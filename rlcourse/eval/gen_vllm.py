"""Batched vLLM generation for final single-turn tests (math, GPQA, IFEval, IFBench, AlpacaEval, Arena-Hard).

Decoding: greedy by default (the original protocol). --temperature/--top-p/--samples (added 2026-12-01) sample
--samples responses per prompt (vLLM n, seeded by --seed), e.g. the training rollout setting temperature 1.0,
top_p 1.0. Rows of an input that is too long are written once per sample index, all "input_too_long".

Output contract = scripts/generate_local.py, so scripts/score_local_v2.py scores math/science unchanged:
  <out>/generations.jsonl  {id, sample_index, status, response, truncated, finish_reason, prompt_tokens, completion_tokens}
  <out>/manifest.json      {input_sha256, generations_sha256, arguments{model_id, revision, samples_per_prompt,
                            thinking, max_new_tokens, ...}, versions, timing}
Every input id gets a row. Inputs longer than --max-input-tokens are never truncated: they get
status "input_too_long" (score stays unresolved downstream). Responses that hit the budget are kept with
truncated=true (scored unsuccessful by the scorer's protocol).
Input rows: {"id", "prompt" | "messages": [{role, content}], ...}.
"""
import argparse
import hashlib
import importlib.metadata
import json
import platform
import time
from pathlib import Path


def filehash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def versions():
    out = {"python": platform.python_version()}
    for n in ["torch", "transformers", "vllm", "tokenizers"]:
        try:
            out[n] = importlib.metadata.version(n)
        except importlib.metadata.PackageNotFoundError:
            out[n] = None
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--model", required=True, help="local HF snapshot or verified HF export directory")
    ap.add_argument("--model-id", required=True)
    ap.add_argument("--revision", required=True, help="HF revision or export provenance id")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-input-tokens", type=int, default=4096)
    ap.add_argument("--max-new-tokens", type=int, default=32768)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    ap.add_argument("--thinking", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--samples", type=int, default=1)
    a = ap.parse_args()
    if a.samples > 1 and a.temperature == 0.0:
        raise SystemExit("--samples > 1 with greedy decoding would repeat identical responses")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    rows = [json.loads(l) for l in open(a.input) if l.strip()]
    ids = [str(r["id"]) for r in rows]
    assert rows and len(set(ids)) == len(ids), "ids must be unique and nonempty"

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    tok = AutoTokenizer.from_pretrained(a.model)
    prompts, keep, results = [], [], {}
    for r in rows:
        msgs = r.get("prompt") or r.get("messages")
        ids_ = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, enable_thinking=a.thinking)
        ids_ = ids_["input_ids"] if hasattr(ids_, "keys") else ids_
        if len(ids_) > a.max_input_tokens:
            results[str(r["id"])] = {"status": "input_too_long", "prompt_tokens": len(ids_)}
            continue
        prompts.append({"prompt_token_ids": list(ids_)})
        keep.append(str(r["id"]))
    t0 = time.time()
    llm = LLM(model=a.model, tokenizer=a.model, tensor_parallel_size=a.tp, seed=a.seed, dtype="bfloat16",
              max_model_len=a.max_input_tokens + a.max_new_tokens, gpu_memory_utilization=a.gpu_memory_utilization,
              enable_prefix_caching=True)
    t_load = time.time() - t0
    sp = SamplingParams(temperature=a.temperature, top_p=a.top_p, n=a.samples, max_tokens=a.max_new_tokens,
                        seed=a.seed, skip_special_tokens=True)
    t1 = time.time()
    outs = llm.generate(prompts, sp) if prompts else []
    t_gen = time.time() - t1
    per = {}  # (id, sample_index) -> row
    for i, o in zip(keep, outs):
        assert len(o.outputs) == a.samples
        for k, c in enumerate(o.outputs):
            per[(i, k)] = {"status": "ok", "response": c.text, "finish_reason": c.finish_reason,
                           "truncated": c.finish_reason == "length", "prompt_tokens": len(o.prompt_token_ids),
                           "completion_tokens": len(c.token_ids)}
    for i, v in results.items():  # input_too_long
        for k in range(a.samples):
            per[(i, k)] = v
    results = per
    with (out / "generations.jsonl").open("x") as f:
        for i in ids:
            for k in range(a.samples):
                f.write(json.dumps({"id": i, "sample_index": k, **results[(i, k)]}, ensure_ascii=False) + "\n")
    manifest = {
        "input": str(Path(a.input).resolve()), "input_sha256": filehash(a.input),
        "generations_sha256": filehash(out / "generations.jsonl"),
        "arguments": {**vars(a), "samples_per_prompt": a.samples, "temperature": a.temperature, "top_p": a.top_p,
                      "model_id": a.model_id},
        "script_sha256": filehash(__file__), "versions": versions(),
        "timing_s": {"load": round(t_load, 1), "generate": round(t_gen, 1)},
        "counts": {s: sum(1 for v in results.values() if v["status"] == s) for s in {v["status"] for v in results.values()}},
        "truncated": sum(1 for v in results.values() if v.get("truncated")),
        "completion_tokens_total": sum(v.get("completion_tokens", 0) for v in results.values()),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({k: manifest[k] for k in ("counts", "truncated", "timing_s", "completion_tokens_total")}))


if __name__ == "__main__":
    main()
