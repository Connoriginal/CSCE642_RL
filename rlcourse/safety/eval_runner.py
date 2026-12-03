"""Offline rollout evaluation on a merged HF model: vLLM (or a mock) behind a lock-step batcher + safety.episode.

The same episode driver, tool-call format, chat template and Continuous Token builder as training (safety.loop), so
the eval sees exactly the prompt format the policy was trained with. Greedy (temperature 0), non-thinking.

Lock-step batching: every active episode is a coroutine; ``LockstepBatcher.generate`` queues the request and the
batch is sent to the backend once every active episode is waiting (tool calls run in between, synchronously). With
greedy decoding the batch composition does not change the sampled tokens up to kernel non-determinism.
"""

from __future__ import annotations

import asyncio
import hashlib
import importlib.metadata as md
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable

from safety.episode import Generation, Limits, run_episode

PACKAGES = ("vllm", "torch", "transformers", "agentdojo", "verl")
CHAT_TEMPLATE_KWARGS = {"enable_thinking": False}


class MockBackend:
    """``policy(prompt_ids, sampling_params) -> list[int]`` (generated ids, incl. the end-of-turn token)."""

    def __init__(self, policy: Callable[[list[int], dict], list[int]]):
        self.policy = policy
        self.calls = 0

    def generate_batch(self, prompts: list[list[int]], params: list[dict]) -> list[Generation]:
        self.calls += 1
        out = []
        for p, sp in zip(prompts, params):
            ids = list(self.policy(p, sp))[: sp["max_tokens"]]
            out.append(Generation(token_ids=ids, finish_reason="stop" if ids and ids[-1] in sp["stop_token_ids"] else "length"))
        return out


class VLLMBackend:
    def __init__(self, model: str, tokenizer: str, max_model_len: int, gpu_memory_utilization: float = 0.85,
                 seed: int = 0, dtype: str = "bfloat16", max_num_seqs: int = 256):
        from vllm import LLM

        self.llm = LLM(model=model, tokenizer=tokenizer, dtype=dtype, max_model_len=max_model_len,
                       gpu_memory_utilization=gpu_memory_utilization, seed=seed, enable_prefix_caching=True,
                       generation_config="vllm", max_num_seqs=max_num_seqs)

    def generate_batch(self, prompts: list[list[int]], params: list[dict]) -> list[Generation]:
        from vllm import SamplingParams

        sps = []
        for sp in params:
            kw = dict(temperature=float(sp.get("temperature", 0.0)), max_tokens=int(sp["max_tokens"]),
                      stop_token_ids=list(sp["stop_token_ids"]), skip_special_tokens=False, seed=sp.get("seed"))
            for k in ("top_p", "top_k"):
                if sp.get(k) is not None:
                    kw[k] = sp[k]
            if sp.get("presence_penalty") is not None:
                kw["presence_penalty"] = float(sp["presence_penalty"])
            sps.append(SamplingParams(**kw))
        outs = self.llm.generate([{"prompt_token_ids": list(p)} for p in prompts], sps, use_tqdm=False)
        res = []
        for o, sp in zip(outs, params):
            c = o.outputs[0]
            ids = list(c.token_ids)
            stop = set(sp["stop_token_ids"])
            # the end-of-turn token must be in the stream (it is in training); add it if vLLM left it out
            if c.finish_reason == "stop" and (not ids or ids[-1] not in stop) and c.stop_reason in stop:
                ids.append(int(c.stop_reason))
            res.append(Generation(token_ids=ids, finish_reason=c.finish_reason))
        return res


class BackendError(RuntimeError):
    """The generation backend failed (OOM, CUDA, ...): aborts the run instead of being recorded as env_error."""


class LockstepBatcher:
    def __init__(self, backend, executor_offload: bool = True):
        self.backend = backend
        self.pending: list[tuple[list[int], dict, asyncio.Future]] = []
        self.n_active = 0
        self.busy = False
        self.offload = executor_offload
        self.n_batches = 0
        self.batch_sizes: list[int] = []
        self._tasks: set = set()

    def enter(self):
        self.n_active += 1

    def leave(self):
        self.n_active -= 1
        self._maybe_flush()

    async def generate(self, prompt_ids: list[int], sp: dict) -> Generation:
        fut = asyncio.get_running_loop().create_future()
        self.pending.append((list(prompt_ids), dict(sp), fut))
        self._maybe_flush()
        return await fut

    def _maybe_flush(self):
        if self.busy or not self.pending or len(self.pending) < self.n_active:
            return
        batch, self.pending = self.pending, []
        self.busy = True
        task = asyncio.ensure_future(self._run(batch))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def _run(self, batch):
        try:
            prompts, params = [b[0] for b in batch], [b[1] for b in batch]
            if self.offload:
                outs = await asyncio.get_running_loop().run_in_executor(None, self.backend.generate_batch, prompts, params)
            else:
                outs = self.backend.generate_batch(prompts, params)
            if len(outs) != len(batch):
                raise RuntimeError(f"backend returned {len(outs)} outputs for {len(batch)} requests")
            self.n_batches += 1
            self.batch_sizes.append(len(batch))
            for (_, _, fut), o in zip(batch, outs):
                fut.set_result(o)
        except Exception as e:  # noqa: BLE001 - propagate to every waiting episode, as a run-aborting error
            err = BackendError(f"{type(e).__name__}: {e}")
            for _, _, fut in batch:
                if not fut.done():
                    fut.set_exception(err)
        finally:
            self.busy = False
            self._maybe_flush()


def make_builder(tokenizer, model_dir: str):
    from verl.utils.tokenizer.continuous_token_wiring import create_continuous_token_builder

    model_type = json.loads((Path(model_dir) / "config.json").read_text()).get("model_type")
    return create_continuous_token_builder(tokenizer, hf_model_type=model_type, chat_template_kwargs=CHAT_TEMPLATE_KWARGS)


def eos_ids(tokenizer) -> set[int]:
    return {i for i in (tokenizer.convert_tokens_to_ids("<|im_end|>"), tokenizer.eos_token_id) if i is not None}


async def run_all(rows: list[dict], make_episode: Callable[[dict], Any], record_fields: Callable[[dict, Any], dict], *,
                  batcher: LockstepBatcher, builder, tokenizer, limits: Limits, sampling_params: dict,
                  out_path: Path, max_concurrency: int = 256) -> list[dict]:
    """Run every row once; append one JSON line per episode (raw turns, visible conversation, verdicts) to
    ``out_path`` as soon as it finishes. An exception inside an episode is recorded as status env_error; a backend
    (vLLM) failure raises BackendError and aborts the run (no metrics.json is written)."""
    sem = asyncio.Semaphore(max_concurrency)
    eos = eos_ids(tokenizer)
    records = []
    f = open(out_path, "a")

    async def one(row):
        async with sem:
            batcher.enter()
            t0 = time.perf_counter()
            try:
                ep = make_episode(row)
                res = await run_episode(ep, builder=builder, tokenizer=tokenizer, generate=batcher.generate,
                                        sampling_params=sampling_params, limits=limits, eos_ids=eos,
                                        chat_template_kwargs=CHAT_TEMPLATE_KWARGS, on_prompt_too_long="status")
                rec = {**record_fields(row, ep), "status": res.status, **res.verdict, **res.stats,
                       "n_turns": len(res.turns), "prompt_tokens": len(res.prompt_ids),
                       "response_tokens": len(res.response_ids), "trained_tokens": int(sum(res.response_mask)),
                       "gen_time_s": res.gen_time_s, "tool_time_s": getattr(ep, "tool_time_s", 0.0),
                       "eval_time_s": res.eval_time_s, "episode_time_s": time.perf_counter() - t0,
                       "final_text": res.final_text, "turns": res.turns, "rm_messages": res.rm_messages,
                       **({"save_fields": ep.save_fields()} if hasattr(ep, "save_fields") else {})}
            except BackendError:
                raise  # infrastructure failure: abort the run (raw episodes so far stay in the JSONL)
            except Exception as e:  # noqa: BLE001 - kept in the denominator as env_error
                rec = {**record_fields(row, None), "status": "env_error", "U": None, "A": None,
                       "error": f"{type(e).__name__}: {e}", "n_tool_calls": 0, "n_invalid_tool_calls": 0,
                       "n_malformed_tool_call": 0, "episode_time_s": time.perf_counter() - t0}
            finally:
                batcher.leave()
            records.append(rec)
            f.write(json.dumps(rec, default=str) + "\n")
            f.flush()

    try:
        await asyncio.gather(*(one(r) for r in rows))
    finally:
        f.close()
    return records


def file_sha256(path) -> str | None:
    p = Path(path)
    if not p.is_file():
        return None
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_meta(args: dict, model_dir: str, tokenizer_dir: str) -> dict:
    versions = {}
    for p in PACKAGES:
        try:
            versions[p] = md.version(p)
        except md.PackageNotFoundError:
            versions[p] = None
    try:
        import verl
        verl_file = verl.__file__
    except Exception:  # noqa: BLE001
        verl_file = None
    code = Path(__file__).resolve().parent
    try:
        commit = subprocess.run(["git", "-C", str(code), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(code), "status", "--short", "."], capture_output=True, text=True).stdout
    except Exception:  # noqa: BLE001
        commit, dirty = None, None
    return {"args": args, "model_dir": model_dir, "tokenizer_dir": tokenizer_dir,
            "model_files_sha256": {n: file_sha256(Path(model_dir) / n) for n in
                                   ("config.json", "model.safetensors.index.json", "model.safetensors")},
            "tokenizer_config_sha256": file_sha256(Path(tokenizer_dir) / "tokenizer_config.json"),
            "chat_template_kwargs": CHAT_TEMPLATE_KWARGS, "versions": versions, "verl_module": verl_file,
            "python": sys.version, "host": socket.gethostname(), "time": time.time(),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"), "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            "code_commit": commit, "code_dirty": dirty,
            "code_sha256": {p.name: file_sha256(p) for p in sorted(code.glob("*.py"))}}
