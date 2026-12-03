"""Build the AlpacaEval 2.0 prompt file (805 instructions) in the gen_vllm.py input format.

Source: tatsu-lab/alpaca_eval (HF dataset) @ 2edc6fad8be6b14ea7230aabfd08188da6b8b814, file alpaca_eval.json
(sha256 d92b92c5...). Only `instruction` and `dataset` are used; the reference `output` field is ignored because we
compare every model against our own student (see judge_pairwise.py).
    python build_alpacaeval.py --raw <raw/alpaca_eval.json> --out <alpacaeval_prompts.jsonl>
"""
import argparse
import hashlib
import json

DS_REV = "2edc6fad8be6b14ea7230aabfd08188da6b8b814"
SHA = "d92b92c51e8f1962a21193abe74e6f727c2bc8286035f4041505ff38a7c3ae51"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    b = open(a.raw, "rb").read()
    assert hashlib.sha256(b).hexdigest() == SHA, "alpaca_eval.json does not match the pinned revision"
    rows = json.loads(b)
    assert len(rows) == 805
    with open(a.out, "x") as f:
        for i, r in enumerate(rows):
            f.write(json.dumps({"id": f"ae_{i:03d}", "prompt": [{"role": "user", "content": r["instruction"]}],
                                "dataset": r["dataset"]}) + "\n")
    print(len(rows), "rows ->", a.out)


if __name__ == "__main__":
    main()
