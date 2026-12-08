"""Grade a saved _raw_*.jsonl (written by generate.py before grading) and write per-bench results + summaries.

Recovery path for jobs that finished generating but died while grading:
  python -m easyep.regrade --raw runs/raw/x.jsonl --benches medqa_test --tag medical_random_k64 --out-dir runs/eval/medical_random_k64
Must be called with the same --benches (order) / --n / --limit / --seed as the generate run.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from . import data
from .generate import DEFAULT_N, _safe_grade


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--benches", nargs="+", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tokenizer", default="Qwen/Qwen3-30B-A3B")
    args = ap.parse_args()

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    raw = [json.loads(line) for line in open(args.raw)]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    i = 0
    for bench in args.benches:
        items = data.load(bench, n=args.limit, seed=args.seed)
        n = args.n or DEFAULT_N.get(bench, 1)
        rows, accs, lens, trunc = [], [], [], []
        for it in items:
            r = raw[i]
            i += 1
            assert len(r["outputs"]) == n, (bench, it["id"], len(r["outputs"]), n)
            correct = [_safe_grade(it, t) for t in r["outputs"]]
            ntok = [len(x) for x in tok(r["outputs"], add_special_tokens=False).input_ids]
            rows.append({**{k: it[k] for k in ("id", "domain", "kind", "answer")}, "outputs": r["outputs"],
                         "finish_reasons": r["finish_reasons"], "num_tokens": ntok, "correct": correct})
            if correct[0] is not None:
                accs.append(np.mean(correct))
            lens += ntok
            trunc += [fr == "length" for fr in r["finish_reasons"]]
        with open(out_dir / f"{bench}.jsonl", "w") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")
        summary = {"tag": args.tag, "bench": bench, "n": n, "num_problems": len(items),
                   "pass@1": float(np.mean(accs)) * 100 if accs else None,
                   "mean_tokens": float(np.mean(lens)), "truncated_frac": float(np.mean(trunc)),
                   "regraded_from": str(args.raw)}
        json.dump(summary, open(out_dir / f"{bench}.summary.json", "w"), indent=2)
        print(f"[regrade] {args.tag} {bench}: {summary}", flush=True)
    assert i == len(raw), f"raw has {len(raw)} rows, consumed {i}: benches/limit mismatch"


if __name__ == "__main__":
    main()
