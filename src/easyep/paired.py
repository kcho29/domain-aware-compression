"""Paired comparison of two eval configs on the same benchmark problems (pass@1 difference, problem-level bootstrap).

    python -m easyep.paired --eval-dir $WORK/eval --pairs medical_easyep_k64_qerrn-medical-8.8:medical_easyep_k64_q3:medqa_test ...

Each pair is A:B:bench[,bench...]; several benches are pooled at the problem level (each problem weighted equally).
The pooled line combines all pairs by inverse-variance weighting of their differences.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def per_problem(path: Path) -> dict[str, float]:
    out = {}
    for line in open(path):
        r = json.loads(line)
        out[r["id"]] = float(np.mean(r["correct"]))
    return out


def paired(eval_dir: Path, a: str, b: str, benches: list[str], n_boot: int = 10000, seed: int = 0):
    da, db = [], []
    for bench in benches:
        pa, pb = per_problem(eval_dir / a / f"{bench}.jsonl"), per_problem(eval_dir / b / f"{bench}.jsonl")
        ids = sorted(set(pa) & set(pb))
        da += [pa[i] for i in ids]
        db += [pb[i] for i in ids]
    d = np.array(da) - np.array(db)
    rng = np.random.default_rng(seed)
    boots = d[rng.integers(0, len(d), (n_boot, len(d)))].mean(1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    se = d.std(ddof=1) / np.sqrt(len(d))
    return {"a": a, "b": b, "benches": benches, "n": len(d), "acc_a": 100 * np.mean(da), "acc_b": 100 * np.mean(db),
            "diff": 100 * d.mean(), "lo": 100 * lo, "hi": 100 * hi, "se": 100 * se,
            "p_boot": float(min(1.0, 2 * min((boots <= 0).mean(), (boots >= 0).mean())))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dir", required=True)
    ap.add_argument("--pairs", nargs="+", required=True, help="A:B:bench[,bench]")
    ap.add_argument("--out", default=None, help="optional json")
    args = ap.parse_args()
    rows = []
    for p in args.pairs:
        a, b, benches = p.split(":")
        try:
            r = paired(Path(args.eval_dir), a, b, benches.split(","))
        except FileNotFoundError as e:
            print(f"skip {p}: {e.filename} missing")
            continue
        rows.append(r)
        print(f"{a:42s} vs {b:32s} {benches:28s} n={r['n']:5d}  {r['acc_a']:5.1f} vs {r['acc_b']:5.1f}  "
              f"diff {r['diff']:+5.2f} [{r['lo']:+.2f},{r['hi']:+.2f}] p={r['p_boot']:.3f}")
    if len(rows) > 1:
        w = np.array([1 / max(r["se"], 1e-9) ** 2 for r in rows])
        m = float((w * [r["diff"] for r in rows]).sum() / w.sum())
        se = float(1 / np.sqrt(w.sum()))
        print(f"pooled (inverse-variance, {len(rows)} pairs): diff {m:+.2f} +- {1.96 * se:.2f} (z={m / se:.2f})")
    if args.out:
        json.dump(rows, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
