"""A-priori damage predictor: how much will compression C hurt domain d, from calibration statistics alone?

    damage(C, d) = sum_{l,e} cost_d[l, e, C(l, e)]
        cost = outY[l, e]       if C drops expert e        (its gate-weighted output energy on domain-d tokens)
             = outE[l, e, b]    if C stores it at b bits   (gate-weighted output error of b-bit RTN)
             = 0                if bf16
    damage_rel(C, d) = sum_l  sum_e cost[l, e] / sum_e outY[l, e]   (relative per-layer damage, summed over layers)
    damage_w(C, d)   = alpha * sum_l sum_{e dropped} s_le / sum_e s_le  +  sum_l sum_{e kept} beta_b * outE_le(b) / sum_e outY_le
        s = EASY-EP importance score (token-weighted) from $WORK/scores/<d>.npz, beta_2 = --bit2-weight, others 1

Dropping an expert is a structured error (and shifts routing), so it is weighted alpha > 1 against RTN noise of the
same energy; 2-bit RTN (SNR ~0.1) is underestimated by output error, hence beta. outY as the drop term ranks
collapsed gating/gnorm pruning as harmless (gnorm *is* the outY-optimal selection, 20 points worse: Goodhart), the
token-weighted score does not. alpha = 3, beta = 2 fit the divergence screens best (runs/FINDINGS.md 2026-11-28).

using $WORK/snr/<d>.npz (easyep.snr). No forward pass on the compressed model and no generation. The bit allocator
(easyep.alloc, objective err/errn) minimises the same quantity for one domain, so this is also the method's
objective evaluated under any domain's statistics.

    python -m easyep.predict --runs runs/eval --snr runs/snr --keep runs/keep --divq runs/divq --out figs/predict.csv

Correlates -damage with measured pass@1 (Spearman, per benchmark) next to the teacher-forced TV screen where both exist.
"""

from __future__ import annotations

import argparse
import ast
import csv
import json
import re
from pathlib import Path

import numpy as np

BENCH_DOMAIN = {"aime24": "math", "aime25": "math", "hmmt25": "math", "math500": "math", "gsm8k": "math",
                "gpqa_diamond": "science", "medqa_test": "medical"}
TAG_RE = re.compile(r"^(?P<base>full|(?P<dom>[a-z]+)_(?P<method>[a-z_]+?)_k(?P<k>\d+))(?:_(?P<q>q.+))?$")


def _rank(x: np.ndarray) -> np.ndarray:
    o = np.argsort(x, kind="stable"); r = np.empty(len(x)); r[o] = np.arange(len(x), dtype=float)
    for v in np.unique(x):  # average ties
        r[x == v] = r[x == v].mean()
    return r


def spearmanr(a, b) -> tuple[float]:
    return (float(np.corrcoef(_rank(np.asarray(a, float)), _rank(np.asarray(b, float)))[0, 1]),)


def load_stats(snr_dir: Path, dom: str) -> dict[str, np.ndarray]:
    z = np.load(snr_dir / f"{dom}.npz")
    return {"outY": z["outY"], "outE": z["outE"], "bits": z["bits"]}


def config_bits(tag: str, eval_dir: Path, keep_dir: Path, L: int = 48, N: int = 128) -> np.ndarray | None:
    """[L, N] storage bits per expert, 0 = dropped, 16 = bf16. None if the tag can't be resolved."""
    m = TAG_RE.match(tag)
    if not m:
        return None
    bits = np.full((L, N), 16, dtype=int)
    qf = eval_dir / tag / "easyep_quant.json"
    if qf.exists():
        b = json.load(open(qf))["bits"]
        b = ast.literal_eval(b) if isinstance(b, str) else b
        bits = np.array([b[str(l)] for l in range(L)], dtype=int)
    elif m["q"]:
        if not m["q"][1:].isdigit():
            return None
        bits[:] = int(m["q"][1:])
    if m["base"] != "full":
        kf = keep_dir / f"{m['base']}.json"
        if not kf.exists():
            return None
        keep = json.load(open(kf))["keep"]
        mask = np.zeros((L, N), bool)
        for l in range(L):
            mask[l, keep[str(l)]] = True
        bits[~mask] = 0
    return bits


def damage(bits: np.ndarray, st: dict[str, np.ndarray], score: np.ndarray | None = None, alpha: float = 3.0,
           beta: float = 2.0) -> dict[str, float]:
    cost = np.zeros(bits.shape)
    cost[bits == 0] = st["outY"][bits == 0]
    for bi, b in enumerate(st["bits"]):
        sel = bits == b
        cost[sel] = st["outE"][..., bi][sel]
    rel = cost / (st["outY"].sum(1, keepdims=True) + 1e-30)
    out = {"damage": float(cost.sum()), "damage_rel": float(rel.sum()),
           "drop_rel": float(rel[bits == 0].sum()), "quant_rel": float(rel[bits > 0].sum())}
    if score is not None:
        out["drop_score"] = float((score / (score.sum(1, keepdims=True) + 1e-30))[bits == 0].sum())
        out["damage_w"] = alpha * out["drop_score"] + out["quant_rel"] + (beta - 1) * float(rel[bits == 2].sum())
    return out


def load_tv(divq: Path | None, div_csv: Path | None) -> dict[tuple[str, str], float]:
    tv = {}
    if div_csv and div_csv.exists():
        for r in csv.DictReader(open(div_csv)):
            tv[(r["config"], r["bench"])] = float(r["tv_samp"])
    if divq and divq.exists():
        for f in sorted(divq.glob("*.summary.json")):
            d = json.load(open(f))
            for cfg, v in d["summary"].items():
                tv[(Path(cfg).name.removesuffix(".json").replace("__", "_"), d["meta"]["bench"])] = v["tv_samp"]
    return tv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs/eval")
    ap.add_argument("--snr", default="runs/snr")
    ap.add_argument("--keep", default="runs/keep")
    ap.add_argument("--divq", default="runs/divq")
    ap.add_argument("--div-csv", default="figs/divergence.csv")
    ap.add_argument("--out", default="figs/predict.csv")
    ap.add_argument("--scores", default="runs/scores", help="dir with easyep.score <domain>.npz")
    ap.add_argument("--drop-weight", type=float, default=3.0, help="alpha in damage_w")
    ap.add_argument("--bit2-weight", type=float, default=2.0, help="beta in damage_w")
    args = ap.parse_args()
    runs, snr, keep = Path(args.runs), Path(args.snr), Path(args.keep)
    stats = {d: load_stats(snr, d) for d in set(BENCH_DOMAIN.values())}
    tv = load_tv(Path(args.divq), Path(args.div_csv))
    from .select import load_scores
    scores = {d: load_scores(Path(args.scores) / f"{d}.npz")["easyep"] for d in stats}

    rows = []
    for tdir in sorted(p for p in runs.iterdir() if p.is_dir()):
        bits = config_bits(tdir.name, runs, keep)
        if bits is None:
            continue
        for sf in sorted(tdir.glob("*.summary.json")):
            bench = sf.name.removesuffix(".summary.json")
            if bench not in BENCH_DOMAIN:
                continue
            s = json.load(open(sf))
            dom = BENCH_DOMAIN[bench]
            d = damage(bits, stats[dom], scores[dom], args.drop_weight, args.bit2_weight)
            rows.append({"tag": tdir.name, "bench": bench, "pass1": s["pass@1"], **d,
                         "tv_samp": tv.get((tdir.name, bench), np.nan), "frac_kept": float((bits > 0).mean())})
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    print(f"{'bench':14s} {'n':>3s}  rho(-damage) rho(-damage_rel) rho(-damage_w) | n_tv  rho(-damage_w) rho(-tv)  (same configs)")
    for bench in BENCH_DOMAIN:
        r = [x for x in rows if x["bench"] == bench]
        if len(r) < 5:
            continue
        p = np.array([x["pass1"] for x in r])
        a = spearmanr(-np.array([x["damage"] for x in r]), p)[0]
        b = spearmanr(-np.array([x["damage_rel"] for x in r]), p)[0]
        c = spearmanr(-np.array([x["damage_w"] for x in r]), p)[0]
        t = [x for x in r if not np.isnan(x["tv_samp"])]
        line = f"{bench:14s} {len(r):3d}  {a:+.2f}        {b:+.2f}            {c:+.2f}          |"
        if len(t) >= 5:
            pt = np.array([x["pass1"] for x in t])
            line += (f" {len(t):4d}  {spearmanr(-np.array([x['damage_w'] for x in t]), pt)[0]:+.2f}          "
                     f"{spearmanr(-np.array([x['tv_samp'] for x in t]), pt)[0]:+.2f}")
        print(line)
    print(f"wrote {args.out} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
