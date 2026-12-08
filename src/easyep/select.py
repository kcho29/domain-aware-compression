"""Turn importance statistics into per-layer keep-sets (EASY-EP Sec. 4.3 / Eq. 4).

Methods (column "Method" of paper Table 2/3):
    random      uniformly random experts per layer
    frequency   Eq. 2 f
    gating      Eq. 2 r  (== ablation "w/o both")
    easyep      Eq. 3    (g * ||e|| * s)
    gnorm       ablation "w/o token"  (g * ||e||)
    gs          ablation "w/o norm"   (g * s)
    easyep_in / gs_in   variants with s computed on the normed MoE input instead of the residual stream

Selection is fixed-ratio per layer (the paper's main setting): keep the top-M experts at every layer.
Mixed-domain scores normalise each domain's scores over the experts of a layer and sum (Eq. 4).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

METHODS = ["random", "frequency", "gating", "easyep", "gnorm", "gs", "easyep_in", "gs_in"]
_STAT = {"frequency": "freq", "gating": "gate"}


def load_scores(path, demos: slice | list[int] | None = None) -> dict[str, np.ndarray]:
    """Returns {stat: [L, N]} summed over the selected demos."""
    z = np.load(path, allow_pickle=False)
    out = {}
    for k in ["freq", "gate", "gnorm", "gs", "easyep", "gs_in", "easyep_in"]:
        a = z[k]
        out[k] = (a if demos is None else a[demos]).sum(0)
    out["moe_layers"] = z["moe_layers"]
    return out


def method_scores(scores: dict[str, np.ndarray], method: str, seed: int = 0) -> np.ndarray:
    if method == "random":
        L, N = scores["freq"].shape
        return np.random.default_rng(seed).random((L, N))
    return scores[_STAT.get(method, method)]


def mix(score_list: list[np.ndarray]) -> np.ndarray:
    """Eq. 4: per-layer normalisation then sum over domains."""
    return sum(s / s.sum(axis=1, keepdims=True).clip(min=1e-30) for s in score_list)


def topm(score: np.ndarray, m: int) -> list[list[int]]:
    """Top-m experts per layer, returned sorted by original expert index (so pruned order is stable)."""
    if not np.isfinite(score).all():
        bad = np.where(~np.isfinite(score).all(axis=1))[0].tolist()
        raise ValueError(f"[select] non-finite scores at layers {bad}")
    # stable argsort on -score; ties broken by lower expert index
    order = np.argsort(-score, axis=1, kind="stable")[:, :m]
    return [sorted(row.tolist()) for row in order]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", nargs="+", required=True, help="one .npz per domain (several => mixed-domain)")
    ap.add_argument("--method", required=True, choices=METHODS)
    ap.add_argument("--keep", type=int, required=True, help="experts kept per layer (paper: 50%% and 25%%)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    per_dom = [load_scores(p) for p in args.scores]
    raw = [method_scores(s, args.method, args.seed) for s in per_dom]
    score = raw[0] if len(raw) == 1 else mix(raw)
    keep = topm(score, args.keep)
    layers = per_dom[0]["moe_layers"].tolist()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({"method": args.method, "keep_per_layer": args.keep, "scores": args.scores,
                   "seed": args.seed, "keep": {str(l): k for l, k in zip(layers, keep)}}, f)
    print(f"[select] wrote {args.out}")


if __name__ == "__main__":
    main()
