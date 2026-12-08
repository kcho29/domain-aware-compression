"""Per-expert bit allocation under a memory budget, from easyep.snr statistics.

Each kept expert e picks a bit-width b_e from BITS to minimise  sum_e cost_e(b_e)  subject to
sum_e bytes(b_e) <= budget. Solved exactly for the Lagrangian relaxation: for a multiplier lam every expert picks
argmin_b cost_e(b) + lam * bytes(b); lam is bisected to the largest-cost-reduction point that fits the budget, then
leftover bytes are spent greedily on the best remaining upgrades.

Objectives (cost_e(b)):
  err   outE[b]                     domain-weighted output error of expert e at b bits (sum_t g^2 ||dy||^2)
  errn  outE[b] / sum_e' outY[e']   err normalised per layer (raw err is dominated by the last layers' large outputs)
  snr   outE[b] / outD              1 / functional SNR on outputs: quant noise relative to the post-training delta
  snrw  sum_p sigE[p,b] / sum_p sigD[p]   groupmate's tr(E Sigma E^T) / tr(D Sigma D^T), per-projection traces
  wq    outE[b] / n                 error per routed token: ignores how often the domain uses e (frequency ablation)
  layer mean_e' err[l, e', b]       raw err averaged within each layer: per-layer bits (protects the late layers);
                                    the errn layer mean is ~flat, i.e. errn's gain is all within-layer expert choice
  use   g2_e / sum_l g2 * 4^-b      routing usage only (gate^2 mass), generic RTN error curve, no quant measurements
  imp   s_e / sum_l s * 4^-b        EASY-EP importance score (--scores) as the allocator, generic RTN error curve
Uniform allocation is the domain-agnostic baseline (`easyep.quant --bits`).

Joint drop-or-quantize (--drop-weight alpha --scores <domain scores.npz> --keep-per-layer M [M ...] --keep-out k.json):
dropping is a 0-byte option with cost  alpha * s_e / sum_l s  (s = EASY-EP score, token-weighted). For each M the
solver picks which N-M experts per layer to drop *and* the bits of the rest under one Lagrangian, then the M with the
lowest total cost wins. --bit2-weight beta multiplies the 2-bit error (2-bit RTN noise exceeds the post-training
signal, SNR ~0.1, and its damage is underestimated by output energy). With objective errn the total is the
easyep.predict damage; alpha = 3, beta = 2 fit the divergence screens best (rho 0.96, 264 cells) and reproduce the
measured keep-count ladder (48/64/80/88 at 7.4/8.8/10.2/11.6 GB). '{M}' in --keep-out / --out is the chosen M.
The drop term must not be outY: gnorm pruning already minimises outY and is 20 points worse on math (Goodhart).
Same M in every layer (one num_experts per checkpoint for vLLM).

    python -m easyep.alloc --snr $WORK/snr/math.npz --objective err --budget-gb 10 [--keep keep.json] --out a.json
    python -m easyep.alloc --snr $WORK/snr/math.npz --objective errn --budget-gb 8.8 --drop-weight 10 \
        --scores $WORK/scores/math.npz --bit2-weight 2 --keep-per-layer 48 56 64 72 80 88 96 --keep-out '$WORK/keep/math_joint_k{M}.json' \
        --out '$WORK/alloc/math_joint_k{M}__qjoint-math-8.8.json'
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .quant import EXPERT_PARAMS, LAYERS, N_EXPERTS, NON_EXPERT_PARAMS, bits_per_weight, model_bytes

EPS = 1e-30


def load_snr(paths: list[str]) -> dict[str, np.ndarray]:
    """Sum statistics over several snr files (e.g. one per domain -> mixed / domain-agnostic)."""
    tot = None
    for p in paths:
        z = np.load(p, allow_pickle=False)
        d = {k: z[k] for k in ("n", "g2", "sigD", "sigE", "outD", "outE", "outY")}
        bits = z["bits"].tolist()
        tot = d if tot is None else {k: tot[k] + d[k] for k in d}
    tot["bits"] = bits
    return tot


def cost_table(st: dict[str, np.ndarray], objective: str, importance: np.ndarray | None = None
               ) -> tuple[np.ndarray, list[int]]:
    """[L, N, B'] cost for each candidate bit-width in BITS' = snr bits + [16] (16 = lossless, cost 0)."""
    bits = list(st["bits"]) + [16]
    curve = 4.0 ** -np.array(st["bits"], dtype=float)  # RTN MSE ~ step^2 ~ 4^-b
    if objective == "err":
        c = st["outE"]
    elif objective == "errn":  # error relative to the layer's total MoE output energy (removes depth scaling)
        c = st["outE"] / (st["outY"].sum(1)[:, None, None] + EPS)
    elif objective == "snr":
        c = st["outE"] / (st["outD"][..., None] + EPS)
    elif objective == "snrw":
        c = st["sigE"].sum(2) / (st["sigD"].sum(2)[..., None] + EPS)
    elif objective == "wq":
        c = st["outE"] / (st["n"][..., None] + 1.0)
    elif objective == "layer":
        c = np.broadcast_to(st["outE"].mean(1, keepdims=True), st["outE"].shape).copy()
    elif objective in ("use", "imp"):
        w = st["g2"] if objective == "use" else importance
        if w is None:
            raise ValueError("objective imp needs importance scores (--scores)")
        w = w / (w.sum(1, keepdims=True) + EPS)
        c = w[..., None] * curve
    else:
        raise ValueError(objective)
    c = np.concatenate([c, np.zeros(c.shape[:2] + (1,))], -1)
    # experts never routed on the calibration text have zero measured cost at every width; keep them ordered by
    # bit-width with a tiny tie-breaker so the solver gives them the cheapest width rather than an arbitrary one
    c = c + 1e-12 * (np.arange(len(bits))[::-1] / len(bits))
    return c, bits


def allocate(cost: np.ndarray, bits: list[int], budget_bytes: float, keep: dict[int, list[int]] | None = None,
             group: int = 128, min_bits: int | None = None, max_bits: int | None = None) -> dict[int, list[int]]:
    L, N, _ = cost.shape
    nbytes = np.array([EXPERT_PARAMS * bits_per_weight(b, group) / 8 for b in bits])
    allowed = np.array([(min_bits is None or b >= min_bits) and (max_bits is None or b <= max_bits) for b in bits])
    mask = np.zeros((L, N), bool)
    for l in range(L):
        mask[l, keep[l] if keep is not None else range(N)] = True
    budget = budget_bytes - NON_EXPERT_PARAMS * 2  # non-expert weights stay bf16
    c = np.where(allowed, cost, np.inf)[mask]  # [K, B]
    if nbytes[allowed].min() * len(c) > budget:
        raise ValueError(f"budget {budget_bytes / 1e9:.2f} GB below the minimum for {len(c)} experts")

    def pick(lam):
        return np.argmin(c + lam * nbytes, -1)

    lo, hi = 0.0, 1.0
    while nbytes[pick(hi)].sum() > budget:
        hi *= 4
    for _ in range(100):
        mid = (lo + hi) / 2
        if nbytes[pick(mid)].sum() > budget:
            lo = mid
        else:
            hi = mid
    choice = pick(hi)
    # spend the remaining slack greedily: best cost reduction per extra byte that still fits
    spent = nbytes[choice].sum()
    rows = np.arange(len(c))
    while True:
        extra = nbytes[None, :] - nbytes[choice][:, None]                  # [K, B]
        ok = (extra > 0) & (spent + extra <= budget) & np.isfinite(c)
        if not ok.any():
            break
        gain = np.where(ok, (c[rows, choice][:, None] - c) / np.where(ok, extra, 1.0), -np.inf)
        i, bj = np.unravel_index(np.argmax(gain), gain.shape)
        if gain[i, bj] <= 0:
            break
        spent += extra[i, bj]
        choice[i] = bj
    out = np.full((L, N), 16, dtype=int)
    out[mask] = np.array(bits)[choice]
    return {l: out[l].tolist() for l in range(L)}


def allocate_joint(cost: np.ndarray, drop: np.ndarray, bits: list[int], budget_bytes: float, m: int,
                   group: int = 128, min_bits: int | None = None, max_bits: int | None = None,
                   by_score: bool = False) -> tuple[dict[int, list[int]], dict[int, list[int]], float]:
    """Keep exactly m experts per layer. For a multiplier lam each expert's best kept option costs
    v = min_b cost[b] + lam * bytes(b); each layer drops the N-m experts with the smallest drop - v. lam is bisected to
    the budget, then bits are re-solved (with greedy fill) among the chosen experts. by_score: keep the top-m by drop
    cost instead (the score decides which experts, the objective only M and bits). Returns (keep, bits, total cost)."""
    L, N, _ = cost.shape
    nbytes = np.array([EXPERT_PARAMS * bits_per_weight(b, group) / 8 for b in bits])
    allowed = np.array([(min_bits is None or b >= min_bits) and (max_bits is None or b <= max_bits) for b in bits])
    c = np.where(allowed, cost, np.inf)
    budget = budget_bytes - NON_EXPERT_PARAMS * 2
    if nbytes[allowed].min() * L * m > budget:
        raise ValueError(f"budget {budget_bytes / 1e9:.2f} GB below the minimum for {m} experts/layer")

    def keep_at(lam):
        v = (c + lam * nbytes).min(-1)                                   # [L, N]
        order = np.argsort(drop - v, axis=1)                             # cheapest-to-drop first
        k = np.sort(order[:, N - m:], axis=1)
        b = np.take_along_axis(np.argmin(c + lam * nbytes, -1), k, 1)
        return k, nbytes[b].sum()

    if by_score:
        k = np.sort(np.argsort(-drop, axis=1)[:, :m], axis=1)
    else:
        lo, hi = 0.0, 1.0
        while keep_at(hi)[1] > budget:
            hi *= 4
        for _ in range(100):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if keep_at(mid)[1] > budget else (lo, mid)
        k, _ = keep_at(hi)
    keep = {l: k[l].tolist() for l in range(L)}
    alloc = allocate(cost, bits, budget_bytes, keep, group, min_bits, max_bits)
    bidx = {b: i for i, b in enumerate(bits)}
    mask = np.zeros((L, N), bool)
    for l in range(L):
        mask[l, keep[l]] = True
    ch = np.array([[bidx[b] for b in alloc[l]] for l in range(L)])
    total = float(np.take_along_axis(cost, ch[..., None], -1)[..., 0][mask].sum() + drop[~mask].sum())
    return keep, alloc, total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--snr", nargs="+", required=True, help="easyep.snr npz(s); several are summed")
    ap.add_argument("--objective", default="err", choices=["err", "errn", "snr", "snrw", "wq", "layer", "use", "imp"])
    ap.add_argument("--scores", nargs="+", default=None, help="easyep.score npz(s) for --objective imp")
    ap.add_argument("--budget-gb", type=float, required=True, help="total model size incl. bf16 non-expert weights")
    ap.add_argument("--keep", default=None, help="json from easyep.select: allocate only among kept experts")
    ap.add_argument("--min-bits", type=int, default=2)
    ap.add_argument("--max-bits", type=int, default=16)
    ap.add_argument("--group", type=int, default=128)
    ap.add_argument("--out", required=True)
    ap.add_argument("--drop-weight", type=float, default=None, help="joint drop-or-quantize: alpha (needs --scores)")
    ap.add_argument("--keep-per-layer", type=int, nargs="+", default=None, help="joint: candidate M (best is kept)")
    ap.add_argument("--keep-out", default=None, help="joint: where to write the chosen keep json ({M} = chosen M)")
    ap.add_argument("--bit2-weight", type=float, default=1.0, help="multiply the 2-bit cost column (beta)")
    ap.add_argument("--by-score", action="store_true", help="joint: experts = top-M by score; solve only M and bits")
    args = ap.parse_args()
    st = load_snr(args.snr)
    imp = None
    if args.scores:
        from .select import load_scores, mix
        sc = [load_scores(p)["easyep"] for p in args.scores]
        imp = sc[0] if len(sc) == 1 else mix(sc)
    cost, bits = cost_table(st, args.objective, imp)
    if args.bit2_weight != 1.0 and 2 in bits:
        cost = cost.copy()
        cost[..., bits.index(2)] *= args.bit2_weight
    keep = {int(l): v for l, v in json.load(open(args.keep))["keep"].items()} if args.keep else None
    extra = {}
    if args.drop_weight is not None:
        if imp is None or not args.keep_per_layer or not args.keep_out or keep is not None:
            raise SystemExit("joint mode needs --scores, --keep-per-layer, --keep-out and no --keep")
        drop = args.drop_weight * imp / (imp.sum(1, keepdims=True) + EPS)
        res = {}
        for m in args.keep_per_layer:
            try:
                res[m] = allocate_joint(cost, drop, bits, args.budget_gb * 1e9, m, args.group, args.min_bits,
                                        args.max_bits, args.by_score)
                print(f"[alloc] joint M={m}: total cost {res[m][2]:.3f}")
            except ValueError as e:
                print(f"[alloc] joint M={m}: {e}")
        m = min(res, key=lambda k: res[k][2])
        keep, alloc, _ = res[m]
        args.keep_out, args.out = args.keep_out.replace("{M}", str(m)), args.out.replace("{M}", str(m))
        Path(args.keep_out).parent.mkdir(parents=True, exist_ok=True)
        json.dump({"method": f"joint(alpha={args.drop_weight:g}{', by_score' if args.by_score else ''})", "keep_per_layer": m, "scores": args.scores,
                   "bit2_weight": args.bit2_weight, "budget_gb": args.budget_gb,
                   "keep": {str(l): v for l, v in keep.items()}}, open(args.keep_out, "w"))
        extra = {"drop_weight": args.drop_weight, "bit2_weight": args.bit2_weight, "by_score": args.by_score,
                 "keep_per_layer": m, "keep_costs": {k: v[2] for k, v in res.items()}}
        args.keep = args.keep_out
    else:
        alloc = allocate(cost, bits, args.budget_gb * 1e9, keep, args.group, args.min_bits, args.max_bits)
    gb = model_bytes(alloc, keep, args.group) / 1e9
    hist = np.unique([b for l in alloc for i, b in enumerate(alloc[l]) if keep is None or i in keep[l]],
                     return_counts=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump({"group": args.group, "bits": {str(l): v for l, v in alloc.items()}, "model_gb": gb,
               "objective": args.objective, "snr": args.snr, "keep": args.keep, "budget_gb": args.budget_gb, **extra},
              open(args.out, "w"))
    print(f"[alloc] {args.out}: {gb:.2f} GB, bits histogram {dict(zip(*[h.tolist() for h in hist]))}")


if __name__ == "__main__":
    main()
