"""Analyse easyep.divergence outputs.

  python -m easyep.div_analysis --div runs/div --runs runs/eval --out figs/

H2: does mean per-token divergence to the full model predict pass@1 across pruned configs? (Spearman per bench)
H1: expected self-speculative speedup of each drafter config.
  * acceptance per drafted token alpha_t = 1 - tv_samp_t (exact for speculative sampling at the eval settings)
  * expected tokens per verification with gamma drafts, using the *actual* per-position alphas (not iid):
        E = 1 + mean_t sum_{j=1..gamma} prod_{i<j} alpha_{t+i}
  * cost per forward = bytes of weights read (memory-bound decode). Attention + lm_head are always read; MoE
    experts read = distinct experts touched by a batch of B tokens. With uniform routing over M kept experts and
    top-k:  M * (1 - (1 - k/M)^B)  per layer. Batch 1 is attention-dominated; at larger B the full model reads ~all
    128 experts while a pruned drafter reads at most M.
        speedup(B) = E / (gamma * c_draft(B) / c_full(B) + 1)
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

# Qwen3-30B-A3B parameter counts (config.json)
D, LAYERS, Q_DIM, KV_DIM, MOE_I, VOCAB = 2048, 48, 32 * 128, 4 * 128, 768, 151936
ATTN = LAYERS * (2 * D * Q_DIM + 2 * D * KV_DIM)
HEAD = D * VOCAB
EXPERT = 3 * D * MOE_I


def cost(m: int, k: int, batch: int) -> float:
    distinct = m * (1 - (1 - k / m) ** batch)
    return ATTN + HEAD + LAYERS * distinct * EXPERT


def parse_cfg(name: str):
    """'math_easyep_k64@top4' -> (m=64, k=4); 'full@top2' -> (128, 2); 'math_gating_k48' -> (48, 8)."""
    base, _, tk = name.partition("@top")
    m = 128 if base == "full" else int(re.search(r"_k(\d+)$", base).group(1))
    return m, int(tk) if tk else 8


def expected_tokens(alpha: np.ndarray, offsets: np.ndarray, gamma: int) -> float:
    vals = []
    for s, e in zip(offsets[:-1], offsets[1:]):
        a = alpha[s:e]
        n = len(a) - gamma
        if n <= 0:
            continue
        run = np.ones(n)
        tot = np.ones(n)
        for j in range(gamma):
            run = run * a[j:j + n]
            tot += run
        vals.append(tot)
    return float(np.concatenate(vals).mean())


def spearman(x, y) -> float:
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1])


def load_div(path: Path):
    z = np.load(path, allow_pickle=False)
    meta = json.loads(str(z["meta"]))
    return z, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--div", required=True, help="dir with <bench>.npz from easyep.divergence")
    ap.add_argument("--runs", required=True, help="eval dir with <tag>/<bench>.summary.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--gamma", type=int, default=4)
    ap.add_argument("--batches", nargs="*", type=int, default=[1, 8, 32])
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    for f in sorted(Path(args.div).glob("*.npz")):
        if f.stem == "smoke":
            continue
        z, meta = load_div(f)
        bench, off = meta["bench"], z["offsets"]
        for c in meta["configs"]:
            tv = z[f"{c}/tv_samp"]
            r = {"bench": bench, "config": c, "tv_samp": float(tv.mean()), "tv_raw": float(z[f"{c}/tv_raw"].mean()),
                 "kl_raw": float(z[f"{c}/kl_raw"].mean()), "top1": float(z[f"{c}/top1"].mean())}
            r["alpha"] = 1 - r["tv_samp"]
            r["E_tokens"] = expected_tokens(1 - tv, off, args.gamma)
            m, k = parse_cfg(c)
            for b in args.batches:
                r[f"speedup_b{b}"] = r["E_tokens"] / (args.gamma * cost(m, k, b) / cost(128, 8, b) + 1)
            s = Path(args.runs) / c / f"{bench}.summary.json"
            r["pass1"] = json.load(open(s))["pass@1"] if "@" not in c and s.exists() else None
            rows.append(r)

    import pandas as pd

    df = pd.DataFrame(rows)
    df.to_csv(out / "divergence.csv", index=False)
    pd.set_option("display.width", 200)
    print("\n== H2: does divergence predict accuracy? (Spearman over pruned configs with a measured pass@1)")
    for bench, g in df[df.pass1.notna()].groupby("bench"):
        msg = "  ".join(f"{m}: {spearman(-g[m], g.pass1) if m != 'top1' else spearman(g[m], g.pass1):+.2f}"
                        for m in ("tv_samp", "kl_raw", "top1"))
        print(f"{bench:13} n={len(g):2}  {msg}")
    print(f"\n== H1: drafter candidates (gamma={args.gamma}; speedup = E / (gamma*c_draft/c_full + 1))")
    cols = ["bench", "config", "alpha", "top1", "E_tokens"] + [f"speedup_b{b}" for b in args.batches]
    dr = df[df.config.str.contains("@top") | df.config.str.contains("_easyep_k(?:64|48)$")]
    print(dr[cols].sort_values(["bench", "alpha"], ascending=[True, False]).to_string(index=False, float_format="%.3f"))
    figures(df, out)



def figures(df, out: Path):
    """tv_vs_accuracy: H2 scatter (math benches); acceptance_matrix: in- vs cross-domain alpha of EASY-EP subsets."""
    import matplotlib.pyplot as plt

    from .viz import CMAP, INK, METHOD_COLOR, METHOD_LABEL, MUTED, _save

    d = df[df.pass1.notna() & df.bench.isin(["aime24", "aime25", "hmmt25"])].copy()
    d = d.groupby("config", as_index=False)[["tv_samp", "pass1"]].mean()
    d["method"] = d.config.str.extract(r"^(?:math|mix)_(.+)_k\d+$")[0]
    d["k"] = d.config.str.extract(r"_k(\d+)$")[0].astype(int)
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    for m, g in d.groupby("method"):
        mixed = g.config.str.startswith("mix")
        ax.scatter(g.tv_samp[~mixed], g.pass1[~mixed], s=34, color=METHOD_COLOR[m], label=METHOD_LABEL[m],
                   edgecolor="white", linewidth=0.8, zorder=3)
        ax.scatter(g.tv_samp[mixed], g.pass1[mixed], s=34, facecolor="white", edgecolor=METHOD_COLOR[m],
                   linewidth=1.4, zorder=3)
    for _, r in d.iterrows():
        if r.config in ("math_gnorm_k64", "math_easyep_k64", "math_easyep_k48", "math_gating_k96",
                        "math_gating_k80", "math_easyep_k32"):
            ax.annotate(f"k{r.k}", (r.tv_samp, r.pass1), xytext=(5, 2), textcoords="offset points",
                        fontsize=7, color=INK)
    ax.set_xscale("log")
    ax.set_xlabel("mean per-token TV to full model (log)")
    ax.set_ylabel("pass@1, mean of AIME24/25 + HMMT25 (%)")
    ax.set_title("Per-token divergence vs accuracy (math)", loc="left")
    ax.legend(loc="upper right", fontsize=7.5, handletextpad=0.2)
    ax.text(0.01, 0.02, "hollow = mixed-domain calibration", transform=ax.transAxes, fontsize=7, color=MUTED)
    _save(fig, out, "tv_vs_accuracy_math")

    rows = ["math", "science", "medical", "mix"]
    cols = [("aime24", "AIME24"), ("aime25", "AIME25"), ("hmmt25", "HMMT25"), ("gpqa_diamond", "GPQA-D"),
            ("medqa_test", "MedQA")]
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 2.9), gridspec_kw={"width_ratios": [1, 1]})
    for ax, k in zip(axes, (64, 32)):
        rs = [r for r in rows if ((df.config == f"{r}_easyep_k{k}")).any()]
        M = np.array([[df[(df.config == f"{r}_easyep_k{k}") & (df.bench == b)].alpha.iloc[0] for b, _ in cols]
                      for r in rs])
        ax.imshow(M, cmap=CMAP, vmin=0.5, vmax=1.0, aspect="auto")
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=8,
                        color="#ffffff" if M[i, j] > 0.8 else INK)
        ax.set_xticks(range(len(cols)), [c for _, c in cols])
        ax.set_yticks(range(len(rs)), [f"{r}-pruned" for r in rs])
        ax.grid(False)
        ax.set_title(f"EASY-EP, {k}/128 experts", loc="left")
    fig.suptitle("Speculative acceptance  α = 1 − TV(full, pruned)", x=0.01, ha="left", fontsize=10,
                 fontweight="semibold")
    fig.tight_layout()
    _save(fig, out, "acceptance_matrix")


if __name__ == "__main__":
    main()
