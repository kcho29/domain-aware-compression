"""Cross-architecture figures styled to match the lab presentation theme:
clean 4-sided axes, pure white canvas, muted Tableau/Seaborn palette
(#3b75af blue, #ef8636 orange, #519e3e green, #c53932 red, #8d6bb8 purple),
crisp direct value labels, and uncluttered legends.

Generates 6 publication & presentation figures (PNG + PDF):
  1. olmoe_2d_frontier.{png,pdf}     — OLMoE-1B-7B Accuracy vs Memory + 2D (k x bits) Heatmap
  2. scaling_q235_and_law.{png,pdf}  — Qwen3-235B (Math + Medical) & Post-Heal KL vs Retention (Router-Only KL)
  3. frontier_6models_grid.{png,pdf} — 2x3 Accuracy vs Memory Pareto curves across all 6 MoEs
  4. scale_qat_breakthrough.{png,pdf}— Scale-QAT: Degraded Rescues vs. Already-Healthy Regimes
  5. ood_coding_cliff.{png,pdf}      — OOD Coding Cliff vs Shared-Expert Safety Net (HumanEval & MBPP)
  6. router_arch_ab.{png,pdf}        — Router Architecture A/B across all 6 MoEs

Usage:
    uv run python -m easyep.viz_cross --out figs/
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

# Presentation-matched palette (same Tableau/Seaborn colors as viz_slides.py)
BLUE = "#3b75af"
ORANGE = "#ef8636"
GREEN = "#519e3e"
RED = "#c53932"
PURPLE = "#8d6bb8"
BROWN = "#8c564b"
GRAY = "#7f7f7f"
DARK = "#222222"

plt.rcParams.update(
    {
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 10.5,
        "axes.titlesize": 12.0,
        "axes.titleweight": "normal",
        "axes.titlepad": 10,
        "axes.labelsize": 10.5,
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.9,
        "axes.spines.top": True,
        "axes.spines.right": True,
        "axes.grid": False,
        "legend.frameon": True,
        "legend.facecolor": "white",
        "legend.edgecolor": "#cccccc",
        "legend.framealpha": 0.95,
        "legend.fontsize": 9.0,
        "savefig.dpi": 240,
        "savefig.facecolor": "white",
    }
)

# Exact bf16 non-expert & routed-expert sizes (GB) matching quant.model_bytes
ARCH_SIZES: dict[str, tuple[float, float, int]] = {
    "olmoe": (0.88, 12.96, 64),
    "q30b": (3.09, 57.97, 128),
    "q235b": (20.0, 450.2, 128),
    "moonlight": (2.841, 29.008, 64),
    "dsv2lite": (2.334, 29.008, 64),
    "mixtral": (3.208, 90.912, 8),
    # Qwen4-35B-A3B (256 experts): from quant.model_bytes (GPU-resident text weights): full 70.075 GB, k128 37.863 GB
    "qwen4": (5.651, 64.424, 256),
    # From safetensors tensor bytes of the HF checkpoints on Oscar (2026-12-05); "experts" = routed experts only.
    "minicpm5": (2.8260, 27.1791, 160),  # MiniCPM5-15B-A2.5B, bf16: 30.01 GB
    "lfm25": (1.4336, 15.5021, 32),  # LFM2.5-8B-A1B, bf16: 16.94 GB
    "gptoss20b": (3.5956, 10.1656, 32),  # gpt-oss-20b ships with MXFP4 experts: 13.76 GB
}
# Official MiniCPM5-2B dense release, safetensors tensor bytes (bf16), same measurement as above.
MINICPM5_2B_GB = 5.0335
# Official Qwen4-35B-A3B-FP8 release vs. the bf16 release, measured on disk (du -sbL of both HF snapshots on Oscar,
# 2026-12-04): 60,201,805,621 / 113,675,746,575 bytes. Used only as a size ratio (both include vision/MTP weights).
QWEN4_FP8_DISK_FRAC = 60201805621 / 113675746575


def _bf16_gb(arch: str, k: int | None = None) -> float:
    non_exp, exp_gb, n_exp = ARCH_SIZES[arch]
    frac = 1.0 if k is None else (k / n_exp)
    return non_exp + exp_gb * frac


def _load_json(path: Path) -> dict | None:
    return json.loads(path.read_text()) if path.exists() else None


def _mean_bench(root: Path, tag: str, benches: list[str]) -> float | None:
    vals = []
    for b in benches:
        j = _load_json(root / tag / f"{b}.summary.json")
        if j is None:
            return None
        vals.append(float(j["pass@1"]))
    return float(np.mean(vals))


def _tag_gb(root: Path, tag: str, arch: str) -> float:
    q = _load_json(root / tag / "easyep_quant.json")
    if q and q.get("model_gb") is not None:
        return float(q["model_gb"])
    if tag == "full":
        return _bf16_gb(arch, None)
    if "_k" in tag:
        k_str = tag.split("_k")[1].split("_")[0]
        if k_str.isdigit():
            return _bf16_gb(arch, int(k_str))
    return _bf16_gb(arch, None)


def _point(root: Path, tag: str, arch: str, benches: list[str]) -> dict | None:
    acc = _mean_bench(root, tag, benches)
    if acc is None:
        return None
    h = _load_json(root / tag / "easyep_heal.json")
    return {
        "tag": tag,
        "gb": _tag_gb(root, tag, arch),
        "acc": acc,
        "kl_after": float(h["val_kl_after"]) if (h and "val_kl_after" in h) else None,
        "kl_before": float(h["val_kl_before"]) if (h and "val_kl_before" in h) else None,
    }


def _save(fig: plt.Figure, out: Path, stem: str) -> None:
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{stem}.{ext}", bbox_inches="tight")
    plt.close(fig)
    print(f"[viz_cross] wrote {stem}.{{png,pdf}}")


def _soft_grid(ax: plt.Axes) -> None:
    ax.grid(True, linestyle="-", alpha=0.18, color="#888888", zorder=0)
    ax.set_axisbelow(True)


# ---------------------------------------------------------------------------
# Figure 1: OLMoE-1B-7B 2D Frontier + Heatmap
# ---------------------------------------------------------------------------
def plot_olmoe_2d(olmoe_eval: Path, out: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.0), gridspec_kw={"width_ratios": [1.28, 1.0]})

    def _series(tags: list[str]):
        pts = [p for t in tags if (p := _point(olmoe_eval, t, "olmoe", ["gsm8k"])) is not None]
        return sorted(pts, key=lambda p: p["gb"])

    prune_only = _series(["math_easyep_k16", "math_easyep_k24", "math_easyep_k32", "math_easyep_k40", "math_easyep_k48", "full"])
    quant_rtn = _series(["full_q3", "full_q4", "full_q6", "full_q8", "full"])
    prune_rtn3 = _series(["math_easyep_k24_q3", "math_easyep_k32_q3", "math_easyep_k40_q3", "math_easyep_k48_q3", "full_q3"])
    ours_g3 = _series([
        "math_easyep_k24_g3-math-160k_heal-router-200",
        "math_easyep_k32_g3-math-160k_heal-router-200",
        "math_easyep_k40_g3-math-160k_heal-router-200",
        "math_easyep_k48_g3-math-160k_heal-router-200",
        "full_g3-math-160k_heal-router-200",
    ])
    ours_g4 = _series([
        "math_easyep_k32_g4-math-160k_heal-router-200",
        "math_easyep_k40_g4-math-160k_heal-router-200",
        "math_easyep_k48_g4-math-160k_heal-router-200",
        "full_g4-math-160k_heal-router-200",
    ])
    scale_qat = _series([
        "math_easyep_k40_g2-math-160k_heal-router+attn+scales+norms-300",
        "math_easyep_k32_g3-math-160k_heal-router+attn+scales+norms-300",
        "math_easyep_k40_2stage-g3_heal-router+attn+scales+norms-300",
        "math_easyep_k48_g3-math-160k_heal-router-200",
    ])

    _soft_grid(ax1)
    ax1.plot([p["gb"] for p in prune_only], [p["acc"] for p in prune_only], "o--", color=GRAY, lw=1.6, ms=5.2, label="EASY-EP")
    ax1.plot([p["gb"] for p in quant_rtn], [p["acc"] for p in quant_rtn], "s:", color=ORANGE, lw=1.6, ms=5.2, label="Quantization Only (RTN 3–8b)")
    ax1.plot([p["gb"] for p in prune_rtn3], [p["acc"] for p in prune_rtn3], "^--", color=RED, lw=1.6, ms=5.5, label="EASY-EP + Standard 3-Bit")
    ax1.plot([p["gb"] for p in ours_g3], [p["acc"] for p in ours_g3], "D-", color=BLUE, lw=2.1, ms=6.0, label="Our method, 3-bit")
    ax1.plot([p["gb"] for p in ours_g4], [p["acc"] for p in ours_g4], "P-", color=GREEN, lw=1.9, ms=6.5, label="Our method, 4-bit")
    if scale_qat:
        ax1.plot([p["gb"] for p in scale_qat], [p["acc"] for p in scale_qat], "*-", color=PURPLE, lw=2.2, ms=10.5, zorder=5, label="Our method + Scale-QAT")

    full_pt = _point(olmoe_eval, "full", "olmoe", ["gsm8k"])
    if full_pt:
        ax1.axhline(full_pt["acc"], color=DARK, ls="--", lw=1.1, alpha=0.75)
        ax1.text(14.5, full_pt["acc"] + 1.5, f"Full Model ({full_pt['acc']:.1f}%, 13.8 GB)", ha="right", fontsize=8.8, color=DARK)

    # Clean minimal pointer labels (no heavy colored boxes)
    p32_sq = _point(olmoe_eval, "math_easyep_k32_g3-math-160k_heal-router+attn+scales+norms-300", "olmoe", ["gsm8k"])
    p48_g3 = _point(olmoe_eval, "math_easyep_k48_g3-math-160k_heal-router-200", "olmoe", ["gsm8k"])
    if p32_sq:
        ax1.annotate(
            f"k32 Scale-QAT\n2.22 GB: {p32_sq['acc']:.1f}%",
            xy=(p32_sq["gb"], p32_sq["acc"]),
            xytext=(1.67, 55.5),
            fontsize=8.3,
            color=PURPLE,
            arrowprops=dict(arrowstyle="->", color=PURPLE, lw=1.1),
        )
    if p48_g3:
        ax1.annotate(
            f"k48 3-bit GPTQ+Heal\n2.85 GB (4.9x): {p48_g3['acc']:.1f}%",
            xy=(p48_g3["gb"], p48_g3["acc"]),
            xytext=(3.75, 70.5),
            fontsize=8.5,
            color=BLUE,
            arrowprops=dict(arrowstyle="->", color=BLUE, lw=1.1),
        )

    ax1.set_xscale("log")
    ax1.set_xticks([2, 3, 4, 6, 8, 10, 14])
    ax1.get_xaxis().set_major_formatter(mticker.ScalarFormatter())
    ax1.set_xlim(1.6, 15.2)
    ax1.set_ylim(-2, 79)
    ax1.set_xlabel("Model Size (GB, log scale)")
    ax1.set_ylabel("GSM8K Accuracy (%)")
    ax1.set_title("OLMoE-1B-7B: Accuracy vs. Memory (13.8 GB to 1.9 GB)")
    ax1.legend(loc="lower right", fontsize=8.2)

    # --- Right: Clean 2D (k x bit-width) Heatmap ---
    ks = [64, 48, 40, 32]
    bits = [("bf16", None), ("6-bit", "g6"), ("4-bit", "g4"), ("3-bit", "g3"), ("2-bit", "g2")]
    mat = np.full((len(ks), len(bits)), np.nan)
    ann = [["" for _ in bits] for _ in ks]

    for i, k in enumerate(ks):
        for j, (_, btag) in enumerate(bits):
            if k == 64:
                cands = ["full"] if btag is None else (["full_q6"] if btag == "g6" else [
                    f"full_{btag}-math-160k_heal-router-200",
                    f"full_{btag}-math-160k_heal-router+attn+scales+norms-300",
                ])
            else:
                cands = [f"math_easyep_k{k}_heal-router-200"] if btag is None else [
                    f"math_easyep_k{k}_{btag}-math-160k_heal-router-200",
                    f"math_easyep_k{k}_{btag}-math-160k_heal-router+attn+scales+norms-300",
                    f"math_easyep_k{k}_2stage-{btag}_heal-router+attn+scales+norms-300",
                ]
            pts = [p for c in cands if (p := _point(olmoe_eval, c, "olmoe", ["gsm8k"])) is not None]
            if pts:
                best = max(pts, key=lambda p: p["acc"])
                mat[i, j] = best["acc"]
                star = "*" if ("scales" in best["tag"] or "2stage" in best["tag"]) else ""
                ann[i][j] = f"{best['acc']:.1f}%{star}\n({best['gb']:.2f}G)"
            else:
                ann[i][j] = "—"

    cmap = plt.cm.Blues.copy()
    cmap.set_bad("#f5f5f5")
    im = ax2.imshow(mat, cmap=cmap, vmin=0, vmax=72, aspect="auto")
    ax2.set_xticks(range(len(bits)), [b[0] for b in bits])
    ax2.set_yticks(range(len(ks)), [f"k={k}\n({100*(64-k)//64}% pruned)" for k in ks])
    for i in range(len(ks)):
        for j in range(len(bits)):
            val = mat[i, j]
            color = "white" if (not np.isnan(val) and val > 45) else DARK
            ax2.text(j, i, ann[i][j], ha="center", va="center", fontsize=8.4, color=color)

    ax2.set_title("2D Grid: Experts Kept x Precision (* = Scale-QAT)")
    cbar = fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
    cbar.set_label("GSM8K Accuracy (%)")

    fig.tight_layout()
    _save(fig, out, "olmoe_2d_frontier")


# ---------------------------------------------------------------------------
# Figure 2: Qwen3-235B (Math + Medical) & Post-Heal KL vs. Retention (Router-Only KL)
# ---------------------------------------------------------------------------
Q235_MEDQA_UNHEALED_LENIENT = 87.5  # Audit of Oscar .jsonl: 401/1,273 responses missing leading `\` in `boxed{X}`


def _average_ranks(a: np.ndarray) -> np.ndarray:
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty(len(a), dtype=float)
    i = 0
    n = len(a)
    while i < n:
        j = i
        while j + 1 < n and a[order[j + 1]] == a[order[i]]:
            j += 1
        ranks[order[i : j + 1]] = 0.5 * (i + j)
        i = j + 1
    return ranks


def _spearman_rho(x: list[float] | np.ndarray, y: list[float] | np.ndarray) -> float:
    rx = _average_ranks(np.asarray(x, dtype=float))
    ry = _average_ranks(np.asarray(y, dtype=float))
    if np.std(rx) == 0 or np.std(ry) == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def _is_router_only_kl_tag(tag: str, heal_meta: dict) -> bool:
    """Strictly filter to router-only KL-healed runs (no CE, no Scale-QAT/attn/2-stage)."""
    if "heal-router" not in tag:
        return False
    if any(tok in tag for tok in ("heal-ce", "scales", "attn", "2stage")):
        return False
    if heal_meta.get("loss") == "ce":
        return False
    return True


def _collect_kl_law_all6(roots: dict[str, Path], router_only_kl: bool = True) -> list[dict]:
    rows: list[dict] = []

    def _add(model: str, root: Path, tag: str, acc: float | None, ref: float | None):
        if acc is None or ref is None or ref <= 0:
            return
        h = _load_json(root / tag / "easyep_heal.json")
        if not h or "val_kl_after" not in h:
            return
        if router_only_kl and not _is_router_only_kl_tag(tag, h):
            return
        kl = float(h["val_kl_after"])
        if not np.isfinite(kl) or kl <= 0:
            return
        rows.append({"model": model, "tag": tag, "kl": kl, "ret": 100.0 * acc / ref})

    r30 = roots["q30b"]
    dom_b30 = {
        "math": ["aime24", "aime25", "hmmt25"],
        "science": ["gpqa_diamond"],
        "medical": ["medqa_test"],
        "code": ["humaneval", "mbpp"],
    }
    full30 = {d: _mean_bench(r30, "full", bs) for d, bs in dom_b30.items()}
    for d in sorted(r30.iterdir()):
        if d.is_dir() and d.name.split("_")[0] in dom_b30:
            dom = d.name.split("_")[0]
            _add("Qwen3-30B-A3B", r30, d.name, _mean_bench(r30, d.name, dom_b30[dom]), full30[dom])

    r235 = roots["q235b"]
    f235_m = _mean_bench(r235, "full", ["aime24", "aime25", "hmmt25"])
    f235_med = _mean_bench(r235, "full", ["medqa_test"])
    for d in sorted(r235.iterdir()):
        if not d.is_dir():
            continue
        if d.name.startswith("medical_"):
            _add("Qwen3-235B-A22B", r235, d.name, _mean_bench(r235, d.name, ["medqa_test"]), f235_med)
        else:
            _add("Qwen3-235B-A22B", r235, d.name, _mean_bench(r235, d.name, ["aime24", "aime25", "hmmt25"]), f235_m)

    rol = roots["olmoe"]
    fol_m = _mean_bench(rol, "full", ["gsm8k"])
    fol_med = _mean_bench(rol, "full", ["medqa_test"])
    for d in sorted(rol.iterdir()):
        if not d.is_dir():
            continue
        if d.name.startswith("medical_"):
            _add("OLMoE-1B-7B", rol, d.name, _mean_bench(rol, d.name, ["medqa_test"]), fol_med)
        else:
            _add("OLMoE-1B-7B", rol, d.name, _mean_bench(rol, d.name, ["gsm8k"]), fol_m)

    for key, label in [("moonlight", "Moonlight-16B"), ("dsv2lite", "DeepSeek-V2-Lite")]:
        r = roots[key]
        if not r.exists():
            continue
        fm = _mean_bench(r, "full", ["gsm8k"])
        fc = _mean_bench(r, "full", ["humaneval", "mbpp"])
        for d in sorted(r.iterdir()):
            if not d.is_dir():
                continue
            if d.name.startswith("code_"):
                _add(label, r, d.name, _mean_bench(r, d.name, ["humaneval", "mbpp"]), fc)
            else:
                _add(label, r, d.name, _mean_bench(r, d.name, ["gsm8k"]), fm)

    rmx = roots["mixtral"]
    if rmx.exists():
        fmx = _mean_bench(rmx, "full", ["gsm8k"])
        for d in sorted(rmx.iterdir()):
            if d.is_dir():
                _add("Mixtral-8x7B", rmx, d.name, _mean_bench(rmx, d.name, ["gsm8k"]), fmx)

    return rows


def plot_scaling_and_law(roots: dict[str, Path], out: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.6, 5.3), gridspec_kw={"width_ratios": [1.14, 1.22]})

    # --- Left: Qwen3-235B-A22B Math + Medical (K*=48, 62.5% pruned) ---
    r235 = roots["q235b"]

    def _vals_235(mtag: str, medtag: str | None) -> list[float]:
        bs = ["aime24", "aime25", "hmmt25"]
        vs = [float((_load_json(r235 / mtag / f"{b}.summary.json") or {"pass@1": 0.0})["pass@1"]) for b in bs]
        mean_m = float(np.mean(vs))
        med_v = np.nan
        if medtag:
            mj = _load_json(r235 / medtag / "medqa_test.summary.json")
            if mj:
                med_v = float(mj["pass@1"])
        return vs + [mean_m, med_v]

    series = [
        ("Full Model (470 GB)", "full", "full", BLUE),
        ("EASY-EP k48 (185 GB)", "math_easyep_k48", "medical_easyep_k48", ORANGE),
        ("EASY-EP k48 + Heal (185 GB)", "math_easyep_k48_heal-router-200", "medical_easyep_k48_heal-router-200", GREEN),
        ("k48 + 3-Bit GPTQ + Heal (49.5 GB)", "math_easyep_k48_g3-math-160k_heal-router-200", None, PURPLE),
        ("Gating/Freq k48 (±Heal)", "math_gating_k48_heal-router-200", None, RED),
    ]
    x = np.arange(5)
    w = 0.162
    for i, (lab, mtag, medtag, col) in enumerate(series):
        vals = _vals_235(mtag, medtag)
        offset = (i - 2.0) * w
        for xi, v in enumerate(vals):
            if np.isnan(v):
                continue
            bx = xi + offset
            # On MedQA unhealed EASY-EP, show solid strict bar (59.0%) + hatched lenient extension (87.5%)
            if xi == 4 and medtag == "medical_easyep_k48":
                ax1.bar(bx, v, w, color=col)
                lenient = Q235_MEDQA_UNHEALED_LENIENT
                ax1.bar(
                    bx,
                    lenient - v,
                    w,
                    bottom=v,
                    facecolor="#fde0c5",
                    edgecolor=col,
                    hatch="///",
                    linewidth=0.9,
                )
                ax1.annotate(
                    f"{lenient:.1f}*\n({v:.1f} strict)",
                    xy=(bx, lenient + 0.4),
                    xytext=(bx, 100.5),
                    ha="center",
                    va="bottom",
                    fontsize=7.6,
                    color="#b85b14",
                    arrowprops=dict(arrowstyle="-", color="#b85b14", lw=0.9),
                )
            else:
                bar = ax1.bar(bx, v, w, color=col, label=lab if xi == 0 else None)
                ax1.bar_label(bar, fmt="%.1f", padding=2, fontsize=6.8)

    ax1.axvline(3.5, color="#bbbbbb", ls="--", lw=1.0)
    ax1.set_xticks(x, ["AIME24", "AIME25", "HMMT25", "Math\nMean", "MedQA\n(USMLE)"])
    ax1.set_ylabel("Accuracy (%)")
    ax1.set_ylim(0, 121)
    ax1.set_title("Qwen3-235B-A22B: 62.5% Pruned (185 GB) & 3-Bit GPTQ (49.5 GB)")
    ax1.legend(loc="upper left", ncol=2, fontsize=7.4)
    ax1.text(
        0.99,
        -0.145,
        r"*87.5% lenient; 401 missing \ in boxed{}",
        transform=ax1.transAxes,
        ha="right",
        va="top",
        fontsize=7.9,
        color="#555555",
    )

    # --- Right: Post-Heal Validation KL vs. Accuracy Retention (Router-Only KL Healing) ---
    rows = _collect_kl_law_all6(roots, router_only_kl=True)
    _soft_grid(ax2)

    styles = {
        "OLMoE-1B-7B": ("o", BLUE, 44),
        "Qwen3-30B-A3B": ("s", ORANGE, 46),
        "Moonlight-16B": ("^", GREEN, 52),
        "DeepSeek-V2-Lite": ("D", RED, 44),
        "Mixtral-8x7B": ("P", BROWN, 60),
        "Qwen3-235B-A22B": ("*", PURPLE, 145),
    }
    for mname, (mk, col, sz) in styles.items():
        pts = [r for r in rows if r["model"] == mname]
        if not pts:
            continue
        kls = [r["kl"] for r in pts]
        rets = [r["ret"] for r in pts]
        if len(pts) >= 4:
            rho = _spearman_rho(kls, rets)
            lbl = f"{mname} (n={len(pts)}, \u03c1={rho:.2f})"
            print(f"[viz_cross] KL-vs-Retention {mname}: n={len(pts)}, spearman_rho={rho:.4f}")
        else:
            lbl = f"{mname} (n={len(pts)})"
            print(f"[viz_cross] KL-vs-Retention {mname}: n={len(pts)}")
        ax2.scatter(
            kls,
            rets,
            marker=mk,
            c=col,
            s=sz,
            alpha=0.88,
            edgecolors="white",
            linewidths=0.5,
            label=lbl,
            zorder=3,
        )

    ax2.set_xscale("log")
    ax2.set_xlim(0.0009, 5.5)
    ax2.set_ylim(-5, 110)
    ax2.set_xlabel("Post-Heal Validation KL to Full Model (log scale)")
    ax2.set_ylabel("Accuracy Retention (% of Full Model)")
    ax2.set_title("Post-Heal Validation KL vs. Accuracy Retention (Router-Only KL Healing)")
    ax2.legend(loc="lower left", fontsize=8.2, ncol=1)

    fig.tight_layout()
    _save(fig, out, "scaling_q235_and_law")


# ---------------------------------------------------------------------------
# Figure 3: 2x3 Accuracy vs. Memory Pareto Frontiers Across All 6 Models
# ---------------------------------------------------------------------------
def plot_frontier_6models(roots: dict[str, Path], out: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(15.0, 8.4))
    axes = axes.ravel()

    specs = [
        {
            "title": "Qwen3-30B-A3B (128 exp, Math M3)",
            "arch": "q30b",
            "root": roots["q30b"],
            "benches": ["aime24", "aime25", "hmmt25"],
            "ylabel": "Math M3 Accuracy (%)",
            "prune": ["math_easyep_k32", "math_easyep_k48", "math_easyep_k64", "full"],
            "rtn": ["math_easyep_k48_q3", "math_easyep_k64_q3", "full_q3", "full_q4", "full_q8"],
            "ours": ["math_easyep_k48_g3-math-160k_heal-router-200", "math_easyep_k64_g3-math-160k_heal-router-200", "full_g3-math-160k"],
            "sq": [
                "math_easyep_k64_g2-math-160k_heal-router+attn+scales+norms-300",
                "math_easyep_k64_g3-math-160k_heal-router+attn+scales+norms-250",
            ],
            "xticks": [7, 10, 15, 30, 60],
        },
        {
            "title": "OLMoE-1B-7B (64 exp, GSM8K)",
            "arch": "olmoe",
            "root": roots["olmoe"],
            "benches": ["gsm8k"],
            "ylabel": "GSM8K Accuracy (%)",
            "prune": ["math_easyep_k24", "math_easyep_k32", "math_easyep_k40", "math_easyep_k48", "full"],
            "rtn": ["math_easyep_k32_q3", "math_easyep_k40_q3", "math_easyep_k48_q3", "full_q3", "full_q4"],
            "ours": [
                "math_easyep_k32_g3-math-160k_heal-router-200",
                "math_easyep_k40_g3-math-160k_heal-router-200",
                "math_easyep_k48_g3-math-160k_heal-router-200",
                "math_easyep_k48_g4-math-160k_heal-router-200",
            ],
            "sq": [
                "math_easyep_k32_g3-math-160k_heal-router+attn+scales+norms-300",
                "math_easyep_k40_2stage-g3_heal-router+attn+scales+norms-300",
            ],
            "xticks": [2, 3, 5, 8, 14],
        },
        {
            "title": "Moonlight-16B (DS-V3 · 2 shared, GSM8K)",
            "arch": "moonlight",
            "root": roots["moonlight"],
            "benches": ["gsm8k"],
            "ylabel": "GSM8K Accuracy (%)",
            "prune": ["math_easyep_k32", "math_easyep_k48", "full"],
            "rtn": ["math_easyep_k32_q3", "math_easyep_k48_q3", "full_q3"],
            "ours": [
                "math_easyep_k32_g3-math-160k_heal-router-200",
                "math_easyep_k48_g3-math-160k_heal-router-200",
                "full_g3-math-160k_heal-router-200",
            ],
            "sq": [
                "math_easyep_k48_g2-math-160k_heal-router+attn+scales+norms-250",
                "math_easyep_k48_g3-math-160k_heal-router+attn+scales+norms-250",
            ],
            "xticks": [5, 7, 10, 18, 32],
        },
        {
            "title": "DeepSeek-V2-Lite (DS-V2 · 2 shared, GSM8K)",
            "arch": "dsv2lite",
            "root": roots["dsv2lite"],
            "benches": ["gsm8k"],
            "ylabel": "GSM8K Accuracy (%)",
            "prune": ["math_easyep_k32", "math_easyep_k48", "full"],
            "rtn": ["math_easyep_k32_q3", "math_easyep_k48_q3", "full_q3"],
            "ours": [
                "math_easyep_k32_g3-math-160k_heal-router-200",
                "math_easyep_k48_g3-math-160k_heal-router-200",
                "full_g3-math-160k_heal-router-200",
            ],
            "sq": [
                "math_easyep_k32_g3-math-160k_heal-router+attn+scales+norms-250",
                "math_easyep_k48_g3-math-160k_heal-router+attn+scales+norms-250",
            ],
            "xticks": [5, 7, 10, 18, 32],
        },
        {
            "title": "Mixtral-8x7B (8 exp, top-2, GSM8K)",
            "arch": "mixtral",
            "root": roots["mixtral"],
            "benches": ["gsm8k"],
            "ylabel": "GSM8K Accuracy (%)",
            "prune": ["math_easyep_k4", "math_easyep_k6", "full"],
            "rtn": ["math_easyep_k6_q3", "full_q3"],
            "ours": ["math_easyep_k6_g3-math-160k_heal-router-200", "full_g3-math-160k_heal-router-200"],
            "sq": [
                "math_easyep_k4_g3-math-160k_heal-router+attn+scales+norms-250",
                "math_easyep_k6_g2-math-160k_heal-router+attn+scales+norms-250",
                "full_g2-math-160k_heal-router+attn+scales+norms-250",
            ],
            "xticks": [12, 16, 25, 50, 95],
        },
        {
            "title": "Qwen3-235B-A22B (94L x 128, Math & MedQA)",
            "arch": "q235b",
            "root": roots["q235b"],
            "benches": ["aime24", "aime25", "hmmt25"],
            "ylabel": "Accuracy (%)",
            "prune": ["math_easyep_k48", "full"],
            "rtn": [],
            "ours": [
                "math_easyep_k48_g3-math-160k_heal-router-200",
                "math_easyep_k48_heal-router-200",
            ],
            "sq": [],
            "xticks": [50, 100, 185, 300, 470],
        },
    ]

    for idx, (ax, sp) in enumerate(zip(axes, specs)):
        _soft_grid(ax)

        def _s(tags):
            pts = [p for t in tags if (p := _point(sp["root"], t, sp["arch"], sp["benches"])) is not None]
            return sorted(pts, key=lambda p: p["gb"])

        pr, rt, ou, sq = _s(sp["prune"]), _s(sp["rtn"]), _s(sp["ours"]), _s(sp["sq"])

        if pr:
            ax.plot([p["gb"] for p in pr], [p["acc"] for p in pr], "o--", color=GRAY, lw=1.6, ms=5.5, label="EASY-EP")
        if rt:
            ax.plot([p["gb"] for p in rt], [p["acc"] for p in rt], "^--", color=ORANGE, lw=1.6, ms=6.0, label="EASY-EP + Standard 3-Bit")
        if ou:
            ou_lbl = "EASY-EP + Router Heal" if sp["arch"] == "q235b" else "Our method"
            ax.plot([p["gb"] for p in ou], [p["acc"] for p in ou], "D-", color=GREEN, lw=2.2, ms=6.2, label=ou_lbl)
        if sq:
            ax.scatter([p["gb"] for p in sq], [p["acc"] for p in sq], marker="*", color=PURPLE, s=140, zorder=5, edgecolors="white", lw=0.4, label="Scale-QAT / 2-Stage")

        if sp["arch"] == "q235b":
            med_full = _point(sp["root"], "full", "q235b", ["medqa_test"])
            med_pr = _point(sp["root"], "medical_easyep_k48", "q235b", ["medqa_test"])
            med_hl = _point(sp["root"], "medical_easyep_k48_heal-router-200", "q235b", ["medqa_test"])
            if med_full and med_pr and med_hl:
                lenient = Q235_MEDQA_UNHEALED_LENIENT
                ax.plot(
                    [med_pr["gb"], med_full["gb"]],
                    [lenient, med_full["acc"]],
                    "s:",
                    color=BLUE,
                    lw=1.5,
                    ms=5.5,
                    label="MedQA (Lenient -> Full)",
                )
                ax.plot([med_pr["gb"], med_pr["gb"]], [med_pr["acc"], lenient], ":", color=BLUE, lw=1.1, alpha=0.75)
                ax.scatter([med_pr["gb"]], [med_pr["acc"]], marker="s", facecolors="white", edgecolors=BLUE, s=34, linewidths=1.3, zorder=5)
                ax.scatter([med_hl["gb"]], [med_hl["acc"]], marker="D", color=GREEN, s=62, zorder=6)
                ax.text(med_hl["gb"] * 1.05, med_hl["acc"] + 2.5, f"MedQA + Heal: {med_hl['acc']:.1f}%", fontsize=8.2, color=GREEN)
                ax.text(
                    med_pr["gb"] * 1.06,
                    med_pr["acc"] - 4.0,
                    f"Unhealed MedQA: {lenient:.1f}% lenient\n({med_pr['acc']:.1f}% strict, boxed{{}} fmt)",
                    fontsize=7.6,
                    color=BLUE,
                    va="center",
                )
            gat = _point(sp["root"], "math_gating_k48_heal-router-200", "q235b", sp["benches"])
            if gat:
                ax.scatter([gat["gb"]], [gat["acc"]], marker="X", color=RED, s=85, zorder=6, label="Gating/Freq (±Heal): 0%")

        full_pt = _point(sp["root"], "full", sp["arch"], sp["benches"])
        if full_pt:
            ax.axhline(full_pt["acc"], color=DARK, ls="--", lw=1.0, alpha=0.6)
            ax.text(full_pt["gb"] * 0.99, full_pt["acc"] + 2.2, f"Full {full_pt['acc']:.1f}%", ha="right", fontsize=8.3, color=DARK)

        ax.set_xscale("log")
        ax.set_xticks(sp["xticks"])
        ax.xaxis.set_major_formatter(mticker.ScalarFormatter())
        ax.xaxis.set_minor_formatter(mticker.NullFormatter())
        ax.set_ylim(-4, 104)
        ax.set_xlabel("Model Size (GB, log scale)")
        ax.set_ylabel(sp["ylabel"])
        ax.set_title(sp["title"], fontsize=11.0)
        if idx in (0, 5):
            ax.legend(loc="lower right", fontsize=8.0)

    fig.suptitle("Accuracy vs. Model Size Across 6 MoE Architectures (5 Labs, 7B to 235B)", fontsize=13.2, y=1.01)
    fig.tight_layout()
    _save(fig, out, "frontier_6models_grid")


# ---------------------------------------------------------------------------
# Figure 4: Scale-QAT — Degraded Rescues vs. Already-Healthy Regimes
# ---------------------------------------------------------------------------
def plot_scale_qat_breakthrough(roots: dict[str, Path], out: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(
        1,
        2,
        figsize=(14.4, 5.15),
        sharey=True,
        gridspec_kw={"width_ratios": [1.05, 1.15]},
    )

    def _bar_val_label(ax: plt.Axes, x_pos: float, val: float) -> None:
        if val >= 14.0:
            ax.text(x_pos, val - 2.0, f"{val:.1f}", ha="center", va="top", fontsize=8.5, color="white", fontweight="bold")
        else:
            ax.text(x_pos, val + 1.4, f"{val:.1f}", ha="center", va="bottom", fontsize=8.5, color=DARK)

    # --- Left panel: Degraded Regimes (Statistically Significant Rescues, p <= 0.0001) ---
    degraded_specs = [
        (
            "OLMoE k32 3b",
            "GSM8K",
            "olmoe",
            ["gsm8k"],
            "math_easyep_k32_q3",
            "math_easyep_k32_g3-math-160k_heal-router-200",
            "math_easyep_k32_g3-math-160k_heal-router+attn+scales+norms-300",
            "p < 0.0001",
            False,
        ),
        (
            "OLMoE k40 3b*",
            "GSM8K",
            "olmoe",
            ["gsm8k"],
            "math_easyep_k40_q3",
            "math_easyep_k40_g3-math-160k_heal-router-200",
            "math_easyep_k40_2stage-g3_heal-router+attn+scales+norms-300",
            "p = 0.0001",
            True,
        ),
        (
            "DSV2-Lite k32 3b",
            "GSM8K",
            "dsv2lite",
            ["gsm8k"],
            "math_easyep_k32_q3",
            "math_easyep_k32_g3-math-160k_heal-router-200",
            "math_easyep_k32_g3-math-160k_heal-router+attn+scales+norms-250",
            "p < 0.0001",
            False,
        ),
    ]

    w1 = 0.25
    x1 = np.arange(len(degraded_specs))
    labels1 = []
    for i, (title, bname, arch, bs, t_rtn, t_rh, t_sq, p_txt, _) in enumerate(degraded_specs):
        r = roots[arch]
        v_rtn = _mean_bench(r, t_rtn, bs)
        v_rh = _mean_bench(r, t_rh, bs)
        v_sq = _mean_bench(r, t_sq, bs)
        v_full = _mean_bench(r, "full", bs)
        gb = _tag_gb(r, t_sq, arch)
        labels1.append(f"{title}\n{bname} ({gb:.2f}G)")

        if v_rtn is not None:
            ax1.bar(i - w1, v_rtn, w1, color=ORANGE, label="Matched 3-Bit RTN" if i == 0 else None)
            _bar_val_label(ax1, i - w1, v_rtn)
        if v_rh is not None:
            ax1.bar(i, v_rh, w1, color=BLUE, label="Domain GPTQ + Router Heal" if i == 0 else None)
            _bar_val_label(ax1, i, v_rh)
        if v_sq is not None:
            ax1.bar(i + w1, v_sq, w1, color=GREEN, label="Domain GPTQ + Scale-QAT (0 extra bytes)" if i == 0 else None)
            _bar_val_label(ax1, i + w1, v_sq)
        if v_full is not None:
            ax1.hlines(v_full, i - 1.55 * w1, i + 1.55 * w1, colors=DARK, linestyles="--", lw=1.1, label="Full Model (bf16)" if i == 0 else None)
            ax1.text(i, v_full + 1.5, f"Full {v_full:.1f}%", ha="center", va="bottom", fontsize=8.1, color="#444444")
        if v_rh is not None and v_sq is not None:
            delta = v_sq - v_rh
            y_ann = (v_full if v_full is not None else v_sq) + 8.5
            ax1.text(
                i,
                y_ann,
                f"{delta:+.1f} pts\n({p_txt})",
                ha="center",
                va="bottom",
                fontsize=8.6,
                color="#2b6e29",
                fontweight="bold",
            )

    _soft_grid(ax1)
    ax1.set_xticks(x1, labels1, fontsize=9.1)
    ax1.set_ylabel("Accuracy (%)")
    ax1.set_ylim(0, 108)
    ax1.set_title("Degraded Regimes: Scale-QAT Rescues")
    ax1.text(
        0.01,
        -0.145,
        "*OLMoE k40 uses 2-Stage Scale-QAT; p-values from paired bootstrap sign-flip test (n=10,000).",
        transform=ax1.transAxes,
        ha="left",
        va="top",
        fontsize=7.9,
        color="#555555",
    )

    # --- Right panel: Already-Healthy Regimes (Slight Non-Significant Regression) ---
    healthy_specs = [
        (
            "Qwen3-30B k48 3b",
            "Math M3",
            "q30b",
            ["aime24", "aime25", "hmmt25"],
            "math_easyep_k48_g3-math-160k_heal-router-200",
            "math_easyep_k48_g3-math-160k_heal-router+attn+scales+norms-250",
            None,
        ),
        (
            "OLMoE k48 3b",
            "GSM8K",
            "olmoe",
            ["gsm8k"],
            "math_easyep_k48_g3-math-160k_heal-router-200",
            "math_easyep_k48_g3-math-160k_heal-router+attn+scales+norms-300",
            "p = 0.32",
        ),
        (
            "Mixtral k6 3b",
            "GSM8K",
            "mixtral",
            ["gsm8k"],
            "math_easyep_k6_g3-math-160k_heal-router-200",
            "math_easyep_k6_g3-math-160k_heal-router+attn+scales+norms-250",
            "p = 0.37",
        ),
        (
            "Moonlight k32 3b",
            "GSM8K",
            "moonlight",
            ["gsm8k"],
            "math_easyep_k32_g3-math-160k_heal-router-200",
            "math_easyep_k32_g3-math-160k_heal-router+attn+scales+norms-250",
            "p = 0.26",
        ),
    ]

    w2 = 0.32
    x2 = np.arange(len(healthy_specs))
    labels2 = []
    for i, (title, bname, arch, bs, t_rh, t_sq, p_txt) in enumerate(healthy_specs):
        r = roots[arch]
        v_rh = _mean_bench(r, t_rh, bs)
        v_sq = _mean_bench(r, t_sq, bs)
        v_full = _mean_bench(r, "full", bs)
        gb = _tag_gb(r, t_sq, arch)
        labels2.append(f"{title}\n{bname} ({gb:.2f}G)")

        if v_rh is not None:
            ax2.bar(i - w2 / 2, v_rh, w2, color=BLUE)
            _bar_val_label(ax2, i - w2 / 2, v_rh)
        if v_sq is not None:
            ax2.bar(i + w2 / 2, v_sq, w2, color=GREEN)
            _bar_val_label(ax2, i + w2 / 2, v_sq)
        if v_full is not None:
            ax2.hlines(v_full, i - 1.15 * w2, i + 1.15 * w2, colors=DARK, linestyles="--", lw=1.1)
            ax2.text(i, v_full + 1.5, f"Full {v_full:.1f}%", ha="center", va="bottom", fontsize=8.1, color="#444444")
        if v_rh is not None and v_sq is not None:
            delta = v_sq - v_rh
            y_ann = (v_full if v_full is not None else max(v_rh, v_sq)) + 8.5
            ann_txt = f"{delta:+.1f} pts\n({p_txt})" if p_txt else f"{delta:+.1f} pts"
            ax2.text(
                i,
                y_ann,
                ann_txt,
                ha="center",
                va="bottom",
                fontsize=8.5,
                color=RED,
            )

    _soft_grid(ax2)
    ax2.set_xticks(x2, labels2, fontsize=9.1)
    ax2.set_title("Already-Healthy Regimes: Slight Regression")

    handles, leg_labels = ax1.get_legend_handles_labels()
    fig.suptitle("Scale-QAT Rescues Degraded Configs but Slightly Regresses on Already-Healthy Ones", fontsize=12.8, y=1.01)
    fig.legend(handles, leg_labels, loc="upper center", bbox_to_anchor=(0.5, 0.96), ncol=4, fontsize=8.8)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.905))
    _save(fig, out, "scale_qat_breakthrough")


# ---------------------------------------------------------------------------
# Figure 5: OOD Coding Cliff vs. Shared-Expert Safety Net (HumanEval & MBPP)
# ---------------------------------------------------------------------------
def plot_ood_coding_cliff(roots: dict[str, Path], out: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.7), sharey=True)

    panels = [
        (
            "Qwen3-30B (0 Shared Experts)",
            roots["q30b"],
            [
                ("Full\n(61.1G)", "full"),
                ("OOD Math\nk64 (32G)", "math_easyep_k64"),
                ("OOD Mix\nk64 (32G)", "mix_easyep_k64"),
                ("OOD Math\n3b (8.8G)", "math_easyep_k64_g3-math-160k_heal-router-200"),
                ("In-Dom Code\n3b (8.8G)", "code_easyep_k64_g3-code-160k_heal-router+attn+scales+norms-250"),
            ],
        ),
        (
            "Moonlight-16B (2 Shared, Sigmoid)",
            roots["moonlight"],
            [
                ("Full\n(31.9G)", "full"),
                ("OOD Math\nk32 (17G)", "math_easyep_k32"),
                ("OOD Math\n3b (7.1G)", "math_easyep_k48_g3-math-160k_heal-router-200"),
                ("In-Dom Code\nk48 (25G)", "code_easyep_k48"),
                ("In-Dom Code\n3b (7.1G)", "code_easyep_k48_g3-code-160k_heal-router+attn+scales+norms-250"),
            ],
        ),
        (
            "DeepSeek-V2-Lite (2 Shared, Softmax)",
            roots["dsv2lite"],
            [
                ("Full\n(31.3G)", "full"),
                ("OOD Math\nk32 (17G)", "math_easyep_k32"),
                ("OOD Math\n3b (6.6G)", "math_easyep_k48_g3-math-160k_heal-router-200"),
                ("In-Dom Code\n3b Heal (6.6G)", "code_easyep_k48_g3-code-160k_heal-router-200"),
                ("In-Dom Code\n3b SQ (6.6G)", "code_easyep_k48_g3-code-160k_heal-router+attn+scales+norms-250"),
            ],
        ),
    ]

    for idx, (ax, (title, root, bars)) in enumerate(zip(axes, panels)):
        x = np.arange(len(bars))
        w = 0.36
        he_vals = [_mean_bench(root, t, ["humaneval"]) or 0.0 for _, t in bars]
        mb_vals = [_mean_bench(root, t, ["mbpp"]) or 0.0 for _, t in bars]

        b1 = ax.bar(x - w / 2, he_vals, w, color=BLUE, label="HumanEval" if idx == 0 else None)
        b2 = ax.bar(x + w / 2, mb_vals, w, color=ORANGE, label="MBPP" if idx == 0 else None)
        ax.bar_label(b1, fmt="%.1f", padding=2, fontsize=7.6)
        ax.bar_label(b2, fmt="%.1f", padding=2, fontsize=7.6)

        ax.set_xticks(x, [lbl for lbl, _ in bars], fontsize=8.2)
        ax.set_ylim(0, 108)
        ax.set_title(title, fontsize=11.0)
        if idx == 0:
            ax.set_ylabel("Code Execution Pass@1 (%)")
            ax.legend(loc="upper center", fontsize=8.8)

    fig.suptitle("Coding Performance: Out-of-Domain Math Compression vs. In-Domain Code Compression", fontsize=12.6, y=1.02)
    fig.tight_layout()
    _save(fig, out, "ood_coding_cliff")


# ---------------------------------------------------------------------------
# Figure 6: Router Architecture A/B Across All 6 Models
# ---------------------------------------------------------------------------
def plot_router_arch_ab(roots: dict[str, Path], out: Path) -> None:
    fig, ax = plt.subplots(figsize=(13.4, 5.0))

    models = [
        (
            "Moonlight-16B\nSigmoid + 2 Shared\n(50% pruned)",
            roots["moonlight"],
            ["gsm8k"],
            {
                "EASY-EP": "math_easyep_k32",
                "EASY-EP + Heal": "math_easyep_k32_heal-router-200",
                "Gating": "math_gating_k32",
                "Gating + Heal": "math_gating_k32_heal-router-200",
                "Random + Heal": "math_random_k32_heal-router-200",
            },
        ),
        (
            "DeepSeek-V2-Lite\nSoftmax + 2 Shared\n(50% pruned)",
            roots["dsv2lite"],
            ["gsm8k"],
            {
                "EASY-EP": "math_easyep_k32",
                "EASY-EP + Heal": "math_easyep_k32_heal-router-200",
                "Gating": "math_gating_k32",
                "Gating + Heal": "math_gating_k32_heal-router-200",
                "Random + Heal": "math_random_k32_heal-router-200",
            },
        ),
        (
            "OLMoE-1B-7B\nSoftmax, No Shared\n(50% pruned)",
            roots["olmoe"],
            ["gsm8k"],
            {
                "EASY-EP": "math_easyep_k32",
                "EASY-EP + Heal": "math_easyep_k32_heal-router-200",
                "Gating": "math_gating_k32",
                "Gating + Heal": "math_gating_k32_heal-router-200",
                "Random + Heal": "math_random_k32_heal-router-200",
            },
        ),
        (
            "Qwen3-30B-A3B\nSoftmax, No Shared\n(50% pruned)",
            roots["q30b"],
            ["aime24", "aime25", "hmmt25"],
            {
                "EASY-EP": "math_easyep_k64",
                "EASY-EP + Heal": "math_easyep_k64_heal-router-200",
                "Gating": "math_gating_k64",
                "Gating + Heal": "math_gating_k64_heal-router-200",
                "Random + Heal": "math_random_k64_heal-router-200",
            },
        ),
        (
            "Mixtral-8x7B\nCoarse Top-2\n(50% pruned)",
            roots["mixtral"],
            ["gsm8k"],
            {
                "EASY-EP": "math_easyep_k4",
                "EASY-EP + Heal": "math_easyep_k4_heal-router-200",
                "Gating": "math_gating_k4",
                "Gating + Heal": "math_gating_k4_heal-router-200",
                "Random + Heal": None,
            },
        ),
        (
            "Qwen3-235B-A22B\n94L x 128 Experts\n(62.5% pruned)",
            roots["q235b"],
            ["aime24", "aime25", "hmmt25"],
            {
                "EASY-EP": "math_easyep_k48",
                "EASY-EP + Heal": "math_easyep_k48_heal-router-200",
                "Gating": "math_gating_k48",
                "Gating + Heal": "math_gating_k48_heal-router-200",
                "Random + Heal": None,
            },
        ),
    ]

    methods = [
        ("EASY-EP", BLUE),
        ("EASY-EP + Heal", GREEN),
        ("Gating", ORANGE),
        ("Gating + Heal", RED),
        ("Random + Heal", PURPLE),
    ]
    x = np.arange(len(models))
    w = 0.16

    for mi, (mname, col) in enumerate(methods):
        vals, valid_x = [], []
        for xi, (_, root, benches, tmap) in enumerate(models):
            tag = tmap.get(mname)
            full_v = _mean_bench(root, "full", benches)
            if tag is None or full_v is None or full_v <= 0:
                continue
            v = _mean_bench(root, tag, benches)
            if v is None:
                continue
            valid_x.append(xi + (mi - 2.0) * w)
            vals.append(100.0 * v / full_v)
        bars = ax.bar(valid_x, vals, w, color=col, label=mname)
        ax.bar_label(bars, fmt="%.0f", padding=2, fontsize=7.6)

    ax.axhline(100.0, color=DARK, ls="--", lw=1.1, alpha=0.75)
    ax.text(len(models) - 0.55, 102.0, "Full Model (100%)", ha="right", fontsize=8.8, color=DARK)
    ax.set_xticks(x, [m[0] for m in models], fontsize=8.8)
    ax.set_ylabel("Accuracy Retention (% of Full Model)")
    ax.set_ylim(0, 120)
    ax.set_title("Pruning Tolerance and Router-Healing Recovery Across 6 MoE Architectures")
    ax.legend(loc="upper center", ncol=5, fontsize=8.8)
    fig.tight_layout()
    _save(fig, out, "router_arch_ab")


# ---------------------------------------------------------------------------
# Figure 7: Small & Edge MoE Compression Summary + Consumer-GPU VRAM Budget
# ---------------------------------------------------------------------------
def plot_small_models_summary(roots: dict[str, Path], out: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(15.4, 5.4), gridspec_kw={"width_ratios": [1.34, 1.0]}
    )

    # --- Left: Grouped GSM8K Accuracy + Exact Weight Size across 3 Small MoEs ---
    groups = [
        (
            "OLMoE-1B-7B\n(64 exp, 0 shared\n13.8 GB full)",
            "olmoe",
            roots["olmoe"],
            [
                ("Full bf16", "full"),
                ("Full + 3-Bit GPTQ+Heal", "full_g3-math-160k_heal-router-200"),
                ("k48 + 3-Bit RTN", "math_easyep_k48_q3"),
                ("k48 + 3-Bit GPTQ+Heal", "math_easyep_k48_g3-math-160k_heal-router-200"),
                ("k32 + 3-Bit Best*", "math_easyep_k32_g3-math-160k_heal-router+attn+scales+norms-300"),
            ],
        ),
        (
            "DeepSeek-V2-Lite\n(64 exp, 2 shared\n31.3 GB full)",
            "dsv2lite",
            roots["dsv2lite"],
            [
                ("Full bf16", "full"),
                ("Full + 3-Bit GPTQ+Heal", "full_g3-math-160k_heal-router-200"),
                ("k48 + 3-Bit RTN", "math_easyep_k48_q3"),
                ("k48 + 3-Bit GPTQ+Heal", "math_easyep_k48_g3-math-160k_heal-router-200"),
                ("k32 + 3-Bit Best*", "math_easyep_k32_g3-math-160k_heal-router+attn+scales+norms-250"),
            ],
        ),
        (
            "Moonlight-16B\n(64 exp, 2 shared\n31.9 GB full)",
            "moonlight",
            roots["moonlight"],
            [
                ("Full bf16", "full"),
                ("Full + 3-Bit GPTQ+Heal", "full_g3-math-160k_heal-router-200"),
                ("k48 + 3-Bit RTN", "math_easyep_k48_q3"),
                ("k48 + 3-Bit GPTQ+Heal", "math_easyep_k48_g3-math-160k_heal-router-200"),
                ("k32 + 3-Bit Best*", "math_easyep_k32_g3-math-160k_heal-router-200"),
            ],
        ),
    ]

    bar_labels = [
        ("Full bf16", BLUE),
        ("Full + 3b GPTQ+Heal (Quant Only)", "#6aa3d5"),
        ("k48 + 3b Standard RTN", ORANGE),
        ("k48 + 3b GPTQ+Heal (25% Pruned)", GREEN),
        ("k32 + 3b Best* (50% Pruned)", PURPLE),
    ]
    x = np.arange(len(groups))
    w = 0.165

    for bi, (blab, col) in enumerate(bar_labels):
        vals, gbs, xpos = [], [], []
        for gi, (_, arch, root, cfgs) in enumerate(groups):
            tag = cfgs[bi][1]
            pt = _point(root, tag, arch, ["gsm8k"])
            if pt is None:
                continue
            xpos.append(gi + (bi - 2.0) * w)
            vals.append(pt["acc"])
            gbs.append(pt["gb"])
        bars = ax1.bar(xpos, vals, w, color=col, label=blab)
        for rect, v, gb in zip(bars, vals, gbs):
            gstr = f"{gb:.1f}G" if gb >= 10 else f"{gb:.2f}G"
            ax1.text(
                rect.get_x() + rect.get_width() / 2.0,
                v + 1.4,
                f"{v:.1f}\n{gstr}",
                ha="center",
                va="bottom",
                fontsize=7.0,
                color=DARK,
            )

    ax1.set_xticks(x, [g[0] for g in groups], fontsize=9.2)
    ax1.set_ylabel("GSM8K Accuracy (%)")
    ax1.set_ylim(0, 112)
    ax1.set_title("Small MoE Compression: Accuracy & Weight Footprint")
    ax1.legend(loc="upper left", ncol=2, fontsize=7.9)
    ax1.text(
        0.01,
        -0.19,
        "*k32 3-bit uses Scale-QAT on OLMoE (2.22G) & DSV2-Lite (5.17G) and router-only heal on Moonlight (5.67G).",
        transform=ax1.transAxes,
        fontsize=7.6,
        color="#555555",
    )

    # --- Right: Consumer-GPU Runtime VRAM Budget (Weights + 1 Seq KV + 1.5 GB Overhead) ---
    # Exact bf16 KV sizes computed from HF config.json:
    # OLMoE: 128 KiB/tok @ 4K = 0.50 GB; Moonlight/DSV2 (MLA): 30.4 KiB/tok @ 4K = 0.12 GB;
    # Qwen3-30B: 96 KiB/tok @ 16K = 1.50 GB; Mixtral: 128 KiB/tok @ 4K = 0.50 GB.
    vram_rows = [
        ("OLMoE k48_g3+heal\n(61.4% GSM8K)", 2.85, 0.50, 1.50, "4K"),
        ("Moonlight k32_g3+heal\n(79.2% GSM8K)", 5.67, 0.12, 1.50, "4K"),
        ("DSV2-Lite k48_g3+heal\n(61.5% GSM8K)", 6.58, 0.12, 1.50, "4K"),
        ("Qwen3-30B k48_g3+heal\n(61.4% Math M3)", 7.36, 1.50, 1.50, "16K"),
        ("Qwen3-30B k64_g3+heal\n(64.6% Math M3)", 8.80, 1.50, 1.50, "16K"),
        ("Mixtral k6_g3+heal\n(74.1% GSM8K)", 16.52, 0.50, 1.50, "4K"),
    ]
    y = np.arange(len(vram_rows))
    wts = np.array([r[1] for r in vram_rows])
    kvs = np.array([r[2] for r in vram_rows])
    ovh = np.array([r[3] for r in vram_rows])
    tot = wts + kvs + ovh

    ax2.barh(y, wts, height=0.58, color=BLUE, label="Compressed Weights (3-bit)")
    ax2.barh(y, kvs, left=wts, height=0.58, color=ORANGE, label="1 Seq KV Cache (bf16)")
    ax2.barh(y, ovh, left=wts + kvs, height=0.58, color="#cbd5e1", label="CUDA / Activation (~1.5 GB)")

    for yi, t, ctx in zip(y, tot, [r[4] for r in vram_rows]):
        ax2.text(t + 0.35, yi, f"{t:.1f} GB ({ctx})", va="center", ha="left", fontsize=8.3, color=DARK)

    for tier, col in [(8, GREEN), (12, "#2b6cb0"), (16, ORANGE), (24, RED)]:
        ax2.axvline(tier, color=col, ls="--", lw=1.0, alpha=0.7)
        ax2.text(tier + 0.2, -0.58, f"{tier}G", ha="left", va="center", fontsize=7.9, color=col)

    ax2.set_yticks(y, [r[0] for r in vram_rows], fontsize=8.5)
    ax2.set_ylim(len(vram_rows) - 0.35, -0.95)
    ax2.set_xlim(0, 26.2)
    ax2.set_xlabel("Estimated Single-GPU Runtime VRAM (GB)")
    ax2.set_title("Runtime VRAM Fit: Weights + KV Cache + Overhead")
    ax2.legend(loc="center right", bbox_to_anchor=(0.99, 0.56), fontsize=8.0)

    fig.tight_layout()
    _save(fig, out, "small_models_compression")


# Blended headline: per model, each domain is scored with its own specialist (same experts kept by EASY-EP and
# ours); domains weigh equally and benchmarks weigh equally within a domain. Only benchmarks that exist for all
# three configs are used. "tok" is the GPTQ calibration-token tag; Qwen medical uses the 57k run because it was
# built from the same 25 demos as pruning (the 160k run used 100 demos).
MAIN_SPECS: list[tuple[str, str, list[tuple[str, int, str, list[str]]]]] = [
    ("Qwen3-30B", "q30b", [
        ("math", 64, "160k", ["aime24", "aime25", "hmmt25"]),
        ("science", 64, "160k", ["gpqa_diamond"]),
        ("medical", 64, "57k", ["medqa_test"]),
        ("code", 64, "160k", ["humaneval", "mbpp"]),
    ]),
    ("Qwen4-35B", "qwen4", [
        ("math", 128, "160k", ["aime24", "aime25", "hmmt25"]),
        ("science", 128, "160k", ["gpqa_diamond"]),
        ("medical", 128, "160k", ["medqa_test"]),
        ("code", 128, "160k", ["humaneval", "mbpp"]),
    ]),
    ("MiniCPM5-15B", "minicpm5", [
        ("math", 80, "", ["aime24", "aime25", "hmmt25"]),
        ("science", 80, "", ["gpqa_diamond"]),
        ("medical", 80, "", ["medqa_test"]),
        ("code", 80, "", ["humaneval", "mbpp"]),
    ]),
    ("LFM2.5-8B", "lfm25", [
        ("math", 24, "", ["aime24", "aime25", "hmmt25"]),
        ("science", 24, "", ["gpqa_diamond"]),
        ("medical", 24, "", ["medqa_test"]),
        ("code", 24, "", ["humaneval", "mbpp"]),
    ]),
    ("GPT-OSS-20B", "gptoss20b", [
        ("math", 16, "", ["aime24", "aime25", "hmmt25"]),
        ("science", 16, "", ["gpqa_diamond"]),
        ("medical", 16, "", ["medqa_test"]),
        ("code", 16, "", ["humaneval", "mbpp"]),
    ]),
    ("OLMoE-1B-7B", "olmoe", [("math", 48, "160k", ["gsm8k", "math500"])]),
    ("Moonlight-16B", "moonlight", [
        ("math", 48, "160k", ["gsm8k", "math500"]),
        ("code", 48, "160k", ["humaneval", "mbpp"]),
    ]),
    ("DeepSeek-V2-Lite", "dsv2lite", [
        ("math", 48, "160k", ["gsm8k", "math500"]),
        ("code", 48, "160k", ["humaneval", "mbpp"]),
    ]),
    ("Mixtral-8x7B", "mixtral", [("math", 6, "160k", ["gsm8k", "math500"])]),
    # Qwen3-235B: our method's best per-domain budget. Math and medicine keep 48 of 128 experts; science and code keep 64,
    # because 48 is past their cliff (plot_q235_expert_budget). EASY-EP was run only at 48 (EASYEP_TAG). Its full
    # model is scored with the same grader as the rest; see Q235_NOTE for EASY-EP's missing-backslash answers.
    ("Qwen3-235B", "q235b", [
        ("math", 48, "160k", ["aime24", "aime25", "hmmt25"]),
        ("science", 64, "160k", ["gpqa_diamond"]),
        ("medical", 48, "160k", ["medqa_test"]),
        ("code", 64, "160k", ["humaneval", "mbpp"]),
    ]),
]
MAIN_SERIES = [("Full model", BLUE), ("EASY-EP", ORANGE), ("Our method", GREEN)]
OFFICIAL_COLOR, OFFICIAL_LABEL = "#7b4fa0", "Official smaller release"
# Per-model (and per-domain) tag of "our method". Qwen4 math skips the router fix, which lowered accuracy there
# (81.7 vs. 84.4); its other domains only have the router-fix run. The newer models' runs use a shorter tag.
OURS_TAG = {
    "qwen4": {"math": "{dom}_easyep_k{k}_g3-{dom}-{tok}"},
    "minicpm5": "{dom}_easyep_k{k}_g3_heal",
    "lfm25": "{dom}_easyep_k{k}_g3_heal",
    "gptoss20b": "{dom}_easyep_k{k}_g3_heal",
}
# Per-model (and per-domain) tag of EASY-EP where it was not run at our method's budget: Qwen3-235B EASY-EP exists
# only at 48 of 128 experts (a 64-expert 16-bit run would be about 240 GB).
EASYEP_TAG = {"q235b": {"science": "science_easyep_k48", "code": "code_easyep_k48"}}
# Official smaller releases: tag, size (GB, or a fraction of full), short name. A release only enters the blended
# charts when it was scored on every domain of that model (both are now scored on all four).
OFFICIAL = {
    "qwen4": {"tag": "full_fp8", "frac": QWEN4_FP8_DISK_FRAC, "name": "FP8", "label": "Qwen4-35B official FP8"},
    "minicpm5": {"tag": "minicpm5_2b", "gb": MINICPM5_2B_GB, "name": "2B", "label": "Official MiniCPM5-2B"},
    # Qwen3-235B's smaller sibling from the same release: the full Qwen3-30B (bf16), scored on the same benchmarks
    # (read from the Qwen3-30B root).
    "q235b": {"tag": "full", "root": "q30b", "gb": _bf16_gb("q30b"), "name": "Qwen3-30B", "label": "Official Qwen3-30B"},
}
# Models scored on all four domains: the main figures show these; the rest go to the appendix figure.
ALL4 = {name for name, _, spec in MAIN_SPECS if len(spec) == 4}
QWEN4_NOTE = ("Qwen4-35B: on math our method skips the router fix, which lowered accuracy there (81.7 vs. 84.4); its other "
              "domains use the router fix.")
NEW_MODELS_NOTE = ("MiniCPM5-15B: 50% of experts kept (k=80); LFM2.5-8B: 75% kept "
                   "(k=24). GPT-OSS-20B: 50% kept (k=16); it ships with 4-bit experts,\nso its full model is already "
                   "13.8 GB and 3-bit saves only 13% over EASY-EP.")
# Talk versions of the two headline figures show a subset picked by a fixed rule, not by score: every model scored on
# all four domains that ships in 16-bit, plus the largest model (Qwen3-235B). The full figures stay as backup.
TALK_MODELS = ["Qwen3-30B", "Qwen4-35B", "MiniCPM5-15B", "LFM2.5-8B", "Qwen3-235B"]
Q235_BUDGET_NOTE = ("Qwen3-235B, our method: 64 of 128 experts for science and code, 48 for math and medicine (size = largest "
                    "specialist); EASY-EP: 48 for every domain (the only budget run).")
TALK_BENCH_NOTE = ("Average accuracy = equal-weight mean over math (AIME 2024/2025 + HMMT 2025), science (GPQA-Diamond), "
                   "medicine (MedQA) and code (HumanEval + MBPP),\neach scored with its own domain specialist. "
                   "Qwen4 math skips the router fix (it lowered accuracy there).\nQwen3-235B EASY-EP often writes boxed{X} without the "
                   "backslash, which the grader marks wrong (MedQA 59.0 strict, 87.5 if counted; GPQA 11.5 and 16.3).\n"
                   + Q235_BUDGET_NOTE)


def _talk_note(roots: dict[str, Path]) -> str:
    rest = [r for r in _blended_rows(roots) if r["name"] not in TALK_MODELS and r["name"] in ALL4]
    cases = ", ".join(f"{r['name']} {r['acc'][2] - r['acc'][1]:+.1f}" for r in rest)
    n_part = sum(1 for r in _blended_rows(roots) if r["name"] not in ALL4)
    return (f"Shown: the models scored on all four domains that ship in 16-bit. Backup figure adds {cases} vs. EASY-EP;\n"
            f"the {n_part} older models scored on fewer domains are in the appendix figure.")


OFFICIAL_NOTE = "Purple = official smaller release: MiniCPM5-2B, Qwen4 FP8, and Qwen3-30B for Qwen3-235B."
OFFICIAL_NOTE_SCATTER = "Purple = official smaller release (MiniCPM5-2B, Qwen4 FP8)."
APPENDIX_NOTE = ("Older models, scored before the four-domain setup. Average accuracy = equal-weight mean over the domains "
                 "tested: math (GSM8K + MATH-500), code (HumanEval + MBPP).\nExperts kept: OLMoE 48 of 64, Moonlight 48 of 64, "
                 "DeepSeek-V2-Lite 48 of 64, Mixtral 6 of 8.")
# Models whose official release already stores experts in 4-bit, so "full" is not a 16-bit baseline.
NATIVE_4BIT = {"gptoss20b"}
DOMAIN_SHORT = {"math": "math", "science": "science", "medical": "medicine", "code": "code"}
Q235_NOTE = ("Qwen3-235B: our method keeps 48 of 128 experts for math and medicine and 64 for science and code (470 GB \u2192 49.5-60.6 GB). Without the router fix, its pruned model often "
             "writes boxed{X} without the backslash, which the grader rejects:\nEASY-EP scores 59.0 on MedQA and 11.5 on GPQA "
             "strictly, 87.5 and 16.3 if those answers count.")
BLEND_NOTE = ("Average accuracy = mean over each model's tested domains (equal weight per domain; benchmarks averaged "
              "within a domain), each domain scored with its own specialist.\nMath: AIME 2024/2025 + HMMT 2025 "
              "(Qwen3-30B, Qwen3-235B, Qwen4, MiniCPM5, LFM2.5, GPT-OSS) or GSM8K + MATH-500. Science: GPQA-Diamond. Medicine: MedQA. Code: HumanEval + MBPP.")


def _main_tag(which: int, dom: str, k: int, tok: str, arch: str | None = None) -> str:
    if which == 1 and arch in EASYEP_TAG and dom in EASYEP_TAG[arch]:
        return EASYEP_TAG[arch][dom]
    if which == 2 and arch in OURS_TAG:
        fmt = OURS_TAG[arch]
        fmt = fmt.get(dom) if isinstance(fmt, dict) else fmt
        if fmt:
            return fmt.format(dom=dom, k=k, tok=tok)
    return ["full", f"{dom}_easyep_k{k}", f"{dom}_easyep_k{k}_g3-{dom}-{tok}_heal-router-200"][which]


def _blended_rows(roots: dict[str, Path]) -> list[dict]:
    rows = []
    for name, arch, spec in MAIN_SPECS:
        accs, gbs, ok = [], [], True
        for which in range(3):
            dom_scores = [_mean_bench(roots[arch], _main_tag(which, d, k, t, arch), b) for d, k, t, b in spec]
            if any(v is None for v in dom_scores):
                ok = False
                break
            accs.append(float(np.mean(dom_scores)))
            # size = the largest domain specialist (they differ only when a model's budget varies by domain)
            gbs.append(max(_tag_gb(roots[arch], _main_tag(which, d, k, t, arch), arch) for d, k, t, _ in spec))
        if not ok:
            print(f"[viz_cross] main_comparison: skipping {arch} (missing summaries)")
            continue
        doms = [DOMAIN_SHORT[d] for d, *_ in spec]
        dom_lbl = " + ".join(doms) if len(doms) <= 2 else ", ".join(doms[:2]) + ",\n" + ", ".join(doms[2:])
        official = None
        if arch in OFFICIAL:
            o = OFFICIAL[arch]
            osc = [_mean_bench(roots[o.get("root", arch)], o["tag"], b) for *_, b in spec]
            if all(v is not None for v in osc):
                ogb = o["gb"] if "gb" in o else o["frac"] * gbs[0]
                official = {"acc": float(np.mean(osc)), "gb": ogb, "frac": ogb / gbs[0], "name": o["name"],
                            "label": o["label"],
                            # sizes known only as a ratio are labelled with it; measured sizes get GB like the rest
                            "size_label": None if "gb" in o else f"{o['name']}\n{o['frac'] * 100:.0f}%"}
        rows.append({"name": name, "arch": arch, "domains": dom_lbl, "acc": accs, "gb": gbs, "partial": False,
                     "official": official})
    return rows


def plot_main_comparison(roots: dict[str, Path], out: Path, talk: bool = False, appendix: bool = False) -> None:
    """Headline bars: full vs. official smaller release vs. EASY-EP vs. ours, blended accuracy (top) and size
    (bottom), for the models scored on all four domains. talk=True keeps only TALK_MODELS, with bigger labels, and
    saves main_comparison_talk; appendix=True shows the other models instead and saves appendix_partial_domains."""
    data = _blended_rows(roots)
    if talk:
        data = [r for r in data if r["name"] in TALK_MODELS]
    elif appendix:
        data = [r for r in data if r["name"] not in ALL4]
    else:
        data = [r for r in data if r["name"] in ALL4]
    if not data:
        return
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11.0, 9.6) if talk else (14.0, 10.6))
    x = np.arange(len(data))
    w = 0.2 if talk else 0.21
    vfs = 9.5 if talk else 6.9
    seen = set()
    for i, r in enumerate(data):
        # (label, colour, acc, gb, size label); the official release slots in after the full model when it exists
        ents = [(MAIN_SERIES[0][0], MAIN_SERIES[0][1], r["acc"][0], r["gb"][0], None)]
        if r.get("official"):
            o = r["official"]
            ents.append((OFFICIAL_LABEL, OFFICIAL_COLOR, o["acc"], o["gb"], o["size_label"]))
        ents += [(MAIN_SERIES[si][0], MAIN_SERIES[si][1], r["acc"][si], r["gb"][si], None) for si in (1, 2)]
        n = len(ents)
        for j, (lbl, c, acc, gb, slbl) in enumerate(ents):
            xx = x[i] + (j - (n - 1) / 2) * w
            leg = lbl if lbl not in seen else None
            seen.add(lbl)
            ax1.bar(xx, acc / r["acc"][0] * 100, w, color=c, label=leg, zorder=3)
            ax2.bar(xx, gb / r["gb"][0] * 100, w, color=c, label=leg, zorder=3)
            ax1.text(xx, acc / r["acc"][0] * 100 + 1.2, f"{acc:.1f}", ha="center", va="bottom", fontsize=vfs, color=DARK)
            glbl = slbl or (f"{gb:.0f}" if gb >= 100 else f"{gb:.1f}")
            ax2.text(xx, gb / r["gb"][0] * 100 + 1.2, glbl, ha="center", va="bottom", fontsize=vfs, color=DARK)
    for ax in (ax1, ax2):
        ax.set_xticks(x)
        ax.set_xticklabels([f"{r['name']}\n{r['domains']}" + ("\n(ours = router fix only;\n3-bit still running)" if r["partial"] else "")
                            for r in data], fontsize=11 if talk else 9)
        ax.set_ylim(0, 118)
        ax.axhline(100, color=GRAY, linestyle="--", linewidth=1.0, zorder=2)
        _soft_grid(ax)
    ax1.set_ylabel("Average accuracy (% of full model)")
    ax1.set_title("Average accuracy across each model's domains; labels = raw score")
    ax2.set_ylabel("Model size (% of full model)")
    ratios = [r["gb"][1] / r["gb"][2] for r in data if not r["partial"] and r["arch"] not in NATIVE_4BIT]
    n4 = [f"{r['gb'][1] / r['gb'][2]:.1f}x on {r['name']}, which ships in 4-bit" for r in data if r["arch"] in NATIVE_4BIT]
    ax2.set_title(f"Size: our method is {min(ratios):.1f}-{max(ratios):.1f}x smaller than EASY-EP"
                  + (f" ({'; '.join(n4)})" if n4 else "") + "; labels = GB")
    handles, labels = ax1.get_legend_handles_labels()
    order = [MAIN_SERIES[0][0], OFFICIAL_LABEL, MAIN_SERIES[1][0], MAIN_SERIES[2][0]]
    hl = sorted(zip(handles, labels), key=lambda t: order.index(t[1]))
    fig.legend([h for h, _ in hl], [l for _, l in hl], loc="upper center", ncol=4, bbox_to_anchor=(0.5, 0.965), fontsize=10)
    fig.suptitle("Appendix: models scored on fewer domains, full model vs. EASY-EP vs. our method" if appendix else
                 "Full model vs. official smaller release vs. EASY-EP vs. our method", fontsize=14, y=0.995)
    if talk:
        note = TALK_BENCH_NOTE + "\n" + OFFICIAL_NOTE + " " + _talk_note(roots)
        fig.text(0.5, 0.005, note, ha="center", va="bottom", fontsize=8.5, color=GRAY)
        fig.tight_layout(rect=(0, 0.085, 1, 0.94), h_pad=2.5)
    elif appendix:
        fig.text(0.5, 0.005, APPENDIX_NOTE, ha="center", va="bottom", fontsize=8.5, color=GRAY)
        fig.tight_layout(rect=(0, 0.06, 1, 0.94), h_pad=2.5)
    else:
        fig.text(0.5, 0.005, TALK_BENCH_NOTE + "\n" + OFFICIAL_NOTE + "\n" + NEW_MODELS_NOTE, ha="center", va="bottom", fontsize=8, color=GRAY)
        fig.tight_layout(rect=(0, 0.105, 1, 0.94), h_pad=2.5)
    _save(fig, out, "main_comparison_talk" if talk else ("appendix_partial_domains" if appendix else "main_comparison"))


def plot_main_tradeoff(roots: dict[str, Path], out: Path, talk: bool = False) -> None:
    """One chart with both axes: size (% of full) vs. blended accuracy (% of full), split into four labelled
    quadrants at the axis midpoints, one EASY-EP -> ours arrow per model. Qwen3-235B is drawn hollow because its
    3-bit step has not run yet (its "ours" point is the router fix only, at EASY-EP's size)."""
    data = [r for r in _blended_rows(roots) if r["name"] in ALL4]
    if talk:
        data = [r for r in data if r["name"] in TALK_MODELS]
    if not data:
        return
    x_mid, y_lo, y_hi = 50.0, 50.0, 109.0
    y_mid = (y_lo + 100.0) / 2
    fig, ax = plt.subplots(figsize=(9.5, 6.2))
    # quadrants: shade the two that matter, label all four
    ax.axvspan(0, x_mid, ymin=(y_mid - y_lo) / (y_hi - y_lo), ymax=1, color=GREEN, alpha=0.07, zorder=0)
    ax.axvspan(x_mid, 105, ymin=0, ymax=(y_mid - y_lo) / (y_hi - y_lo), color="#c0392b", alpha=0.06, zorder=0)
    ax.axvline(x_mid, color="#bbbbbb", linewidth=1.0, zorder=1)
    ax.axhline(y_mid, color="#bbbbbb", linewidth=1.0, zorder=1)
    ax.axhline(100, color=GRAY, linestyle="--", linewidth=0.9, zorder=1)
    qk = dict(fontsize=11, fontweight="bold", alpha=0.85, zorder=1)
    ax.text(1.5, y_hi - 1.2, "Small, keeps accuracy", ha="left", va="top", color="#2e7d32", **qk)
    ax.text(103.5, y_hi - 1.2, "Big, keeps accuracy", ha="right", va="top", color="#666666", **qk)
    ax.text(1.5, y_lo + 1.2, "Small, loses accuracy", ha="left", va="bottom", color="#666666", **qk)
    ax.text(103.5, y_lo + 1.2, "Big, loses accuracy", ha="right", va="bottom", color="#b03a2e", **qk)
    for r in data:
        xs = [g / r["gb"][0] * 100 for g in r["gb"]]
        ys = [a / r["acc"][0] * 100 for a in r["acc"]]
        ax.annotate("", xy=(xs[2], ys[2]), xytext=(xs[1], ys[1]),
                    arrowprops=dict(arrowstyle="-|>", color="#999999", lw=1.2, shrinkA=6, shrinkB=6), zorder=2)
        r["xy"] = (xs, ys)
    ax.scatter([100], [100], s=170, color=BLUE, edgecolor="white", linewidth=1.2, zorder=4, label=MAIN_SERIES[0][0])
    ax.scatter([r["xy"][0][1] for r in data], [r["xy"][1][1] for r in data], s=90, color=ORANGE,
               edgecolor="white", linewidth=1.2, zorder=4, label=MAIN_SERIES[1][0])
    done = [r for r in data if not r["partial"]]
    part = [r for r in data if r["partial"]]
    ax.scatter([r["xy"][0][2] for r in done], [r["xy"][1][2] for r in done], s=90, color=GREEN,
               edgecolor="white", linewidth=1.2, zorder=4, label=MAIN_SERIES[2][0])
    if part:
        ax.scatter([r["xy"][0][2] for r in part], [r["xy"][1][2] for r in part], s=80, facecolor="white",
                   edgecolor=GREEN, linewidth=2.0, zorder=4, label="Router fix only (3-bit step still running)")
    # sibling models (Qwen3-30B for Qwen3-235B) are already on the chart as their own model: no second marker
    offs = [r for r in data if r.get("official") and "root" not in OFFICIAL.get(r["arch"], {})]
    if offs:
        ox = [r["official"]["frac"] * 100 for r in offs]
        oy = [r["official"]["acc"] / r["acc"][0] * 100 for r in offs]
        ax.scatter(ox, oy, s=110, marker="D", color=OFFICIAL_COLOR, edgecolor="white", linewidth=1.2, zorder=5,
                   label=OFFICIAL_LABEL)
        for r, px, py in zip(offs, ox, oy):
            ax.annotate(r["official"]["label"], xy=(px, py), xytext=(0, -9), textcoords="offset points",
                        ha="center", va="top", fontsize=8.6, color=OFFICIAL_COLOR, zorder=5,
                        bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.85))
    # label placement per model: (dx, dy) in points, ha, va -- or ("abs", x, y, ha): a label row above the
    # dashed line with a leader line, for the crowded top-left cluster
    place = {"Qwen3-235B": ("abs", 0.7, 90.6, "left"), "Qwen3-30B": ("abs", 12.5, 103.2, "left"),
             "Qwen4-35B": ("abs", 23.0, 103.2, "left"),
             "LFM2.5-8B": ("abs", 14.0, 87.0, "right"), "Moonlight-16B": ("abs", 27.0, 87.4, "left"),
             "MiniCPM5-15B": ("abs", 33.0, 103.2, "left"), "OLMoE-1B-7B": ("abs", 14.0, 86.0, "right"),
             "Mixtral-8x7B": ("abs", 14.0, 82.6, "right"), "DeepSeek-V2-Lite": ("abs", 14.0, 80.2, "right"),
             "GPT-OSS-20B": (8, 0, "left", "center")}
    if talk:  # fewer points: room for sizes in the labels
        place = {"Qwen3-235B": ("abs", 1.0, 82.0, "left"), "Qwen4-35B": ("abs", 19.0, 103.2, "left"),
                 "Qwen3-30B": ("abs", 1.0, 103.2, "left"), "LFM2.5-8B": ("abs", 14.0, 91.6, "right"),
                 "MiniCPM5-15B": (0, -10, "center", "top")}
    box = dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.85)
    for r in data:
        xs, ys = r["xy"]
        txt = r["name"] + ("\n(ships in 4-bit)" if r["arch"] in NATIVE_4BIT else "")
        if talk:
            gb = r["gb"][2]
            txt += f": {gb:.0f} GB" if gb >= 100 else f": {gb:.1f} GB"
        pl = place.get(r["name"], (0, -9, "center", "top"))
        if pl[0] == "abs":
            _, tx, ty, ha = pl
            ax.annotate(txt, xy=(xs[2], ys[2]), xytext=(tx, ty), textcoords="data", ha=ha, va="center",
                        fontsize=8.6, color=DARK, zorder=5, bbox=box,
                        arrowprops=dict(arrowstyle="-", color="#777777", lw=0.8, shrinkA=2, shrinkB=5))
        else:
            dx, dy, ha, va = pl
            ax.annotate(txt, xy=(xs[2], ys[2]), xytext=(dx, dy), textcoords="offset points", ha=ha, va=va,
                        fontsize=8.6, color=DARK, zorder=5, bbox=box)
    ax.text(100, 98.4, "full models", ha="center", va="top", fontsize=8.5, color=DARK)
    ax.set_xlim(0, 105)
    ax.set_ylim(y_lo, y_hi)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel("Model size (% of full model)   \u2190 smaller")
    ax.set_ylabel("Average accuracy (% of full model)")
    n_in = sum(1 for r in data if r["xy"][0][2] < x_mid and r["xy"][1][2] >= y_mid)
    if talk:
        title = (f"On all {len(data)} models shown, our method lands in the small, accurate corner" if n_in == len(data)
                 else f"Our method puts {n_in} of the {len(data)} models shown in the small, accurate corner")
    else:
        title = f"Our method puts {n_in} of the {len(data)} four-domain models in the small, accurate corner"
    ax.set_title(title, pad=40)
    handles, labels = ax.get_legend_handles_labels()
    order = [MAIN_SERIES[0][0], OFFICIAL_LABEL, MAIN_SERIES[1][0], MAIN_SERIES[2][0]]
    hl = sorted(zip(handles, labels), key=lambda t: order.index(t[1]) if t[1] in order else 9)
    ax.legend([h for h, _ in hl], [l for _, l in hl], loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2,
              fontsize=8.8, frameon=False)
    if talk:
        note = (TALK_BENCH_NOTE + "\n" + OFFICIAL_NOTE_SCATTER + " " + _talk_note(roots)
                + " Quadrant lines sit at the middle of each axis.")
        fig.text(0.5, -0.01, note, ha="center", va="top", fontsize=7.4, color=GRAY)
    else:
        fig.text(0.5, -0.01, TALK_BENCH_NOTE + "\n" + OFFICIAL_NOTE_SCATTER + "\n" + NEW_MODELS_NOTE + "\nQuadrant lines sit at the middle of each axis. Older models scored on fewer domains: appendix figure.", ha="center", va="top", fontsize=7.2, color=GRAY)
    fig.tight_layout()
    _save(fig, out, "main_tradeoff_talk" if talk else "main_tradeoff")


def plot_qwen4_official(roots: dict[str, Path], out: Path) -> None:
    """Qwen4-35B-A3B on competition math: full bf16 vs. the official FP8 release vs. EASY-EP vs. our pipeline
    (with and without the router fix). Accuracy (left) and size as % of full (right)."""
    root = roots.get("qwen4")
    if root is None:
        return
    benches = ["aime24", "aime25", "hmmt25"]
    rows = [  # label, tag, colour, hatch
        ("Full model", "full", BLUE, None),
        ("Official FP8 release", "full_fp8", OFFICIAL_COLOR, None),
        ("EASY-EP", "math_easyep_k128", ORANGE, None),
        ("Our method", "math_easyep_k128_g3-math-160k", GREEN, None),
    ]
    accs = [_mean_bench(root, t, benches) for _, t, _, _ in rows]
    if any(a is None for a in accs):
        print("[viz_cross] qwen4_official: skipping (missing summaries)")
        return
    full_gb = _tag_gb(root, "full", "qwen4")
    sizes, size_lbl = [], []
    for _, t, _, _ in rows:
        if t == "full_fp8":
            sizes.append(QWEN4_FP8_DISK_FRAC * 100)
            size_lbl.append(f"{QWEN4_FP8_DISK_FRAC * 100:.0f}% (on-disk ratio)")
        else:
            g = _tag_gb(root, t, "qwen4")
            sizes.append(g / full_gb * 100)
            size_lbl.append(f"{g:.1f} GB")
    # One chart, two bars per config on a shared "% of full model" axis: accuracy (solid) and size (light, hatched).
    from matplotlib.patches import Patch
    fig, ax = plt.subplots(figsize=(10.0, 4.6))
    x = np.arange(len(rows))
    w = 0.36
    for i, (lbl, t, c, h) in enumerate(rows):
        acc_pct = accs[i] / accs[0] * 100
        ax.bar(x[i] - w / 2, acc_pct, w, color=c, zorder=3)
        ax.bar(x[i] + w / 2, sizes[i], w, facecolor=c, alpha=0.38, edgecolor=c, hatch="//", linewidth=0, zorder=3)
        bold = "bold" if t == rows[-1][1] else "normal"
        ax.text(x[i] - w / 2, acc_pct + 1.5, f"{accs[i]:.1f}%", ha="center", va="bottom", fontsize=10,
                fontweight=bold, color=DARK)
        slbl = size_lbl[i].replace(" (on-disk ratio)", "")
        ax.text(x[i] + w / 2, sizes[i] + 1.5, slbl, ha="center", va="bottom", fontsize=10, fontweight=bold, color=DARK)
    ax.axhline(100, color=GRAY, linestyle="--", linewidth=0.9, zorder=2)
    ax.set_xticks(x)
    ax.set_xticklabels([r[0] for r in rows], fontsize=11)
    ax.set_ylim(0, 118)
    ax.set_ylabel("% of full model")
    ax.grid(axis="y", color="#e6e6e6", zorder=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(handles=[Patch(facecolor="#777777", label="Accuracy (label = score)"),
                       Patch(facecolor="#777777", alpha=0.38, hatch="//", edgecolor="#777777", linewidth=0,
                             label="Size (label = GB)")],
              loc="upper right", fontsize=9.5, frameon=False, ncol=2, bbox_to_anchor=(1.0, 1.06))
    ours_frac = sizes[-1]
    fig.suptitle(f"Qwen4-35B: about the same accuracy at {ours_frac:.0f}% of the full model's size", fontsize=13)
    fig.text(0.5, -0.01, "Accuracy: competition math (AIME 2024/2025 + HMMT 2025, 8 samples each). EASY-EP and our method "
             "keep the same 50% of experts; our method adds 3-bit domain GPTQ.\nOur sizes count weights analytically "
             "(3-bit, group 128, fp16 scales). The FP8 size (53%) is the ratio of the two official checkpoints on disk "
             "(60.2 / 113.7 GB).", ha="center", va="top", fontsize=7.6, color=GRAY)
    fig.tight_layout()
    _save(fig, out, "qwen4_vs_official")


def plot_minicpm5_vs_2b(roots: dict[str, Path], out: Path) -> None:
    """MiniCPM5-15B-A2.5B: full model vs. the official dense MiniCPM5-2B vs. our method (k=80 + 3-bit domain GPTQ +
    router fix), per domain and blended. The 2B and our method need about the same memory (5.0 vs. 5.4 GB)."""
    root = roots.get("minicpm5")
    if root is None:
        return
    spec = [("Math", "math", ["aime24", "aime25", "hmmt25"]), ("Science", "science", ["gpqa_diamond"]),
            ("Medicine", "medical", ["medqa_test"]), ("Code", "code", ["humaneval", "mbpp"])]
    full_gb = _tag_gb(root, "full", "minicpm5")
    ours_gb = _tag_gb(root, "math_easyep_k80_g3_heal", "minicpm5")
    series = [  # label, colour, tag pattern, size
        (f"Full model, {full_gb:.1f} GB", BLUE, "full", full_gb),
        (f"Official MiniCPM5-2B, {MINICPM5_2B_GB:.1f} GB", OFFICIAL_COLOR, "minicpm5_2b", MINICPM5_2B_GB),
        (f"Our method, {ours_gb:.1f} GB", GREEN, "{dom}_easyep_k80_g3_heal", ours_gb),
    ]
    scores = []
    for _, _, pat, _ in series:
        row = [_mean_bench(root, pat.format(dom=d), b) for _, d, b in spec]
        if any(v is None for v in row):
            print("[viz_cross] minicpm5_vs_2b: skipping (missing summaries)")
            return
        scores.append(row + [float(np.mean(row))])
    groups = [g for g, *_ in spec] + ["Average"]
    fig, ax = plt.subplots(figsize=(10.0, 4.8))
    x = np.arange(len(groups))
    w = 0.26
    for j, (lbl, c, _, _) in enumerate(series):
        xs = x + (j - 1) * w
        ax.bar(xs, scores[j], w, color=c, label=lbl, zorder=3)
        for xx, v in zip(xs, scores[j]):
            ax.text(xx, v + 1.2, f"{v:.1f}", ha="center", va="bottom", fontsize=9.5, color=DARK,
                    fontweight="bold" if j == 2 else "normal")
    ax.axvline(len(spec) - 0.5, color="#cccccc", linewidth=1.0, zorder=1)
    ax.set_xticks(x)
    ax.set_xticklabels(groups, fontsize=11)
    ax.set_ylim(0, 105)
    ax.set_ylabel("Accuracy (%)")
    ax.grid(axis="y", color="#e6e6e6", zorder=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=9.5, frameon=False)
    gaps = [o - t for o, t in zip(scores[2][:-1], scores[1][:-1])]
    head = ("beats the official 2B model in every domain" if min(gaps) > 0 else "vs. the official 2B model")
    fig.suptitle(f"MiniCPM5: at about the same memory, our method {head} (+{min(gaps):.1f} to +{max(gaps):.1f})",
                 fontsize=12.5, y=1.0)
    # The smaller k=64 version (below the 2B's size) is reported, not hidden.
    k64 = []
    for g, d, b in spec:
        v = _mean_bench(root, f"{d}_easyep_k64_g3_heal", b)
        t = _mean_bench(root, "minicpm5_2b", b)
        k64.append(f"{g.lower()} {v:.1f} vs. {t:.1f}" if v is not None else f"{g.lower()} not yet evaluated")
    k64_gb = _tag_gb(root, "math_easyep_k64_g3_heal", "minicpm5")
    fig.text(0.5, -0.01,
             "Each domain uses its own specialist: 50% of experts kept (k=80 of 160), 3-bit domain GPTQ, router fix. "
             "MiniCPM5-2B is OpenBMB's separately trained dense 2B model\n(one general model). Math: AIME 2024/2025 + "
             "HMMT 2025 (4 samples each). Science: GPQA-Diamond. Medicine: MedQA. Code: HumanEval + MBPP. Sizes are "
             f"weight bytes.\nSmaller version, 60% pruned (k=64, {k64_gb:.1f} GB, below the 2B's size), vs. the 2B: "
             + "; ".join(k64) + ".", ha="center", va="top", fontsize=7.6, color=GRAY)
    fig.tight_layout()
    _save(fig, out, "minicpm5_vs_2b")


DOM4 = [("Math", "math", ["aime24", "aime25", "hmmt25"]), ("Science", "science", ["gpqa_diamond"]),
        ("Medicine", "medical", ["medqa_test"]), ("Code", "code", ["humaneval", "mbpp"])]


def _blend4(root: Path, fmt: str, doms=DOM4) -> float | None:
    """Equal-weight blend over domains; fmt is a tag with an optional {dom} slot."""
    vals = [_mean_bench(root, fmt.format(dom=d), b) for _, d, b in doms]
    return None if any(v is None for v in vals) else float(np.mean(vals))


def plot_domain_heatmap(roots: dict[str, Path], out: Path) -> None:
    """Per-model, per-domain view of the headline: our method as % of the full model (left) and our method minus
    EASY-EP in points (right). Blank cells = domain not evaluated for that model."""
    cols = ["math", "science", "medical", "code"]
    names, ret, gap = [], [], []
    for name, arch, spec in [s for s in MAIN_SPECS if s[0] in ALL4]:
        r_row, g_row = [np.nan] * 4, [np.nan] * 4
        for d, k, t, b in spec:
            f, e, o = (_mean_bench(roots[arch], _main_tag(w, d, k, t, arch), b) for w in range(3))
            if None not in (f, e, o):
                r_row[cols.index(d)] = o / f * 100
                g_row[cols.index(d)] = o - e
        names.append(name)
        ret.append(r_row)
        gap.append(g_row)
    ret, gap = np.array(ret), np.array(gap)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.5, 0.42 * len(names) + 1.8))
    panels = [(a1, ret, "Greens", 60, 100, "Our method, % of full model", "{:.0f}"),
              (a2, gap, "RdBu", -12, 12, "Our method minus EASY-EP (points)", "{:+.1f}")]
    for ax, m, cmap, lo, hi, title, fmtv in panels:
        cm = plt.get_cmap(cmap).copy()
        cm.set_bad("#f2f2f2")
        ax.imshow(np.ma.masked_invalid(m), cmap=cm, vmin=lo, vmax=hi, aspect="auto")
        for i in range(m.shape[0]):
            for j in range(m.shape[1]):
                v = m[i, j]
                if np.isnan(v):
                    ax.text(j, i, "\u2014", ha="center", va="center", fontsize=9, color="#aaaaaa")
                else:
                    strong = (v - lo) / (hi - lo)
                    light = strong > 0.75 or (cmap == "RdBu" and strong < 0.2)
                    ax.text(j, i, fmtv.format(v), ha="center", va="center", fontsize=9,
                            color="white" if light else DARK)
        ax.set_xticks(range(4))
        ax.set_xticklabels([DOMAIN_SHORT[c].capitalize() for c in cols])
        ax.set_yticks(range(len(names)))
        ax.set_yticklabels(names if ax is a1 else [])
        ax.set_title(title, fontsize=11)
        ax.tick_params(length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
    fig.suptitle("Where our method holds up, per model and domain", fontsize=13)
    fig.text(0.5, -0.01, "Models scored on all four domains. Math: AIME 2024/2025 + HMMT 2025. Science: GPQA-Diamond. "
             "Medicine: MedQA. Code: HumanEval + MBPP.\nSame expert budget as the headline figures. GPT-OSS-20B ships "
             "in 4-bit.\nQwen3-235B science and medicine: "
             "EASY-EP often writes boxed{X} without the backslash and is graded wrong (GPQA 11.5 \u2192 16.3, MedQA 59.0 "
             "\u2192 87.5 if counted).\n" + Q235_BUDGET_NOTE + " Expert sweep: q235_expert_budget.", ha="center", va="top",
             fontsize=7.8, color=GRAY)
    fig.tight_layout()
    _save(fig, out, "domain_heatmap")


# ---------------------------------------------------------------------------
# Project charts: the four-domain models (talk_*). Same data and configs as the headline figures.
# ---------------------------------------------------------------------------
MEM_COLOR = "#5b6770"  # memory bars: a neutral slate, so green stays "our method's accuracy"


# Talk-chart order: the Qwen models together, by generation, then the other labs.
CORE_ORDER = ["Qwen3-30B", "Qwen3-235B", "Qwen4-35B", "MiniCPM5-15B", "LFM2.5-8B", "GPT-OSS-20B"]
CORE_GROUP = {"Qwen3-30B": "Qwen3", "Qwen3-235B": "Qwen3", "Qwen4-35B": "Qwen4"}


def _core_rows(roots: dict[str, Path]) -> list[dict]:
    rows = [r for r in _blended_rows(roots) if r["name"] in ALL4]
    return sorted(rows, key=lambda r: CORE_ORDER.index(r["name"]) if r["name"] in CORE_ORDER else len(CORE_ORDER))


def _grouped_x(rows: list[dict], gap: float = 0.4) -> np.ndarray:
    """x positions with an extra gap wherever the model generation changes (Qwen3 | Qwen4 | other labs)."""
    xs, x, prev = [], 0.0, None
    for r in rows:
        g = CORE_GROUP.get(r["name"], "other")
        if prev is not None:
            x += 1.0 + (gap if g != prev else 0.0)
        xs.append(x)
        prev = g
    return np.array(xs)


def plot_talk_retained_vs_memory(roots: dict[str, Path], out: Path) -> None:
    """Chart 1: for each four-domain model, our method's accuracy kept and memory used, both as % of the full model."""
    rows = _core_rows(roots)
    if not rows:
        return
    ret = [r["acc"][2] / r["acc"][0] * 100 for r in rows]
    mem = [r["gb"][2] / r["gb"][0] * 100 for r in rows]
    fig, ax = plt.subplots(figsize=(10.5, 5.6))
    y = np.arange(len(rows))[::-1]
    h = 0.36
    ax.barh(y + h / 2, ret, h, color=GREEN, label="Accuracy kept (average, % of full model; higher is better)", zorder=3)
    ax.barh(y - h / 2, mem, h, color=MEM_COLOR, label="Memory used (% of full model; lower is better)", zorder=3)
    for yy, r, a, m in zip(y, rows, ret, mem):
        ax.text(a - 1, yy + h / 2, f"{a:.1f}%", va="center", ha="right", fontsize=9.5, color="white", fontweight="bold", zorder=4)
        gb = r["gb"][2]
        ax.text(m + 1, yy - h / 2, f"{m:.1f}%  ({gb:.1f} of {r['gb'][0]:.0f} GB)" if r["gb"][0] >= 100
                else f"{m:.1f}%  ({gb:.1f} of {r['gb'][0]:.1f} GB)", va="center", ha="left", fontsize=9.5, color=DARK)
    ax.set_yticks(y)
    ax.set_yticklabels([r["name"] + ("\n(ships in 4-bit)" if r["arch"] in NATIVE_4BIT else "") for r in rows], fontsize=11)
    ax.set_xlim(0, 118)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax.axvline(100, color=GRAY, linestyle="--", linewidth=1.0, zorder=2)
    _soft_grid(ax)
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, fontsize=10)
    ax.set_title(f"Our method keeps {min(ret):.0f}-{max(ret):.0f}% of accuracy using {min(mem):.0f}-{max(mem):.0f}% of the memory",
                 fontsize=13, pad=34)
    fig.text(0.5, -0.01, "Average accuracy = equal-weight mean over math (AIME 2024/2025 + HMMT 2025), science (GPQA-Diamond), "
             "medicine (MedQA) and code (HumanEval + MBPP).\n" + Q235_BUDGET_NOTE.replace("; EASY-EP: 48 for every domain (the only budget run)", ""),
             ha="center", va="top", fontsize=8, color=GRAY)
    fig.tight_layout()
    _save(fig, out, "talk_retained_vs_memory")


def plot_talk_blended(roots: dict[str, Path], out: Path) -> None:
    """Chart 2: full model vs. official smaller release (where one exists) vs. EASY-EP vs. our method for each
    four-domain model: blended accuracy as % of the full model (top, labels = raw score) and size as % of the full
    model (bottom, labels = GB)."""
    rows = _core_rows(roots)
    if not rows:
        return
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15.0, 10.0))
    x = _grouped_x(rows)
    w = 0.21
    box = dict(facecolor="white", edgecolor="none", pad=0.6, alpha=0.9)
    seen = set()
    for i, r in enumerate(rows):
        ents = [(MAIN_SERIES[0][0], BLUE, r["acc"][0], r["gb"][0])]
        if r.get("official"):
            ents.append((OFFICIAL_LABEL, OFFICIAL_COLOR, r["official"]["acc"], r["official"]["gb"]))
        ents += [(MAIN_SERIES[1][0], ORANGE, r["acc"][1], r["gb"][1]), (MAIN_SERIES[2][0], GREEN, r["acc"][2], r["gb"][2])]
        for j, (lbl, c, acc, gb) in enumerate(ents):
            xx = x[i] + (j - (len(ents) - 1) / 2) * w
            leg = lbl if lbl not in seen else None
            seen.add(lbl)
            pa, pg = acc / r["acc"][0] * 100, gb / r["gb"][0] * 100
            ax1.bar(xx, pa, w * 0.94, color=c, label=leg, zorder=3)
            ax2.bar(xx, pg, w * 0.94, color=c, zorder=3)
            ax1.text(xx, pa + 1.5, f"{acc:.1f}", ha="center", va="bottom", fontsize=9.5, color=DARK, zorder=5, bbox=box)
            ax2.text(xx, pg + 1.5, (f"{gb:.0f}" if gb >= 100 else f"{gb:.1f}") + "\nGB", ha="center", va="bottom",
                     fontsize=9.2, linespacing=1.0, color=DARK, zorder=5, bbox=box)
    for ax in (ax1, ax2):
        ax.set_xticks(x)
        ax.set_xticklabels([r["name"] + ("\n(ships in 4-bit)" if r["arch"] in NATIVE_4BIT else "") for r in rows], fontsize=11.5)
        ax.set_ylim(0, 118 if ax is ax1 else 124)
        ax.set_yticks(range(0, 101, 20))
        ax.axhline(100, color=GRAY, linestyle="--", linewidth=1.0, zorder=2)
        _soft_grid(ax)
        ax.grid(axis="x", visible=False)
    ax1.set_ylabel("Average accuracy (% of full model)\n\u2191 higher is better")
    ax1.set_title("Average accuracy across math, science, medicine and code; labels = raw score", fontsize=12.5)
    ax2.set_ylabel("Model size (% of full model)\n\u2193 lower is better")
    ratios = [r["gb"][1] / r["gb"][2] for r in rows if r["arch"] not in NATIVE_4BIT]
    ax2.set_title(f"Size: our method is {min(ratios):.1f}-{max(ratios):.1f}x smaller than EASY-EP", fontsize=12.5)
    handles, labels = ax1.get_legend_handles_labels()
    order = [MAIN_SERIES[0][0], OFFICIAL_LABEL, MAIN_SERIES[1][0], MAIN_SERIES[2][0]]
    hl = sorted(zip(handles, labels), key=lambda t: order.index(t[1]))
    fig.legend([h for h, _ in hl], [l for _, l in hl], loc="upper center", ncol=4, bbox_to_anchor=(0.5, 0.955), fontsize=11)
    fig.suptitle("Full model vs. official smaller release vs. EASY-EP vs. our method", fontsize=15, y=0.995)
    n4 = "; ".join(f"{r['name']} ships with 4-bit experts, so our method is only {r['gb'][1] / r['gb'][2]:.1f}x smaller than EASY-EP there"
                   for r in rows if r["arch"] in NATIVE_4BIT)
    fig.text(0.5, 0.005, TALK_BENCH_NOTE + "\n" + OFFICIAL_NOTE + (" " + n4 + "." if n4 else ""),
             ha="center", va="bottom", fontsize=8.3, color=GRAY)
    fig.tight_layout(rect=(0, 0.085, 1, 0.93), h_pad=2.5)
    _save(fig, out, "talk_blended")


def _domain_pair(roots: dict[str, Path], name: str) -> dict | None:
    """Per-domain scores of our method and the model's official smaller release, plus blended, for one model."""
    spec = next((sp for n, _, sp in MAIN_SPECS if n == name), None)
    arch = next((a for n, a, _ in MAIN_SPECS if n == name), None)
    row = next((r for r in _blended_rows(roots) if r["name"] == name), None)
    if spec is None or arch not in OFFICIAL or row is None or not row.get("official"):
        return None
    o = OFFICIAL[arch]
    labels, ours, off, full = [], [], [], []
    for d, k, t, b in spec:
        labels.append(DOMAIN_SHORT[d].capitalize())
        ours.append(_mean_bench(roots[arch], _main_tag(2, d, k, t, arch), b))
        off.append(_mean_bench(roots[o.get("root", arch)], o["tag"], b))
        full.append(_mean_bench(roots[arch], "full", b))
    if None in ours + off:
        return None
    pair = {"labels": labels + ["Average"], "ours": ours + [row["acc"][2]], "off": off + [row["official"]["acc"]],
            "full": full + [row["acc"][0]], "ours_gb": row["gb"][2], "off_gb": row["official"]["gb"],
            "off_label": o["label"], "wins": sum(a > b for a, b in zip(ours, off)), "n": len(ours)}
    # When the smaller release is itself one of our models (Qwen3-30B for Qwen3-235B), add our method applied to it.
    small = next((r for r in _blended_rows(roots) if r["arch"] == o.get("root")), None)
    small_spec = next((sp for _, a, sp in MAIN_SPECS if a == o.get("root")), None)
    if small and small_spec and [d for d, *_ in small_spec] == [d for d, *_ in spec]:
        so = [_mean_bench(roots[small["arch"]], _main_tag(2, d, k, t, small["arch"]), b) for d, k, t, b in small_spec]
        if None not in so:
            pair.update(small_ours=so + [small["acc"][2]], small_gb=small["gb"][2], small_name=small["name"])
    return pair


def plot_talk_big_vs_small(roots: dict[str, Path], out: Path) -> None:
    """Chart 3: a big model compressed with our method vs. the same lab's smaller official release of about the same
    size, by domain: MiniCPM5-15B vs. the official dense MiniCPM5-2B, and Qwen3-235B vs. the full Qwen3-30B."""
    pairs = [(n, _domain_pair(roots, n)) for n in ("MiniCPM5-15B", "Qwen3-235B")]
    pairs = [(n, p) for n, p in pairs if p]
    if not pairs:
        return
    fig, axes = plt.subplots(len(pairs), 1, figsize=(11.0, 4.9 * len(pairs)), squeeze=False)
    for ax, (name, p) in zip(axes[:, 0], pairs):
        x = np.arange(len(p["labels"]))
        w = 0.38
        off_label = {"Official MiniCPM5-2B": "Official dense MiniCPM5-2B"}.get(p["off_label"], p["off_label"])
        ax.bar(x - w / 2, p["off"], w * 0.94, color=OFFICIAL_COLOR, zorder=3, label=f"{off_label} ({p['off_gb']:.1f} GB)")
        ax.bar(x + w / 2, p["ours"], w * 0.94, color=GREEN, zorder=3, label=f"{name}, our method ({p['ours_gb']:.1f} GB)")
        ax.scatter(x + w / 2, p["full"], marker="_", s=420, color=BLUE, linewidths=2.2, zorder=4, label=f"Full {name} (reference)")
        small = p.get("small_ours")
        if small:  # our method on the smaller release: a diamond on its bar, value just below
            ax.scatter(x - w / 2, small, marker="D", s=70, facecolor="white", edgecolor=GREEN, linewidths=1.8, zorder=6,
                       label=f"{p['small_name']}, our method ({p['small_gb']:.1f} GB)")
            for xx, v in zip(x, small):
                ax.text(xx - w / 2, v - 2.6, f"{v:.1f}", ha="center", va="top", fontsize=8.5, color="white",
                        fontweight="bold", zorder=6)
        for xx, a, b in zip(x, p["off"], p["ours"]):
            # with a diamond on the purple bar, its own value moves to the bar's base
            ax.text(xx - w / 2, 1.5 if small else a - 1.5, f"{a:.1f}", ha="center", va="bottom" if small else "top",
                    fontsize=9, color="white", fontweight="bold", zorder=5)
            ax.text(xx + w / 2, b - 1.5, f"{b:.1f}", ha="center", va="top", fontsize=9, color="white", fontweight="bold", zorder=5)
        ax.axvline(len(p["labels"]) - 1.5, color="#bbbbbb", linewidth=1.0, zorder=1)
        ax.set_xticks(x)
        ax.set_xticklabels(p["labels"], fontsize=11)
        ax.set_ylim(0, 108)
        ax.set_ylabel("Accuracy (%)\n\u2191 higher is better")
        _soft_grid(ax)
        ax.grid(axis="x", visible=False)
        hs, ls = ax.get_legend_handles_labels()
        # bars first, then the full-model tick, then the diamond (if any)
        def _rank(lbl: str) -> int:
            return 2 if small and lbl.startswith(p["small_name"] + ",") else 1 if lbl.startswith("Full ") else 0
        order = sorted(range(len(ls)), key=lambda i: (_rank(ls[i]), i))
        hs, ls = [hs[i] for i in order], [ls[i] for i in order]
        ax.legend(hs, ls, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=len(ls), frameon=False,
                  fontsize=9.5 if len(ls) <= 3 else 8.8)
        d = round(p["ours"][-1], 1) - round(p["off"][-1], 1)  # match the bar labels
        ratio = p["off_gb"] / p["ours_gb"]
        if ratio < 1.25:  # about the same size: the domain count is the headline
            same = {"MiniCPM5-15B": "dense MiniCPM5-2B", "Qwen3-235B": "official Qwen3-30B"}.get(name, "the official release")
            ttl = (f"{name}, our method ({p['ours_gb']:.1f} GB) vs. {same} ({p['off_gb']:.1f} GB): "
                   f"wins {p['wins']} of {p['n']} domains, {d:+.1f} average")
        else:
            ttl = (f"{name}: our method is {ratio:.1f}x smaller than the official FP8,\n"
                   f"{abs(d):.1f} points {'lower' if d < 0 else 'higher'} on average (wins {p['wins']} of {p['n']} domains)")
        ax.set_title(ttl, fontsize=12, pad=26)
    fig.suptitle("A big model compressed with our method vs. a smaller official release of the same size", fontsize=13.5, y=1.01)
    fig.text(0.5, -0.01, "Math: AIME 2024/2025 + HMMT 2025; science: GPQA-Diamond; medicine: MedQA; code: HumanEval + MBPP. "
             "Average = equal-weight mean of the four.\n" + Q235_BUDGET_NOTE.replace("; EASY-EP: 48 for every domain (the only budget run)", "")
             + "\nQwen3-30B, our method (diamonds): 64 of 128 experts for every domain.",
             ha="center", va="top", fontsize=8, color=GRAY)
    fig.tight_layout()
    _save(fig, out, "talk_big_vs_small")


# Out-of-domain code: math specialists (16-bit EASY-EP, and our 3-bit + heal) scored on HumanEval + MBPP, next to our
# code specialist. Only these three models have math specialists scored on code. The 16-bit math run with code evals is
# 64 of 128 experts on Qwen3-30B but 32 of 64 on Moonlight and DeepSeek-V2-Lite (their 48-of-64 16-bit run has none).
OOD_CODE_SPECS = [
    ("Qwen3-30B", "q30b", "0 shared experts", ["math_easyep_k64", "math_easyep_k64_g3-math-160k_heal-router-200",
                                               "code_easyep_k64_g3-code-160k_heal-router-200"]),
    ("Moonlight-16B", "moonlight", "2 shared experts", ["math_easyep_k32", "math_easyep_k48_g3-math-160k_heal-router-200",
                                                        "code_easyep_k48_g3-code-160k_heal-router-200"]),
    ("DeepSeek-V2-Lite", "dsv2lite", "2 shared experts", ["math_easyep_k32", "math_easyep_k48_g3-math-160k_heal-router-200",
                                                          "code_easyep_k48_g3-code-160k_heal-router-200"]),
]
OOD_BUDGET = {"q30b": "EASY-EP and ours: 64/128", "moonlight": "EASY-EP 32/64, ours 48/64",
              "dsv2lite": "EASY-EP 32/64, ours 48/64"}


def plot_talk_ood_code(roots: dict[str, Path], out: Path) -> None:
    """Out-of-domain code, in the main_comparison layout: a math specialist (EASY-EP, and our method) scored on code,
    next to our in-domain code specialist and the full model; code accuracy (top) and size (bottom), as % of full."""
    code = ["humaneval", "mbpp"]
    series = [("Full model", BLUE, None), ("EASY-EP, math specialist", ORANGE, None),
              ("Our method, math specialist", GREEN, None), ("Our method, code specialist (in domain)", GREEN, "///")]
    rows = []
    for name, arch, shared, tags in OOD_CODE_SPECS:
        tags = ["full"] + tags
        acc = [_mean_bench(roots[arch], t, code) for t in tags]
        if None in acc:
            print(f"[viz_cross] talk_ood_code: skipping {arch} (missing summaries)")
            continue
        rows.append({"name": name, "arch": arch, "shared": shared, "acc": acc,
                     "gb": [_tag_gb(roots[arch], t, arch) for t in tags]})
    if not rows:
        return
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11.0, 9.6))
    x = np.arange(len(rows))
    w, vfs = 0.2, 9.5
    for i, r in enumerate(rows):
        for j, (lbl, c, hatch) in enumerate(series):
            xx = x[i] + (j - 1.5) * w
            leg = lbl if i == 0 else None
            for ax, v, ref in ((ax1, r["acc"][j], r["acc"][0]), (ax2, r["gb"][j], r["gb"][0])):
                ax.bar(xx, v / ref * 100, w, color=c, hatch=hatch, edgecolor="white" if hatch else None,
                       linewidth=0, label=leg, zorder=3)
            ax1.text(xx, r["acc"][j] / r["acc"][0] * 100 + 1.2, f"{r['acc'][j]:.1f}", ha="center", va="bottom",
                     fontsize=vfs, color=DARK)
            ax2.text(xx, r["gb"][j] / r["gb"][0] * 100 + 1.2, f"{r['gb'][j]:.1f}", ha="center", va="bottom",
                     fontsize=vfs, color=DARK)
    for ax in (ax1, ax2):
        ax.set_xticks(x)
        ax.set_xticklabels([f"{r['name']}\n{r['shared']}\n{OOD_BUDGET[r['arch']]}" for r in rows], fontsize=11)
        ax.set_ylim(0, 118)
        ax.axhline(100, color=GRAY, linestyle="--", linewidth=1.0, zorder=2)
        _soft_grid(ax)
    q = rows[0]
    ax1.set_ylabel("Code accuracy (% of full model)")
    ax1.set_title(f"Code accuracy of a math specialist; {q['name']} keeps {q['acc'][1] / q['acc'][0] * 100:.0f}%, "
                  "models with shared experts keep more; labels = raw score")
    ax2.set_ylabel("Model size (% of full model)")
    ax2.set_title("Size: the math and code specialists of our method are the same size; labels = GB")
    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 0.965), fontsize=10)
    fig.suptitle("Out of domain: math specialists scored on code, full model vs. EASY-EP vs. our method", fontsize=14,
                 y=0.995)
    fig.text(0.5, 0.005, "Code = mean of HumanEval and MBPP pass@1. Math specialist = experts kept for math, run on code "
             "(out of domain); code specialist = our method's in-domain result, for reference.\nEASY-EP is 16-bit; our "
             "method is 3-bit + router-fix heal. Moonlight and DeepSeek-V2-Lite have no code scores for 16-bit EASY-EP at "
             "48 of 64 experts, so their EASY-EP bar keeps 32 of 64.\nOnly these three models have a math specialist "
             "scored on code.", ha="center", va="bottom", fontsize=8.5, color=GRAY)
    fig.tight_layout(rect=(0, 0.07, 1, 0.94), h_pad=2.5)
    _save(fig, out, "talk_ood_code")


def plot_q235_expert_budget(roots: dict[str, Path], out: Path) -> None:
    """Why Qwen3-235B science and code keep 64 experts. Left: accuracy (% of full) vs. experts kept, for our method on
    235B science and code, with the Qwen3-30B 16-bit pruning sweep on science for reference. Right: 235B blended
    accuracy and size for every variant, uniform 48 experts vs. the per-domain budget used in the headline figures."""
    r235, r30 = roots["q235b"], roots["q30b"]
    gq, cd = ["gpqa_diamond"], ["humaneval", "mbpp"]
    f_sci, f_code = _mean_bench(r235, "full", gq), _mean_bench(r235, "full", cd)
    if None in (f_sci, f_code):
        return
    ours = lambda d, k: f"{d}_easyep_k{k}_g3-{d}-160k_heal-router-200"
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14.0, 5.6), gridspec_kw={"width_ratios": [1.15, 1]})

    # left: accuracy vs. experts kept
    a1.axvspan(60, 68, color=GREEN, alpha=0.08, zorder=0)
    a1.text(64, 42, "used in the\nheadline figures", ha="center", va="center", fontsize=8.5, color="#2e7d32")
    a1.axhline(100, color=GRAY, linestyle="--", linewidth=1.0, zorder=1)
    f30 = _mean_bench(r30, "full", gq)
    pts30 = [(k, _mean_bench(r30, f"science_easyep_k{k}", gq)) for k in (32, 48, 64, 80, 96)] + [(128, f30)]
    pts30 = [(k, v / f30 * 100) for k, v in pts30 if v is not None and f30]
    if pts30:
        a1.plot(*zip(*pts30), color="#9a9a9a", linestyle=":", marker="o", ms=5, lw=1.5, zorder=2,
                label="Qwen3-30B science, pruning only (16-bit)")
    series = [("science", gq, f_sci, "o", "-", "Qwen3-235B science, our method"),
              ("code", cd, f_code, "s", "--", "Qwen3-235B code, our method")]
    for d, b, f, mk, ls, lbl in series:
        pts = [(k, _mean_bench(r235, ours(d, k), b), k) for k in (48, 64, 80, 96)]
        pts = [(k, v, _tag_gb(r235, ours(d, k), "q235b")) for k, v, _ in pts if v is not None]
        if not pts:
            continue
        a1.plot([k for k, *_ in pts], [v / f * 100 for _, v, _ in pts], color=GREEN, marker=mk, linestyle=ls, ms=7,
                lw=2.0, zorder=4, label=lbl)
        for k, v, gb in pts:
            # (dx, dy, ha, va) in points; the 48-expert points sit close together, so they get their own spots
            pos = {("science", 48): (0, -11, "center", "top"), ("code", 48): (-10, 0, "right", "center"),
                   ("code", 64): (0, -11, "center", "top")}.get((d, k), (0, 12, "center", "bottom"))
            a1.annotate(f"{v:.1f}\n{gb:.1f} GB", xy=(k, v / f * 100), xytext=pos[:2], textcoords="offset points",
                        ha=pos[2], va=pos[3], fontsize=8, color=DARK)
        e = _mean_bench(r235, f"{d}_easyep_k48", b)
        if e is not None:
            a1.scatter([48], [e / f * 100], s=60, marker=mk, color=ORANGE, edgecolor="white", zorder=5,
                       label="Qwen3-235B, EASY-EP (48 experts, 16-bit)" if d == "science" else None)
            a1.annotate(f"EASY-EP {d}: {e:.1f}", xy=(48, e / f * 100), xytext=(-4, 9) if d == "code" else (8, 0),
                        textcoords="offset points", ha="right" if d == "code" else "left",
                        va="bottom" if d == "code" else "center", fontsize=8, color=ORANGE)
    a1.set_xticks([32, 48, 64, 80, 96, 128])
    a1.set_xlim(26, 132)
    a1.set_ylim(0, 112)
    a1.set_xlabel("Experts kept (of 128)")
    a1.set_ylabel("Accuracy (% of the full model)\n\u2191 higher is better")
    a1.set_title("Science and code need 64 of 128 experts; 48 is past the cliff", fontsize=11)
    a1.legend(loc="lower right", fontsize=8.3, frameon=False)
    _soft_grid(a1)

    # right: 235B blended variants
    spec = next(sp for _, a, sp in MAIN_SPECS if a == "q235b")
    def blend(tag_fn):
        vals = [_mean_bench(r235, tag_fn(d, k), b) for d, k, _, b in spec]
        gbs = [_tag_gb(r235, tag_fn(d, k), "q235b") for d, k, _, _ in spec]
        return (None, None) if None in vals else (float(np.mean(vals)), max(gbs))
    o = OFFICIAL["q235b"]
    osc = [_mean_bench(roots[o["root"]], o["tag"], b) for *_, b in spec]
    rows = [("Full Qwen3-235B", BLUE, *blend(lambda d, k: "full")),
            (o["label"], OFFICIAL_COLOR, None if None in osc else float(np.mean(osc)), o["gb"]),
            ("EASY-EP, 48 experts", ORANGE, *blend(lambda d, k: f"{d}_easyep_k48")),
            ("Our method, 48 experts", "#a9cf9a", *blend(lambda d, k: ours(d, 48))),
            ("Our method, science & code at 64\n(headline)", GREEN, *blend(lambda d, k: ours(d, k)))]
    rows = [r for r in rows if r[2] is not None]
    y = np.arange(len(rows))[::-1]
    a2.barh(y, [r[2] for r in rows], color=[r[1] for r in rows], height=0.62, zorder=3)
    for yy, (lbl, c, acc, gb) in zip(y, rows):
        a2.text(acc + 0.8, yy, f"{acc:.1f}  \u00b7  {gb:.0f} GB" if gb >= 100 else f"{acc:.1f}  \u00b7  {gb:.1f} GB",
                va="center", ha="left", fontsize=9.5, color=DARK)
    a2.set_yticks(y)
    a2.set_yticklabels([r[0] for r in rows], fontsize=9.5)
    a2.set_xlim(0, 100)
    a2.set_xlabel("Average accuracy (math, science, medicine, code)\nhigher is better \u2192")
    a2.set_title("Qwen3-235B: every variant, average accuracy and size", fontsize=11)
    _soft_grid(a2)
    a2.grid(axis="y", visible=False)
    fig.suptitle("Qwen3-235B: choosing the expert budget per domain", fontsize=13.5)
    fig.text(0.5, -0.01, "Our method = domain pruning + 3-bit GPTQ calibrated on the domain + router fix. Science: GPQA-Diamond; "
             "code: HumanEval + MBPP. Size of an averaged variant = its largest domain specialist.\nThe Qwen3-30B line is "
             "16-bit pruning only (its 48-expert run has no GPQA score). EASY-EP science and medicine are also hurt by "
             "answers missing the backslash in boxed{X}.", ha="center", va="top", fontsize=8, color=GRAY)
    fig.tight_layout()
    _save(fig, out, "q235_expert_budget")


def plot_new_model_sweeps(roots: dict[str, Path], out: Path) -> None:
    """Accuracy vs. memory for every config run on MiniCPM5, LFM2.5 and Qwen4 (more pruning, 3- vs. 4-bit)."""
    mc, lf, q4 = roots.get("minicpm5"), roots.get("lfm25"), roots.get("qwen4")
    q4math = [DOM4[0]]
    panels = []
    if mc is not None:
        pts = [("Full model", "full", None, BLUE, "o"),
               ("Official 2B", "minicpm5_2b", MINICPM5_2B_GB, OFFICIAL_COLOR, "D", (8, 0, "left")),
               ("EASY-EP k80", "{dom}_easyep_k80", None, ORANGE, "o"),
               ("Ours k80, 3-bit", "{dom}_easyep_k80_g3_heal", None, GREEN, "o"),
               ("Ours k64, 3-bit", "{dom}_easyep_k64_g3_heal", None, GREEN, "o", (8, -14, "left"))]
        panels.append(("MiniCPM5-15B (average, 4 domains)", mc, "minicpm5", DOM4, pts))
    if lf is not None:
        pts = [("Full model", "full", None, BLUE, "o"),
               ("EASY-EP k24", "{dom}_easyep_k24", None, ORANGE, "o"),
               ("EASY-EP k16", "{dom}_easyep_k16", None, ORANGE, "o")]
        pts += [(f"Ours k{k}, {b}-bit", f"{{dom}}_easyep_k{k}_g{b}_heal", None, GREEN, "o")
                for k in (24, 16) for b in (4, 3)]
        panels.append(("LFM2.5-8B (average, 4 domains)", lf, "lfm25", DOM4, pts))
    if q4 is not None:
        full_gb = _tag_gb(q4, "full", "qwen4")
        pts = [("Full model", "full", None, BLUE, "o"),
               ("Official FP8", "full_fp8", QWEN4_FP8_DISK_FRAC * full_gb, OFFICIAL_COLOR, "D", (4, 12, "left")),
               ("EASY-EP k128", "math_easyep_k128", None, ORANGE, "o", (4, -22, "left")),
               ("Ours k128, 3-bit", "math_easyep_k128_g3-math-160k", None, GREEN, "o", (-4, 7, "left")),
               ("Ours k128, 3-bit + router fix", "math_easyep_k128_g3-math-160k_heal-router-200", None, GREEN, "s",
                (7, -12, "left")),
               ("Ours k96, 3-bit + router fix", "math_easyep_k96_g3-math-160k_heal-router-200", None, GREEN, "s",
                (-7, -4, "right")),
               ("Ours k64, 3-bit + router fix", "math_easyep_k64_g3-math-160k_heal-router-200", None, GREEN, "s")]
        panels.append(("Qwen4-35B (math)", q4, "qwen4", q4math, pts))
    if not panels:
        return
    fig, axes = plt.subplots(1, len(panels), figsize=(5.2 * len(panels), 4.6))
    axes = np.atleast_1d(axes)
    for ax, (title, root, arch, doms, pts) in zip(axes, panels):
        rows = []
        for lbl, fmt, gb, c, mk, *off in pts:
            acc = _blend4(root, fmt, doms)
            if acc is None:
                print(f"[viz_cross] new_model_sweeps: {arch} {lbl} missing, skipped")
                continue
            if gb is None:
                gb = _tag_gb(root, fmt.format(dom=doms[0][1]), arch)
            rows.append((lbl, gb, acc, c, mk, off[0] if off else (5, 3, "left")))
        ours = sorted([r for r in rows if r[3] == GREEN and r[4] == "o"], key=lambda r: r[1])
        if len(ours) > 1:
            ax.plot([r[1] for r in ours], [r[2] for r in ours], color=GREEN, alpha=0.5, lw=1.2, zorder=2)
        for lbl, gb, acc, c, mk, (dx, dy, ha) in rows:
            ax.scatter(gb, acc, s=70, color=c, marker=mk, edgecolor="white", linewidth=1.0, zorder=3)
            ax.annotate(f"{lbl}\n{acc:.1f}%, {gb:.1f} GB", (gb, acc), xytext=(dx, dy), textcoords="offset points",
                        ha=ha, fontsize=7.2, color=DARK)
        ax.set_xscale("log")
        from matplotlib.ticker import FixedLocator, NullFormatter, NullLocator
        ax.xaxis.set_major_locator(FixedLocator([3, 5, 10, 20, 40, 70, 100]))
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_xlabel("Model size (GB, log scale)")
        ax.set_title(title, fontsize=11)
        _soft_grid(ax)
        lo = min(r[2] for r in rows)
        hi = max(r[2] for r in rows)
        ax.set_ylim(lo - 4, hi + 4)
        xs = [r[1] for r in rows]
        ax.set_xlim(min(xs) * (0.42 if arch == "qwen4" else 0.7), max(xs) * 2.2)
    axes[0].set_ylabel("Accuracy (%)")
    fig.suptitle("Every configuration we ran on the newest models: accuracy vs. memory", fontsize=13)
    fig.text(0.5, -0.01, "Green circles = our method (connected): 3- or 4-bit domain GPTQ + router fix, except Qwen4, whose "
             "math recipe skips the router fix. Green squares = Qwen4 with the router fix.\n Average = equal weight over math, science, medicine "
             "and code.", ha="center", va="top", fontsize=7.8, color=GRAY)
    fig.tight_layout()
    _save(fig, out, "new_model_sweeps")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval30", default="runs/eval")
    ap.add_argument("--eval235", default="runs/q235/eval")
    ap.add_argument("--eval-olmoe", default="runs/olmoe/eval")
    ap.add_argument("--eval-moonlight", default="runs/moonlight/eval")
    ap.add_argument("--eval-dsv2lite", default="runs/dsv2lite/eval")
    ap.add_argument("--eval-mixtral", default="runs/mixtral/eval")
    ap.add_argument("--eval-qwen4", default="runs/qwen4")
    ap.add_argument("--eval-minicpm5", default="runs/minicpm5")
    ap.add_argument("--eval-lfm25", default="runs/lfm25")
    ap.add_argument("--eval-gptoss20b", default="runs/gptoss20b")
    ap.add_argument("--out", default="figs")
    args = ap.parse_args()

    roots = {
        "q30b": Path(args.eval30),
        "q235b": Path(args.eval235),
        "olmoe": Path(args.eval_olmoe),
        "moonlight": Path(args.eval_moonlight),
        "dsv2lite": Path(args.eval_dsv2lite),
        "mixtral": Path(args.eval_mixtral),
        "qwen4": Path(args.eval_qwen4),
        "minicpm5": Path(args.eval_minicpm5),
        "lfm25": Path(args.eval_lfm25),
        "gptoss20b": Path(args.eval_gptoss20b),
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    plot_olmoe_2d(roots["olmoe"], out)
    plot_scaling_and_law(roots, out)
    plot_frontier_6models(roots, out)
    plot_scale_qat_breakthrough(roots, out)
    plot_ood_coding_cliff(roots, out)
    plot_router_arch_ab(roots, out)
    plot_small_models_summary(roots, out)
    plot_main_comparison(roots, out)
    plot_main_tradeoff(roots, out)
    plot_main_comparison(roots, out, talk=True)
    plot_main_tradeoff(roots, out, talk=True)
    plot_main_comparison(roots, out, appendix=True)
    plot_qwen4_official(roots, out)
    plot_minicpm5_vs_2b(roots, out)
    plot_domain_heatmap(roots, out)
    plot_new_model_sweeps(roots, out)
    plot_q235_expert_budget(roots, out)
    plot_talk_retained_vs_memory(roots, out)
    plot_talk_blended(roots, out)
    plot_talk_big_vs_small(roots, out)
    plot_talk_ood_code(roots, out)


if __name__ == "__main__":
    main()
