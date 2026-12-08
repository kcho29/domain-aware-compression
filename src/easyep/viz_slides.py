"""Clean, default-matplotlib.pyplot figures for the progress update (single multi-page PDF + PNGs).

    .venv/bin/python -m easyep.viz_slides --out figs/slides
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .viz import DOMAIN_BENCHES, load_results

# Reset any rcParams modified when importing easyep.viz so plots use authentic default pyplot style.
plt.rcdefaults()


def _mean(df: pd.DataFrame, tag: str, benches: list[str]) -> float | None:
    d = df[(df.tag == tag) & (df.bench.isin(benches))]
    if set(d.bench) >= set(benches):
        return float(d["pass@1"].mean())
    return None


def _save(fig, out: Path, name: str, pdf: PdfPages):
    out.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out / f"{name}.png", dpi=200)
    pdf.savefig(fig)
    plt.close(fig)
    print(f"[viz_slides] wrote {name}")


# ------------------------------------------------------------------------------ Page 1: Pruning 50% across domains

def page1_pruning_50pct(df: pd.DataFrame, out: Path, pdf: PdfPages):
    groups = [
        ("Math", "math", DOMAIN_BENCHES["math"]),
        ("Science", "science", ["gpqa_diamond"]),
        ("Medical", "medical", ["medqa_test"]),
    ]
    series = [
        ("Full Model", None),
        ("EASY-EP", "easyep"),
        ("Gating", "gating"),
        ("Frequency", "frequency"),
        ("Random", "random"),
    ]

    x = np.arange(len(groups))
    width = 0.16
    fig, ax = plt.subplots(figsize=(8.0, 4.8))

    for i, (label, method) in enumerate(series):
        vals = []
        for _, dom, benches in groups:
            tag = "full" if method is None else f"{dom}_{method}_k64"
            vals.append(_mean(df, tag, benches) or 0.0)
        offset = (i - (len(series) - 1) / 2) * width
        bars = ax.bar(x + offset, vals, width, label=label)
        ax.bar_label(bars, fmt="%.1f", padding=2, fontsize=8)

    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Qwen3-30B-A3B: accuracy after pruning 50% of experts")
    ax.set_xticks(x, [g[0] for g in groups])
    ax.set_ylim(0, 102)
    ax.legend()
    _save(fig, out, "slide1_pruning_50pct", pdf)


# ------------------------------------------------------------------------------ Page 2: Before vs after router fine-tuning

def page2_router_healing(dfq: pd.DataFrame, out: Path, pdf: PdfPages):
    math_b = DOMAIN_BENCHES["math"]
    full_acc = _mean(dfq, "full", math_b)
    configs = [
        ("EASY-EP\n(64 exp)", "math_easyep_k64", "math_easyep_k64_heal-router-200"),
        ("Gating\n(64 exp)", "math_gating_k64", "math_gating_k64_heal-router-200"),
        ("Frequency\n(64 exp)", "math_frequency_k64", "math_frequency_k64_heal-router-200"),
        ("Random\n(64 exp)", "math_random_k64", "math_random_k64_heal-router-200"),
        ("EASY-EP\n(48 exp)", "math_easyep_k48", "math_easyep_k48_heal-router-200"),
        ("EASY-EP\n(32 exp)", "math_easyep_k32", "math_easyep_k32_heal-router-200"),
    ]

    before = [_mean(dfq, b, math_b) for _, b, _ in configs]
    after = [_mean(dfq, a, math_b) for _, _, a in configs]

    x = np.arange(len(configs))
    width = 0.36
    fig, ax = plt.subplots(figsize=(8.4, 4.8))

    b1 = ax.bar(x - width / 2, before, width, label="Before Router Fine-Tuning")
    b2 = ax.bar(x + width / 2, after, width, label="After Router Fine-Tuning")
    ax.bar_label(b1, fmt="%.1f", padding=2, fontsize=8.5)
    ax.bar_label(b2, fmt="%.1f", padding=2, fontsize=8.5)

    ax.axhline(full_acc, color="black", linestyle="--", linewidth=1.0, label=f"Full Model ({full_acc:.1f}%)")
    ax.set_ylabel("Math Accuracy (%)")
    ax.set_title("Qwen3-30B-A3B: math accuracy before and after router fine-tuning")
    ax.set_xticks(x, [c[0] for c in configs])
    ax.set_ylim(0, 90)
    ax.legend(loc="upper right")
    _save(fig, out, "slide2_router_healing", pdf)


# ------------------------------------------------------------------------------ Page 3: Direct head-to-head: Our Method vs original EASY-EP

def page3_ours_vs_easyep_fullprec(dfq: pd.DataFrame, out: Path, pdf: PdfPages):
    math_b = DOMAIN_BENCHES["math"]
    groups = [
        "Math\n(64 experts)",
        "Math\n(48 experts)",
        "Science\n(64 experts)",
        "Medical\n(64 experts)",
    ]
    full_vals = [
        _mean(dfq, "full", math_b),
        _mean(dfq, "full", math_b),
        _mean(dfq, "full", ["gpqa_diamond"]),
        _mean(dfq, "full", ["medqa_test"]),
    ]
    easyep_vals = [
        _mean(dfq, "math_easyep_k64", math_b),
        _mean(dfq, "math_easyep_k48", math_b),
        _mean(dfq, "science_easyep_k64", ["gpqa_diamond"]),
        _mean(dfq, "medical_easyep_k64", ["medqa_test"]),
    ]
    ours_vals = [
        _mean(dfq, "math_easyep_k64_g3-math-160k_heal-router-200", math_b),
        _mean(dfq, "math_easyep_k48_g3-math-160k_heal-router-200", math_b),
        _mean(dfq, "science_easyep_k64_g3-science-160k_heal-router-200", ["gpqa_diamond"]),
        _mean(dfq, "medical_easyep_k64_g3-medical-160k_heal-router-200", ["medqa_test"]),
    ]

    x = np.arange(len(groups))
    width = 0.25
    fig, ax = plt.subplots(figsize=(8.4, 4.8))

    b1 = ax.bar(x - width, full_vals, width, label="Full model")
    b2 = ax.bar(x, easyep_vals, width, label="EASY-EP")
    b3 = ax.bar(x + width, ours_vals, width, label="Our method")
    ax.bar_label(b1, fmt="%.1f", padding=2, fontsize=8.5)
    ax.bar_label(b2, fmt="%.1f", padding=2, fontsize=8.5)
    ax.bar_label(b3, fmt="%.1f", padding=2, fontsize=8.5)

    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Qwen3-30B-A3B: our method vs. EASY-EP, higher or matched accuracy at ~3.5x less memory\n(61.1 / 24.8–32.1 / 7.4–8.8 GB)")
    ax.set_xticks(x, groups)
    ax.set_ylim(0, 108)
    ax.legend(loc="upper left")
    _save(fig, out, "slide3_ours_vs_easyep", pdf)


# ------------------------------------------------------------------------------ Page 4: Matched 8.8 GB across 5 benchmarks: EASY-EP + 3-Bit vs Our Method

def page4_matched_8gb_5benches(dfq: pd.DataFrame, out: Path, pdf: PdfPages):
    math_b = DOMAIN_BENCHES["math"]
    groups = ["Math\n(AIME/HMMT)", "MATH-500", "GSM8K", "Science\n(GPQA)", "Medical\n(MedQA)"]
    easyep_q3 = [
        _mean(dfq, "math_easyep_k64_q3", math_b),
        _mean(dfq, "math_easyep_k64_q3", ["math500"]),
        _mean(dfq, "math_easyep_k64_q3", ["gsm8k"]),
        _mean(dfq, "science_easyep_k64_q3", ["gpqa_diamond"]),
        _mean(dfq, "medical_easyep_k64_q3", ["medqa_test"]),
    ]
    ours = [
        _mean(dfq, "math_easyep_k64_g3-math-160k_heal-router-200", math_b),
        _mean(dfq, "math_easyep_k64_g3-math-160k_heal-router-200", ["math500"]),
        _mean(dfq, "math_easyep_k64_g3-math-160k_heal-router-200", ["gsm8k"]),
        _mean(dfq, "science_easyep_k64_g3-science-160k_heal-router-200", ["gpqa_diamond"]),
        _mean(dfq, "medical_easyep_k64_g3-medical-160k_heal-router-200", ["medqa_test"]),
    ]
    full_vals = [
        _mean(dfq, "full", math_b),
        _mean(dfq, "full", ["math500"]),
        _mean(dfq, "full", ["gsm8k"]),
        _mean(dfq, "full", ["gpqa_diamond"]),
        _mean(dfq, "full", ["medqa_test"]),
    ]

    x = np.arange(len(groups))
    width = 0.25
    fig, ax = plt.subplots(figsize=(8.6, 4.8))

    b1 = ax.bar(x - width, full_vals, width, label="Full model, 61.1 GB")
    b2 = ax.bar(x, easyep_q3, width, label="EASY-EP + standard 3-bit, 8.8 GB")
    b3 = ax.bar(x + width, ours, width, label="Our method, 8.8 GB")
    ax.bar_label(b1, fmt="%.1f", padding=2, fontsize=8.3)
    ax.bar_label(b2, fmt="%.1f", padding=2, fontsize=8.3)
    ax.bar_label(b3, fmt="%.1f", padding=2, fontsize=8.3)

    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Qwen3-30B-A3B at matched memory (8.8 GB): EASY-EP + 3-bit vs. our method")
    ax.set_xticks(x, groups)
    ax.set_ylim(45, 114)
    ax.legend(loc="upper left")
    _save(fig, out, "slide4_matched_8gb_vs_easyep", pdf)


# ------------------------------------------------------------------------------ Page 5: Component breakdown at 8.8 GB (2x2 synergy)

def page5_combined_synergy(dfq: pd.DataFrame, out: Path, pdf: PdfPages):
    math_b = DOMAIN_BENCHES["math"]
    groups = ["Math (AIME/HMMT)", "Science (GPQA)"]
    series = [
        ("EASY-EP + Standard 3-Bit", [
            _mean(dfq, "math_easyep_k64_q3", math_b),
            _mean(dfq, "science_easyep_k64_q3", ["gpqa_diamond"]),
        ]),
        ("EASY-EP + Domain GPTQ", [
            _mean(dfq, "math_easyep_k64_g3-math-160k", math_b),
            _mean(dfq, "science_easyep_k64_g3-science-160k", ["gpqa_diamond"]),
        ]),
        ("EASY-EP + Standard 3-Bit + Router", [
            _mean(dfq, "math_easyep_k64_q3_heal-router-200", math_b),
            _mean(dfq, "science_easyep_k64_q3_heal-router-200", ["gpqa_diamond"]),
        ]),
        ("Our method", [
            _mean(dfq, "math_easyep_k64_g3-math-160k_heal-router-200", math_b),
            _mean(dfq, "science_easyep_k64_g3-science-160k_heal-router-200", ["gpqa_diamond"]),
        ]),
    ]

    x = np.arange(len(groups))
    width = 0.19
    fig, ax = plt.subplots(figsize=(8.2, 4.8))

    for i, (label, vals) in enumerate(series):
        offset = (i - (len(series) - 1) / 2) * width
        bars = ax.bar(x + offset, vals, width, label=label)
        ax.bar_label(bars, fmt="%.1f", padding=2, fontsize=9)

    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Qwen3-30B-A3B ablation at 8.8 GB: why both domain GPTQ and router fine-tuning matter")
    ax.set_xticks(x, groups)
    ax.set_ylim(54, 69)
    ax.legend(loc="upper right", fontsize=8.5)
    _save(fig, out, "slide5_ablation_8gb", pdf)


# ------------------------------------------------------------------------------ Page 6: Low-memory comparison (~9-11 GB) vs 2-bit quant only

def page6_low_memory_comparison(dfq: pd.DataFrame, out: Path, pdf: PdfPages):
    groups = ["Math (AIME 2024)", "Science (GPQA)", "Medical (MedQA)"]
    series = [
        ("Full model, 61.1 GB", [
            _mean(dfq, "full", ["aime24"]),
            _mean(dfq, "full", ["gpqa_diamond"]),
            _mean(dfq, "full", ["medqa_test"]),
        ]),
        ("2-bit quantization only, 10.8 GB", [
            _mean(dfq, "full_q2", ["aime24"]),
            _mean(dfq, "full_g2-science-160k", ["gpqa_diamond"]),
            _mean(dfq, "full_g2-medical-57k", ["medqa_test"]),
        ]),
        ("EASY-EP + standard 3-bit, 8.8 GB", [
            _mean(dfq, "math_easyep_k64_q3", ["aime24"]),
            _mean(dfq, "science_easyep_k64_q3", ["gpqa_diamond"]),
            _mean(dfq, "medical_easyep_k64_q3", ["medqa_test"]),
        ]),
        ("Our method, 8.8 GB", [
            _mean(dfq, "math_easyep_k64_g3-math-160k_heal-router-200", ["aime24"]),
            _mean(dfq, "science_easyep_k64_g3-science-160k_heal-router-200", ["gpqa_diamond"]),
            _mean(dfq, "medical_easyep_k64_g3-medical-160k_heal-router-200", ["medqa_test"]),
        ]),
    ]

    x = np.arange(len(groups))
    width = 0.20
    fig, ax = plt.subplots(figsize=(8.4, 4.8))

    for i, (label, vals) in enumerate(series):
        offset = (i - (len(series) - 1) / 2) * width
        bars = ax.bar(x + offset, vals, width, label=label)
        ax.bar_label(bars, fmt="%.1f", padding=2, fontsize=8.5)

    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Qwen3-30B-A3B at ~9–11 GB: quantization only vs. EASY-EP vs. our method")
    ax.set_xticks(x, groups)
    ax.set_ylim(0, 112)
    ax.legend(loc="upper left", ncol=2, fontsize=8.5)
    _save(fig, out, "slide6_low_memory_comparison", pdf)


# ------------------------------------------------------------------------------ Page 7: AIME 2024 accuracy vs model size

def page7_accuracy_vs_size(dfq: pd.DataFrame, out: Path, pdf: PdfPages):
    def _pts(tags):
        out_pts = []
        for t in tags:
            d = dfq[(dfq.tag == t) & (dfq.bench == "aime24")]
            if len(d):
                out_pts.append((float(d["model_gb"].iloc[0]), float(d["pass@1"].iloc[0])))
        return sorted(out_pts)

    easyep_only = _pts(["math_easyep_k32", "math_easyep_k48", "math_easyep_k64", "math_easyep_k80", "math_easyep_k96", "full"])
    quant_only = _pts(["full_q2", "full_q3", "full_q4", "full_q8", "full"])
    easyep_rtn = _pts(["math_easyep_k64_q3", "math_easyep_k64_q4", "math_easyep_k96_q3"])
    ours = _pts(["math_easyep_k48_g3-math-160k_heal-router-200", "math_easyep_k64_g3-math-160k_heal-router-200"])

    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    ax.plot([p[0] for p in easyep_only], [p[1] for p in easyep_only], marker="o", label="EASY-EP")
    ax.plot([p[0] for p in quant_only], [p[1] for p in quant_only], marker="s", label="Quantization Only (8 / 4 / 3 / 2-bit)")
    ax.plot([p[0] for p in easyep_rtn], [p[1] for p in easyep_rtn], marker="^", label="EASY-EP + Standard Quantization")
    ax.plot([p[0] for p in ours], [p[1] for p in ours], marker="D", linewidth=2.2,
            label="Our method")

    ax.annotate("Our method\n8.8 GB (79.6%)", ours[1], xytext=(0, 8), textcoords="offset points", ha="center", fontsize=8.5)
    ax.annotate("7.4 GB (75.4%)", ours[0], xytext=(-2, -16), textcoords="offset points", ha="center", fontsize=8.5)
    ax.annotate("2-bit Only\n10.8 GB (14.2%)", quant_only[0], xytext=(-8, 0), textcoords="offset points", ha="right", va="center", fontsize=8.5)

    ax.set_xlabel("Model Size (GB)")
    ax.set_ylabel("AIME 2024 Accuracy (%)")
    ax.set_title("Qwen3-30B-A3B: math accuracy (AIME 2024) vs. model size, EASY-EP vs. our method")
    ax.set_xlim(1, 65)
    ax.set_ylim(-2, 95)
    ax.legend(loc="lower right")
    _save(fig, out, "slide7_accuracy_vs_size", pdf)


# ------------------------------------------------------------------------------ Page 8: Minimum memory for >=95% math accuracy

def page8_min_memory_95pct(dfq: pd.DataFrame, out: Path, pdf: PdfPages):
    math_b = DOMAIN_BENCHES["math"]
    full_gb = float(dfq[dfq.tag == "full"]["model_gb"].iloc[0])

    entries = [
        ("Full Model", "full"),
        ("EASY-EP", "math_easyep_k80"),
        ("Quantization\nOnly (3-bit)", "full_g3-math-160k"),
        ("EASY-EP +\nStandard 3-Bit", "math_easyep_k96_q3"),
        ("Our method", "math_easyep_k64_g3-math-160k_heal-router-200"),
    ]

    labels = [e[0] for e in entries]
    gbs = [float(dfq[dfq.tag == tag]["model_gb"].iloc[0]) for _, tag in entries]
    accs = [_mean(dfq, tag, math_b) for _, tag in entries]

    x = np.arange(len(entries))
    colors = ["C0", "C0", "C1", "C2", "C3"]
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    bars = ax.bar(x, gbs, width=0.55, color=colors)

    bar_labels = [f"{gb:.1f} GB\n({full_gb / gb:.1f}x smaller, {acc:.1f}%)" if i > 0
                  else f"{gb:.1f} GB\n(baseline, {acc:.1f}%)"
                  for i, (gb, acc) in enumerate(zip(gbs, accs))]
    ax.bar_label(bars, labels=bar_labels, padding=3, fontsize=8.3)

    ax.set_ylabel("Model Size (GB) — Lower Is Better")
    ax.set_title("Qwen3-30B-A3B: smallest model retaining >= 95% of full math accuracy (>= 64.3%)")
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 72)
    _save(fig, out, "slide8_min_memory_95pct", pdf)


# ------------------------------------------------------------------------------ Page 9: Scaling to Qwen3-235B-A22B

def page9_scaling_235b(out: Path, pdf: PdfPages):
    def _eval235(tag, bench):
        return json.loads(Path(f"runs/q235/eval/{tag}/{bench}.summary.json").read_text())["pass@1"]

    benches = [("AIME 2024", "aime24"), ("AIME 2025", "aime25"), ("HMMT 2025", "hmmt25")]
    full_vals = [_eval235("full", b) for _, b in benches]
    pruned_vals = [_eval235("math_easyep_k48", b) for _, b in benches]
    healed_vals = [_eval235("math_easyep_k48_heal-router-200", b) for _, b in benches]
    gating_vals = [_eval235("math_gating_k48_heal-router-200", b) for _, b in benches]
    labels = [lab for lab, _ in benches] + ["Average"]
    for arr in (full_vals, pruned_vals, healed_vals, gating_vals):
        arr.append(float(np.mean(arr)))

    x = np.arange(len(labels))
    width = 0.20
    fig, ax = plt.subplots(figsize=(8.6, 4.8))

    b1 = ax.bar(x - 1.5 * width, full_vals, width, label="Full model, 470 GB")
    b2 = ax.bar(x - 0.5 * width, pruned_vals, width, label="EASY-EP, 62.5% pruned, 185 GB")
    b3 = ax.bar(x + 0.5 * width, healed_vals, width, label="EASY-EP + router fix, 185 GB")
    b4 = ax.bar(x + 1.5 * width, gating_vals, width, label="Gating/Freq + Heal (0.0%)")
    for bars in (b1, b2, b3, b4):
        ax.bar_label(bars, fmt="%.1f", padding=2, fontsize=8)

    ax.set_ylabel("Math Accuracy (%)")
    ax.set_title("Scaling to Qwen3-235B-A22B (62.5% Pruned, K*=48)")
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 98)
    ax.legend(loc="upper right", fontsize=8.5)
    _save(fig, out, "slide9_scaling_235b", pdf)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs/eval")
    ap.add_argument("--out", default="figs/slides")
    ap.add_argument("--pdf", default=None, help="Output PDF path (default: <out>/progress_update_figures.pdf)")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    pdf_path = Path(args.pdf) if args.pdf else out / "progress_update_figures.pdf"

    dfq = load_results(Path(args.runs), quantized=True)
    df = dfq[dfq.quant.isna() & ~dfq["merged"] & dfq.heal.isna()].reset_index(drop=True)

    with PdfPages(pdf_path) as pdf:
        page1_pruning_50pct(df, out, pdf)
        page2_router_healing(dfq, out, pdf)
        page3_ours_vs_easyep_fullprec(dfq, out, pdf)
        page4_matched_8gb_5benches(dfq, out, pdf)
        page5_combined_synergy(dfq, out, pdf)
        page6_low_memory_comparison(dfq, out, pdf)
        page7_accuracy_vs_size(dfq, out, pdf)
        page8_min_memory_95pct(dfq, out, pdf)
        page9_scaling_235b(out, pdf)
    print(f"[viz_slides] wrote {pdf_path}")


if __name__ == "__main__":
    main()
