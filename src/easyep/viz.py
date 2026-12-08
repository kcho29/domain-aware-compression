"""Figures for the EASY-EP reproduction (static PNG/PDF, matplotlib).

    python -m easyep.viz scores  --scores math=runs/scores/math.npz science=... --out figs/
    python -m easyep.viz results --runs runs/eval --out figs/

Score figures (paper analogue in brackets):
    overlap_<stat>_top<M>.png       cross-domain top-M overlap heatmap            [Fig 2A/B, 6, 9]
    overlap_vs_demos_<dom>.png      overlap with 25-shot set vs #demos            [Fig 2C, 7-left]
    per_layer_overlap_top<M>.png    cross-domain overlap by layer                 [Fig 5 mid/right]
    importance_<stat>.png           layer x expert importance, one panel/domain   [new]
    method_overlap_<dom>.png        top-M overlap between scoring methods         [Fig 9]
    gate_vs_gnorm_<dom>.png         g vs g*||e|| per expert                       [Fig 8 left]
    token_sim_<dom>.png             1 - s (cos sim) per token x layer             [Fig 8 right]
Result figures:
    acc_vs_experts.png              pass@1 vs experts kept, per benchmark         [Fig 1, Table 2]
    frontier.png                    in-domain pass@1 vs model GB: quant / prune / both (goal B headline)
"""

from __future__ import annotations

import argparse
import itertools
import re
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from .select import load_scores, topm

# ---- reference palette (dataviz skill, light mode) -------------------------------------------
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
SEQ = ["#fcfcfb", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
CMAP = LinearSegmentedColormap.from_list("seq_blue", SEQ)
# fixed method -> slot mapping so colour follows the entity across every figure
METHOD_COLOR = {"easyep": SERIES[0], "gating": SERIES[1], "frequency": SERIES[2], "random": SERIES[3],
                "gnorm": SERIES[4], "gs": SERIES[5], "easyep_in": SERIES[6], "gs_in": SERIES[7]}
METHOD_LABEL = {"easyep": "EASY-EP", "gating": "Gating", "frequency": "Frequency", "random": "Random",
                "gnorm": "w/o token", "gs": "w/o norm", "easyep_in": "EASY-EP (normed h)", "gs_in": "w/o norm (normed h)"}
STAT_OF = {"frequency": "freq", "gating": "gate"}

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"], "font.size": 9,
    "text.color": INK, "axes.labelcolor": INK2, "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "lines.linewidth": 2.0, "lines.markersize": 5, "axes.titleweight": "semibold", "axes.titlesize": 10,
})


def _save(fig, out: Path, name: str):
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[viz] {out / name}.png")


def _heat_cells(ax, mat, labels, fmt="{:.0%}", vmin=0, vmax=1):
    im = ax.imshow(mat, cmap=CMAP, vmin=vmin, vmax=vmax)
    ax.set_xticks(range(len(labels)), labels, rotation=30, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    for i, j in itertools.product(range(mat.shape[0]), range(mat.shape[1])):
        v = mat[i, j]
        dark = (v - vmin) / (vmax - vmin + 1e-12) > 0.55
        ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=8, color="#ffffff" if dark else INK)
    return im


def overlap(a: list[list[int]], b: list[list[int]]) -> np.ndarray:
    """per-layer |A∩B| / M"""
    return np.array([len(set(x) & set(y)) / len(x) for x, y in zip(a, b)])


def _stat(scores, method):
    return scores[STAT_OF.get(method, method)]


# ============================================================================== score figures

def fig_domain_overlap(doms: dict[str, dict], method: str, m: int, out: Path):
    names = list(doms)
    sets = {d: topm(_stat(s, method), m) for d, s in doms.items()}
    mat = np.array([[overlap(sets[a], sets[b]).mean() for b in names] for a in names])
    fig, ax = plt.subplots(figsize=(1.0 + 0.75 * len(names), 0.6 + 0.75 * len(names)))
    _heat_cells(ax, mat, names)
    n_exp = _stat(next(iter(doms.values())), method).shape[1]
    ax.set_title(f"{METHOD_LABEL[method]}: top-{m}/{n_exp} overlap", loc="left")
    _save(fig, out, f"overlap_{method}_top{m}")
    return mat


def fig_per_layer_overlap(doms: dict[str, dict], method: str, m: int, out: Path):
    names = list(doms)
    sets = {d: topm(_stat(s, method), m) for d, s in doms.items()}
    pairs = list(itertools.combinations(names, 2))[:4]
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    for c, (a, b) in zip(SERIES, pairs):
        y = overlap(sets[a], sets[b])
        ax.plot(np.arange(len(y)), y, color=c, label=f"{a}–{b}")
    ax.set_xlabel("MoE layer")
    ax.set_ylabel(f"top-{m} overlap")
    ax.set_ylim(0, 1.02)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_title(f"Cross-domain expert overlap by layer ({METHOD_LABEL[method]}, top-{m})", loc="left")
    ax.legend(loc="lower left", ncol=len(pairs), fontsize=8)
    _save(fig, out, f"per_layer_overlap_{method}_top{m}")


def fig_overlap_vs_demos(path, dom: str, m: int, out: Path, methods=("easyep", "gating"), ks=(1, 2, 5, 10, 15, 20),
                         reps=50, seed=0):
    z = np.load(path)
    n_demo = z["freq"].shape[0]
    ks = [k for k in ks if k < n_demo] + [n_demo]
    rng = np.random.default_rng(seed)
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    for method in methods:
        st = STAT_OF.get(method, method)
        full = topm(z[st].sum(0), m)
        mean, lo, hi = [], [], []
        for k in ks:
            vals = [overlap(topm(z[st][rng.choice(n_demo, k, replace=False)].sum(0), m), full).mean()
                    for _ in range(reps if k < n_demo else 1)]
            mean.append(np.mean(vals)); lo.append(np.percentile(vals, 5)); hi.append(np.percentile(vals, 95))
        c = METHOD_COLOR[method]
        ax.fill_between(ks, lo, hi, color=c, alpha=0.15, linewidth=0)
        ax.plot(ks, mean, color=c, marker="o", label=METHOD_LABEL[method])
    ax.set_xlabel("# calibration demos")
    ax.set_ylabel(f"overlap with {n_demo}-demo top-{m}")
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_title(f"{dom}: stability of selected experts", loc="left")
    ax.legend(loc="lower right")
    _save(fig, out, f"overlap_vs_demos_{dom}_top{m}")


def fig_method_overlap(scores: dict, dom: str, m: int, out: Path,
                       methods=("frequency", "gating", "gnorm", "gs", "easyep")):
    sets = {mm: topm(_stat(scores, mm), m) for mm in methods}
    mat = np.array([[overlap(sets[a], sets[b]).mean() for b in methods] for a in methods])
    fig, ax = plt.subplots(figsize=(4.4, 3.8))
    _heat_cells(ax, mat, [METHOD_LABEL[x] for x in methods])
    ax.set_title(f"{dom}: top-{m} overlap between scoring rules", loc="left")
    _save(fig, out, f"method_overlap_{dom}_top{m}")


def fig_importance(doms: dict[str, dict], method: str, out: Path):
    """Layer x expert importance (normalised per layer), experts in original index order."""
    names = list(doms)
    fig, axes = plt.subplots(1, len(names), figsize=(3.2 * len(names), 3.6), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, d in zip(axes, names):
        s = _stat(doms[d], method)
        s = s / s.sum(1, keepdims=True)
        vmax = np.percentile(s, 99)
        ax.imshow(s, aspect="auto", cmap=CMAP, vmin=0, vmax=vmax, interpolation="nearest")
        ax.set_title(d, loc="left")
        ax.set_xlabel("expert index")
        ax.grid(False)
    axes[0].set_ylabel("MoE layer")
    fig.suptitle(f"Per-layer expert importance ({METHOD_LABEL[method]}, share of layer total)",
                 x=0.01, ha="left", fontsize=10, fontweight="semibold")
    fig.tight_layout()
    _save(fig, out, f"importance_{method}")


def fig_gate_vs_gnorm(scores: dict, dom: str, m: int, out: Path):
    g = scores["gate"] / scores["gate"].sum(1, keepdims=True)
    ge = scores["gnorm"] / scores["gnorm"].sum(1, keepdims=True)
    top_g = np.zeros_like(g, bool)
    top_ge = np.zeros_like(g, bool)
    for l, (a, b) in enumerate(zip(topm(g, m), topm(ge, m))):
        top_g[l, a] = True
        top_ge[l, b] = True
    fig, ax = plt.subplots(figsize=(4.4, 4.0))
    groups = [(top_g & top_ge, "kept by both", SERIES[0]), (top_g & ~top_ge, "only gating", SERIES[1]),
              (~top_g & top_ge, "only g·‖e‖", SERIES[2]), (~top_g & ~top_ge, "neither", AXIS)]
    for mask, lab, c in groups[::-1]:
        ax.scatter(g[mask], ge[mask], s=9, color=c, label=f"{lab} ({mask.sum()})", linewidths=0, alpha=0.8)
    lim = max(g.max(), ge.max()) * 1.05
    ax.plot([0, lim], [0, lim], color=MUTED, linewidth=1, linestyle="--")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("gating share  Σg")
    ax.set_ylabel("output-aware share  Σg‖e‖")
    ax.set_title(f"{dom}: gate vs output-aware importance (top-{m})", loc="left")
    h, lab = ax.get_legend_handles_labels()
    ax.legend(h[::-1], lab[::-1], loc="upper left", fontsize=8, markerscale=1.6)
    _save(fig, out, f"gate_vs_gnorm_{dom}_top{m}")


def fig_token_sim(path, dom: str, out: Path, demo: int = 0, max_tokens: int = 256):
    z = np.load(path)
    if "token_sims" not in z:
        return
    off = z["token_offsets"]
    s = z["token_sims"][off[demo] : off[demo + 1]][:max_tokens].astype(np.float32)  # [T, L], s = 1 - cos
    cos = 1.0 - s
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    im = ax.imshow(cos.T, aspect="auto", cmap=CMAP.reversed(), vmin=np.percentile(cos, 1), vmax=1.0,
                   interpolation="nearest")
    ax.set_xlabel("token position")
    ax.set_ylabel("MoE layer")
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax, pad=0.01)
    cb.set_label("cos(h, h + MoE(h))", color=INK2)
    cb.outline.set_visible(False)
    ax.set_title(f"{dom}: how much each MoE layer moves each token (demo {demo}; darker = larger change)",
                 loc="left")
    _save(fig, out, f"token_sim_{dom}")


def score_figures(paths: dict[str, str], out: Path, ms=(64, 32)):
    doms = {d: load_scores(p) for d, p in paths.items()}
    for m in ms:
        for method in ("gating", "frequency", "easyep"):
            fig_domain_overlap(doms, method, m, out)
        if len(doms) > 1:
            for method in ("gating", "easyep"):
                fig_per_layer_overlap(doms, method, m, out)
    fig_importance(doms, "easyep", out)
    fig_importance(doms, "gating", out)
    for d, p in paths.items():
        fig_overlap_vs_demos(p, d, ms[0], out)
        fig_method_overlap(doms[d], d, ms[0], out)
        fig_gate_vs_gnorm(doms[d], d, ms[0], out)
        fig_token_sim(p, d, out)


# ============================================================================== result figures

def parse_tag(tag: str) -> dict:
    """Parse an eval tag into {domain, method, keep, quant, quant_type, bits, merged, heal}."""
    rest = tag
    heal = None
    mh = re.search(r"_heal-(.+)$", rest)
    if mh:
        heal = mh.group(1)
        rest = rest[:mh.start()]
    merged = False
    if "_merge" in rest:
        merged = True
        rest = rest.replace("_merge", "", 1)
    m = re.match(r"^(?:full|(?P<dom>[^_]+)_(?P<method>.+?)_k(?P<k>\d+))(?:_(?P<quant>.+))?$", rest)
    quant = m.group("quant")
    bits = None
    quant_type = None
    if quant:
        if re.fullmatch(r"q\d+", quant):
            quant_type, bits = "rtn", int(quant[1:])
        else:
            mg = re.match(r"g(\d+)-", quant)
            if mg:
                quant_type, bits = "gptq", int(mg.group(1))
            else:
                quant_type = "alloc"
    base = ({"domain": "-", "method": "full", "keep": None} if m.group("dom") is None
            else {"domain": m.group("dom"), "method": m.group("method"), "keep": int(m.group("k"))})
    return {**base, "quant": quant, "quant_type": quant_type, "bits": bits, "merged": merged, "heal": heal}


def load_results(runs: Path, quantized: bool = False):
    """One row per (config, benchmark). quantized=False keeps only the phase-1 (bf16, unhealed, unmerged) configs."""
    import pandas as pd

    from .quant import LAYERS, model_bytes

    rows = []
    for f in runs.glob("*/*.summary.json"):
        s = json.load(open(f))
        tag = f.parent.name
        t = parse_tag(tag)
        qf = f.parent / "easyep_quant.json"
        if qf.exists():
            gb = json.load(open(qf))["model_gb"]
        else:
            keep = {l: list(range(t["keep"])) for l in range(LAYERS)} if t["keep"] else None
            gb = model_bytes(keep=keep, uniform=t["bits"] or 16) / 1e9
        rows.append({"tag": tag, **t, "model_gb": gb, **s})
    df = pd.DataFrame(rows)
    if quantized:
        return df
    return df[df.quant.isna() & ~df["merged"] & df.heal.isna()].reset_index(drop=True)


DOMAIN_BENCHES = {"math": ["aime24", "aime25", "hmmt25"], "math_broad": ["math500", "gsm8k"],
                  "science": ["gpqa_diamond"], "medical": ["medqa_test"]}
PANEL_DOMAIN = {"math_broad": "math"}  # panel -> calibration domain whose pruned models it shows
PANEL_TITLE = {"math": "Math (AIME24/25, HMMT25)", "math_broad": "Math, shifted (MATH-500, GSM8K)",
               "science": "Science (GPQA-D)", "medical": "Medical (MedQA)"}


def _na(v):
    return v is None or (isinstance(v, float) and np.isnan(v))


def _calib_matches(quant, dom: str) -> bool:
    """True for uniform RTN / bf16, or domain-calibrated alloc/GPTQ whose stats match `dom`."""
    if _na(quant) or re.fullmatch(r"q\d+", str(quant)):
        return True
    s = str(quant)
    m = re.match(r"(?:g\d+|q[a-z]+)-([a-z]+)-", s)
    return bool(m and m.group(1) == dom)


FRONTIER_SERIES = [  # (label, colour, row filter); rows come from pandas, so missing values may be NaN
    ("Quantize only (RTN)", SERIES[1],
     lambda r: r.method == "full" and not r["merged"] and _na(r.heal) and (_na(r.quant_type) or r.quant_type == "rtn")),
    ("Prune only (EASY-EP)", SERIES[0],
     lambda r: r.method == "easyep" and not r["merged"] and _na(r.heal) and _na(r.quant_type)),
    ("Prune + uniform RTN", SERIES[2],
     lambda r: r.method == "easyep" and not r["merged"] and _na(r.heal) and r.quant_type == "rtn"),
    ("Prune + allocated bits", SERIES[6],
     lambda r: not r["merged"] and _na(r.heal) and r.quant_type == "alloc" and r.method != "joint"),
    ("Domain GPTQ", SERIES[3],
     lambda r: not r["merged"] and _na(r.heal) and r.quant_type == "gptq"),
    ("Prune + RTN + router heal", SERIES[4],
     lambda r: r.method == "easyep" and not r["merged"] and not _na(r.heal) and r.quant_type == "rtn"),
    ("Pipeline (EASY-EP + GPTQ + heal)", SERIES[7],
     lambda r: r.method == "easyep" and not r["merged"] and not _na(r.heal) and r.quant_type == "gptq"),
]


def _pareto(pts):
    """Upper-left frontier (min memory, max accuracy) of (gb, acc) points, sorted by gb."""
    best, out = -1.0, []
    for gb, acc in sorted(pts):
        if acc > best:
            out.append((gb, acc))
            best = acc
    return out


def fig_frontier(dfq, out: Path):
    """Headline: mean in-domain pass@1 vs model size, per domain."""
    doms = [d for d in DOMAIN_BENCHES if dfq.bench.isin(DOMAIN_BENCHES[d]).any()]
    fig, axes = plt.subplots(1, len(doms), figsize=(4.2 * len(doms), 3.6), squeeze=False)
    rows = []
    for ax, dom in zip(axes[0], doms):
        benches = DOMAIN_BENCHES[dom]
        pdom = PANEL_DOMAIN.get(dom, dom)
        d = dfq[dfq.bench.isin(benches) & dfq.domain.isin([pdom, "-"])]
        g = d.groupby("tag").filter(lambda x: set(x.bench) >= set(benches))
        agg = g.groupby("tag").agg(acc=("pass@1", "mean"), gb=("model_gb", "first")).reset_index()
        agg = agg.join(agg.tag.apply(parse_tag).apply(pd_series))
        agg = agg[agg.quant.apply(lambda q: _calib_matches(q, pdom))]
        for label, color, keep_row in FRONTIER_SERIES:
            sel = agg[agg.apply(keep_row, axis=1)]
            if label == "Prune only (EASY-EP)":
                sel = pd_concat(sel, agg[agg.tag == "full"])
            if sel.empty:
                continue
            z = 4 if "Pipeline" in label else 3
            ax.scatter(sel.gb, sel.acc, s=36 if "Pipeline" in label else 26, color=color,
                       edgecolor="white", linewidth=0.8, zorder=z, label=label)
            fr = _pareto(list(zip(sel.gb, sel.acc)))
            if len(fr) > 1:
                ax.plot([p[0] for p in fr], [p[1] for p in fr], color=color, lw=1.4, zorder=z - 1)
            fr_set = set(fr)
            for _, r in sel.iterrows():
                rows.append({"domain": dom, "series": label, "tag": r.tag, "model_gb": r.gb, "pass1": r.acc})
                # annotate key milestones + pipeline points to avoid text pile-ups in the dense 8-16 GB band
                key = ("Pipeline" in label or r.tag in ("full", "full_q4", "full_q3")
                       or (r.method == "easyep" and _na(r.quant) and r.keep in (32, 48, 64))
                       or (r.quant_type == "gptq" and r.bits == 2)
                       or ((r.gb, r.acc) in fr_set and r.gb < 12.0 and "RTN" not in label))
                if not key:
                    continue
                q_short = ("" if _na(r.quant) else f"g{int(r.bits)}" if r.quant_type == "gptq"
                           else str(r.quant).split("-")[0])
                h_short = "" if _na(r.heal) else "+heal"
                lab = ("bf16" if r.tag == "full" else f"{q_short}{h_short}" if r.method == "full"
                       else f"k{int(r.keep)}" + (f"·{q_short}" if q_short else "") + h_short)
                ax.annotate(lab, (r.gb, r.acc), xytext=(4, 3), textcoords="offset points", fontsize=6.5, color=INK2)
        ax.set_xscale("log")
        ax.set_xticks([8, 10, 15, 20, 30, 60], ["8", "10", "15", "20", "30", "60"])
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xlabel("model size (GB, log scale, analytic)")
        ax.set_ylabel("pass@1 (%)" if len(benches) == 1 else "mean pass@1 (%)")
        ax.set_title(PANEL_TITLE[dom], loc="left")
    h, l = [], []
    for ax in axes[0]:
        for hh, ll in zip(*ax.get_legend_handles_labels()):
            if ll not in l:
                h.append(hh); l.append(ll)
    fig.legend(h, l, loc="upper left", ncol=min(4, len(l)), bbox_to_anchor=(0.01, 1.07), fontsize=7.5)
    fig.suptitle("Accuracy vs memory: pruning, quantization, GPTQ, and router healing", x=0.01, y=1.12, ha="left",
                 fontsize=10, fontweight="semibold")
    fig.tight_layout()
    _save(fig, out, "frontier")
    import pandas as pd

    pd.DataFrame(rows).to_csv(out / "frontier.csv", index=False)


def pd_series(d):
    import pandas as pd

    return pd.Series(d)


def pd_concat(a, b):
    import pandas as pd

    return pd.concat([a, b])


def fig_acc_vs_experts(df, out: Path, n_experts: int = 128):
    benches = [b for b in BENCH_LABEL if b in set(df.bench)]
    methods = [m for m in ("easyep", "gating", "frequency", "random") if m in set(df.method)]
    ncol = min(4, len(benches))
    nrow = int(np.ceil(len(benches) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.0 * ncol, 2.6 * nrow), squeeze=False)
    for ax, b in zip(axes.flat, benches):
        d = df[df.bench == b]
        full = d[d.method == "full"]["pass@1"]
        for mth in methods:
            dm = d[(d.method == mth) & (d.domain == DOMAIN_OF.get(b))].sort_values("keep")
            if len(dm):
                ax.plot(dm.keep, dm["pass@1"], color=METHOD_COLOR[mth], marker="o", markersize=4,
                        label=METHOD_LABEL[mth])
                if len(full):  # keeping all experts == full model; dotted = not measured in between
                    ax.plot([dm.keep.iloc[-1], n_experts], [dm["pass@1"].iloc[-1], full.iloc[0]],
                            color=METHOD_COLOR[mth], linestyle=":", linewidth=1, alpha=0.6)
        if len(full):
            ax.axhline(full.iloc[0], color=MUTED, linestyle="--", linewidth=1)
            ax.annotate("full", (n_experts, full.iloc[0]), xytext=(0, 3), textcoords="offset points",
                        ha="right", fontsize=8, color=INK2)
        ax.set_title(BENCH_LABEL.get(b, b), loc="left")
        ax.set_xlabel("experts kept / layer")
        ax.set_xlim(24, n_experts + 6)
        ax.set_xticks([32, 64, 96, 128])
        ax.set_ylim(bottom=0)
    for ax in axes.flat[len(benches):]:
        ax.set_visible(False)
    axes[0, 0].set_ylabel("pass@1 (%)")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper left", ncol=len(methods), bbox_to_anchor=(0.01, 1.06))
    fig.tight_layout()
    _save(fig, out, "acc_vs_experts")


BENCH_LABEL = {"aime24": "AIME 2024", "aime25": "AIME 2025", "hmmt25": "HMMT Feb 2025",
               "gpqa_diamond": "GPQA Diamond", "medqa_test": "MedQA"}


def fig_methods_at_k(df, out: Path, k: int = 64, methods=("easyep", "gating", "frequency", "random")):
    """Grouped bars per benchmark: domain-calibrated pruning at k experts vs the full model (dashed)."""
    order = [b for b in BENCH_LABEL if b in set(df.bench)]
    methods = [m for m in methods if len(df[(df.method == m) & (df.keep == k) & (df.domain != "mix")])]
    if not order or not methods:
        return
    fig, ax = plt.subplots(figsize=(1.55 * len(order) + 1.2, 3.0))
    w = 0.8 / len(methods)
    for i, m in enumerate(methods):
        for j, b in enumerate(order):
            r = df[(df.method == m) & (df.keep == k) & (df.bench == b) & (df.domain == DOMAIN_OF.get(b))]
            if not len(r):
                continue
            x = j - 0.4 + w * (i + 0.5)
            v = r["pass@1"].iloc[0]
            if v < 1.5:
                ax.text(x, v + 1, f"{v:.0f}", ha="center", va="bottom", fontsize=7, color=INK2)
            ax.bar(x, v, width=w - 0.03, color=METHOD_COLOR[m],
                   label=METHOD_LABEL[m] if j == next(jj for jj, bb in enumerate(order)
                                                       if len(df[(df.method == m) & (df.keep == k) & (df.bench == bb) & (df.domain == DOMAIN_OF.get(bb))])) else None)
    for j, b in enumerate(order):
        f = df[(df.method == "full") & (df.bench == b)]
        if len(f):
            v = f["pass@1"].iloc[0]
            ax.hlines(v, j - 0.45, j + 0.45, color=INK, linestyle="--", linewidth=1.2,
                      label="Full model (128)" if j == 0 else None)
    ax.set_xticks(range(len(order)), [BENCH_LABEL[b] for b in order])
    ax.set_ylabel("pass@1 (%)")
    ax.set_ylim(0, 100)
    ax.set_title(f"Pruning to {k}/128 experts per layer, calibrated on the same domain", loc="left")
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), frameon=False)
    ax.grid(axis="x", visible=False)
    _save(fig, out, f"methods_at_k{k}")


def fig_bars(df, out: Path, name: str, title: str, series, benches=None):
    """Generic grouped bars. series = [(label, color, tag_fn(bench)->tag)]; full model drawn as dashed line."""
    tags = set(df.tag)
    order = [b for b in (benches or BENCH_LABEL) if b in set(df.bench)]
    w = 0.8 / len(series)
    fig, ax = plt.subplots(figsize=(1.5 * len(order) + 1.8, 3.0))
    for i, (label, color, tag_fn) in enumerate(series):
        first = True
        for j, b in enumerate(order):
            r = df[(df.tag == tag_fn(b)) & (df.bench == b)] if tag_fn(b) in tags else df.iloc[:0]
            if not len(r):
                continue
            v, x = r["pass@1"].iloc[0], j - 0.4 + w * (i + 0.5)
            ax.bar(x, v, width=w - 0.03, color=color, label=label if first else None)
            first = False
            if v < 1.5:
                ax.text(x, v + 1, f"{v:.0f}", ha="center", va="bottom", fontsize=7, color=INK2)
    for j, b in enumerate(order):
        f = df[(df.method == "full") & (df.bench == b)]
        if len(f):
            ax.hlines(f["pass@1"].iloc[0], j - 0.45, j + 0.45, color=INK, linestyle="--", linewidth=1.2,
                      label="Full model (128)" if j == 0 else None)
    ax.set_xticks(range(len(order)), [BENCH_LABEL[b] for b in order])
    ax.set_ylabel("pass@1 (%)")
    ax.set_ylim(0, 100)
    ax.set_title(title, loc="left")
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), frameon=False)
    ax.grid(axis="x", visible=False)
    _save(fig, out, name)


DOMAIN_OF = {"aime24": "math", "aime25": "math", "hmmt25": "math", "gpqa_diamond": "science", "medqa_test": "medical"}


def fig_gptq_domains(dfq, out: Path):
    """Full model at 3 bits: domain-calibrated GPTQ vs WikiText GPTQ vs RTN 3-bit vs bf16."""
    groups = [
        ("Math\n(AIME/HMMT)", ["aime24", "aime25", "hmmt25"], "full_g3-math-160k", "full_g3-wikitext2-160k"),
        ("Science\n(GPQA-D)", ["gpqa_diamond"], "full_g3-science-160k", "full_g3-wikitext2-160k"),
        ("Medical\n(MedQA)", ["medqa_test"], "full_g3-medical-57k", "full_g3-wikitext2-57k"),
    ]
    series = [
        ("Domain GPTQ 3-bit", SERIES[0], lambda g: g[2]),
        ("WikiText GPTQ 3-bit", SERIES[1], lambda g: g[3]),
        ("Uniform RTN 3-bit", SERIES[2], lambda g: "full_q3"),
    ]
    def _mean(tag, benches):
        d = dfq[(dfq.tag == tag) & dfq.bench.isin(benches)]
        return float(d["pass@1"].mean()) if set(d.bench) >= set(benches) else None

    if not any(_mean(g[2], g[1]) is not None for g in groups):
        return
    fig, ax = plt.subplots(figsize=(6.2, 3.2))
    w = 0.25
    for i, (lab, col, tag_fn) in enumerate(series):
        first = True
        for j, g in enumerate(groups):
            v = _mean(tag_fn(g), g[1])
            if v is None:
                continue
            x = j + (i - 1) * w
            ax.bar(x, v, width=w - 0.03, color=col, label=lab if first else None)
            ax.text(x, v - 2.0, f"{v:.1f}", ha="center", va="top", fontsize=7.5, color="#ffffff", fontweight="semibold")
            first = False
    for j, g in enumerate(groups):
        fv = _mean("full", g[1])
        if fv is not None:
            ax.hlines(fv, j - 0.42, j + 0.42, color=INK, linestyle="--", linewidth=1.2,
                      label="Full model (bf16)" if j == 0 else None)
    ax.set_xticks(range(len(groups)), [g[0] for g in groups])
    ax.set_ylabel("pass@1 (%)")
    ax.set_ylim(0, 100)
    ax.set_title("3-bit GPTQ works only when calibrated on the target domain (14.5 GB)", loc="left")
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), frameon=False)
    ax.grid(axis="x", visible=False)
    _save(fig, out, "gptq_domains")


def fig_healsel(dfq, out: Path):
    """Unhealed vs router-healed pass@1 across pruning methods on math (mean AIME24/25 + HMMT25)."""
    benches = ["aime24", "aime25", "hmmt25"]
    def _mean(tag):
        d = dfq[(dfq.tag == tag) & dfq.bench.isin(benches)]
        return float(d["pass@1"].mean()) if set(d.bench) >= set(benches) else None

    rows = []
    for lab, base, healed in [
        ("EASY-EP\nk64", "math_easyep_k64", "math_easyep_k64_heal-router-200"),
        ("Gating\nk64", "math_gating_k64", "math_gating_k64_heal-router-200"),
        ("Frequency\nk64", "math_frequency_k64", "math_frequency_k64_heal-router-200"),
        ("Random\nk64", "math_random_k64", "math_random_k64_heal-router-200"),
        ("EASY-EP\nk48", "math_easyep_k48", "math_easyep_k48_heal-router-200"),
        ("EASY-EP\nk32", "math_easyep_k32", "math_easyep_k32_heal-router-200"),
    ]:
        vh = _mean(healed)
        if vh is not None:
            rows.append((lab, _mean(base), vh))
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(1.25 * len(rows) + 1.8, 3.2))
    w = 0.36
    for j, (lab, vu, vh) in enumerate(rows):
        if vu is not None:
            ax.bar(j - w / 2, vu, width=w - 0.03, color=AXIS, label="Unhealed" if j == 0 else None)
            ax.text(j - w / 2, vu + 1.0, f"{vu:.1f}", ha="center", va="bottom", fontsize=7, color=INK2)
        ax.bar(j + w / 2, vh, width=w - 0.03, color=SERIES[0], label="Router healed (20 demos)" if j == 0 else None)
        ax.text(j + w / 2, vh + 1.0, f"{vh:.1f}", ha="center", va="bottom", fontsize=7, color=INK)
    fv = _mean("full")
    if fv is not None:
        ax.axhline(fv, color=INK, linestyle="--", linewidth=1.2, label="Full model (128)")
    ax.set_xticks(range(len(rows)), [r[0] for r in rows])
    ax.set_ylabel("mean pass@1, AIME24/25 + HMMT25 (%)")
    ax.set_ylim(0, 82)
    ax.set_title("Router healing rescues collapsed baselines and aggressive pruning", loc="left")
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), frameon=False)
    ax.grid(axis="x", visible=False)
    _save(fig, out, "healsel_math")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("scores")
    a.add_argument("--scores", nargs="+", required=True, help="domain=path.npz")
    a.add_argument("--out", required=True)
    a.add_argument("--ms", nargs="+", type=int, default=[64, 32])
    b = sub.add_parser("results")
    b.add_argument("--runs", required=True)
    b.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.cmd == "scores":
        score_figures(dict(s.split("=", 1) for s in args.scores), Path(args.out), args.ms)
    else:
        dfq = load_results(Path(args.runs), quantized=True)
        df = dfq[dfq.quant.isna() & ~dfq["merged"] & dfq.heal.isna()].reset_index(drop=True)
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        dfq.to_csv(out / "results.csv", index=False)
        if dfq.quant.notna().any() or dfq.heal.notna().any():
            fig_frontier(dfq, out)
        fig_gptq_domains(dfq, out)
        fig_healsel(dfq, out)
        fig_acc_vs_experts(df, out)
        fig_methods_at_k(df, out, 64)
        fig_bars(df, out, "ablation_math_k64", "Ablations at 64/128 experts (math calibration)",
                 [(METHOD_LABEL[m], METHOD_COLOR[m], lambda b, m=m: f"math_{m}_k64")
                  for m in ("easyep", "easyep_in", "gnorm", "gs")], benches=["aime24", "aime25", "hmmt25"])
        fig_bars(df, out, "mixed_vs_specific_k64", "One mixed-domain model vs per-domain models (64/128 experts)",
                 [("EASY-EP, same domain", METHOD_COLOR["easyep"], lambda b: f"{DOMAIN_OF[b]}_easyep_k64"),
                  ("EASY-EP, mixed", SEQ[3], lambda b: "mix_easyep_k64"),
                  ("Gating, same domain", METHOD_COLOR["gating"], lambda b: f"{DOMAIN_OF[b]}_gating_k64"),
                  ("Gating, mixed", "#f4a582", lambda b: "mix_gating_k64")])


if __name__ == "__main__":
    main()
