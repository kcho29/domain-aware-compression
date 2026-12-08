# Domain-Aware MoE Compression

We compress mixture-of-experts (MoE) language models into smaller specialists using a few worked examples from the target domain. Starting from a from-scratch reproduction of EASY-EP, we prune experts, apply domain-calibrated 3-bit GPTQ, and fine-tune the router to recover accuracy lost after pruning.

![Accuracy and weight size across six models evaluated in all four domains](figs/main_comparison.png)

## Results

Ten MoE checkpoints were studied. Six have results across all four domains. The other four—OLMoE-1B-7B, Moonlight-16B, DeepSeek-V2-Lite, and Mixtral-8x7B—have partial coverage.

| Model | Full | EASY-EP | Our method |
|---|---:|---:|---:|
| Qwen3-30B-A3B | 76.3% · 61.1 GB | 73.9% · 32.1 GB | **73.3% · 8.8 GB** |
| Qwen4-35B-A3B | 87.6% · 70.1 GB | 87.6% · 37.9 GB | **84.7% · 12.0 GB** |
| MiniCPM5-15B-A2.5B | 86.2% · 30.0 GB | 72.8% · 16.4 GB | **77.5% · 5.4 GB** |
| LFM2.5-8B-A1B | 62.3% · 16.9 GB | 59.0% · 13.1 GB | **57.4% · 3.7 GB** |
| GPT-OSS-20B | 77.8% · 13.8 GB | 74.3% · 8.7 GB | **68.0% · 7.5 GB** |
| Qwen3-235B-A22B | 82.7% · 470.2 GB | 54.4% · 188.8 GB | **77.7% · 60.6 GB** |

Each score averages benchmarks within a domain and weights the four domains equally. Each domain uses its own specialist checkpoint. The table reports the largest specialist's weight size for each method. Qwen3-235B keeps 48 experts per layer for math and medicine and 64 for science and code. Its EASY-EP comparison uses 48 in each domain and strict grading, which penalizes missing answer delimiters in science and medicine. Qwen4 math uses pruning and GPTQ. GPT-OSS ships in MXFP4, which leaves less room for further weight compression. See the [visual guide](docs/VISUAL_GUIDE.md) for per-domain results and caveats.

- **Qwen3-30B math:** 64.6% at 8.8 GB, versus 67.6% at 61.1 GB for the full model and 62.2% at 32.1 GB for EASY-EP.
- **Qwen3-235B math:** 71.1% at 49.5 GB, versus 73.3% at 470.2 GB for the full model. The math specialist is 9.5× smaller by weight.
- **Smaller official releases:** MiniCPM5-15B specialists averaged 77.5% at 5.4 GB versus 67.9% for MiniCPM5-2B at 5.0 GB. Qwen4 specialists averaged 84.7% at 12.0 GB versus 87.9% for official FP8 at an estimated 37.1 GB. [MiniCPM5 comparison](figs/minicpm5_vs_2b.png) · [Qwen4 comparison](figs/qwen4_vs_official.png)
- **Specialization cost:** Qwen3-30B compressed for math fell from 92.1% to 0.6% on HumanEval. Moonlight and DeepSeek-V2-Lite also lost coding accuracy under math compression. [Cross-domain coding results](figs/ood_coding_cliff.png)

## Experimental setup

| Domain | Calibration source | Held-out evaluation |
|---|---|---|
| Math | AIME 2023 or GSM8K train | AIME 2024/25, HMMT Feb. 2025, MATH-500, GSM8K test |
| Science | GPQA Main excluding Diamond | GPQA Diamond |
| Medicine | MedQA train | MedQA test |
| Code | LiveCodeBench v3 additions or sanitized MBPP train | HumanEval, sanitized MBPP test |

The standard Qwen3 setup uses 25 seeded calibration questions per domain and one full-model response per question. Router healing uses 20 responses for training and five for validation. Some runs use all 30 AIME 2023 questions, 100 MedQA questions, or larger pools of short GSM8K and MBPP responses. Evaluation measures pass@1, with unit tests for code. See the [calibration and evaluation notes](docs/VISUAL_GUIDE.md#calibration-and-evaluation) for counts and run-specific settings.

The charts report weight storage in decimal GB. Most low-bit results use simulated quantization and analytic storage estimates. One packed INT4 Qwen3-30B checkpoint measured 10.60 GB on disk versus 10.61 GB estimated. Runtime memory also depends on the KV cache and serving overhead. [Packed INT4 verification](runs/eval/math_easyep_k64_q4_packed/)

## Discussion and future work

Aggressive pruning can cause repetitive generation. Router fine-tuning recovers much of the lost accuracy in several configurations, although very small expert budgets can still degrade performance. Next steps are to test the full pipeline with mixed-domain calibration, vary the number of experts retained by layer at a fixed size, and validate packed 3-bit checkpoints under realistic serving loads.

## Reproduce

Tests and figures from the committed summaries run on CPU:

```bash
uv sync
uv run pytest tests/
uv run python -m easyep.viz results --runs runs/eval --out figs/
uv run python -m easyep.viz_cross --out figs/
uv run python -m easyep.viz_slides --out figs/slides
```

GPU experiments use separate Hugging Face and vLLM environments. See the [run guide](AGENTS.md) and [experiment recipes](docs/AGENT_PLAYBOOK.md). Source files and aggregate scores are included. Reproducing generation requires access to the model checkpoints and benchmark datasets.

- [Visual guide and results](docs/VISUAL_GUIDE.md)
- [Architecture and implementation](docs/ARCHITECTURE_GUIDE.md)
- [Findings and statistical tests](runs/FINDINGS.md)
- [Qualitative examples](docs/SAMPLE_OUTPUTS.md)
- [Presentation figure outline](figs/slides/OUTLINE.md)
