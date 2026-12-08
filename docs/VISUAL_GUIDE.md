# Visual Project Guide for Groupmates

*Updated 2026-12-08*

This is the detailed companion to the [`README.md`](../README.md). It has the same story with exact config tags and numbers, so you can write the paper or build slides without overclaiming. Every number here comes from `runs/**/*.summary.json`, `easyep_heal.json`, or [`runs/FINDINGS.md`](../runs/FINDINGS.md), which also has the paired bootstrap p-values.

> Also see [`docs/SAMPLE_OUTPUTS.md`](SAMPLE_OUTPUTS.md) for example outputs and [`docs/ARCHITECTURE_GUIDE.md`](ARCHITECTURE_GUIDE.md) for the code and math.

---

## How to present this work

Start with the [six-model comparison](../figs/main_comparison.png), then show why the three stages work and where specialization costs accuracy. The six models with all four domains are Qwen3-30B, Qwen4-35B, MiniCPM5-15B, LFM2.5-8B, GPT-OSS-20B, and Qwen3-235B. The [partial-coverage figure](../figs/appendix_partial_domains.png) covers OLMoE, Moonlight, DeepSeek-V2-Lite, and Mixtral.

### Calibration and evaluation

Each full model generates one response per calibration question. Expert scoring, GPTQ, and router healing generally reuse these responses. The standard Qwen3 calibration uses a reproducible, seed-0 sample without replacement and splits the 25 responses into 20 for router training and five for validation. Evaluation uses held-out problems.

| Domain | Standard Qwen3 calibration | Held-out Qwen3-30B evaluation | Calibration / evaluation |
|---|---|---|---:|
| Math | 25 from AIME 2023 | AIME 2024 (30), AIME 2025 (30), HMMT Feb. 2025 (30), MATH-500 (500), GSM8K test (1,319) | 25 / 1,909 = 1.3% |
| Science | 25 from GPQA Main excluding Diamond | GPQA Diamond (198) | 25 / 198 = 12.6% |
| Medical | 25 from MedQA train | MedQA test (1,273) | 25 / 1,273 = 2.0% |
| Code | 25 from the LiveCodeBench v3 additions | HumanEval (164), sanitized MBPP test (257) | 25 / 421 = 5.9% |

The four calibration sets total 100 problems, or 2.6% of 3,801 evaluation problems across the listed benchmarks. Competition math alone has 90 evaluation problems. These denominators count benchmark problems, regardless of the number of generations per problem.

- **Competition-model runs.** Qwen4 uses 25 math, science, and code examples. MiniCPM5, LFM2.5 and GPT-OSS use 30 math and 25 science/code examples. Their medical scripts use 100, as does the Qwen4 medical script. Qwen3-30B's alternate 160k-token medical run uses 100 MedQA demos for GPTQ and healing. The 25-demo, 57k-token medical variant is the one in the headline figure.
- **Other architectures.** OLMoE, Moonlight, DeepSeek-V2-Lite and Mixtral calibrate math on GSM8K train and use larger pools of short responses. Moonlight and DeepSeek-V2-Lite use 120 sanitized MBPP training problems for code.
- **Decoding and aggregation.** Full and compressed models use the settings from their corresponding job scripts. Generation counts and temperatures vary by model and benchmark. The blended charts average benchmarks within each domain, then weight the domains equally. Their size labels show the largest specialist checkpoint for each method.

## Act 1: Full vs. EASY-EP vs. our method

![Blended accuracy and weight footprint across six models evaluated in all four domains](../figs/main_comparison.png)

See the [full four-domain summary](../README.md#results) and [per-domain comparison](../figs/domain_heatmap.png). EASY-EP and our method use the same selected experts at matched budgets. Qwen3-235B's science and code comparisons use a different budget for our method, and its strict EASY-EP grading is sensitive to missing answer delimiters. Qwen4's math specialist uses pruning and GPTQ because the router-healed variant scored lower on this suite. GPT-OSS starts from the official MXFP4 release, so the weight-size savings are smaller.

Two comparisons to official releases are available. MiniCPM5-15B specialists average 77.5% at 5.4 GB versus MiniCPM5-2B at 67.9% and 5.0 GB. Qwen4 specialists average 84.7% at 12.0 GB versus the official FP8 release at 87.9% and an estimated 37.1 GB. [MiniCPM5 comparison](../figs/minicpm5_vs_2b.png) · [Qwen4 comparison](../figs/qwen4_vs_official.png)

**Qwen3-30B in all four domains** (8.8 GB vs. EASY-EP 32.1 GB):

| Domain | Full | EASY-EP `k64` | Our method |
|---|---:|---:|---:|
| Math (AIME/HMMT mean) | 67.6 | 62.2 | **64.6** |
| Science (GPQA-D) | 63.3 | 63.0 | **63.4** |
| Medical (MedQA) | 86.6 | 84.7 | 83.7 (100-demo GPTQ) / 84.6 (`k64·errn`) |
| Code (HumanEval / MBPP) | 92.1 / 82.9 | 88.4 / 83.3 | 87.8 / 76.7 (router heal); 92.1 / 78.2 (Scale-QAT) |

At 48 experts, EASY-EP alone collapses (`math_easyep_k48`, 35.7%, 24.8 GB), while our method with the same experts scores 61.4% at 7.4 GB.

![Our method vs. EASY-EP on Qwen3-30B](../figs/slides/slide3_ours_vs_easyep.png)
![Smallest model that keeps ≥95% of full math accuracy](../figs/slides/slide8_min_memory_95pct.png)
![Accuracy vs. size on AIME 2024](../figs/slides/slide7_accuracy_vs_size.png)

---

## Act 2: Why each step matters

**2×2 at 8.8 GB (Qwen3-30B `k64`, 3-bit)**, replicated in two domains:

| | RTN | Domain GPTQ | RTN + heal | **GPTQ + heal** | GPTQ + heal vs. RTN |
|---|---:|---:|---:|---:|---|
| Math (AIME/HMMT) | 59.7 | 60.3 | 61.8 | **64.6** | +4.9 (p=0.003) |
| Science (GPQA-D) | 59.6 | 59.5 | 61.6 | **63.4** | +3.8 (p=0.010) |
| Medical (MedQA) | 83.1 | — | — | 83.0 (57k) / 83.7 (160k) | n.s.; `errn` 84.6 is best |

Medical didn't replicate because RTN only lost 1.6 points there and wasn't looping.

**Domain calibration matters.** On the full 3-bit model (14.5 GB), WikiText-2 GPTQ is worse than RTN (−0.65 pooled), while domain GPTQ beats WikiText-2 by +2.4 (z=3.69).

**Mixed precision (`errn`, goal B).** At matched memory, `errn` beats uniform 3-bit RTN by +1.07 ± 0.62 pooled over 12 pairs (z=3.37, 10/12 positive). At ~3.5 bits it matches uniform 4-bit while saving 0.9–1.9 GB (+0.56 ± 0.58, z=1.9). Medical `k64·errn` at 8.8 GB (84.6%) equals bf16 `k64` (84.7%, p=1.0) and beats wrong-domain math stats by +11.4 (p=3e-23). Caveats: it doesn't help near 2 bits, and it loops on math `k64` at 8.8 GB (56.8 vs. 59.7 RTN).

**Transfer beyond the AIME calibration set.** The math pipeline at 8.8 GB, vs. `k64_q3`: MATH-500 89.6 → 95.6, GSM8K 92.5 → 93.6, off-domain GPQA-D 46.3 → 48.5.

![2×2 ablation](../figs/slides/slide5_ablation_8gb.png)
![Domain vs. generic GPTQ](../figs/gptq_domains.png)
![Matched 8.8 GB on five benchmarks](../figs/slides/slide4_matched_8gb_vs_easyep.png)

---

## Act 3: Cross-architecture trade-offs

The pattern generalizes, but the best prune-vs-quantize point depends on how many experts a model has. Don't claim a uniform "5–8×".

- **Qwen3-30B (128 experts):** pruning half + 3-bit (8.8 GB, 64.6) beats quantizing the full model to 3 bits (14.5 GB, 64.0 RTN / 65.1 GPTQ).
- **OLMoE (64 experts):** `k48_g3+heal` (2.85 GB, 61.4) vs. `full_g3+heal` (3.49 GB, 63.3): pruning buys a modest extra step. `k32` hits capacity loss (35.0 → 45.9 healed).
- **Moonlight vs. DeepSeek-V2-Lite (both 64 + 2 shared):** Moonlight absorbs `k32` (80.1 → 84.0 healed); DSV2-Lite doesn't (19.9 → 43.1). Pretraining also differs, so present this as a contrast, not a causal ablation.
- **Mixtral (8 experts):** quantize-only `full_g3+heal` (20.96 GB, 78.4) equals the full model (78.1, p=0.84) and is the best point. `k6_g3+heal` (16.52 GB, 74.1) saves 4.4 GB for about 4 points.

![Small MoE compression and GPU fit](../figs/small_models_compression.png)
![Accuracy vs. size across 6 models](../figs/frontier_6models_grid.png)
![OLMoE 2D sweep](../figs/olmoe_2d_frontier.png)

---

## Act 4: Qwen3-235B-A22B

| Domain | Full | EASY-EP, 48 experts | 3-bit GPTQ + router healing | Experts retained | Estimated weight size |
|---|---:|---:|---:|---:|---:|
| Math (AIME/HMMT mean) | 73.3% | 69.4% | 71.1% | 48 | 49.5 GB |
| Science (GPQA Diamond) | 73.4% | 11.5% | 71.0% | 64 | 60.6 GB |
| Medical (MedQA) | 91.2% | 59.0% | 89.0% | 48 | 49.4 GB |
| Code (HumanEval/MBPP mean) | 93.0% | 77.8% | 79.7% | 64 | 60.6 GB |

- **Math.** The full model weighs 470.2 GB. The 49.5 GB math specialist scores 81.7% on AIME 2024, 75.0% on AIME 2025 and 56.7% on HMMT.
- **Higher expert budgets for science and code.** The 48-expert specialist scored substantially lower in these domains. The reported science and code configurations use 64 of 128 experts. [Expert-budget sweep](../figs/q235_expert_budget.png)
- **Formatting affects the strict EASY-EP scores.** Counting boxed answers with a missing backslash raises science from 11.5% to 16.3% and medicine from 59.0% to 87.5%. The separate BF16 medical router-healed run scores 90.4%.

![Qwen3-235B math specialist and within-model KL diagnostic](../figs/scaling_q235_and_law.png)

---

## Act 5: The cost of specialization

- **Qwen3-30B:** full 92.1 HE / 82.9 MBPP. The 8.8 GB math specialist reached 0.6 / 0.0 and scored 48.5% on GPQA Diamond (full 63.3%). Math- or mix-compressed models drop to 0.6–1.8 / 0.0, writing math prose instead of Python. Code calibration (`lcb_v3`) restores 87.8–92.1 / 76.7–83.3 at 8.8–32.1 GB.
- **Moonlight (7.09 GB):** math-compressed `k48_g3+heal` keeps 55.5 / 47.1; code-compressed `code_easyep_k48_g3 + Scale-QAT` gets 65.9 / 61.5 (full 74.4 / 65.4).
- **DeepSeek-V2-Lite (6.58 GB):** math-compressed drops to 18.9 / 14.4. Code-compressed: `+ heal` 42.1 / 33.1, `+ Scale-QAT` 39.6 / 37.0. **Never mix numbers from the two configs.**
- **Confounds:** Qwen3 writes long reasoning chains (44–46% truncation out of domain) while Moonlight and DSV2-Lite write short answers, and the pruning fractions differ. Treat "shared experts protect against forgetting" as an observation, not a principle.

![OOD coding](../figs/ood_coding_cliff.png)

The three plotted models have saved math-specialist code evaluations. The matched-size 3-bit math and code specialists provide the direct comparison. The 16-bit baseline for Moonlight and DeepSeek-V2-Lite keeps 32 experts per layer, while their plotted 3-bit configs keep 48.

![Domain expert overlap](../figs/overlap_easyep_top64.png)

---

## Appendix A: Why pruned models break (Gating / Frequency / Random)

- **Qwen3-30B math `k64`:** unhealed, `gating` and `frequency` reach 3.5% (100% looping). Router-only heal (4.7M params, 20 demos, ~20 min) brings them to 61.4% / 62.5%, close to healed EASY-EP at 63.6%. `random k64 + heal` stays at 0.0%. `easyep k32 + heal` reaches 27.2% (true capacity loss). `easyep k48`: 35.7 → 63.3.
- **Science (GPQA-D):** gating 58.0 → 60.1, frequency 55.9 → 60.6; looping drops from 93–97% to near 0.
- **Code (new, `code_gating_k64_heal-router-200`):** HumanEval 68.9 → 81.7, MBPP 20.2 → 65.8 (MBPP truncation 83% → 8%; val KL 0.239 → 0.068). A gap to EASY-EP `k64` remains (88.4 / 83.3), larger than on math. No paired test yet.
- **Overlap:** gating and EASY-EP share 92% of their top-64 math experts, yet score 3.5% vs. 62% before healing.
- **Mechanism:** healing changes router weights by ~3.0–3.8% and flips 5–15% of top-8 assignments. Teacher-free CE recovers 92–97% of the KL gain.
- **Where selection matters again:** Qwen3-235B `k48` and Mixtral `k6/k4`. Every gating/frequency variant (± KL/CE heal) stays at 0.0–0.2%.

![Router healing](../figs/healsel_math.png)
![Scoring-rule overlap](../figs/method_overlap_math_top64.png)
![Across 6 models](../figs/router_arch_ab.png)
![Methods at k64](../figs/methods_at_k64.png)
![Experts kept](../figs/acc_vs_experts.png)

---

## Appendix B: Extra tools, diagnostics and negative results

- **Scale-QAT** (frozen integer codes, trainable fp16 scales + router + attention LoRA + norms, 0 extra bytes) is a targeted rescue. It helps degraded configs: OLMoE `k32_g3` 34.6 → 49.3, OLMoE `k40_2stage` 52.2 → 58.3, DSV2-Lite `k32_g3` 37.9 → 53.5. It slightly hurts healthy ones: Qwen3-30B `k48_g3` 61.4 → 57.8, OLMoE `k48_g3` 61.4 → 60.0, Mixtral `k6_g3` 74.1 → 72.9, Moonlight `k32_g3` 79.2 → 77.8. The 2-bit Qwen3-30B point (6.96 GB, 40.0) is dominated by 3-bit `k48` (7.36 GB, 61.4).
- **Post-heal validation KL** is a within-model rank signal for router-only KL healing (pooled ρ = −0.88), not a universal cutoff. Counterexamples: Moonlight `k48_g2` (20% retention at KL 0.056), Mixtral `k6_g2` (17% at 0.061), OLMoE medical (82% at 0.541). It is measured on the same 5 sequences used to pick the checkpoint.
- **Teacher-forced TV screen** flags collapses but misses fine rankings (<0.01 TV) and long-horizon looping. **Self-speculative acceptance:** 0.95 in-domain for math-pruned `k64`.
- **Negative results:** expert merging scores 7.6 vs. 35.7 for dropping (`math k48`, p<0.001). Layer dropping or tying costs ~30× more divergence per byte than expert pruning.

![Scale-QAT](../figs/scale_qat_breakthrough.png)
![235B + KL diagnostic](../figs/scaling_q235_and_law.png)
![TV vs. accuracy](../figs/tv_vs_accuracy_math.png)
![Acceptance matrix](../figs/acceptance_matrix.png)

---

## Discussion and future work

- **Pruning and routing.** Aggressive pruning can cause loops and truncation. Router fine-tuning can recover substantial accuracy, while severe expert removal can leave too little capacity.
- **Specialization.** Run the whole pipeline with mixed-domain examples and compare it with single-domain specialists at the same weight size. The existing mixed-domain experiment compares pruning strategies. [Mixed-domain pruning results](../figs/mixed_vs_specific_k64.png)
- **Per-layer expert budgets.** Vary retained expert counts by layer and allocate bit width to the surviving experts under one weight budget. Compare with uniform expert counts and precision.
- **Calibration stability.** Main results use one draw for each setup. Repeat with other seeds and budgets to measure how much selection and accuracy vary.
- **Serving measurements.** Most size results are analytic. One packed INT4 checkpoint confirmed 10.60 GB on disk versus 10.61 GB estimated. In a separate pruning-only H100 test, batch-1 throughput was 0.94× baseline and batch 8–64 achieved up to 1.43×. Packed 3-bit memory, throughput, and latency need direct measurement.

---

## Figure catalog

| File | What it shows | Where it belongs |
|---|---|---|
| `figs/main_comparison.png` | Full vs. EASY-EP vs. our method, blended accuracy and size, six four-domain models | Headline |
| `figs/slides/slide3_ours_vs_easyep.png` | Full vs. EASY-EP vs. our method on Qwen3-30B (math k64/k48, science, medical) | Headline |
| `figs/slides/slide8_min_memory_95pct.png` | Smallest Qwen3-30B keeping ≥95% of full math accuracy | Headline |
| `figs/slides/slide7_accuracy_vs_size.png` | AIME 2024 accuracy vs. size, all approaches | Headline |
| `figs/slides/slide5_ablation_8gb.png` | 2×2 GPTQ × heal at 8.8 GB | Why each step matters |
| `figs/gptq_domains.png` | Domain vs. WikiText GPTQ vs. RTN (14.5 GB) | Why each step matters |
| `figs/slides/slide4_matched_8gb_vs_easyep.png` | 8.8 GB: EASY-EP + 3-bit vs. our method on 5 benchmarks | Generalization |
| `figs/small_models_compression.png` | Small MoEs + runtime VRAM fit | Cross-architecture |
| `figs/frontier_6models_grid.png` | Accuracy vs. size, 6 models | Cross-architecture |
| `figs/olmoe_2d_frontier.png` | OLMoE experts × bits grid | Cross-architecture |
| `figs/slides/slide9_scaling_235b.png` | Qwen3-235B at k48 | Scale |
| `figs/ood_coding_cliff.png` | OOD math vs. in-domain code compression | Specialization cost |
| `figs/appendix_partial_domains.png`, `figs/domain_heatmap.png` | Partial-coverage models and per-domain accuracy | Headline detail |
| `figs/q235_expert_budget.png`, `figs/qwen4_vs_official.png`, `figs/minicpm5_vs_2b.png` | Expert budgets and official model baselines | Comparisons |
| `figs/overlap_easyep_top64.png` | Cross-domain expert overlap | Specialization cost |
| `figs/healsel_math.png`, `figs/slides/slide2_router_healing.png` | Router healing on gating/frequency/random | Appendix A |
| `figs/method_overlap_math_top64.png` | Overlap between scoring rules | Appendix A |
| `figs/router_arch_ab.png` | Pruning tolerance + healing, 6 models | Appendix A |
| `figs/slides/slide1_pruning_50pct.png`, `figs/methods_at_k64.png`, `figs/acc_vs_experts.png` | EASY-EP vs. gating/frequency/random | Appendix A |
| `figs/mixed_vs_specific_k64.png` | Mixed-domain vs. per-domain pruning | Appendix A |
| `figs/scale_qat_breakthrough.png` | Scale-QAT rescue vs. regression | Appendix B |
| `figs/scaling_q235_and_law.png` | 235B + within-model KL diagnostic | Appendix B |
| `figs/tv_vs_accuracy_math.png`, `figs/acceptance_matrix.png` | TV screen, speculative acceptance | Appendix B |
| `figs/overlap_vs_demos_*`, `figs/ablation_math_k64.png`, `figs/gate_vs_gnorm_*`, `figs/per_layer_overlap_*`, `figs/token_sim_*`, `figs/importance_*` | Selection stability, score ablation, layer analyses | Expert diagnostics |
| `figs/frontier.png`, `figs/slides/slide6_low_memory_comparison.png` | Full Qwen3-30B frontier; 2-bit comparison | Extra |
