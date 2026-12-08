# Presentation figure outline

Rebuild the slide figures and cross-model charts from saved summaries:

```bash
uv run python -m easyep.viz_slides --out figs/slides
uv run python -m easyep.viz_cross --out figs/
```

| Slide | Figure | Point to make |
|---|---|---|
| Experiment setup | [Calibration and evaluation table](../../docs/VISUAL_GUIDE.md#calibration-and-evaluation) | The standard Qwen3 setup uses 25 calibration questions per domain, with separate evaluation benchmarks. |
| Full vs. EASY-EP vs. our method | [Four-domain comparison](../main_comparison_talk.png) | Weight savings vary by model. Report the largest specialist weight size and the equal-weight domain average. |
| Why heal the router? | [Router healing](slide2_router_healing.png) | Aggressive pruning can cause loops. Fine-tuning the router can recover much of the lost accuracy. |
| Why domain-calibrated GPTQ? | [Matched-size ablation](slide5_ablation_8gb.png) | GPTQ and router healing together improved Qwen3-30B math by 4.9 points and science by 3.8 points at 8.8 GB. |
| How far does it scale? | [Qwen3-235B expert budget](../q235_expert_budget.png) | The 49.5 GB math specialist scored 71.1%. The science and code specialists retained more experts per layer. |
| Does a compressed large model beat a smaller release? | [Official smaller model comparison](../talk_big_vs_small.png) | Compare at similar weight sizes and report domain differences alongside the average. |
| What does specialization cost? | [Cross-domain coding comparison](../ood_coding_cliff.png) | Qwen3-30B's math specialist dropped from 92.1% to 0.6% on HumanEval. The chart also covers Moonlight and DeepSeek-V2-Lite. |
| Discussion and next steps | [Mixed-domain pruning baseline](../mixed_vs_specific_k64.png) | Extend mixed-domain calibration to the full pipeline and test variable expert budgets per layer at matched model size. |

See the [visual guide](../../docs/VISUAL_GUIDE.md) for per-domain scores, grading caveats, and additional figures.
