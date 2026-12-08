# Phase 3 findings log (goal B: accuracy vs memory)

Running notes, newest last. "TV" = mean per-token sampled-distribution TV to the full bf16 model, teacher-forced on
the full model's own generations (phase-2 proxy: TV <= 0.05 always healthy, >= 0.12 always collapsed, but it once
mis-ranked two healthy configs). Memory is analytic (`quant.model_bytes`), non-expert weights bf16 (~3.1 GB floor).
Early screens use asymmetric group-128 RTN fake quantization. Later entries include domain GPTQ, router healing, and a packed INT4 verification.

## 2026-11-25 ~03:30 ET: SNR statistics + first divergence screen

**SNR stats** (`runs/snr/*.npz`, 25 calibration demos per domain, 2/3/4/8 bits):
- Functional SNR (post-training delta / quant noise, on expert outputs) crosses 1 between 3 and 4 bits:
  median 0.12 @2b, 0.70 @3b (80% of experts < 1), 3.3 @4b (0.9% < 1), 705 @8b. 3-bit RTN "erases" post-training
  for most experts.
- Error is very concentrated: top 10% of experts carry 96% of 4-bit output error; layers 43-47 dominate
  (30,000x spread across layers, partly residual-stream growth) -> per-layer normalised objective `errn`.
- Sensitivity is domain-specific: Spearman of per-expert 4-bit error math-science 0.84, math-medical 0.61,
  code-medical 0.50 (same pattern as EASY-EP expert overlap: medical is the outlier).
- Trace-SNR (groupmate's tr(DΣDᵀ)/tr(EΣEᵀ) per projection) and output SNR agree (Spearman 0.83 at 4 bits).

**Divergence screen, math (AIME24, 30 seqs)**:

| ~GB | config | TV |
|---|---|---|
| 61.1 | full bf16 | 0 |
| 32.8 | full q8 | 0.0095 |
| 18.1 | full q4 | 0.0269 |
| 17.9 | k64 q8 | 0.0496 |
| 16.3 | full errn | 0.0231 |
| 16.3 | full snr | 0.0498 |
| 14.5 | full q3 | 0.0515 |
| 14.4 | k96 q4 | 0.0294 |
| 14.5 | full err / errn / errn(mix stats) | 0.0309 / 0.0314 / 0.0329 |
| 14.5 | full snrw / snr | 0.0523 / 0.0762 |
| 12.5 | k80 q4 | 0.0342 |
| 11.6 | k96 q3 | 0.0526 |
| 10.8 | full q2 | 0.1574 (collapse) |
| 10.6 | k64 q4 | 0.0444 |
| 10.2 | k80 q3 | 0.0559 |
| 8.8 | k64 q3 / errn / err / snrw / snr | 0.0662 / 0.0631 / 0.0705 / 0.0621 / 0.0787 |
| 7.0 | k64 q2 | 0.1604 (collapse) |

Reading (TV only, pass@1 pending):
1. >= 18 GB: quantization alone wins (q4 0.027 vs k64·q8 0.050). Pruning half the experts costs more than 4-bit.
2. ~14.5 GB: both "prune 25% + 4-bit" (k96·q4) and error-guided mixed precision on the full model (errn) halve
   the TV of uniform 3-bit. Below ~15 GB combining the two axes is the way.
3. ~10-11 GB: uniform quant collapses (q2); prune more + keep 4-bit (k64·q4, 0.044) beats prune less + 3-bit
   (k96·q3 0.053, k80·q3 0.056).
4. SNR-guided allocation (groupmate's metric) never beats uniform; the trace form (snrw) ~= uniform, the output form
   (snr) is worse. Noise and post-training delta both scale with how much an expert is used, so the ratio throws
   away usage, which is what matters.
5. Domain-specific vs mixed-domain stats for allocation: barely different on math (0.0314 vs 0.0329 at 14.5 GB,
   0.0631 vs 0.0631 at 8.8 GB); on MedQA 0.097 vs 0.106 at 8.8 GB.
6. On a pruned model (8.8 GB) allocation buys little over uniform 3-bit (0.063 vs 0.066).

Science (GPQA-D, 60 seqs): full q8/q4/q3 0.012/0.035/0.067; science k64 q8/q4/q3 0.065/0.059/0.087.
Medical (MedQA, 100 seqs): full q8/q4 0.014/0.044; medical k64 q8/q4 0.069/0.079; at 8.8 GB err/errn/snr/snrw/
errn(mix) = 0.107/0.097/0.122/0.105/0.106.

## 2026-11-25 ~04:00 ET: first screens complete (`runs/divq/*.summary.json`)

**Bit allocation is domain-specific (MedQA, medical-pruned k64 at 8.8 GB):** errn allocation computed from
*medical* calibration stats 0.0966, from mixed stats 0.1058, from *math* stats **0.1502**, uniform 3-bit 0.1047.
Allocating bits with another domain's statistics is worse than not allocating at all. (On math, mixed vs math stats
were nearly tied, consistent with math being close to the "average" domain; medical is the outlier in expert
overlap and in 4-bit error rank correlation.) This is the cleanest "domain statistics matter" result so far.

Remaining grid points: math k48 q8/q4 (14.2/8.7 GB) 0.0718/0.0715; GPQA full q2 0.188, sci k64 q2 0.194;
MedQA full q3 0.085, q2 0.241, med k64 q3/q2 0.105/0.246. MedQA has uniformly higher TV than math at the same
config (shorter answers, more of the text is the model's free-form reasoning), so compare within a benchmark only.

## 2026-11-25 ~04:15 ET: first pass@1

- **medical k64·q4 (10.6 GB): MedQA 84.3** (full bf16 61.1 GB 86.6; medical k64 bf16 32.1 GB 84.7). 5.8x smaller
  for -2.3 points; quantizing the pruned model to 4 bits costs only 0.4 points. 0.2% truncated, 7 min on a B200.
- **medical k64·q3 (8.8 GB): MedQA 83.1** (vs k64·q4 84.3, k64 bf16 84.7). 6.9x smaller than full for -3.5 points.
  Uniform 3-bit on a pruned model still works on MedQA despite median functional SNR < 1 at 3 bits.
- **full bf16 on the shifted math suite: MATH-500 97.0, GSM8K 96.5** (14 min). Both near ceiling, so they will
  mainly detect breakage rather than rank healthy configs; AIME/HMMT remain the discriminating math benchmarks.
- **science k64·q3 (8.8 GB): GPQA-D 59.6** (science k64 bf16 63.0, full 63.3; 4 samples x 198, so ~±2 points).
- **full q8 (32.8 GB): AIME24 78.3** vs bf16 84.2. Suspicious: q8 has the lowest TV of any config (0.0095) and 8-bit
  RTN g128 should be ~lossless. 30 problems x 8 samples has ~±3-4 points of noise (problem-level clustering), so
  this is ~1.5-2 SE. **Watch item**: if AIME25/HMMT25 (and GPQA/MedQA) also drop, suspect the fake-quant
  checkpoint path rather than quantization itself (e.g. compare one layer's weights in the written checkpoint
  against fake_quant of the original).

## 2026-11-25 ~05:30 ET: math sweep screen (joint prune + errn allocation, `runs/divq/sweep_aime24.summary.json`)

Best TV per budget (AIME24): 18.1 GB full q4 0.027 · 16.3 full+errn 0.023 · 14.4 k96 q4 0.029 (full+errn 0.031,
full q3 0.052) · 12.5 k96+errn 0.033 (k80 q4 0.034; full+errn at 13.0 GB only 0.043) · 11.6 k96+errn 0.039
(k96 q3 0.053) · 11.0 k80+errn 0.042 · 10.6 k64 q4 0.044-0.048 · 10.2 k80+errn 0.047 (k80 q3 0.056) ·
9.7 k64+errn 0.059 · 8.8 k64+snrw/errn 0.062/0.063 · 8.0 k48+errn 0.080 · 7.4 k48 q3 0.085 (k48+errn 0.093).

- **The optimal keep-count falls smoothly with the budget** (128 -> 96 -> 80 -> 64 -> 48). Neither axis alone is on
  the frontier below ~16 GB.
- **Allocation helps in the 3-4 average-bit regime and hurts near the 2-bit floor** (full+errn at 12.0 GB 0.070,
  k96+errn at 10.0 GB 0.071, k48+errn at 7.4 GB worse than uniform q3): when the budget forces many 2-bit experts,
  error-guided choice can't save them. Practical rule: prune until the kept experts can average >= 3 bits, then
  allocate.
- Everything >= ~10.2 GB is below the phase-2 "always healthy" TV line (0.05): ~6x compression of a 61 GB model.
- Run-to-run reproducibility of TV across jobs: identical configs agree to 3 decimals except k64 q4 (0.0444 vs
  0.0480, batched vs unbatched forward); treat TV differences < ~0.004 as noise.
- Queued pass@1 for k96+errn@11.6, k80+errn@10.2, full+errn@16.3 (AIME24/25, HMMT25).

## 2026-11-25 ~06:00 ET: science sweep screen (GPQA-D, 60 seqs) replicates the math frontier

Best TV per budget: 18.1 GB full q4 0.035 · 16.3 full+errn 0.030 · 14.4/14.5 k96 q4 0.039 = full+errn 0.039
(full q3 0.067) · 12.5 k80 q4 0.041 = k96+errn 0.041 (full+errn @13.0 0.057) · 11.6 k96+errn 0.051 (k96 q3 0.069)
· 11.0 k80+errn 0.049 · 10.6 k64 q4 0.059 · 10.2 k80+errn 0.060 (k80 q3 0.070) · 9.7 k64+errn 0.074 ·
8.8 k64+errn 0.085 ~ k64 q3 0.087 · 7.4 k48 q3 0.112 < k48+errn 0.116.

Same three regularities as math: (1) optimal keep-count falls with the budget; (2) errn allocation beats uniform
when the average lands between 3 and 4 bits and stops helping (or hurts) near the 2-bit floor; (3) at ~13 GB
pruning to 96 experts + allocation beats allocating on all 128. GPQA TVs run ~1.3x math TVs at the same config.
- **pass@1 confirms cross-domain allocation damage (MedQA, medical-pruned k64, 8.8 GB):** bits allocated from
  *math* statistics **73.2** vs uniform 3-bit 83.1 (-9.9; MedQA n=1273, SE ~1.2). The TV screen predicted the
  ordering (0.150 vs 0.105). Medical-stats allocation (TV 0.097) is still running. Mixed-precision allocation is
  domain-specific: calibrate it on the target domain or don't do it.

## 2026-11-25 ~06:30 ET: medical sweep screen (MedQA, 100 seqs): third replication

18.1 GB full q4 0.044 · 16.3 full+errn 0.039 · 14.4/14.5 k96 q4 0.049 = full+errn 0.049 (full q3 0.085) ·
12.5 k96+errn 0.055 = k80 q4 0.055 (full+errn @13.0 0.070) · 11.6 k96+errn 0.063 (k96 q3 0.088) · 11.0 k80+errn
0.063 · 10.6 k64 q4 0.079 · 10.2 k80+errn 0.073 (k80 q3 0.091) · 9.7 k64+errn 0.085 · 8.8 k64+errn 0.097 (q3 0.105)
· 7.4 k48 q3 0.138 ~ k48+errn 0.137. Same three regularities in all three domains.

MedQA TV vs measured pass@1 so far (medical k64): q4 0.079 -> 84.3, q3 0.105 -> 83.1, math-stats errn 0.150 -> 73.2.
- **medical-stats errn allocation (8.8 GB): MedQA 84.6**, paired against the same 1273 questions:
  vs uniform q3 @8.8 +1.5 (95% CI [-0.2,+3.3], McNemar p=0.12; suggestive, not significant) · vs math-stats errn
  @8.8 +11.4 ([+9.3,+13.7], p=3e-23) · vs k64 q4 @10.6 +0.3 (p=0.76) · vs k64 bf16 @32.1 -0.1 (p=1).
  **A domain-calibrated 8.8 GB model is statistically indistinguishable from the 32 GB pruned bf16 model** (and 2.0
  points below the 61 GB full model, 86.6); the same allocation calibrated on the wrong domain loses 11 points.
  Uniform q3 -> math-stats errn: -9.9 ([+7.6,+12.2] the other way, p=5e-17).

## 2026-11-27 ~14:00 ET: measured frontier (~90 evals landed), paired tests (`easyep.paired`, problem-level bootstrap)

**H1 (q8 watch item) resolved: the quant pipeline is fine; full-bf16 AIME24 (84.2) is the lucky outlier.** full q8 vs
bf16 on AIME24+25+HMMT25 pooled: 67.6 vs 67.6 (diff 0.00, [-2.9,+3.1]); AIME25 73.8 vs 69.2, HMMT 50.8 vs 49.6,
GPQA 62.5 vs 63.3, MedQA 86.4 vs 86.6, MATH-500/GSM8K 96.2/96.6 vs 97.0/96.5. Every quantized full model (q8/q4/q3)
scores ~78 on AIME24, so treat AIME24 differences vs bf16 with care; always pool the three math benches.

**Uniform quantization of the full model** (pooled diffs vs bf16): q4 18.1 GB: math -1.3 [-3.9,+1.4], GPQA -0.6,
MedQA -0.5, MATH-500+GSM8K -0.5 → ~lossless. q3 14.5 GB: GPQA -2.9 (p=0.08), MedQA -1.2 (p=0.11), MATH500+GSM8K
-0.3. q2 10.8 GB: AIME24 14.2 (collapse).

**Measured frontier (pass@1; full bf16 61.1 GB = math 67.6 (mean AIME24/25/HMMT25), GPQA 63.3, MedQA 86.6):**

| GB | math (AIME24/25/HMMT mean) | GPQA-D (science-pruned) | MedQA (medical-pruned) |
|---|---|---|---|
| 18.1 full q4 | 66.4 | 62.6 | 86.2 |
| 16.3 full+errn | (AIME25 71.3, HMMT 49.2) | — | 87.4 |
| 14.5 full+errn / full q3 | 66.0* / — | 63.5 / 60.4 | 87.1 / 85.5 |
| 14.4 k96 q4 | (AIME25 67.5, HMMT 50.4) | 63.6 | 85.9 |
| 12.5 k96+errn / k80 q4 | — | 63.8 / 61.2 | 85.4 / 85.5 |
| 11.6 k96+errn / k96 q3 | 65.6 / pending | 62.8 / pending | 85.9 / 86.1 |
| 11.0 k80+errn | — | **65.2** | 85.8 |
| 10.6 k64 q4 | 61.7 | 61.5 | 84.3 |
| 10.2 k80+errn / k80 q3 | **64.7** / pending | 63.0 / 62.4 | **85.7** / 84.4 |
| 9.7 k64+errn | — | 62.4 | 85.2 |
| 8.8 k64+errn / k64 q3 | 56.8 / 59.7 | pending / 59.6 | 84.6 / 83.1 |
| 8.7 k48 q4 | — | timeout | 82.2 |
| 7.4-8.0 k48 q3 / k48+errn@8.0 | — | timeout | 79.7 / 80.2 |
(*AIME24+HMMT only for the paired test: 64.8 vs full q3 62.5.)

- **~10 GB (6x smaller) holds up in all three domains**: k80+errn@10.2 vs full bf16 is math -2.9 ([-6.1,0.0]),
  GPQA -0.3 ([-3.4,+2.9]), MedQA -0.9 ([-2.4,+0.5]). Below ~9 GB accuracy starts to fall (MedQA k64+errn@8.8 -2.0,
  p=0.02; math k64 q3 -7.9, p<0.001; k48 MedQA ~80).
- **The divergence screen's keep-count rule holds on pass@1**: at ~10.2-10.6 GB, prune to 80 + allocate beats
  prune to 64 + uniform 4-bit: math +3.1 ([-0.1,+6.5]), GPQA +1.5 ([-1.5,+4.6]), MedQA +1.4 ([-0.2,+3.0]).
- MATH-500/GSM8K stay near ceiling (k96 q4 is -1.2, p<0.001 but only because n=1819); they detect breakage only.

**H2 (errn allocation vs uniform 3-bit at matched keep-count and memory), 8 matched pairs:**
medical k64@8.8 +1.5 (p=0.10), k80@10.2 +1.3 (p=0.11), k96@11.6 -0.2, full@14.5 **+1.7 (p=0.03)**; science
k80@10.2 +0.6, full@14.5 +3.2 (p=0.06); math full@14.5 +2.3 (p=0.14), **math k64@8.8 -2.9 (p=0.07)**.
**Pooled (inverse-variance): +0.96 ± 0.68 points (z=2.75); MCQ domains only +1.10 ± 0.72 (z=2.98).** Allocation
helps by ~1 point on average, but each pair alone is underpowered. The exception is math k64@8.8: truncation
rises from 0.16-0.34 (uniform q3) to 0.27-0.40 (looping). It is *not* simply the 2-bit share: that allocation has
25% of experts at 2 bits, while math k80+errn@10.2 has 31% and is fine (64.7, truncation 0.01-0.13). More likely the
math k64 model is already fragile (bf16 k64 truncation 0.20-0.26, vs 0.01-0.10 for the full model), and allocation
moves bits off experts that matter for long generations but not for the short calibration traces. The screen had it
as a tie (0.063 vs 0.066), so the teacher-forced proxy misses this loop failure mode.

**Queued 2026-11-27 (hypothesis batch, `run_frontier.sh retry|pairs|demos|hyp`):** retries of engine-init failures
and timeouts; H2 matched halves (math k80/k96 q3, science k64 errn@8.8, science k96 q3); H5 SNR stats from 3/5/10
demos (math, medical; `demoscreen` stage once done); one `hyp` screen per domain (20-21 configs): H3 3x3 cross-domain
stats @8.8, H4 pruning-domain x allocation-domain, H6 per-layer bits (`layer`: errn's layer mean is ~flat, so this
uses raw err, i.e. late-layer protection: ~2 bits early -> 4-8 bits in layers 37-47), H7 usage-only (`use`), H8
EASY-EP importance as allocator (`imp`).

## 2026-11-27 ~20:00 ET: hypothesis screens (`runs/divq/hyp_{aime24,medqa_test}.summary.json`; GPQA pending)

Sampled TV vs the full model (lower = better); each domain's own EASY-EP pruning unless noted.

| config | AIME24 | MedQA |
|---|---|---|
| k64 uniform q3 (8.8 GB) | 0.066 | 0.105 |
| k64 errn, own-domain stats | 0.063 | 0.097 |
| k64 errn, science stats | 0.069 | 0.108 |
| k64 errn, mixed stats | 0.063 | 0.106 |
| k64 errn, math↔medical stats (other outlier) | 0.094 | 0.151 |
| k64 **layer** (per-layer bits, raw err) | 0.086 | 0.138 |
| k64 **use** (routing usage only) | 0.064 | 0.092 |
| k64 **imp** (EASY-EP scores) | **0.057** | **0.092** |
| k80 q3 / errn / layer / use / imp (10.2 GB) | 0.056 / 0.047 / 0.077 / 0.046 / **0.046** | 0.091 / 0.073 / 0.124 / **0.068** / 0.069 |
| full q3 / errn / layer / use / imp (14.5 GB) | 0.052 / 0.032 / 0.073 / 0.030 / **0.030** | 0.085 / 0.049 / 0.119 / 0.046 / **0.045** |
| other-domain-pruned k64, q3 / own stats / other stats | 0.228 / 0.228 / 0.223 | 0.277 / 0.275 / 0.283 |

- **H7/H8: allocation needs no quantization measurements.** Allocating bits by routing usage (`use`, gate² mass)
  or by the EASY-EP importance score already computed for pruning (`imp`), with a generic 4^-b error curve, matches
  or beats the measured-error allocator (errn) at all 6 (budget, domain) points; the gap is largest at 8.8 GB
  (AIME24 imp 0.057 vs errn 0.063). This fits the SNR failure story: what matters is how much the domain uses an
  expert, not how quantization-sensitive its weights are. Practical upshot: EASY-EP's own scores do pruning *and*
  bit allocation, with no base model and no extra calibration pass. pass@1 queued (`impeval` stage).
- **H6: per-layer allocation hurts.** Protecting the late layers (2 bits early -> 4-8 bits late) is worse than
  uniform 3-bit everywhere (AIME24 0.086 vs 0.066; MedQA 0.138 vs 0.105). Errn's layer means are ~flat, so its gain
  is all *within-layer* expert choice; starving early layers is harmful.
- **H3: cross-domain stats damage is asymmetric and tracks domain similarity.** Medical stats on math cost +0.031
  over own stats (0.094 vs 0.063); math stats on medical cost +0.054 (0.151 vs 0.097). Science stats are ~uniform in
  both domains (slightly worse); mixed stats ≈ own on math, ≈ uniform on medical. Any allocation from a dissimilar
  domain is worse than uniform bits.
- **H4: which experts you keep dominates how you quantize them.** A model pruned for the other domain is collapsed
  (TV 0.22-0.28) whatever bits it gets (own vs other stats differ by <0.01). Bit allocation is a second-order
  refinement (0.01-0.05 TV) on top of the right expert set.

## 2026-11-27 ~23:00 ET: GPQA hyp screen + first imp/use pass@1. The screen's imp/use ranking does not hold

**GPQA hyp screen** (`hyp_gpqa_diamond`) repeats the AIME24/MedQA pattern: at 8.8/10.2/14.5 GB imp 0.071/0.056/0.037,
use 0.079/0.056/0.038, errn 0.085/0.060/0.039, uniform q3 0.086/0.070/0.067; layer worse than uniform (0.114/0.098/
0.096). Cross-domain stats on science-pruned k64: math 0.107, medical 0.104 vs own 0.085 (uniform 0.086). H4 again:
medical-pruned k64 on GPQA 0.17-0.18 regardless of stats.

**pass@1 (MedQA, paired, n=1273):**

| comparison | diff | 95% CI | p |
|---|---|---|---|
| k80 imp@10.2 vs k80 errn@10.2 | -0.6 | [-2.1,+0.9] | 0.46 |
| k80 use@10.2 vs k80 errn@10.2 | **-1.6** | [-3.1,-0.2] | 0.03 |
| full imp@14.5 vs full errn@14.5 | -0.6 | [-1.7,+0.6] | 0.41 |
| k80 imp@10.2 vs k80 q3 | +0.6 | [-0.9,+2.1] | 0.44 |
| k80 use@10.2 vs k80 q3 | -0.4 | [-2.0,+1.3] | 0.68 |
| full imp@14.5 vs full q3 | +1.1 | [-0.3,+2.5] | 0.14 |

So on MedQA accuracy the order is errn ≥ imp ≥ uniform ≈ use, the *opposite* of the TV screen's order between errn and
imp/use (TV 0.073 vs 0.069/0.068 at 10.2 GB). **Retract the 20:00 "allocation needs no quantization measurements"
reading** until the math/GPQA imp evals land; for now: measured error (errn) is the best allocator on pass@1, the
importance score recovers about half of its gain over uniform, usage alone recovers none.

**How far to trust the screen (TV vs pass@1 over all configs with both, Spearman):** MedQA -0.86 (n=24; -0.79 among
healthy TV<0.12), GPQA -0.49 (n=14), AIME24 -0.41 (n=10; -0.18 healthy). TV is reliable for coarse decisions (collapse,
budget level, keep-count, wrong-domain stats: all confirmed by pass@1) but not for ranking allocators whose TVs differ
by < ~0.01. That is the second time (after phase 2's "without token weight") that a lower-TV config scored worse.
A plausible mechanism: imp/use spread bits by usage, which minimises *average* per-token error on teacher-forced text,
while errn protects experts with large output error per routed token, which matter for the rarer, decisive tokens.

## 2026-11-28 ~09:00 ET: allocator verdict across all three domains + full matched-memory H2

All pairs are problem-level paired bootstraps (`easyep.paired`, raw output in `$WORK/paired_h2_q{3,4}.json`).

**imp (EASY-EP score allocation, no quantization measurements) vs errn and vs uniform q3, same memory:**

| config | vs errn | vs uniform q3 |
|---|---|---|
| math k80 @10.2 (AIME24/25+HMMT, n=90) | -0.6 [-3.6,+2.6] | **+3.3** [+0.1,+6.8] p=0.048 |
| science k80 @10.2 (GPQA, n=198) | -0.8 [-3.7,+2.2] | -0.1 |
| medical k80 @10.2 (MedQA, n=1273) | -0.6 | +0.6 |
| medical k64 @8.8 | -0.5 | +1.0 |
| medical full @14.5 | -0.6 | +1.1 |
| **pooled (5)** | **-0.57 ± 0.76 (z=-1.5)** | **+0.97 ± 0.83 (z=2.3)** |

Verdict: imp sits between uniform and errn in every domain. It gets most of errn's gain with zero
quantization-sensitivity measurements (just the pruning scores you already have), but errn is never beaten.
The screen's "imp ≥ errn" call (20:00 ET) is definitively retracted. Usage-only stays ruled out (MedQA -1.6 vs errn).

**H2, errn vs uniform q3 at the same memory, now 12 pairs (every domain × k64/k80/k96/full):** pooled
**+1.07 ± 0.62 (z=3.37)**. Per pair: math +3.9 (k80, p=0.01), +2.1 (k96), +1.9 (full), -2.9 (k64, the looping
exception); GPQA +0.6/+0.6/+0.3/+3.2 (full p=0.06); MedQA +1.5/+1.3/-0.2/+1.7 (full p=0.03). 10 of 12 positive.

**errn at ~3.5 bits vs uniform q4 (errn uses 0.9-1.9 GB *less*, 9 pairs):** pooled +0.56 ± 0.58 (z=1.9).
So errn matches or beats q4 while saving ~10% of memory: full 16.3 vs 18.1 GB math 66.8 vs 66.4, MedQA 87.4 vs 86.2;
science k80 11.0 vs 12.5 GB 65.2 vs 61.2 (p=0.004); one negative (science full 61.5 vs 62.6, n.s.).
The gain from allocation shrinks as the average bit-width grows (+1.1 at 3 bits, +0.6 at 3.5 bits vs 4), as expected.

**Other new points:** full q3 AIME25 completes full-q3 math pooled at 64.0 (q4 66.4, errn-14.5 66.0).
math k96 q3 (AIME25/HMMT) 56.7 vs errn-11.6 58.8. science k96 q3 62.5, k64 errn-8.8 60.2 (vs q3 59.6).

**Running:** H5 demo-count screens (errn from n=3/5/10 calibration problems vs n=25, math 9732919, medical 9732928);
math k64 imp@8.8 AIME24 re-run with a 5 h limit (9732929; the 3 h run timed out, k64 at 8.8 GB loops);
its AIME25/HMMT halves are running; science k48 q4 / errn-8.0 GPQA. Queued (`impmore`): full imp@14.5 math (9733168-70)
and GPQA (9733204), math k80 errn@11.0 x3 (9733205,06,39).

## 2026-11-28 ~10:30 ET: math k96 q3 AIME24 landed

math k96 errn@11.6 vs q3 over all three math benches: 65.6 vs 64.7, +0.8 [-1.5,+3.2] (was +2.1 on AIME25/HMMT only;
AIME24 alone -1.7). H2 12-pair pooled updates to **+1.01 ± 0.61 (z=3.21)**; still 10 of 12 positive.

## 2026-11-28 ~11:30 ET: a-priori damage predictor from calibration statistics alone (`easyep.predict`)

Reframing agreed with the user: contribution = (b) predict how any compression (drop experts, drop bits, both)
will hurt a domain *before* running it, and (a) a compression method that optimises that prediction.

Predictor: `damage_w(C, d) = alpha * sum_l [sum_{e dropped} outY_le / sum_e outY_le] + sum_l [sum_{e kept at b} outE_le(b) / sum_e outY_le]`
with domain-d stats from `$WORK/snr/<d>.npz` (25 calibration examples, full model only). No forward pass on the
compressed model, no generation. Scored on 214 (config, bench) cells = every eval we have: EASY-EP/gating/frequency/
random/gnorm/gs pruning at 32-96 experts, uniform and allocated quantization, both, and cross-domain cells.

| Spearman(-predictor, pass@1) | AIME24 | AIME25 | HMMT25 | GPQA-D | MedQA |
|---|---|---|---|---|---|
| unweighted (alpha=1) | 0.75 | 0.79 | 0.80 | 0.82 | 0.89 |
| **alpha=10** | **0.92** | **0.93** | **0.92** | **0.83** | **0.96** |
| TV screen, same configs (needs a forward pass per config) | 0.90 | 0.95 | 0.92 | 0.81 | 0.92 |

- **alpha matters, and is stable:** dropping an expert hurts ~10x more than RTN noise of the same output energy
  (structured error + routing shift vs ~random noise). Flat optimum for alpha 3-30; leave-one-domain-out picks 5/10/5
  and scores 0.92-0.93 math, 0.83 GPQA, 0.96 MedQA on the held-out domain. Unweighted, collapsed gating/frequency
  pruning (k64-80, pass@1 1-8) ranks *less* damaged than working 3-bit models.
- **Healthy configs only** (pass@1 >= 0.8x full): AIME24 0.76, AIME25 0.89, HMMT 0.67, GPQA 0.66, MedQA 0.93; on the
  subset with TV it ties or beats TV (AIME24 0.72 vs 0.56, GPQA 0.64 vs 0.59, MedQA 0.92 vs 0.86).
- **Cross-domain matrix predicted in order** (k64, damage_w / pass@1): math-pruned 18.7/77.1 AIME24, 90.6/48.9 GPQA,
  197/20.4 MedQA; medical-pruned 19.7/84.7 MedQA, 86.5/27.9 GPQA, 198/3.8 AIME24; science-pruned 22-44 everywhere
  (63.0/68.3/81.8, transfers broadly). Rough scale: ~20 = near-full, ~40 = small loss, ~90 = large loss, ~200 = collapse.
- Caveats: alpha is one parameter fit on the same 214 cells (but LODO holds); much of the rank correlation is
  collapsed-vs-working; within-healthy rho on GPQA/HMMT (~0.66) is limited by eval noise (±3 math points); the
  known blind spot is long-horizon looping (math k64 errn@8.8 predicted *better* than k64 q3, measured -2.9).
  Stats are from the uncompressed model, so interactions (compounding errors, router renormalisation) are ignored.

## 2026-11-28 ~13:00 ET: predictor revised (EASY-EP drop term, 2-bit weight) + joint drop-or-quantize method

**Goodhart check.** With outY as the drop term, the predictor ranks math gnorm k64 (pass@1 41.9) as *half* the
damage of EASY-EP k64 (62.2): gnorm keeps exactly the experts with the largest gate x output norm, i.e. it is the
outY-optimal selection. Any method optimising that predictor would rediscover gnorm. Replacing the drop term by the
(token-weighted) EASY-EP score keeps the overall fit (pass@1 mean rho 0.90) and ranks gnorm below EASY-EP (barely:
18.5 vs 17.0 at alpha=10). No sum-of-scores term captures the gnorm/no-token-weight failure strongly; it remains the
known blind spot together with looping.

**2-bit weight.** Against the divergence screens (264 cells, where 2-bit-heavy allocations are common), the
predictor with alpha=3 and beta=2 (2-bit error x2) agrees with TV at rho 0.92/0.97/0.98 (AIME24/GPQA/MedQA). pass@1
alone can't pin alpha/beta (mean rho 0.89-0.90 for every pair tried), the screens can. With alpha=10, beta=1 the joint
solver wanted k80 @ 8.8 GB with 67% 2-bit experts; the screen already shows k80 @ 9.0 GB worse than k64 @ 8.8 in all
three domains, so that setting was out of its fitted range.

**The predictor reproduces the measured keep-count ladder a priori.** Minimising alpha=3/beta=2 damage over M picks
48 / 64 / 80 / 88 experts at 7.4 / 8.8 / 10.2 / 11.6 GB in math, science and medical alike: the same ladder the
screens and pass@1 found empirically (only 11.6 GB differs: 88 vs the 96 we evaluated). It also gives fewer experts
2 bits than errn (math 8.8 GB: 16% vs 25%; the errn config is the one that loops).

**Method = joint drop-or-quantize** (`easyep.alloc --drop-weight 3 --bit2-weight 2 --keep-per-layer ...`): one
Lagrangian picks M, which experts, and their bits. Same M in every layer (vLLM needs one num_experts per
checkpoint). Its expert sets overlap EASY-EP's 99.8%, so the differences from EASY-EP-then-errn are the bits
(2-bit penalised) and M. Screens submitted for 3 domains x 4 budgets vs errn and uniform q3 at the same memory:
math 9736969, science 9736973, medical 9736975 (`run_frontier.sh joint`). Test in `tests/test_tiny.py`.

**Ops note (~13:30 ET).** GPUs we hold run at their 300 W cap (saturated), but most scavenger jobs land on RTX PRO
6000 Max-Q cards, ~2x slower than B200, and 5 running jobs were certain to time out with no output (vLLM writes
nothing on TIMEOUT): science k48 q4 / errn-8.0 GPQA (18% after 2.3 h of 4 h), math k64 imp@8.8 AIME25/HMMT (50% at
2 h of 3 h), math k64 q4 MATH-500+GSM8K. Cancelled them; resubmitted math k64 imp AIME25/HMMT (5 h: 9737929/30) and
k64 q4 broad (7 h: 9737932). Science k48 GPQA pair dropped for now (~13 h each on Max-Q; the 7.4 GB joint screen
covers that budget). Raised pending limits: math evals 5 h, GPQA 4 h, divergence screens 4 h.

## 2026-11-28 ~15:00 ET: joint screen, math (AIME24, n=30 seqs)

| budget | joint (alpha=3, beta=2) | EASY-EP + errn | EASY-EP + uniform q3 |
|---|---|---|---|
| 11.6 GB | k88 0.0389 | k96 0.0388 | k96 0.0525 |
| 10.2 GB | k80 **0.0459** | k80 0.0469 | k80 0.0558 |
| 8.8 GB | k64 0.0638 | k64 0.0632 | k64 0.0662 |
| 7.4 GB | k48 **0.1218** | k48 0.0925 | k48 0.0854 |

Joint ties errn at 8.8-11.6 GB (k88 matches k96 with 8 fewer experts) and is much worse at 7.4 GB. The cause is the
expert set, not the bits: the joint bits are *closer* to uniform than errn's (k48: 2-bit 254 vs 414, 4-bit 320 vs
475) yet TV is far worse, and the only other difference is 29 swapped experts (98.7% overlap). The solver drops
borderline experts (score rank ~46, outY rank ~41, mostly layers 29-47) that are expensive to quantize and adds cheaper
ones (score rank ~49, outY rank ~58). Near the k48 cliff, letting quantization cost pick which borderline experts
survive is harmful: the token-weighted score is the better judge of *which*; the objective should pick only *how many*
and the bits. Also note at 7.4 GB uniform q3 beats errn (0.085 vs 0.093).

Variant `--by-score` (experts = top-M by EASY-EP score; objective picks M and bits, beta=2) screened on math at
7.4/8.8/10.2 GB (9738664). Science/medical joint screens still running (9736973, 9736975).

## 2026-11-28 ~15:15 ET: pivot: the joint allocator is not a rigorous result; four new techniques

User call: the joint drop-or-quantize result rests on a 30-sequence TV proxy, weights fit to that same proxy, and
~1-point effects, against the weakest quantizer (RTN). All queued jobs cancelled. New techniques, all judged by paired
pass@1 against existing baselines (screens only to rule out collapse):

- **A. Domain-calibrated GPTQ** (`easyep.gptq`, `GPTQ=<domain>|wikitext2 BITS=b slurm/eval.sbatch`): sequential
  layer-wise GPTQ of the routed experts, Hessians sum g^2 x x^T over calibration tokens routed to each expert (gate/up
  from layer inputs, down from activations of the already-quantized gate/up), quantized-input propagation, same
  storage grid as RTN (memory accounting unchanged). Tests: identity Hessian == RTN exactly; beats RTN on correlated
  inputs; layer runner reproduces the HF forward; CLI end-to-end with pruning. On the real model it runs ~2 s/layer
  on a B200; in-sample MoE-output error at 3 bits 0.02-0.05 vs RTN 0.06-0.11, at 2 bits 0.20-0.26 vs 0.48-0.54.
  Round 1 (`run_frontier.sh gptq`, 9739449-58): full model 3-bit with math/science (160k tokens), medical (57k = all
  it has) and WikiText-2 at 160k and 57k (matched-token generic controls), all five benchmarks (cross-domain too);
  2-bit on MedQA (medical vs WikiText 57k) and GPQA (science vs WikiText 160k). Baselines: full_q3 RTN, bf16.
- **B/D. Distillation healing** (`easyep.heal`, written by a subagent, reviewed/integrated): forward KL(teacher ||
  student) on completion tokens of the domain calibration set, chunked lm_head (no full-vocab logits), trainable
  groups router (full fine-tune, fp32 master) / attention LoRA / expert LoRA (merged on save; expert LoRA leaves the
  quantization grid, flagged). Best-val-KL state saved. `HEAL=<groups> slurm/eval.sbatch` (B200 only).
- **C. Expert merging** (`easyep.merge`, subagent): dropped experts folded into the most output-similar kept expert
  after neuron alignment (activation correlation; greedy matching because scipy isn't in the HF env), usage-weighted
  average; reduces exactly to pruning at zero dropped usage (tested). `MERGE=1 slurm/eval.sbatch`.
- Round 1 heal/merge (`run_frontier.sh healmerge`, 9739489-94), at k48 where EASY-EP collapses (math pooled 35.7):
  merge math k48 / medical k48; heal router, router+attn, router+attn+experts on math k48; heal router medical k48.
  Caveats known up front: only 25 calibration sequences per domain (20 train / 5 val for healing), so LoRA healing
  may overfit (val KL guards); merging probes are uniform tokens, not routed tokens; assignment is unbalanced.

## 2026-11-28 ~15:40 ET: first GPTQ results (MedQA)

| full model | MedQA |
|---|---|
| bf16 | 86.6 |
| RTN q4 / q3 | 86.2 / 85.5 |
| GPTQ 3-bit, WikiText-2 57k tokens | **83.7** |
| GPTQ 2-bit, medical 57k tokens | 63.1 (2% truncated, 2x longer answers) |

Generic-calibrated GPTQ is *worse* than RTN on MedQA at 3 bits (paired numbers below). GPTQ fits the calibration
distribution; on out-of-distribution text its error compensation can hurt. Pending the medical-calibrated 3-bit
counterpart (inside the all-benchmark job 9739452) and WikiText 2-bit (9739456). Heal router math k48 trains at
~5.5 s/step (200 steps ~20 min), train KL 0.02 at step 45.

## 2026-11-28 ~17:30 ET: router healing rescues math k48; domain calibration is what makes GPTQ work

**Router healing (math k48, bf16 experts).** We distilled the full model into the router weights only (4.7M params,
fp32 master; forward KL on completion tokens). The data was 20 AIME-2023 calibration sequences, with 5 held out
for validation; there is no eval leakage. Training ran 200 steps, about 20 min on one B200.
- Val KL fell from 0.095 to 0.044 and was still falling at step 200 (best step = last).
- Paired over AIME24+25+HMMT25 (n=90 problems × 8 samples):

| config | GB | pass@1 | truncated | vs unhealed k48 | vs full_q3 | vs bf16 |
|---|---|---|---|---|---|---|
| math_easyep_k48 | 24.8 | 35.7 | 81-91% | | | |
| + heal router 200 | 24.8 | **63.3** | 7-24% | **+27.6 [+21.5, +33.8] p<0.001** | −0.7 [−4.0, +2.5] p=0.73 | −4.3 [−8.1, −0.7] p=0.02 |

The collapse of aggressive EASY-EP pruning on math is mostly a *routing* failure, not missing capacity. The pruned
model loops until the 32K limit; renormalising top-8 over the survivors with the original router weights is the
problem. Retraining the router alone on 20 sequences removes most of it.

This is not a frontier win yet: bf16 k48 (24.8 GB) only matches full_q3 (14.5 GB). Round 2 (`healq`) tests whether
it composes with 3-bit experts:
- 9745631: math k64 q3 + heal, 8.8 GB, vs math_easyep_k64_q3 at 59.7.
- 9745632: math k48 q3 + heal, 7.4 GB.
- 9745633 / 9745635: math k64 domain-GPTQ 3-bit ± heal. Together with the jobs above this gives the 2×2 {RTN,
  GPTQ} × {heal, no heal}.
- 9745638: medical k48 q3 + heal, vs medical_easyep_k48_q3 at 79.7.
- 9745639: science k48 q3 + heal. Its unhealed baseline was never evaluated, so 9745641 runs it now.

**GPTQ, full model at 3 bits, paired.** Calibration tokens are matched within each pair.

| calibration | in-domain benchmark | domain GPTQ | WikiText GPTQ | RTN q3 | bf16 | domain vs WikiText | domain vs RTN |
|---|---|---|---|---|---|---|---|
| medical 57k | MedQA | 86.4 | 83.7 | 85.5 | 86.6 | +2.67 [+1.10, +4.24] p=0.001 | +0.94 p=0.22 |
| science 160k | GPQA-D | 63.1 | 61.0 | 60.4 | 63.3 | +2.15 p=0.16 | +2.78 [0.00, +5.68] p=0.057 |
| math 160k | AIME/HMMT | 65.1 | 63.6 | 64.0 | 67.6 | +1.53 p=0.36 | +1.11 p=0.48 |
| **pooled (3)** | | | | | | **+2.39 ± 1.27 (z=3.69)** | **+1.29 ± 1.19 (z=2.12)** |

- Generic (WikiText) GPTQ is no better than RTN: −0.65 [−2.03, +0.70] over all 5 benchmarks.
- Calibration on the target domain is what turns GPTQ into a gain. Medical-calibrated 3-bit is indistinguishable
  from bf16 on MedQA (−0.24, p=0.78).
- Off-domain cost is nil:
  - medical-calibrated GPTQ on math+GPQA: +0.26 vs RTN;
  - science-calibrated GPTQ on math+MedQA: −0.48;
  - math-calibrated GPTQ on GPQA+MedQA: +0.83 vs RTN, and +1.50 (p=0.047) vs WikiText-calibrated.
- A domain-calibrated 3-bit model is therefore a free upgrade over RTN for that domain. It is not a specialist that
  trades away other domains.
- Pending: the 2-bit pairs. WikiText 2-bit MedQA (9739456) is close to its 4 h limit and may time out with no
  output. Science 2-bit on GPQA is 44.2 vs bf16 63.3.

## 2026-11-28 ~18:30 ET: medical healing is small; merging and generic 2-bit loop (no numbers, jobs killed)

**Medical k48, router healing (MedQA, n=1273, paired).**

| config | GB | MedQA | vs unhealed | vs reference |
|---|---|---|---|---|
| medical_easyep_k48 + heal router | 24.8 | 82.7 | +1.81 [+0.16, +3.53] p=0.035 | vs bf16 −3.93 p<0.001 |
| medical_easyep_k48_q3 + heal router | 7.4 | 80.4 | +0.63 p=0.53 | vs k64_q3 (8.8 GB) −2.75 p=0.004; vs full_q3 −5.11 |

Healing helps in proportion to how much the pruned model *loops*. Math k48 was 81-91% truncated, and healing gave
+27.6. Medical k48 is only 1.6% truncated: it loses MedQA by answering wrong, not by looping, and healing gives
+1.8.

The router also overfits 20 calibration sequences:
- Medical: best val KL at step 100-125 of 200.
- Medical q3: val KL 0.135 vs train 0.037.
- Medical has only 25 calibration examples. More calibration text is the obvious lever, but it is unsupported here.

The medical frontier is unchanged: at 7.4 GB, healed k48 q3 is still worse than k64 q3 at 8.8 GB.

**Expert merging (k48) looks collapsed.**
- Medical merge (9739490): generation reached only 27% of MedQA in 2.7 h. The unmerged k48 finishes MedQA in about
  1 h with 1.9k mean tokens, so the merged model is producing much longer outputs (looping). Killed at the limit;
  no score.
- Math merge (9739489): at 67% of AIME/HMMT after 4.2 h, about as slow as the collapsed unmerged k48 (10 h). Still
  running.
- Diagnosis from easyep_merge.json:
  - After neuron alignment, the cosine between a dropped expert and its best kept expert is only about 0.15-0.27.
    Qwen3's 128 fine-grained experts are near-orthogonal.
  - Assignment is very unbalanced; one layer-0 expert absorbs 15 dropped experts.
  - Usage-weighted averaging of near-orthogonal experts blurs the kept expert instead of adding its neighbours'
    function.
- Negative result: on this model, merging is worse than dropping.

**2-bit, generic vs domain GPTQ.** Both WikiText-calibrated 2-bit runs failed to finish:
- MedQA 9739456 timed out at 4 h.
- GPQA 9739458 was cancelled at 44% after 4 h, because it could not finish.
- The domain-calibrated 2-bit counterparts finished within those limits: medical MedQA 63.1, science GPQA 44.2.

The throughput gap means WikiText 2-bit generates far longer outputs, consistent with looping, but there is no
paired score. Re-running needs ~12 h of a B200 for a 2-bit comparison that the 3-bit result already makes. Not
resubmitted (minimise GPU time).

## 2026-11-28 ~19:00 ET: looped / weight-tied layers as a third axis (depth): screen submitted

Idea (user): reuse one block's weights across depth (looped / recursive transformers). On Qwen3-30B-A3B the experts
are 58 of 61 GB, so the memory win has to come from layers *sharing experts*. Tying n layers frees n/48 of expert
memory, the same as dropping 2.67n experts per layer. The test is matched memory: does tying ~9 layers cost less
than EASY-EP k104 (or tying 12 vs k96)?

**Implementation.**
- `divergence.DepthEditor` swaps modules in the loaded model; there are no weight copies, and `restore()` is exact.
  `--depth` specs take the form `[<stem>~]<op>:<layers>[+...]`.
- Ops:
  - `drop:L`: skip layer L.
  - `tiefull:L`: layer L-1 is run again (a literal loop).
  - `tiemlp:L`: share L-1's MoE block (router + experts); L keeps its own attention and norms.
  - `tieexp:L`: L-1's experts under L's own router.
- Chains loop: `tiemlp:40,41` makes layers 39-41 share one MoE block.
- Tests: each op matches a materialised model with copied weights, including chains and drop. A shared block keeps
  L-1's keep-mask. 33 tests pass.

**Screen** (`run_frontier.sh depth`; `slurm/divdepth.sbatch`):
- Jobs: AIME24, 16 seqs (9748066); MedQA, 60 seqs (9748068).
- Configs:
  - every single-layer edit, drop / tiefull / tiemlp × L=1..47;
  - tieexp at 6 depths;
  - EASY-EP k120/k112/k104/k96 references, i.e. the matched-memory comparison points.
- Running both benches also asks whether *which* layers can be looped depends on the domain.

**Priors.**
- Merging just failed because experts are near-orthogonal within a layer. If that holds across layers, tieexp
  fails, and tiemlp only works where adjacent MoE blocks are nearly redundant.
- Published conversions of pretrained models into recursive ones needed billions of tokens of uptraining.
  Router-only healing (the one cheap fix that worked here) is the adaptation we could afford.

**Next step if promising.** Greedily combine the cheapest single-layer ties into 3/6/9/12-layer configs and screen
them against k120..k96. Generation evals and healing come only after that.

## 2026-11-28 ~21:00 ET: depth screen verdict: looping / tying layers is dominated by expert pruning (~30x per byte)

The tv_samp noise floor, from full 8-bit on the same benchmark, is 0.0095 on AIME24 and 0.0138 on MedQA.

| config | expert memory freed | AIME24 TV | MedQA TV |
|---|---|---|---|
| EASY-EP k120 / k112 / k104 / k96 | 3 / 6 / 9 / 12 layers' worth | 0.010 / 0.011 / 0.012 / **0.0145** | 0.015 / 0.017 / 0.021 / **0.0235** |
| best single `tiemlp` (share L-1's MoE block) | 1 layer | 0.022 (L=4) | 0.040 (L=13) |
| best single `drop` | 1 layer (+attn) | 0.026 (L=12) | 0.040 (L=12) |
| best single `tiefull` (run L-1 twice) | 1 layer (+attn) | 0.029 (L=5) | 0.050 (L=11) |
| `tieexp` (L-1's experts, L's own router) | 1 layer | 0.024 (L=4,12) | 0.039 (L=12) |
| worst | | tiemlp:2 0.42, drop:47 0.089 | tiemlp:2 0.38, drop:47 0.157 |

**Verdict.**
- Even the *cheapest* single-layer tie costs 2.6× the above-floor divergence of k96 while freeing 1/12 of the
  memory: about 30× worse per byte. It is about as damaging as quantizing every expert to 4 bits (full_q4 AIME TV
  0.027), which frees 36× more memory.
- Ties compound, so the 3/6/9/12-layer combinations would only be worse. Stage 2 was not run; there is no GPU time
  to justify it.
- Router healing would have to cut a tie's damage by ~30× just to break even with unhealed pruning, which can be
  healed too.
- **Negative result: on Qwen3-30B-A3B, depth sharing is not a viable memory axis without large-scale uptraining.**

Secondary observations:
- **Ordering:** tiemlp ≤ tieexp < drop < tiefull. Re-running L-1's attention is worse than skipping layer L
  entirely. Giving layer L its neighbour's experts under its *own* router is no worse than sharing the neighbour's
  whole block. The router mismatch therefore isn't the bottleneck; losing layer L's own expert function is.
- **The layer profile is mostly domain-agnostic** (Spearman of per-layer TV, AIME vs MedQA: drop 0.92, tiefull
  0.91, tiemlp 0.76):
  - layers 3-15 are cheapest;
  - layers 1-2, 38-43 and 47 are worst;
  - tiemlp:2 is catastrophic, so layer 1's MoE is special.
  - Unlike expert selection, depth gives no domain-specific lever.
- Screen cost: 2 jobs × ~25 min (151 configs each at ~10 s/config).

## 2026-11-28 ~21:00 ET: healing: attention LoRA adds nothing over router-only

| math k48 | trainable | val KL | pass@1 | vs router-only |
|---|---|---|---|---|
| heal router | 4.7M | 0.044 | 63.3 | |
| heal router + attn LoRA r16 | 18.1M | 0.040 | 63.5 | +0.14 [−2.78, +3.06] p=0.97 |

Router+attn vs full_q3 is −0.56 (p=0.81); vs bf16 it is −4.17 (p=0.03). The router does all the work.

Science k48 q3 + heal router: GPQA 55.8 (12.5% truncated). Its unhealed baseline (9745641) is still running.

## 2026-11-28 ~21:30 ET: merging verdict (math); science baseline rerun

**Math k48 merge: 7.6 vs 35.7 for dropping** (−28.1 [−34.2, −21.8], p<0.001), with 100% of samples hitting 32K.
Merging near-orthogonal experts is far worse than dropping them; both domains agree, since the medical merge also
looped. Merging is closed as a negative result.

**Science k48 q3 unhealed baseline (9745641) looped:** 32% of GPQA after 2.1 h, so it could not finish in 3 h.
Healed, the same config finished in 1.5 h at 55.8 with 12.5% truncated. Resubmitted with 1 sample per problem
(`N=1`, new passthrough in eval.sbatch) as 9749660. easyep.paired compares per-problem means, so n=1 vs n=4 is
valid, just noisier.

## 2026-11-28 ~22:00 ET: healing on 3-bit experts (math k64, 8.8 GB): best 8.8 GB point, but not yet significant

| math, 8.8 GB | pass@1 | truncated | heal vs this |
|---|---|---|---|
| k64 q3 + heal router | **61.8** | 2.5-19% | |
| k64 q3 (RTN) | 59.7 | | +2.08 [−0.83, +5.14] p=0.19 |
| k64 errn 8.8 | 56.8 | | **+5.00 [+1.67, +8.47] p=0.004** |
| full_q3 (14.5 GB) | 64.0 | | −2.22 p=0.18 |
| k80 errn 10.2 GB | 64.7 | | −2.92 p=0.054 |

Router healing is now the best measured config at 8.8 GB, but its edge over uniform 3-bit is within noise. Its
benefit shrinks as the base config collapses less: +27.6 at k48 bf16 (81-91% truncated), +2.1 at k64 q3, +1.8 at
medical k48 bf16 (1.6% truncated). It is a looping fix, so its value lives in the regime where pruning causes
looping. k48 q3 + heal at 7.4 GB (9745632) is the test where that matters most.

**Healing groups (math k48 bf16), all paired vs router-only:**
- router + attention LoRA: +0.14 (p=0.97);
- router + attention + expert LoRA (330M params, best val at step 125): **64.6**, +1.25 (p=0.37); vs bf16 −3.06
  (p=0.09).

The extra groups don't pay; router-only is the method.

## 2026-11-28 ~22:40 ET: **the pipeline (EASY-EP → domain GPTQ → router healing) moves the math frontier**

| math (AIME24/25 + HMMT25) | GB | pass@1 | truncated |
|---|---|---|---|
| bf16 full | 61.1 | 67.6 | 1-10% |
| full GPTQ-math 3-bit | 14.5 | 65.1 | |
| full_q3 (RTN) | 14.5 | 64.0 | |
| k80 errn (previous best ≤ 11 GB) | 10.2 | 64.7 | |
| **k64 GPTQ-math 3-bit + heal router** | **8.8** | **64.6** | 5-12% |
| k64 q3 + heal router | 8.8 | 61.8 | 3-19% |
| k64 q3 (RTN) | 8.8 | 59.7 | |
| k64 errn | 8.8 | 56.8 | |
| **k48 q3 + heal router** | **7.4** | **60.0** | 12-33% |

Paired, n=90 problems:
- **8.8 GB pipeline:**

  | vs | diff | p |
  |---|---|---|
  | k64 q3 at the same memory | **+4.86 [+1.53, +8.19]** | **0.003** |
  | k64 q3 + heal (RTN instead of GPTQ) | +2.78 | 0.10 |
  | full_q3 at 14.5 GB | +0.56 | 0.75 |
  | k80 errn at 10.2 GB | −0.14 | 0.96 |
  | full GPTQ-math at 14.5 GB | −0.56 | 0.78 |
  | bf16 | −3.06 | 0.07 |

  7× smaller than bf16 at ~3 points; what previously needed 10.2-14.5 GB now fits in 8.8.
- **7.4 GB, k48 q3 + heal:**

  | vs | diff | p |
  |---|---|---|
  | k64 q3 at 8.8 GB | +0.28 | 0.88 |
  | k64 errn at 8.8 GB | +3.19 | 0.09 |
  | unhealed k48 bf16 at 24.8 GB | +24.3 | <0.001 |
  | healed k48 bf16 | −3.33 | 0.03 |

  So healing buys back a full pruning step: 16% less memory for the same accuracy.

The two components stack roughly additively over k64 q3: GPTQ-domain +2.8 and healing +2.1. The GPTQ-no-heal cell
(9745635, 73% done) closes the 2×2.

**Replication** (`run_frontier.sh pipeline`):
- 9750980: math k48 GPTQ + heal at 7.4 GB.
- 9750981: science k64 at 8.8 GB, vs sci k64 q3 at 59.6 and errn at 60.2.
- 9750982: medical k64 at 8.8 GB, vs med k64 q3 at 83.1 and errn at 84.6.

Condo is 80/80 busy with 78 pending, so expect a queue.

## 2026-11-28 ~23:20 ET: science k48 q3 healing: looping fixed, accuracy within noise

| science k48 q3 (7.4 GB), GPQA-D | n | pass@1 | truncated | mean tokens |
|---|---|---|---|---|
| unhealed (9749660) | 1 | 53.5 | **96.5%** | 31.6k |
| + heal router | 4 | 55.8 | 12.5% | 10.8k |

Paired: +2.27 [−2.65, +7.32], p=0.38. Healed vs k64 q3 (8.8 GB) is −3.79 (p=0.04); vs full_q3 −4.55 (p=0.02).

Healing removes the looping here too: truncation falls from 96.5% to 12.5%, and generation is 3× shorter. GPQA
accuracy barely moves, because the MCQ grader still finds an answer letter in most looping outputs. Math needs a
boxed final answer, so looping zeroes it. Healing's accuracy gain therefore depends on how the benchmark punishes
looping, while its 3× cut in generated tokens is a real serving-cost win on every domain. No frontier change for
science at 7.4 GB.

## 2026-11-29 ~00:10 ET: 2×2 closed: GPTQ and healing are synergistic, not additive (math k64, 8.8 GB)

| math k64, 3-bit experts | no heal | heal router | heal effect |
|---|---|---|---|
| RTN | 59.7 | 61.8 | +2.08 p=0.19 |
| GPTQ-math 160k | 60.3 (16-25% truncated) | **64.6** | **+4.31 [+1.25, +7.36] p=0.006** |
| GPTQ effect | +0.56 p=0.76 | +2.78 p=0.10 | |

Neither component alone is significant at k64. Together they give +4.86 (p=0.003).

A likely mechanism:
- GPTQ cuts expert error, but the pruned router still drives the model into loops (truncation 16-25%, the same as
  RTN), so the lower error is masked.
- Healing removes the loops. The healed router's KD target, the full model, is then reachable only if the experts
  are accurate, so the accurate GPTQ experts pay off.

One 2×2 at n=90 cannot pin an interaction (CI widths about ±3); the replications in science and medical will test
it (9750980-2, still queued behind 69 condo jobs). **Practical reading: domain-calibrated GPTQ is only worth doing
together with healing.**

## 2026-11-29 ~01:00 ET: is EASY-EP's advantage selection or routing? (healsel submitted)

User: "is this better than EASY-EP? I think we need a new result."

Honest answer: the 8.8 GB pipeline is EASY-EP plus GPTQ plus KD. It beats EASY-EP + RTN by +4.9, but it is a
combination of existing tools. The genuinely new finding is that **EASY-EP's collapse is a routing failure that
router-only KD on 20 sequences undoes** (+27.6 at k48). That raises a sharper question.

**H-sel.** EASY-EP's headline advantage over simple criteria (k64 AIME24: 77.1 vs gating 7.9 / frequency 5.8 /
random 0.0) may be mostly that its experts *don't break routing*, not that they are the right experts.
- If router healing brings gating/frequency close to healed EASY-EP, the paper's scoring matters far less than it
  claims.
- If healed EASY-EP stays far ahead, selection is real, and we have measured it cleanly for the first time, with
  the routing confound removed.
- Either outcome is new. Random k64 bounds how much healing alone can do.

**H-k32.** EASY-EP k32 collapses on everything (AIME24 2.5, 100% truncated). If healing rescues it, that is 75%
pruning, which EASY-EP cannot reach: 16 GB bf16, ~6 GB at 3 bits.

**Jobs** (`run_frontier.sh healsel`; N=4 samples/problem, to bound cost if a config still loops):
- 9754912: healed EASY-EP k64, the reference;
- 9754913 / 9754916 / 9754917: healed gating / frequency / random k64;
- 9754918: healed EASY-EP k32.

All unhealed baselines exist and are 100% truncated.

**Ops.** All 8 B200 nodes are draining for an admin reboot (since 2026-11-28 23:59), and the lab condo is at its
80-GPU cap (QOSGrpGRES). Heal jobs need teacher + student on one 180 GB card, so they are blocked. Added
`heal --teacher-device` and `HEAL_TDEV` in eval.sbatch so healing can also run on 2× H100 / 2× RTX PRO 6000
(teacher on the second GPU); the tests pass. Pending jobs are left as-is for now.

### 2026-11-29 ~01:00 — ops: heal jobs moved to scavenger (2× H100)
The condo stayed at 80/80 GPUs (labmates' jobs with 13 h–2 days left), and all B200s are still draining. So the 8 pending
heal jobs were cancelled (9750980–2 pipeline, 9754912–18 healsel) and resubmitted on gpu-scavenger with 2× H100: teacher on
cuda:1 (`HEAL_TDEV`) and eval at TP=2. Stage `healscav` in run_frontier.sh: pipeline math k48 9756523, sci k64 9756524,
med k64 9756525; healsel easyep k64 9756526, gating k64 9756527, frequency k64 9756528, random k64 9756529, easyep k32 9756530.
These jobs are preemptible and requeue; their tags are unchanged, so the analysis plan stays the same.
- ~02:30: on 2× H100 only, scavenger estimated a 2026-12-02 start. Allowing 2× Max-Q (`Features=h100|h100-nvl|maxq`)
  pulled the estimate to 2026-11-29 ~24:00 – 11-30 05:00. Limits raised for Max-Q speed: math k48 pipeline 10 h,
  sci/med 6 h, healsel kept at 9 h (N=4).
- ~04:30: 4 heal jobs are running on 2× GPU scavenger nodes ([cluster node], [cluster node]): 9756523–26. The 2-GPU teacher path works,
  at about 9 s/step (≈30 min per heal). 9756527–30 are estimated to start 08:15–17:20.

### 2026-11-29 ~05:20 — pipeline replication, medical (9756525): **does not replicate**
medical k64 GPTQ(medical, 57k tokens)+heal, 8.8 GB: MedQA **83.0** (n=1273, 0.9% truncated). Paired comparisons:
- vs k64 RTN q3: 83.1, −0.08 (p=0.98)
- vs k64 errn: 84.6, −1.57 (p=0.08)
- vs k64 bf16: 84.7, −1.65 (p=0.06)
- vs full_g3-medical: 86.4, −3.38 (p<0.001)
- vs full_q3: 85.5, −2.44 (p=0.005)

Reading: medical k64 q3 was not looping (healthy, short outputs), so the router heal had nothing to fix. This matches
the science-k48 lesson: healing gains come from removing looping/truncation, and they appear where the pruned model
degenerates (math, long CoT). Domain GPTQ's +2.7 on the *full* model does not carry over to the pruned k64 model at
57k tokens. For medical at 8.8 GB, errn stays best. So the pipeline claim becomes "math only" unless science differs.

### 2026-11-29 ~05:50 — pipeline replication, science (9756524): **replicates**
science k64 GPTQ(science, 160k)+heal, 8.8 GB: GPQA-Diamond **63.4** (n=4×198, 0.6% truncated). Paired comparisons:
- vs k64 RTN q3: 59.6, **+3.79 [+0.88,+6.82], p=0.010**
- vs k64 errn: 60.2, +3.16 (p=0.07)
- vs k64 bf16 (32.1 GB): 63.0, +0.38 (n.s.)
- vs full_g3-science (14.5 GB): 63.1, +0.25 (n.s.)
- vs full_q3: 60.4, +3.03 (p=0.11)

So 2 of 3 domains replicate (math +4.86, science +3.79; medical −0.08). Caveat: science k64 q3 was *not* looping
(0.4% truncated). The science gain therefore isn't a de-looping effect, unlike math. Either domain GPTQ or the heal
recovers real accuracy here, and we have no science k64 GPTQ-only arm to split the two. Revised reading: the pipeline
helps where 3-bit RTN costs accuracy relative to bf16 k64 (math −5.2 → recovered, science −3.4 → recovered). Medical
k64 q3 lost only 1.6 vs bf16, so there was little to recover.

Early healsel signal (heal logs only, evals running): teacher-forced val KL to the full model.
- gating k64: 0.476 → **0.035** after heal
- easyep k64: 0.055 → 0.019

Healed gating ends below *unhealed* EASY-EP. Waiting on AIME accuracy.
- ~06:15 healsel reference (9756526): healed EASY-EP k64 bf16 (N=4) scores M3 **63.6** vs unhealed k64 62.2 (+1.39, p=0.49) and
  vs full 67.6 (−4.03, p=0.013). Healing doesn't hurt a healthy config and adds little there. This is the bar for healed
  gating/frequency/random. Random k64's heal train KL is still 0.45 at step 80, much higher than gating's.

### 2026-11-29 ~06:50 — **H-sel: healed gating ≈ EASY-EP.** Most of EASY-EP's advantage at k64 comes from routing, not from which experts it keeps.
math gating k64 + router heal (9756527, N=4): AIME24/25/HMMT **76.7 / 62.5 / 45.0** (truncated 7.5/17.5/22.5%).
Unhealed gating k64 scored 7.9 / 1.2 / 1.2 with 100% truncated. Paired over M3 (n=90 problems):
- vs unhealed gating k64: 3.5, **+57.9 [+49.0,+66.5], p<0.001**
- vs healed EASY-EP k64: 63.6, −2.22 [−6.39,+1.94], p=0.35
- vs unhealed EASY-EP k64 (the paper's method): 62.2, −0.83 [−5.28,+3.61], p=0.75
- vs full: 67.6, −6.25, p=0.006

Interpretation: the paper's headline gap at k64 (EASY-EP 77 vs gating 8 on AIME24) is almost entirely a *routing*
failure. Gating's kept experts are about as good, but the unmodified router sends tokens to bad combinations and
generation loops. 200 router-only KD steps on 20 calibration sequences (~30 min on 2 GPUs) close ~95% of the gap. The
remaining EASY-EP edge is ≤ ~6 pts (CI) and not significant. Caveat: 1 domain, 1 budget, N=4. The heal adds a training
step that EASY-EP avoids by design.

Heal-log KL (val, to full) supports the ordering: easyep 0.055→0.019, gating 0.476→0.035, frequency 0.460→0.058,
**random 3.51→0.54**. Random stays an order of magnitude worse, so selection still matters for random, just not
between the reasonable criteria.

### 2026-11-29 ~07:15 — H-sel: healed frequency ≈ EASY-EP as well; math k48 pipeline (7.4 GB)
math frequency k64 + heal (9756528, N=4): **77.5 / 63.3 / 46.7**, M3 62.5. Paired comparisons:
- vs unhealed frequency: 3.5, +59.0 (p<0.001)
- vs healed EASY-EP: 63.6, −1.11 [−4.72,+2.50] (p=0.60)
- vs unhealed EASY-EP: 62.2, +0.28 (p=0.90)
- vs healed gating: +1.11 (n.s.)

Both of the paper's non-trivial baselines (gating 7.9, frequency 5.8 on AIME24) land within ~1–2 pts of EASY-EP after
router healing. The paper's selection-criterion comparison at k64 is confounded by routing collapse.

math k48 GPTQ(math)+heal (9756523), 7.4 GB: 75.4 / 62.1 / 46.7, M3 **61.4**. Paired comparisons:
- vs k48 RTN+heal: 60.0, +1.39 (p=0.40)
- vs k64 q3 (8.8 GB): 59.7, +1.67 (p=0.32)
- vs k64 pipeline (8.8 GB): 64.6, −3.19 (p=0.06)
- vs full_q3 (14.5 GB): −2.64 (p=0.07)
- vs full: −6.25 (p<0.001)

So k48 pipeline at 7.4 GB ≥ EASY-EP k64 q3 at 8.8 GB (−16% memory, n.s. better). The k64 pipeline is the sweet spot.
- ~08:35: 9756530 (healed EASY-EP k32) was preempted on scavenger 54 min in (heal finished, eval had just started). It was requeued, est. start 17:58, and the heal reruns from scratch.

### 2026-11-29 ~09:00 — broader / off-domain evals for the pipeline (user: "what about on other benchmarks")
None of the new models (pipeline, healed) had been evaluated outside AIME/HMMT/GPQA/MedQA in-domain. What existed on
MATH-500 / GSM8K (n=1):
- full: 97.0 / 96.5
- full_q3: 96.0 / 96.4
- math k64 q3 (EASY-EP+RTN, 8.8 GB): **89.6 (15.4% truncated) / 92.5**
- math k64 errn: 84.2 / 91.0
- math k96 q4: 95.8 / 95.4
- science k64: 94.6 / 94.8

Off-domain, math k64 bf16: GPQA 48.9, MedQA 20.4.

So EASY-EP math k64 still loops on easy math (MATH-500 15% truncated). Healing should help there. Open question: does
healing the router on AIME23 hurt off-domain?

Submitted (scavenger):
- 9765891: math k64 GPTQ+heal on MATH-500, GSM8K, GPQA, MedQA. 2 GPU, 8 h. The checkpoint is rebuilt, so
  easyep_heal/quant.json of the AIME run were backed up as *.aime-run.json.
- 9765892: math k64 q3 on GPQA, MedQA (off-domain baseline at the same 8.8 GB). 5 h.

### 2026-11-29 ~12:40 — Qwen3-235B-A22B scaling study (user: "see if this result scales to larger models")
User's choices: Qwen3-235B-A22B (same architecture: 128 experts, top-8, 94 layers); core claims on math + medical;
weights in the scratch HF cache, over the 512 GB soft quota (~/data = shared nopi group dir, not writable).
**Delete models--Qwen--Qwen3-235B-A22B when the study ends.** Settings in `slurm/q235.env`
(MODEL, WORK=/oscar/scratch/$USER/easyep235).

Code changes so a 470 GB teacher works:
- `heal`: the teacher runs once up front (final hidden states on the completion positions + lm_head, ~3 GB) and is freed
  before the student loads. The KL is identical to a live teacher. Peak memory is max(teacher, student) instead of the
  sum, so 30B healing needs only 1 GPU again and the teacher runs once per sequence instead of once per step.
- `--teacher-cache` is reused across heal jobs (atomic write). Pass `--device auto` / `--teacher-device auto` to shard.
- `prune` writes the routers to their own last shard. `heal` hard-links unchanged shards, so a healed 244 GB 235B k64
  checkpoint doesn't need a second copy in /dev/shm.
- `divergence --device-map auto`.
- Tests: 34 pass (new: cache reuse is exact; only the router shard is rewritten).

Plan:
1. Stage 1, 9765980 (after download 9765931): calibration for math + medical, plus full-model baselines AIME24/25/HMMT25
   (N=4) and MedQA, on one 8-GPU scavenger job.
2. Score math/medical, select easyep + gating at k32–k96, then a divergence screen on AIME24 + MedQA to pick the budget
   where gating collapses but EASY-EP doesn't. That budget might not be k64 on a bigger model.
3. At that budget, easyep and gating, each ± router heal, on math (N=4) and MedQA.

Risk: every step needs an 8-GPU node (bf16 470 GB). With the condo full and the B200s draining, that's scavenger
H100/Max-Q whole nodes.
- ~13:40: download done (438 GB). The new heal code runs on GPU (9765891): the teacher pass takes 59 s, then the
  teacher is freed, and steps are ~7.6 s. Pre-heal KL differs from the original AIME run of the same config
  (val 0.0664 vs 0.0742). Candidates: GPTQ rebuilt on different hardware (B200 → H100/Max-Q), or the new code path.
  Check: 9756530 (k32, bf16 prune, deterministic) logged val_kl_before 0.30677 with the old code. Its requeued rerun
  uses the new code, so the two numbers must match to ~1e-3. 9756529 (healed random) was preempted twice (2h44 at
  66% of eval, then 4 min in) and is requeued.

### 2026-11-29 evening: queue status
- 9765891 (math k64 GPTQ+heal, broader benches) was preempted at heal step 155/200 (val KL 0.0343, falling). It is
  requeued and will redo GPTQ + heal from scratch; the teacher cache in $WORK/teacher/ is reused.
- Condo is at its 80/80 GPU cap with 98 jobs pending, and scavenger has 728 pending. All five of our jobs
  (9765891/2, 9756529/30, 235B stage 1 9765980) have Slurm start estimates of Dec 1. Nothing to change: the
  `gpu` partition (2×48 GB) is too small for the 235B jobs and slower for the 30B heal jobs.

### 2026-11-29 night: resubmitted as 1-GPU condo+scavenger twins (user OK'd)
- The new heal code frees the teacher before loading the student, so the 2-GPU (HEAL_TDEV=cuda:1) requests were
  wasted. Cancelled 9765891/9765892/9756529/9756530 and resubmitted at 1 GPU via `FORCE=both` (new in submit.sh):
  one copy on condo, one on scavenger, same job name. common.sh (TWIN=1) has the first copy to start cancel its
  pending twin. Job names: e-math-k64-g3heal-broad (9780341/2), e-math-k64-q3-offdom (9780344/5),
  e-heal-random-k64 (9780347/8), e-heal-easyep-k32 (9780349/50).
- The k32 heal-code check still stands: the old code's val_kl_before was 0.30677.
- 235B stage 1 (9765980) left on scavenger only.

## 2026-11-30 ~06:00–15:45 ET: rigor sweep, H-sel closed, Science 2×2 synergy, teacher-free CE, speed bench, router diagnostics

**Code & Slurm upgrades (synced to Oscar `~/easyep`, 37/37 tests pass):**
- **235B compatibility:** removed hardcoded 48-layer / 30B dims from `quant.py` (`model_spec(cfg)`), `gptq.py` (multi-GPU device movement per layer), and `divergence.py` (`n_layers`/`n_experts` from `AutoConfig`, `lm_head` device handling). `slurm/eval.sbatch` now checks `/dev/shm` free space and falls back to `$TMPDIR` when needed; Stage 2/3 commands documented in `slurm/q235.env`.
- **`heal.py`:** added `--loss {kl,ce}` (`HEAL_LOSS=ce` in `eval.sbatch`, no teacher model loaded) and automatic before/after `router_diag` (normalized routing entropy, max expert load ratio, dead expert fraction, top-k assignment overlap, relative weight change `||dW||/||W||`).
- **`bench_speed.py` + `slurm/bench_speed.sbatch`:** controlled same-GPU vLLM throughput benchmark (`ignore_eos=True`, fixed prompt/output lengths).
- **`viz.py`:** fixed `parse_tag()` so GPTQ / merged / healed / pipeline runs are properly separated (no longer lumped into "allocated bits"), filtered cross-domain calibration tags out of in-domain frontier panels, switched `frontier.png` to log-GB x-axis, and added `gptq_domains.png` and `healsel_math.png`.
- **`slurm/run_frontier.sh`:** added `rigor-hsel-sci`, `rigor-sft`, `rigor-sci2x2`, `rigor-broad`, `rigor-speed`, `rigor-med160k`.
- **Heal-code check passed:** `9780350` (k32, new cached-teacher code) logged `val_kl_before = 0.3073` vs old code `0.30677` (~5e-4 bf16 noise). Scratch quota check: 624.5 GB / 512 GB soft limit with **20 days** grace remaining.

**H-sel closed on math (k64 bf16, N=4, AIME24/25 + HMMT25) + k32 capacity cliff (`figs/healsel_math.png`):**
- `math_random_k64_heal-router-200` (`9780348`): **0.0 / 0.0 / 0.0** (mean **0.0%**, 82–90% truncated). Proves healing cannot rescue random experts; selection still matters vs random, just not between `easyep` (63.6%), `frequency` (62.5%), and `gating` (61.4%).
- `math_easyep_k32_heal-router-200` (`9780350`): **33.3 / 34.2 / 14.2** (mean **27.2%** vs 1.5% unhealed, still 71–83% truncated). Separates **routing collapse** (k48: 35.7% → 63.3%) from **true capacity loss** (k32: 1.5% → 27.2%).

**Science H-sel replication (GPQA-D, k64 bf16, `9803590`, `9803591`, `9790328`):**
| config | GPQA-D pass@1 | truncated | mean tokens |
|---|---:|---:|---:|
| full (128) | 63.3 | 0.0% | 7,719 |
| science_easyep_k64 (unhealed) | 63.0 | 0.5% | 6,589 |
| **science_easyep_k64 + heal router** | **63.0** (+0.0) | **0.3%** | **7,861** |
| science_gating_k64 (unhealed) | 58.0 | 97.0% | 31,701 |
| **science_gating_k64 + heal router** | **60.1** (+2.1) | **0.5%** | **8,035 (3.9× shorter)** |
| science_frequency_k64 (unhealed) | 55.9 | 92.9% | 30,545 |
| **science_frequency_k64 + heal router** | **60.6** (+4.7) | **2.3%** | **8,402 (3.6× shorter)** |

Replicates the math finding in a second domain: unhealed `gating`/`frequency` suffer 93–97% looping; 200 steps of router healing eliminates looping (~4× shorter outputs) and recovers most of the accuracy gap, while `easyep + heal` holds steady at 63.0% (0.25% trunc, router `dW/W = 2.9%`, `topk_ov = 0.951`), leaving EASY-EP with a modest ~2.4–2.9 pt selection edge.

**Science k64 2×2 replicates the exact GPTQ + Router Healing synergy seen on math (GPQA-D, 8.8 GB, `9803594`, `9803595`):**
| science k64, 3-bit (8.8 GB) | no heal | + router heal |
|---|---:|---:|
| RTN 3-bit | 59.6 (0.4% trunc) | 61.6 (+2.0, 0.1% trunc) |
| Domain GPTQ 3-bit (160k) | 59.5 (−0.1, 0.6% trunc) | **63.4 (+3.8, 0.6% trunc)** |

Matches the math k64 2×2 pattern (RTN 59.7, GPTQ-only 60.3, RTN+heal 61.8, **GPTQ+heal 64.6**): GPTQ alone adds ~0 pts, healing alone adds ~+2 pts, and together they recover +3.8 to +4.9 pts — even on science where RTN was not looping.

**Medical 160k-token check (`9790351` calib 100 demos + `9803578` eval, MedQA, 8.8 GB):**
- `medical_easyep_k64_g3-medical-160k_heal-router-200`: **83.7%** (0.5% trunc, val KL 0.1125 → 0.0683), up +0.7 over 57k-token pipeline (83.0%) and +0.6 over RTN q3 (83.1%), but still below `errn` bit allocation (84.6%). More tokens reduce medical overfitting slightly, while `errn` remains best on medical where 3-bit RTN only lost 1.6 pts vs bf16.

**Shifted math & off-domain transfer of the 8.8 GB math pipeline (`9803580`, `9803582`, `9803586`):**
- **MATH-500 (n=1):** full 97.0 (0.2% trunc) · `math k64 q3` 89.6 (15.4% trunc, 9,256 tok) · **`math k64 GPTQ+heal` 95.6** (+6.0 pts, **1.0% trunc**, 5,220 tok — 1.8× shorter).
- **GSM8K (n=1):** full 96.5 · `math k64 q3` 92.5 (3.4% trunc) · **`math k64 GPTQ+heal` 93.6** (0.6% trunc, 2,560 tok).
- **Off-domain GPQA-D (math-pruned k64):** bf16 (32 GB) 48.9 (15.2% trunc) · `math k64 q3` (8.8 GB) 46.3 (10.6% trunc) · **`math k64 GPTQ+heal` (8.8 GB) 48.5** (+2.2 over RTN, **2.1% trunc** — 5× less off-domain looping). Healing on 20 AIME23 sequences does *not* hurt off-domain GPQA.

**Teacher-free CE (`--loss ce`, no teacher model) vs Teacher KL router healing (math, N=4, `9803592`, `9803593`):**
| config | unhealed | teacher-free CE (`--loss ce`) | teacher KL (`--loss kl`) |
|---|---:|---:|---:|
| math_easyep_k48 (24.8 GB) | 35.7 (81–91% trunc) | **62.5** (77.5/68.3/41.7; 11–37% trunc) | **63.3** (78.3/64.6/47.1; 7–24% trunc) |
| math_gating_k64 (32.1 GB) | 3.5 (100% trunc) | **56.9** (70.8/57.5/42.5; 11–28% trunc) | **61.4** (76.7/62.5/45.0; 7.5–23% trunc) |

Plain next-token CE on the 20 calibration completions (zero teacher memory/pass) already recovers **92–97%** of the collapse (+53.4 on gating k64, +26.8 on EASY-EP k48). Teacher KL still wins by +4.5 pts on severely collapsed gating k64 and yields lower truncation on both.

**Mechanistic router diagnostics (`router_diag` in `easyep_heal.json`):**
- Across healthy/mildly degraded configs (`math/sci easyep k64`, `sci gating/freq k64`, `math k48`, `med 160k`), healing changes router weights by only **~3.0–3.4%** (`dW/W`), leaves **94.2–95.4%** of top-8 expert assignments unchanged, and leaves routing entropy (~0.87–0.89) and dead-expert fraction (~0.000–0.005) nearly constant.
- On severely collapsed `math_gating_k64` (CE), it changes weights by **3.8%** and flips **15.4%** of top-8 assignments (`topk_ov = 0.846`).
- Takeaway: router healing is a surgical ~3% adjustment flipping 5–15% of assignments, not a wholesale routing rewrite.

**Controlled same-GPU throughput benchmark (`runs/speed/*.json`, NVIDIA H100 80GB HBM3, TP=1, fixed 256→256 tokens, `9790349`):**
| batch size | full (128, 61.1 GB) | math_easyep_k64 (32.1 GB) | math_easyep_k48 (24.8 GB) |
|---:|---:|---:|---:|
| 1 | 231.8 tok/s | 218.8 (0.94×) | 221.3 (0.95×) |
| 8 | 395.0 tok/s | **497.0 (1.26×)** | 429.4 (1.09×) |
| 32 | 1,449.3 tok/s | **1,676.9 (1.16×)** | 1,542.3 (1.06×) |
| 64 | 2,374.5 tok/s | 2,456.5 (1.03×) | **3,392.5 (1.43×)** |

No speedup at batch 1 (still top-8 active experts per token); up to 1.26–1.43× higher throughput at larger batches.

**Status on Oscar as of 2026-12-01 ~16:57 ET (13:57 PT):**
- **Qwen3-235B-A22B (`runs/q235/`):**
  - **Stage 1 & Stage 2 COMPLETE** (via `9812671`):
    - **Calibration (`n=1`, 25 demos):** `aime23` **92.0%** (0% trunc), `medqa_train` **100.0%** (0% trunc).
    - **Full-model baselines (`runs/q235/eval/full/`):**
      - Math (`n=4`, 117 min @ 743 tok/s): AIME24 **82.5%** (0% trunc) · AIME25 **79.2%** (0.8% trunc) · HMMT25 **58.3%** (0% trunc) · **3-bench mean 73.3%**.
      - Medical (`n=1`, 25.6 min @ 1,725 tok/s): MedQA-test **91.2%** (0% trunc).
    - **Stage 2 AIME24 divergence screen (`tv_samp`, `runs/q235/div/aime24.summary.json`):**
      | keep M (of 128) | EASY-EP | Gating | Frequency |
      |---:|---:|---:|---:|
      | 96 (25% pruned) | 0.027 | 0.026 | — |
      | 80 (37.5% pruned) | 0.035 | 0.050 | — |
      | 64 (50% pruned) | 0.059 | 0.082 | 0.084 |
      | **48 (62.5% pruned)** | **0.079** | **0.496** | **0.513** |
      | 32 (75% pruned) | 0.129 | 0.633 | — |
    - **Key scale insight:** Unlike 30B (where gating/frequency already collapse at `k=64`), 235B is redundant enough to survive `k=64` across methods and hits a sharp **6.3× separation cliff at `k=48`** (`0.079` vs `0.496/0.513`). Auto-selector picked **`M* = 48`**.
  - **Stage 3A results so far (`9853786`, running 8h57m / 30h on `[cluster node]` after `heal.py` multi-GPU fix):**
    - `math_easyep_k48` (62.5% pruned, ~185 GB, unhealed, 75 min @ 1,120 tok/s): **82.5 / 71.7 / 54.2** (**mean 69.4%**, 2.5–5.0% trunc) — ties full 470 GB model on AIME24!
    - **`math_easyep_k48 + heal router` (KL, 200 steps, 92.5m heal + 89m eval @ 1,060 tok/s):** **81.7 / 78.3 / 53.3** (**mean 71.1%**, **+1.7** over unhealed, within **2.2 pts** of full 470 GB 73.3% despite pruning 62.5% of experts; AIME25 jumps +6.6 pts `71.7 → 78.3%`; 2.5–4.2% trunc; `val_kl 0.0735 → 0.0509`, `best_step = 150`, surgical `dW/W = 3.13%`, `topk_ov = 94.6%`, `dead = 0.0000`).
    - `math_gating_k48 + heal router` (KL, 200 steps, 92m heal + 188m eval): **0.0 / 0.0 / 0.0** (**mean 0.0%**, 75–78% trunc). `val_kl` dropped 3.4× (`1.9960 → 0.5870`, `dW/W = 5.31%`, `topk_ov = 62.4%`), but `0.587` is still ~10× above a healthy model. **Major boundary finding:** at 62.5% pruning on 235B, naive `gating` (`tv = 0.496`, `val_kl = 2.00`) causes *irrecoverable capacity destruction* (like 30B `random k64` / `gating k32`), NOT mild routing collapse — proving EASY-EP's expert selection remains decisive at aggressive pruning ratios!
    - Now evaluating unhealed `math_gating_k48`.
- **Universal post-heal `val_kl_after` threshold law (24 healed runs across 30B + 235B, 3 domains, prune + quant — 0 exceptions):**
  - **Zone 1 (`val_kl_after ≤ 0.07`, 18/18 runs):** cleanly works/recovers within ~1–4 pts of full (incl. 30B `gating/freq k64` `0.48→0.035`, 30B `k64+g3+heal` `0.034–0.068`, and 235B `easyep k48+heal` `0.051 → 71.1%`).
  - **Zone 2 (`0.08–0.14`):** degraded edge (−5 to −8 pts, 12–21% trunc; 30B `k48+q3+heal`).
  - **Zone 3 (`≥ 0.15`):** irrecoverable capacity cliff (30B `easyep k32+heal` `0.154 → 27.2%`; 30B `random k64` `0.545 → 0.0%`; 235B `gating k48` `0.587 → 0.0%`).
- **NEW Edge-Scale Study Launched — `allenai/OLMoE-1B-7B-0125-Instruct` (6.9B total / 1.3B active, 13.84 GB → 2.22 GB `k32+3b` / 1.90 GB `k24+3b` / 1.59 GB `k16+3b`):**
  - Generalized `quant.py` (`intermediate_size` fallback), `data.py` (`gsm8k_train` disjoint calibration), `generate.py` (chat-template `enable_thinking` guard + `max_tokens` clamp); added `test_olmoe_end_to_end` (39/39 tests pass) and `slurm/olmoe_all.sbatch`.
  - Queued as **`9880327`** (`olmoe-all`, 1 GPU on `gpu-he` condo, 6h, est. start **17:46 ET today**; outputs in `/oscar/scratch/$USER/easyep_olmoe/`).
- **30B remaining (both RUNNING on scavenger):** `9790347` (`e-math-k64-heal-off`, 2h22m/4h on `[cluster node]`), `9790345` (`e-mix-k64-broad`, 2h21m/3h on `[cluster node]`).
- **Timed out (not rerun unless needed):** `9790343` (`e-math-k64-broad`, 3h limit, hit ~85–95%), `9803584` & `9803588` (off-domain MedQA on math-pruned models — heavy looping).
- **Completed & synced above:** `9790328` (`e-sci-heal-easyep-k64` → 63.0%, 0.25% trunc). Note: `9780342` and `9780345` timed out earlier and were split into `9803580–89` (of which `m5g` and both `gpqa` halves completed above).

---

## 2026-12-02 ~13:45 ET: OLMoE-1B-7B 2D sweep complete (62 tags), Qwen3-235B Stage 3A complete + Stage 3B started

### 1. OLMoE-1B-7B-0125-Instruct (`runs/olmoe/`, 100% COMPLETE via `9885131` + `9886421`, 118 summaries across 62 tags)

Edge-scale cross-architecture study (16 layers, 64 experts/layer, top-8 = 12.5% active, bf16 = 13.84 GB) across a full 2D grid (`k ∈ {64, 48, 40, 32, 24, 16}` × `bits ∈ {2, 3, 4, 6, 8}`, RTN vs Domain GPTQ ± router heal) on GSM8K, MATH-500, and MedQA.

**Math 2D Pareto frontier (`full`: 13.84 GB → GSM8K 66.2%, MATH-500 23.2%):**
| Config | Size (GB) | GSM8K | MATH-500 | `val_kl` (before → after) |
|---|---:|---:|---:|---|
| `full` (bf16, 64 exp) | 13.84 | 66.2 | 23.2 | — |
| `full_q6` / `full_q4` (RTN) | 5.92 / 4.30 | 65.4 / 64.7 | 23.0 / 19.4 | — |
| `full_g4-math-160k + heal` | 4.30 | **63.9** | **23.2** | 0.006 → 0.006 |
| `full_g3-math-160k + heal` | 3.49 | **63.3** | 18.6 | 0.017 → 0.017 |
| `full_q3` (RTN) | 3.49 | 57.5 | 18.4 | — |
| **`math_easyep_k48_g4-math-160k + heal`** | **3.46** | **63.1** | **20.0** | **0.043 → 0.034** |
| `math_easyep_k48` (bf16) / `+ heal` | ~10.6 | 61.6 / 63.0 | 19.2 / 19.2 | 0.038 → 0.030 |
| **`math_easyep_k48_g3-math-160k + heal`** | **2.85** | **61.4** | **18.0** | **0.060 → 0.047** |
| `math_easyep_k48_q3` (RTN) / `g3` (no heal) | 2.85 | 52.5 / 57.4 | 16.4 / 18.0 | — |
| `math_easyep_k40_g4-math-160k + heal` | 3.05 | 55.9 | 17.8 | 0.110 → 0.072 |
| `math_easyep_k40_g3-math-160k + heal` | 2.54 | 52.2 | 16.2 | 0.132 → 0.093 |
| `math_easyep_k40_q3` (RTN) | 2.54 | 42.7 | 12.6 | — |
| `full_g2-math-160k + heal` | 2.68 | 44.0 | 5.0 | 0.117 → 0.105 |
| `math_easyep_k32` (bf16) / `+ heal` | ~7.4 | 35.0 / 45.9 | 9.6 / 11.0 | 0.428 → 0.242 |
| `math_easyep_k32_g3-math-160k + heal` | 2.22 | 34.6 | 8.6 | 0.480 → 0.289 |
| `math_easyep_k24 + heal` / `k24_g3 + heal` | ~5.8 / 1.90 | 12.3 / 3.8 | 4.0 / 2.4 | 1.242→0.684 / 1.567→0.858 |
| `math_easyep_k16 + heal` | ~4.2 | 0.4 | 0.8 | 5.682 → 3.494 |

**Key OLMoE findings:**
1. **4.9× edge compression with <5 pt drop:** `k48 + 3-bit Domain GPTQ + heal` hits **2.85 GB** at **61.4% GSM8K / 18.0% MATH-500** (**+8.9 pts** over 2.85 GB `k48_q3` RTN 52.5% and +4.0 over unhealed GPTQ 57.4%). At 3.46 GB, `k48_g4+heal` (63.1% / 20.0%) beats unquantized bf16 `k48` (61.6% / 19.2%) and matches `full_g3+heal` (3.49 GB, 63.3% / 18.6%) with higher MATH-500.
2. **Quantize before aggressive pruning on low-expert-count MoEs:** Because OLMoE has 64 experts (top-8 = 12.5% active, twice Qwen3's 6.25% active ratio), 50% pruning (`k32`) already hits irrecoverable capacity loss (bf16 35.0% → 45.9% healed), whereas `full_g3+heal` (3.49 GB, 63.3%) and `k48_g3+heal` (2.85 GB, 61.4%) retain full quality at less than half the memory of bf16 `k32`.
3. **H-sel & teacher-free CE replicate on OLMoE (`k32`):**
   - Math `k32`: unhealed `easyep` 35.0 / `gating` 31.2 / `frequency` 29.0 → healed `easyep` **45.9** / `gating` **44.2** (teacher-free CE: **44.0**, MATH-500 **14.6**) / `frequency` **40.7** / `random` **1.7** (proves again healing closes the gap across non-random criteria while failing on random).
   - Medical `k32` (`full` MedQA = 30.2%): `easyep` 11.2% → **23.3%** healed (**20.8%** at 2.22 GB `g3+heal`, vs 11.6% RTN `q3`); `gating` 13.1% → **24.7%** healed (`val_kl` 0.860 → 0.541).
4. **Universal `val_kl_after` threshold law holds cross-architecture (now 3 models: OLMoE-7B, Qwen3-30B, Qwen3-235B):**
   - `val_kl_after ≤ 0.05` (`full_g4`, `full_g3`, `k48`, `k48_g4`, `k48_g3`): healthy (61.4–63.9% GSM8K).
   - `0.06–0.11` (`k40`, `k40_g4`, `k40_g3`, `full_g2`): degraded edge (44.0–57.5%).
   - `≥ 0.15` (`k32` at 0.242–0.364, `random k32` 0.546, `k24` ≥ 0.684, `k16` ≥ 3.49): capacity cliff.

### 2. Qwen3-235B-A22B (`runs/q235/`, Stage 3A complete; continuation queued)

**All 6 Stage 3A Math configs at $K^*=48$ (62.5% pruned, ~185 GB vs 470 GB full) are COMPLETE & synced:**
| Config | AIME24 | AIME25 | HMMT25 | 3-Math Mean | Trunc | `val_kl` / `val_loss` |
|---|---:|---:|---:|---:|---:|---|
| `full` (470 GB) | 82.5 | 79.2 | 58.3 | **73.3** | 0–1% | — |
| `math_easyep_k48` | 82.5 | 71.7 | 54.2 | **69.4** | 2–5% | — |
| **`math_easyep_k48 + heal (KL)`** | **81.7** | **78.3** | **53.3** | **71.1** (+1.7) | **2–4%** | **`0.073 → 0.051`** |
| `math_gating_k48` | 0.0 | 0.0 | 0.0 | 0.0 | 100% | — |
| `math_gating_k48 + heal (KL)` | 0.0 | 0.0 | 0.0 | 0.0 | 75–78% | `1.996 → 0.587` |
| `math_gating_k48 + heal (CE)` | 0.0 | 0.0 | 0.0 | 0.0 | 81–86% | `2.350 → 0.929` |
| `math_frequency_k48 + heal (KL)` | 0.0 | 0.0 | 0.0 | 0.0 | 57–63% | `2.261 → 0.637` |

- Every single non-EASY-EP baseline (`gating` unhealed, `gating+KL`, `gating+CE`, `frequency+KL`) stays at **0.0%** with `val_kl_after ∈ [0.587, 0.929]` (deep in Zone 3), confirming that at aggressive 62.5% pruning on 235B, naive criteria destroy irrecoverable capacity rather than merely misrouting.
- **Stage 3B Medical (`K^*=48`):** `medical_easyep_k48` landed at **59.0% MedQA** (0% trunc, 1,531 mean tok vs 91.2% full). `medical_gating_k48` reached 45% (570/1273) as `9853786` neared its 30h walltime (~14:00 ET).
- **Reordered continuation queued (`9959861`, `afterany:9853786`, 30h on `gpu-he`):** updated `slurm/q235_all.sbatch` so `medical_easyep_k48 + heal` and Stage 3C (`math_easyep_k48_g3-math-160k + heal`, 3-bit Domain GPTQ + heal on 235B) run *first*, ahead of the slow collapsed `medical_gating_k48` controls.

### 3. Qwen3-30B-A3B controls resubmitted
- Yesterday's two scavenger controls timed out (`9790347` `e-math-k64-heal-off` at 85% / 4h; `9790345` `e-mix-k64-broad` at 49% / 3h).
- Resubmitted on `gpu-he` condo with generous limits: **`9959935`** (`e-math-k64-heal-off`, 6h) and **`9959936`** (`e-mix-k64-broad`, 8h).

---

## Update (2026-12-03): 6 MoE Architectures / 5 Labs, Coding Domain, Exact Scale-QAT & Rigor Audit

All completed summaries across **6 MoE architectures / 5 labs / 4 domains** are now synced locally (**692 benchmark summaries**, **130 healed runs**).

### 1. Exact Bit-Budget-Preserving Scale-QAT (`heal.py --train scales`) — OLMoE & Healthy-vs-Degraded Regime Audit
Freezing exact $b$-bit integer codes $(Q - z)$ and optimizing only the per-group `fp16` scales in log-multiplier space $s = s_0 \exp(\text{clamp}(\delta, -2, 2))$ via fp16 STE (0 extra storage bytes) delivers large rescues in **degraded regimes** (where router-only healing leaves significant accuracy loss), while **regressing slightly (typically −1.2 to −3.6 pts, n.s. on GSM8K)** in already-healthy regimes where router-only healing is saturated:

| Config (`OLMoE-1B-7B`) | Size (GB) | GSM8K | MATH-500 | `val_kl_after` | Key Comparison |
|---|---:|---:|---:|---:|---|
| `full` | 13.84 | 66.2 | 23.2 | — | Baseline |
| `math_easyep_k48_g3 + heal` (router-only) | 2.85 | **61.4** | 18.0 | 0.047 | Already healthy (+8.9 vs RTN, $p<0.0001$) |
| `math_easyep_k48_g3 + Scale-QAT` | 2.85 | 60.0 | 18.4 | 0.049 | −1.4 GSM8K vs router-only ($p=0.32$, n.s.) |
| `math_easyep_k40_g3 + heal` (router-only) | 2.54 | 52.2 | 16.2 | 0.093 | Degraded regime |
| **`math_easyep_k40_2stage-g3 + Scale-QAT`** | **2.54** | **58.3** | **17.4** | **0.069** | **+6.1 pts** vs router-only ($p=0.0001$); matches 8.98 GB bf16 `k40+heal` (57.5%) |
| `math_easyep_k32_g3 + heal` (router-only) | 2.22 | 34.6 | 8.6 | 0.289 | Degraded regime |
| **`math_easyep_k32_g3 + Scale-QAT`** | **2.22** | **49.3** | **11.8** | **0.129** | **+14.6 pts** vs router-only ($p<0.0001$); beats 7.36 GB bf16 `k32+heal` (45.9%) |
| `math_easyep_k48_gmix25 + Scale-QAT` | 2.58 | 56.0 | 15.8 | 0.064 | Mixed 2/3-bit |
| `math_easyep_k48_2stage-g2 + Scale-QAT` | 2.25 | 39.2 | 7.0 | 0.132 | 2-bit pruned |
| `math_easyep_k40_g2 + Scale-QAT` | 2.03 | 35.1 | 4.6 | 0.167 | 6.8× smaller |

**Scale-QAT Healthy-vs-Degraded Summary (all 7 matched router-only vs. Scale-QAT pairs):**

| Regime | Model & Config | Metric | Router-only | + Scale-QAT | Δ (pts) | `val_kl_after` | Verdict |
|---|---|---|---:|---:|---:|---:|---|
| **Degraded** | `OLMoE k32_g3` (2.22 GB) | GSM8K | 34.6 | **49.3** | **+14.6** | `0.289 → 0.129` | Rescue ($p<0.0001$) |
| **Degraded** | `OLMoE k40_2stage-g3` (2.54 GB) | GSM8K | 52.2 | **58.3** | **+6.1** | `0.093 → 0.069` | Rescue ($p=0.0001$) |
| **Degraded** | `DSV2-Lite k32_g3` (5.17 GB) | GSM8K | 37.9 | **53.5** | **+15.6** | `0.239 → 0.095` | Rescue ($p<0.0001$) |
| **Healthy** | `Qwen3-30B k48_g3` (7.36 GB) | 3-Math M3 | **61.4** | 57.8 | −3.6 | `0.060 → 0.055` | Regresses (lower val KL, worse test) |
| **Healthy** | `OLMoE k48_g3` (2.85 GB) | GSM8K | **61.4** | 60.0 | −1.4 | `0.047 → 0.049` | Slight regression ($p=0.32$, n.s.) |
| **Healthy** | `Mixtral k6_g3` (16.52 GB) | GSM8K | **74.1** | 72.9 | −1.2 | `0.032 → 0.033` | Slight regression ($p=0.37$, n.s.) |
| **Healthy** | `Moonlight k32_g3` (5.67 GB) | GSM8K | **79.2** | 77.8 | −1.4 | `0.026 → 0.023` | Slight regression ($p=0.26$, n.s.) |

- **2-bit vs. 3-bit frontier note:** On Qwen3-30B, 2-bit `math_easyep_k64_g2 + Scale-QAT` (`6.96 GB`, `40.0%` M3, **37.5% AIME24 truncation**) is strongly outperformed at nearly the same footprint by 3-bit `math_easyep_k48_g3 + heal` (`7.36 GB`, **`61.4%`** M3). Across architectures, 3-bit pruning + healing dominates 2-bit at matched memory.

### 2. Qwen3-30B-A3B: Coding Domain, OOD Coding Cliff, Scale-QAT & Controls (`runs/eval/`)
- **Pending controls landed:**
  - `math_easyep_k64_heal-router-200` off-domain: GPQA-D **50.6%** (+1.7 over unhealed 48.9%), MedQA **24.7%** (+4.3 over unhealed 20.4%) — math router healing *improves* off-domain!
  - `mix_easyep_k64` broader math: **93.6% GSM8K / 90.8% MATH-500**.
- **2-bit Scale-QAT (`6.96 GB`, 8.8× smaller):** `math_easyep_k64_g2 + Scale-QAT` reaches **40.0% M3** (AIME24 **43.3%** with 37.5% trunc, AIME25 **46.7%**, HMMT25 **30.0%**, `val_kl = 0.114`) — **+29.1 pts** on AIME24 over 10.8 GB `full_q2` RTN (14.2%), though still well behind 3-bit `k48_g3 + heal` (`7.36 GB`, `61.4%` M3).
- **Coding (`humaneval` / `mbpp`, isolated `python -I` execution grader):**

| Config (`Qwen3-30B-A3B`) | Size (GB) | HumanEval | MBPP | `val_kl_after` | Notes |
|---|---:|---:|---:|---:|---|
| `full` | 61.06 | **92.1** | **82.9** | — | Baseline |
| `math_easyep_k64` (OOD Math) | 32.08 | 1.8 | 0.0 | — | Severe OOD Coding Cliff |
| `mix_easyep_k64` (OOD Math+Sci+Med) | 32.08 | 0.6 | 0.0 | — | Severe OOD Coding Cliff |
| `math_easyep_k64_g3 + heal` (OOD Math) | 8.80 | 0.6 | 0.0 | 0.034 | Writes math prose instead of Python `return` |
| `code_easyep_k64` (`lcb_v3`-calibrated) | 32.08 | 88.4 | **83.3** | — | In-domain bf16 |
| `code_easyep_k64_q3` (RTN) | 8.80 | 87.8 | 82.5 | — | — |
| `code_easyep_k64_g3 + heal` | 8.80 | 87.8 | 76.7 | 0.061 | — |
| **`code_easyep_k64_g3 + Scale-QAT`** | **8.80** | **92.1** | **78.2** | **0.052** | 7.0× smaller; within noise of full (HE $p=1.0$, MBPP −4.7, $p=0.12$ n.s.) |
| `code_easyep_k48_g3 + Scale-QAT` | 7.36 | 78.0 | 66.5 | 0.103 | 8.3× smaller |
| `code_gating_k64` | 32.08 | 68.9 | 20.2 | — | Naive gating degrades MBPP by −63 pts |

### 3. Moonlight-16B-A3B (`runs/moonlight/`, Moonshot AI — DeepSeek-V3 arch: sigmoid + 2 shared + MLA)
| Config | Size (GB) | GSM8K | MATH-500 | HumanEval | MBPP | `val_kl_after` |
|---|---:|---:|---:|---:|---:|---:|
| `full` | 31.85 | **83.8** | **67.8** | **74.4** | **65.4** | — |
| `math_easyep_k48` / `+ heal` | 24.60 | 83.5 / 82.6 | **68.8** / **68.8** | — | — | — / 0.001 |
| `math_easyep_k32` / `+ heal` | 17.35 | 80.1 / **84.0** | 60.8 / 59.4 | 34.1 (OOD) | 31.5 (OOD) | — / 0.018 |
| `math_gating_k32` / `+ KL` / `+ CE` | 17.35 | 81.1 / 81.0 / 82.4 | 57.8 / 59.2 / 61.0 | — | — | 0.030 / 0.095 |
| `math_random_k32 + heal` | 17.35 | 0.9 | 0.4 | — | — | 0.411 |
| `full_q3` / **`full_g3 + heal`** | 9.18 / **8.51** | 74.0 / **83.3** | 55.2 / **58.8** | — | — | 0.009 |
| `math_easyep_k48_q3` / **`k48_g3 + Scale-QAT`** | 7.54 / **7.09** | 74.1 / **82.0** | 54.6 / **57.4** | — / **51.2** (OOD) | — / **44.0** (OOD) | 0.010 |
| `math_easyep_k32_q3` / **`k32_g3 + heal`** / `+ Scale-QAT` | 6.13 / **5.67** | 71.9 / **79.2** / 77.8 | 48.2 / **52.2** / 51.8 | — | — | 0.026 / 0.023 |
| `code_easyep_k48` / **`k48_g3 + Scale-QAT`** | 24.60 / **7.09** | — | — | **75.6** / **65.9** | **62.6** / **61.5** | 0.014 |
| **`code_easyep_k32_g3 + Scale-QAT`** | **5.67** | — | — | **66.5** | **58.8** | **0.029** |

### 4. DeepSeek-V2-Lite-Chat (`runs/dsv2lite/`, DeepSeek — unnormalized softmax + 2 shared + MLA)
Clean A/B vs Moonlight at identical 64-expert / 2-shared-expert scale:

| Config | Size (GB) | GSM8K | MATH-500 | HumanEval | MBPP | `val_kl_after` |
|---|---:|---:|---:|---:|---:|---:|
| `full` | 31.34 | **69.6** | **25.8** | **55.5** | **43.6** | — |
| `math_easyep_k48` / `+ heal` | 24.09 | 62.1 / 64.9 | 16.6 / 20.4 | — | — | 0.036 |
| `math_easyep_k32` / `+ heal` | 16.84 | 19.9 / 43.1 | 5.4 / 9.4 | 4.3 (OOD) | 3.5 (OOD) | 0.195 |
| `math_gating_k32` / `+ KL` / `+ CE` | 16.84 | 18.1 / 46.9 / 46.6 | 7.6 / 8.8 / 11.0 | — | — | 0.188 / 0.418 |
| `math_random_k32 + heal` | 16.84 | 1.2 | 0.4 | — | — | 0.528 |
| `math_easyep_k48_q3` / **`k48_g3 + heal`** | 7.03 / **6.58** | 44.7 / **61.5** | 11.2 / **16.4** | — / 18.9 (OOD) | — / 14.4 (OOD) | 0.052 |
| `math_easyep_k32_q3` / `k32_g3 + heal` | 5.62 / 5.17 | 3.3 / 37.9 | 2.0 / 4.6 | — | — | 0.239 |
| **`math_easyep_k32_g3 + Scale-QAT`** | **5.17** | **53.5** | **13.4** | — | — | **0.095** |
| `code_easyep_k48_q3` / **`k48_g3 + heal`** / **`+ Scale-QAT`** | 7.03 / **6.58** | — | — | 25.6 / **42.1** / 39.6 | 23.3 / 33.1 / **37.0** | 0.078 / 0.079 |

### 5. Mixtral-8x7B (`runs/mixtral/`, `Nous-Hermes-2-Mixtral-8x7B-DPO` — coarse 8 experts, top-2)
| Config | Size (GB) | GSM8K | MATH-500 | `val_kl_after` |
|---|---:|---:|---:|---:|
| `full` | 94.12 | **78.1** | **38.2** | — |
| `math_easyep_k6` / `+ heal` | 71.39 | 76.2 / 75.7 | 26.4 / 27.4 | 0.028 |
| `math_easyep_k4` / `+ heal` | 48.66 | 62.5 / 65.3 | 14.2 / 15.0 | 0.068 |
| `math_gating_k6` / `+ heal` & `k4` / `+ KL` / `+ CE` | 71.4 / 48.7 | **0.0–0.2** | **0.0** | **0.558–0.685** (Zone 3) |
| `full_q3` / **`full_g3 + heal`** | **20.96** | 59.9 / **78.4** (+18.5 vs `q3`; +0.3 vs `full`, $p=0.84$ n.s.) | 27.2 / **30.8** | **0.005** |
| `math_easyep_k6_q3` / **`k6_g3 + heal`** / `+ Scale-QAT` | **16.52** | 58.0 / **74.1** (+16.1 vs `q3`) / 72.9 | 18.2 / **22.0** / 21.8 | **0.032** / 0.033 |
| **`math_easyep_k4_g3 + Scale-QAT`** | **12.09** (7.8×) | **61.9** | **14.8** | **0.059** |
| `full_g2 + Scale-QAT` / `k6_g2 + Scale-QAT` | 15.28 / 12.26 | 57.8 / 57.2 | 6.4 / 6.6 | 0.053 / 0.061 |

### 6. Qwen3-235B-A22B Stage 3B Medical Formatting Audit (`runs/q235/`)
Auditing the raw `.jsonl` outputs on MedQA ($n=1,273$) reveals that the apparent `+31.4 pt` strict jump on `medical_easyep_k48` is predominantly a **formatting-drift repair** rather than a massive knowledge rescue:

| Config (`Qwen3-235B-A22B`, MedQA $n=1,273$) | Strict Pass@1 | Lenient Pass@1 | Missing-`\` `boxed{X}` Count | `val_kl` |
|---|---:|---:|---:|---:|
| `full` (~470 GB) | **91.2%** | **91.2%** | `0` | — |
| `medical_easyep_k48` (~185 GB, unhealed) | 59.0% | **87.5%** | **`401` / 1,273** | — |
| **`medical_easyep_k48 + heal` (~185 GB)** | **90.4%** | **90.4%** | **`0`** | **`0.117 → 0.098`** |

- Unhealed `medical_easyep_k48` reached the right clinical letter on **87.5%** of questions, but **401 of 1,273** responses emitted `boxed{X}` missing the leading backslash `\` (rejected by the strict `\boxed{}` grader).
- Router-only healing eliminates **all 401 formatting errors** (`0` missing backslashes) and adds a genuine **`+2.9 pts` lenient clinical gain** (`87.5% → 90.4%`, within `0.8 pts` of `full`), consistent with its modest `val_kl` move (`0.117 → 0.098`).
- Stage 3C (`math_easyep_k48_g3-math-160k + heal`, 3-bit Domain GPTQ + Heal on 235B) is currently running on Oscar (`10008528`).

### 7. Complete Paired Bootstrap Significance Table ($n=10,000$ resamples, sign-flip two-sided $p$-values from raw `.jsonl`)

| Model | Benchmark ($n$) | Baseline → Candidate | Acc (%) | Δ (pts) | 95% Bootstrap CI | Two-sided $p$ |
|---|---|---|---:|---:|---:|---:|
| **OLMoE-1B-7B** | GSM8K ($1,319$) | `k48_q3` → `k48_g3+heal` | 52.5 → 61.4 | **+8.9** | `[+5.8, +11.9]` | **`<0.0001`** |
| **OLMoE-1B-7B** | GSM8K ($1,319$) | `k32_g3+heal` → `k32_g3+ScaleQAT` | 34.6 → 49.3 | **+14.6** | `[+11.7, +17.7]` | **`<0.0001`** |
| **OLMoE-1B-7B** | GSM8K ($1,319$) | `k40_g3+heal` → `k40_2stage+ScaleQAT` | 52.2 → 58.3 | **+6.1** | `[+3.1, +9.2]` | **`0.0001`** |
| **OLMoE-1B-7B** | GSM8K ($1,319$) | `k48_g3+heal` → `k48_g3+ScaleQAT` | 61.4 → 60.0 | −1.4 | `[−4.2, +1.4]` | `0.32` (n.s.) |
| **DeepSeek-V2-Lite** | GSM8K ($1,319$) | `k48_q3` → `k48_g3+heal` | 44.7 → 61.5 | **+16.8** | `[+13.7, +19.9]` | **`<0.0001`** |
| **DeepSeek-V2-Lite** | GSM8K ($1,319$) | `k32_g3+heal` → `k32_g3+ScaleQAT` | 37.9 → 53.5 | **+15.6** | `[+12.4, +18.7]` | **`<0.0001`** |
| **DeepSeek-V2-Lite** | GSM8K ($1,319$) | `k32+heal (bf16)` → `k32_g3+ScaleQAT` | 43.1 → 53.5 | **+10.5** | `[+7.4, +13.5]` | **`<0.0001`** |
| **DeepSeek-V2-Lite** | HumanEval ($164$) | OOD math → In-Domain code `k48_g3+heal` | 18.9 → 42.1 | **+23.2** | `[+15.2, +31.1]` | **`<0.0001`** |
| **DeepSeek-V2-Lite** | MBPP ($257$) | OOD math → In-Domain code `k48_g3+SQ` | 11.7 → 37.0 | **+25.3** | `[+18.7, +31.5]` | **`<0.0001`** |
| **Moonlight-16B** | GSM8K ($1,319$) | `full_q3` → `full_g3+heal` | 74.0 → 83.3 | **+9.3** | `[+6.9, +11.8]` | **`<0.0001`** |
| **Moonlight-16B** | GSM8K ($1,319$) | `k48_q3` → `k48_g3+ScaleQAT` | 74.1 → 82.0 | **+7.9** | `[+5.5, +10.3]` | **`<0.0001`** |
| **Moonlight-16B** | GSM8K ($1,319$) | `k32_q3` → `k32_g3+heal` | 71.9 → 79.2 | **+7.2** | `[+4.7, +9.8]` | **`<0.0001`** |
| **Moonlight-16B** | GSM8K ($1,319$) | `k32_g3+heal` → `k32_g3+ScaleQAT` | 79.2 → 77.8 | −1.4 | `[−3.6, +0.9]` | `0.26` (n.s.) |
| **Moonlight-16B** | HumanEval ($164$) | OOD math → In-Domain code `k48_g3+SQ` | 51.2 → 65.9 | **+14.6** | `[+6.1, +23.2]` | **`0.0017`** |
| **Moonlight-16B** | MBPP ($257$) | OOD math → In-Domain code `k48_g3+SQ` | 44.0 → 61.5 | **+17.5** | `[+11.3, +24.1]` | **`<0.0001`** |
| **Mixtral-8x7B** | GSM8K ($1,319$) | `full` → `full_g3+heal` | 78.1 → 78.4 | +0.3 | `[−2.0, +2.6]` | `0.84` (indistinguishable from full) |
| **Mixtral-8x7B** | GSM8K ($1,319$) | `full_q3` → `full_g3+heal` | 59.9 → 78.4 | **+18.5** | `[+15.6, +21.3]` | **`<0.0001`** |
| **Mixtral-8x7B** | GSM8K ($1,319$) | `k6_q3` → `k6_g3+heal` | 58.0 → 74.1 | **+16.1** | `[+13.2, +19.0]` | **`<0.0001`** |
| **Mixtral-8x7B** | GSM8K ($1,319$) | `k6_g3+heal` → `k6_g3+ScaleQAT` | 74.1 → 72.9 | −1.2 | `[−3.6, +1.2]` | `0.37` (n.s.) |
| **Qwen3-30B-A3B** | HumanEval ($164$) | `code k64_q3` → `code k64_g3+ScaleQAT` | 87.8 → 92.1 | +4.3 | `[−0.6, +9.1]` | `0.14` (n.s.) |
| **Qwen3-30B-A3B** | MBPP ($257$) | `code k64_q3` → `code k64_g3+ScaleQAT` | 82.5 → 78.2 | −4.3 | `[−9.3, +0.4]` | `0.11` (n.s.) |
| **Qwen3-30B-A3B** | HumanEval ($164$) | `full` → `code k64_g3+ScaleQAT` | 92.1 → 92.1 | 0.0 | — | `1.0` (n.s.) |
| **Qwen3-30B-A3B** | MBPP ($257$) | `full` → `code k64_g3+ScaleQAT` | 82.9 → 78.2 | −4.7 | `[−10.1, +0.8]` | `0.12` (n.s.) |

### 8. KL-vs-Retention Caveat Note
`val_kl_after` is a **strong within-model rank correlation for router-only KL healing** (reliably separating Zone-1/2 recoveries from Zone-3 catastrophic collapses within a fixed model, domain, and loss), **not a universal cross-model / cross-regime threshold law**. Documented counterexamples:
1. **2-bit MATH-500 & long-CoT math:** Low `val_kl_after` (`0.053–0.061` on Mixtral `g2 + Scale-QAT`; `0.114` on Qwen3-30B `k64_g2 + Scale-QAT`) coincides with severe MATH-500 / reasoning degradation (`6.4–6.6%` vs `38.2%` full on Mixtral; `40.0%` M3 with `37.5%` AIME24 truncation on Qwen3-30B).
2. **Mixtral `k4`:** `math_easyep_k4 + heal` (`val_kl_after = 0.068`) and `k4_g3 + Scale-QAT` (`0.059`) retain only `14.8–15.0%` MATH-500 (`~39%` of `38.2%` full) despite low validation KL.
3. **OLMoE medical:** `medical_easyep_k32 + heal` (`0.480`), `medical_gating_k32 + heal` (`0.541`), and `medical_easyep_k32_g3 + heal` (`0.581`) sit in what would be Zone 3 on math, yet still retain `20.8–24.7%` MedQA (`69–82%` of `30.2%` full) rather than collapsing to `0%`.
4. **Teacher-free CE runs:** CE optimizes cross-entropy rather than teacher KL, so its logged validation loss (`0.095` on Moonlight `gating_k32+CE`, `0.418` on DSV2-Lite `gating_k32+CE`) is on a different scale and cannot share a KL cutoff.
5. **Scale-QAT:** Optimizing scales/attention/norms can lower `val_kl_after` slightly while regressing test accuracy in healthy regimes (e.g., Qwen3-30B `k48_g3`: `0.060 → 0.055` KL with `61.4% → 57.8%` M3; Moonlight `k32_g3`: `0.026 → 0.023` KL with `79.2% → 77.8%` GSM8K).
6. **5-seq validation-selection optimism:** Healing selects the best checkpoint across periodic evals on only `n_val = 5` held-out calibration sequences, introducing downward selection bias in reported `val_kl_after` (strongest when training more parameters under Scale-QAT).

---

## 2026-12-03 evening: code-domain router healing on gating (Qwen3-30B) + README reframing

**`code_gating_k64_heal-router-200`** (Qwen3-30B, 64/128 experts chosen by gating on `lcb_v3`, router-only KL heal, 200 steps; `val_kl 0.239 → 0.068`; n=1, HumanEval N=164 / MBPP N=257):

| config (Qwen3-30B, code, 32.1 GB bf16) | HumanEval | MBPP | trunc (HE / MBPP) | mean tokens (HE / MBPP) |
|---|---:|---:|---|---|
| `full` (61.1 GB) | 92.1 | 82.9 | 3.7% / 1.9% | 3,434 / 2,836 |
| `code_gating_k64` | 68.9 | 20.2 | 32.3% / 82.9% | 6,805 / 13,684 |
| **`code_gating_k64` + heal router** | **81.7** (+12.8) | **65.8** (+45.6) | 11.0% / 8.2% | 4,585 / 3,825 |
| `code_easyep_k64` (unhealed) | 88.4 | 83.3 | 10.4% / 5.1% | 4,062 / 3,066 |

- Replicates the routing-collapse pattern in a fourth domain: router-only healing cuts MBPP truncation from 83% to 8% and recovers +45.6 pts.
- Unlike math k64 (healed gating within ~2 pts of EASY-EP), a gap remains on code: −6.7 HumanEval, −17.5 MBPP vs unhealed EASY-EP. Expert selection matters more on code than on math at the same pruning level.
- No paired test yet (per-problem `.jsonl` lives on Oscar).

**Docs:** README restructured around full vs EASY-EP vs ours (same experts kept); gating/frequency/random moved to an appendix. New figure `figs/main_comparison.{png,pdf}` (`viz_cross.plot_main_comparison`, 5 models, EASY-EP is 3.5–4.3× larger than ours at matched experts). Clarified that every step uses the same calibration set as pruning (25 problems for Qwen; 120–300 short solutions for the smaller models; exception: medical 160k GPTQ used 100 MedQA demos). Comparison against official quantized releases (e.g. developer 4-bit/8-bit checkpoints) is still TODO. Qwen3-235B Stage 3C (`math_easyep_k48_g3-math-160k_heal-router-200`) has no results yet.

### 9. Final Completed Runs (2026-12-03 Evening): Qwen3-235B 3-Bit (49.51 GB), Code Gating Heal & Real Packed INT4
- **Qwen3-235B-A22B Stage 3C (`math_easyep_k48_g3-math-160k_heal-router-200`, `49.51 GB`, 9.5× smaller than 470.2 GB full):**
  - **AIME 2024:** **81.7%** (1.7% trunc, 13.2K tok) · **AIME 2025:** **75.0%** (4.2% trunc, 16.3K tok) · **HMMT 2025:** **56.7%** (7.5% trunc, 16.9K tok) → **3-Bench Mean = `71.1%`** (`val_kl: 0.0993 → 0.0738`).
  - Matches 189 GB bf16 `k48 + heal` (**71.1%**) at **3.8× smaller memory**, stays within **2.2 pts** of 470 GB full (**73.3%**), and outperforms full bf16 **Qwen3-30B-A3B** (**67.6%** at **61.1 GB**) by **+3.5 pts** while using **11.6 GB less weight memory**. Fits weights + 32K KV cache (`~58 GB`) on a single 80 GB GPU.
- **Qwen3-30B Coding Router-Healing Control (`code_gating_k64_heal-router-200`):**
  - Unhealed `code_gating_k64`: **68.9% HumanEval / 20.2% MBPP** → Healed: **81.7% HumanEval (+12.8) / 65.8% MBPP (+45.6)** (`val_kl = 0.0678`), confirming router healing replicates on a 4th domain (Code) while leaving a larger gap to EASY-EP (`88.4% / 83.3%`) than on Math.
- **Real Packed 4-Bit INT4 Verification (`src/easyep/pack_gptq.py`, `math_easyep_k64_q4_packed` in vLLM `MoeWNA16`):**
  - Packed 9,216 expert tensors into real `awq_moe_wna16_int4` safetensors: **`10.60 GB` on disk** (vs. `10.61 GB` analytic `quant.model_bytes`, 0.1% match).
  - Real vLLM GPU memory on H100/B200: **`11.79 GiB` consumed** (weights + CUDA context) + `1.18 GiB` peak activation + `0.21 GiB` CUDA graph (vs. `31.76 GiB` for bf16 `k64`).
  - Accuracy parity on AIME 2024 (`n=8`, 240 seqs): **`77.9%` real packed INT4** vs. **`76.7%` simulated fake-quant** (`runs/eval/math_easyep_k64_q4`).


## 2026-12-08 documentation snapshot

The final comparison in [the README](../README.md#results) covers six MoE checkpoints evaluated on all four domains. OLMoE, Moonlight, DeepSeek-V2-Lite, and Mixtral have partial domain coverage. The blended comparison equally weights domains after averaging the benchmarks within each domain. See the [figure code](../src/easyep/viz_cross.py) for exact tags.

- **Official comparisons.** MiniCPM5-15B specialists average 77.5% at 5.4 GB and MiniCPM5-2B averages 67.9% at 5.0 GB. Qwen4 specialists average 84.7% at 12.0 GB and the official FP8 release averages 87.9% at an estimated 37.1 GB. The selected Qwen4 math specialist uses GPTQ without the router-healing step.
- **Qwen3-235B.** The 3-bit, 48-expert math specialist is 49.5 GB at 71.1%. For science and code, 64-expert configurations reached 71.0% and 79.7%, respectively, at 60.6 GB. The reported medicine specialist uses 48 experts and scores 89.0% at 49.5 GB. See the [expert-budget figure](../figs/q235_expert_budget.png).
- **Cross-domain code.** Saved math-specialist coding scores cover Qwen3-30B, Moonlight, and DeepSeek-V2-Lite. Other model families have in-domain results in their respective result folders. See the [coding comparison](../figs/ood_coding_cliff.png).

Dated queue notes in earlier entries refer to those runs at the time of writing. Use the model-specific result roots in the [playbook](../docs/AGENT_PLAYBOOK.md#2-how-to-decode-experiment-tags--result-files) to locate saved scores.
