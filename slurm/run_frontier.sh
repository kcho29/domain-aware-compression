#!/bin/bash
# Phase 3 (goal B): accuracy-vs-memory frontier. Run on the Oscar login node from ~/easyep.
#   bash slurm/run_frontier.sh base        download Qwen3-30B-A3B-Base, then per-domain SNR stats (easyep.snr)
#   bash slurm/run_frontier.sh screen      teacher-forced divergence of quantized (+pruned) configs
#   bash slurm/run_frontier.sh uniform     pass@1 of the uniform-quant frontier points
#   bash slurm/run_frontier.sh crossdom    cross-domain accuracy of the per-domain EASY-EP k64 models
#   bash slurm/run_frontier.sh alloc       per-expert bit allocations from SNR stats + their divergence screen
#   bash slurm/run_frontier.sh retry|pairs|demos|hyp|demoscreen|impeval|impmore|joint|gptq|healmerge|healq|depth|pipeline|healsel|healscav   2026-11-27 hypothesis batch (see runs/FINDINGS.md)
#   bash slurm/run_frontier.sh broad       (supersedes uniform 8/4/3 + crossdom + math k64q4) same, plus MATH-500/GSM8K
set -euo pipefail
cd "$HOME/easyep"
source slurm/common.sh >/dev/null
IDS=$WORK/jobids; mkdir -p "$IDS"
S=slurm/submit.sh
BIG=--mem=220G   # unpruned quantized checkpoints are 61 GB in /dev/shm

stage=${1:?stage}; shift || true
case $stage in
  base)
    dl=$(MODEL=Qwen/Qwen3-30B-A3B-Base sbatch --parsable slurm/download.sbatch); echo "download $dl"
    for d in ${@:-math science medical code}; do
      j=$($S --dep "$dl" slurm/snr.sbatch "$d"); echo "$j" > "$IDS/snr_$d"; echo "snr $d $j"
    done ;;
  screen)
    q=""
    for c in full math_easyep_k64; do for b in 8 4 3 2; do q="$q $c:q$b"; done; done
    q="$q math_easyep_k96:q4 math_easyep_k96:q3 math_easyep_k80:q4 math_easyep_k80:q3 math_easyep_k48:q8 math_easyep_k48:q4"
    echo "aime24: $(NSEQ=30 $S slurm/divquant.sbatch aime24 grid $q)"
    qs=""; qm=""
    for b in 8 4 3 2; do qs="$qs full:q$b science_easyep_k64:q$b"; qm="$qm full:q$b medical_easyep_k64:q$b"; done
    echo "gpqa: $(NSEQ=60 $S slurm/divquant.sbatch gpqa_diamond grid $qs)"
    echo "medqa: $(NSEQ=100 $S slurm/divquant.sbatch medqa_test grid $qm)" ;;
  uniform)
    for b in ${@:-8 4 3 2}; do
      echo "full q$b: $(BITS=$b $S $BIG slurm/eval.sbatch full $(eval_benches all))"
    done ;;
  crossdom)
    echo "math->sci,med $($S slurm/eval.sbatch math easyep 64 gpqa_diamond medqa_test)"
    echo "sci->math,med $($S slurm/eval.sbatch science easyep 64 aime24 aime25 hmmt25 medqa_test)"
    echo "med->math,sci $($S slurm/eval.sbatch medical easyep 64 aime24 aime25 hmmt25 gpqa_diamond)" ;;
  broad)
    # 2026-11-24: pending jobs were resubmitted with MATH-500 + GSM8K folded in (one vLLM call per config).
    # q2 is left without them: collapsed configs run every sample to 32K tokens.
    B="$(eval_benches math_broad)"
    for b in 8 4 3; do echo "full q$b: $(BITS=$b $S $BIG slurm/eval.sbatch full $(eval_benches all) $B)"; done
    echo "full bf16 broad: $($S slurm/eval.sbatch full $B)"
    echo "math k64 q4: $(BITS=4 $S slurm/eval.sbatch math easyep 64 $(eval_benches math) $B)"
    echo "math k64 (cross+broad): $($S slurm/eval.sbatch math easyep 64 gpqa_diamond medqa_test $B)"
    echo "sci k64 (cross+broad): $($S slurm/eval.sbatch science easyep 64 $(eval_benches math) medqa_test $B)"
    echo "med k64 (cross+broad): $($S slurm/eval.sbatch medical easyep 64 $(eval_benches math) gpqa_diamond $B)"
    echo "mix k64 broad: $($S slurm/eval.sbatch math,science,medical easyep 64 $B)" ;;
  alloc)
    # per-expert bit allocations (CPU, login node) + divergence screen of them. Name: q<objective>-<stats>-<GB>
    A=$WORK/alloc; mkdir -p "$A"
    snr_of() { [ "$1" = mix ] && echo "$WORK"/snr/{math,science,medical,code}.npz || echo "$WORK/snr/$1.npz"; }
    mk() {  # mk <objective> <stats> <budget> [keep-stem]  -> prints the divergence spec
      local name="q$1-$2-$3" stem=${4:-full}
      local out="$A/$([ "$stem" = full ] || echo "${stem}__")$name.json"
      "$HF_PY" -m easyep.alloc --snr $(snr_of "$2") --objective "$1" --budget-gb "$3" \
        $([ "$stem" = full ] || echo "--keep $WORK/keep/$stem.json") --out "$out" >&2
      echo "$stem:$out"
    }
    qm=""; qd=""
    for o in err errn snr snrw; do
      qm="$qm $(mk $o math 14.5) $(mk $o math 8.8 math_easyep_k64)"
      qd="$qd $(mk $o medical 8.8 medical_easyep_k64)"
    done
    for b in 16.3; do for o in errn snr; do qm="$qm $(mk $o math $b)"; done; done
    qm="$qm $(mk errn mix 14.5) $(mk errn mix 8.8 math_easyep_k64)"
    qd="$qd $(mk errn mix 8.8 medical_easyep_k64) $(mk errn math 8.8 medical_easyep_k64) $(mk snr math 8.8 medical_easyep_k64)"
    echo "aime24: $(NSEQ=30 $S slurm/divquant.sbatch aime24 alloc $qm)"
    echo "medqa: $(NSEQ=100 $S slurm/divquant.sbatch medqa_test alloc $qd)" ;;
  night1)
    # 2026-11-25: matched-memory pairs picked from the divergence screen. Time limits sized from phase-1 runtimes
    # (healthy math 2.4-5.3h, MCQ <1.6h, collapse 10-18h) so jobs can backfill on the crowded scavenger partition.
    B="$(eval_benches math_broad)"; M="$(eval_benches math)"; A=$WORK/alloc
    echo "full errn@14.5: $(ALLOC=$A/qerrn-math-14.5.json $S $BIG -t 12:00:00 slurm/eval.sbatch full $M $B)"
    echo "k64 errn@8.8:   $(ALLOC=$A/math_easyep_k64__qerrn-math-8.8.json $S -t 10:00:00 slurm/eval.sbatch math easyep 64 $M $B)"
    echo "k64 q3 (8.8):   $(BITS=3 $S -t 12:00:00 slurm/eval.sbatch math easyep 64 $M $B)"
    echo "sci k64 q3:     $(BITS=3 $S -t 6:00:00 slurm/eval.sbatch science easyep 64 gpqa_diamond)"
    echo "med k64 q3:     $(BITS=3 $S -t 6:00:00 slurm/eval.sbatch medical easyep 64 medqa_test)" ;;
  split)
    # 2026-11-25: scavenger only backfills short jobs, so every eval runs as one job per benchmark (MATH-500+GSM8K
    # together). Throughput is KV-cache-bound (~80 concurrent 12K-token sequences on a B200), so a 240-sequence
    # benchmark saturates a GPU as well as a merged batch does. Limits: healthy 4h, borderline/cross-domain 6h.
    A=$WORK/alloc
    ev() {  # ev <limit> "<ENV=..>" <config args (full | dom method keep)> -- <bench groups, ',' joins benches>
      local lim=$1 envs=$2; shift 2; local cfg=(); while [ "$1" != -- ]; do cfg+=("$1"); shift; done; shift
      local mem=(); [ "${cfg[0]}" = full ] && [ -n "$envs" ] && mem=($BIG)
      for g in "$@"; do
        j=$(env $envs $S "${mem[@]}" -t "$lim" slurm/eval.sbatch "${cfg[@]}" ${g//,/ } 2>/dev/null)
        echo "${envs:-bf16} ${cfg[*]} [$g] -> $j"
      done
    }
    MATH="aime24 aime25 hmmt25 math500,gsm8k"
    ev 4:00:00 BITS=8 full -- $MATH gpqa_diamond medqa_test
    ev 6:00:00 BITS=3 full -- $MATH gpqa_diamond medqa_test
    ev 6:00:00 BITS=2 full -- aime24
    ev 4:00:00 BITS=4 math easyep 64 -- $MATH
    ev 6:00:00 BITS=3 math easyep 64 -- $MATH
    ev 6:00:00 ALLOC=$A/qerrn-math-14.5.json full -- $MATH
    ev 6:00:00 ALLOC=$A/math_easyep_k64__qerrn-math-8.8.json math easyep 64 -- $MATH
    ev 6:00:00 "" math easyep 64 -- gpqa_diamond medqa_test math500,gsm8k
    ev 6:00:00 "" science easyep 64 -- $MATH medqa_test
    ev 6:00:00 "" medical easyep 64 -- $MATH gpqa_diamond ;;
  sweep)
    # joint prune + error-guided (errn) bit allocation: keep in {128,96,80,64,48} x budgets between all-2-bit and
    # uniform 4-bit, plus matched uniform points; one divergence screen per domain.
    A=$WORK/alloc; mkdir -p "$A"
    declare -A BUD=([full]="12.0 13.0 14.5 16.3" [96]="10.0 11.6 12.5" [80]="9.0 10.2 11.0" [64]="8.0 8.8 9.7"
                    [48]="6.8 7.4 8.0")
    declare -A BENCH=([math]=aime24 [science]=gpqa_diamond [medical]=medqa_test)
    declare -A NSEQS=([math]=30 [science]=60 [medical]=100)
    for dom in ${@:-math science medical}; do
      q=""
      for k in full 96 80 64 48; do
        stem=$([ $k = full ] && echo full || echo "${dom}_easyep_k$k")
        if [ $k != full ] && [ ! -f "$WORK/keep/$stem.json" ]; then
          "$HF_PY" -m easyep.select --scores "$WORK/scores/$dom.npz" --method easyep --keep $k --out "$WORK/keep/$stem.json" >&2
        fi
        [ $k != full ] && q="$q $stem:q4 $stem:q3"
        for b in ${BUD[$k]}; do
          out="$A/$([ $k = full ] || echo "${stem}__")qerrn-$dom-$b.json"
          "$HF_PY" -m easyep.alloc --snr "$WORK/snr/$dom.npz" --objective errn --budget-gb $b \
            $([ $k = full ] || echo "--keep $WORK/keep/$stem.json") --out "$out" >&2
          q="$q $stem:$out"
        done
      done
      echo "$dom sweep: $(NSEQ=${NSEQS[$dom]} $S -t 3:00:00 slurm/divquant.sbatch ${BENCH[$dom]} sweep $q)"
    done ;;
  night2)
    # k96 q4 (14.4 GB) screened as good as the best allocation at 14.5 GB: get its pass@1
    for g in aime24 aime25 hmmt25 math500,gsm8k; do
      echo "k96 q4 [$g]: $(BITS=4 $S -t 3:00:00 slurm/eval.sbatch math easyep 96 ${g//,/ })"
    done ;;
  night3)
    # cross-domain allocation check on MedQA: medical-pruned k64 at 8.8 GB, bits from medical vs math statistics
    A=$WORK/alloc
    echo "med errn-medical: $(ALLOC=$A/medical_easyep_k64__qerrn-medical-8.8.json $S -t 3:00:00 slurm/eval.sbatch medical easyep 64 medqa_test)"
    echo "med errn-math: $(ALLOC=$A/medical_easyep_k64__qerrn-math-8.8.json $S -t 5:00:00 slurm/eval.sbatch medical easyep 64 medqa_test)" ;;
  night4)
    # frontier points from the math sweep screen (joint prune + errn allocation), AIME/HMMT only (MATH-500/GSM8K at ceiling)
    A=$WORK/alloc
    for g in aime24 aime25 hmmt25; do
      echo "k96 errn@11.6 [$g]: $(ALLOC=$A/math_easyep_k96__qerrn-math-11.6.json $S -t 3:00:00 slurm/eval.sbatch math easyep 96 $g)"
      echo "k80 errn@10.2 [$g]: $(ALLOC=$A/math_easyep_k80__qerrn-math-10.2.json $S -t 3:00:00 slurm/eval.sbatch math easyep 80 $g)"
      echo "full errn@16.3 [$g]: $(ALLOC=$A/qerrn-math-16.3.json $S $BIG -t 3:00:00 slurm/eval.sbatch full $g)"
    done ;;
  mcqfront)
    # measured frontier on the fast MCQ domains (MedQA ~10-25 min, GPQA ~25 min per config): sweep frontier points,
    # matched uniform points and prune-only points. Short limits so they backfill.
    A=$WORK/alloc
    for dom in medical science; do
      b=$([ $dom = medical ] && echo medqa_test || echo gpqa_diamond)
      lim=$([ $dom = medical ] && echo 1:00:00 || echo 1:30:00)
      e() { echo "$dom $* -> $(env "$@" 2>/dev/null)"; }
      for g in 16.3 14.5; do e ALLOC=$A/qerrn-$dom-$g.json $S $BIG -t $lim slurm/eval.sbatch full $b; done
      for kb in 96:12.5 96:11.6 80:11.0 80:10.2 64:9.7 48:8.0; do k=${kb%:*}; g=${kb#*:}
        e ALLOC=$A/${dom}_easyep_k${k}__qerrn-$dom-$g.json $S -t $lim slurm/eval.sbatch $dom easyep $k $b; done
      for k in 96 80 48; do e BITS=4 $S -t $lim slurm/eval.sbatch $dom easyep $k $b; e BITS=3 $S -t $lim slurm/eval.sbatch $dom easyep $k $b; done
      for k in 96 80 48; do e $S -t $lim slurm/eval.sbatch $dom easyep $k $b; done
    done ;;
  retry)
    # 2026-11-27: engine-init failures and timeouts from the mcqfront/night4/split batches
    A=$WORK/alloc
    echo "full q3 aime25: $(BITS=3 $S $BIG -t 3:00:00 slurm/eval.sbatch full aime25)"
    echo "full errn-math@16.3 aime24: $(ALLOC=$A/qerrn-math-16.3.json $S $BIG -t 3:00:00 slurm/eval.sbatch full aime24)"
    echo "full errn-sci@16.3 gpqa: $(ALLOC=$A/qerrn-science-16.3.json $S $BIG -t 3:00:00 slurm/eval.sbatch full gpqa_diamond)"
    echo "sci k96 q3 gpqa: $(BITS=3 $S -t 3:00:00 slurm/eval.sbatch science easyep 96 gpqa_diamond)"
    echo "sci k48 q4 gpqa: $(BITS=4 $S -t 4:00:00 slurm/eval.sbatch science easyep 48 gpqa_diamond)"
    echo "sci k48 errn@8.0 gpqa: $(ALLOC=$A/science_easyep_k48__qerrn-science-8.0.json $S -t 4:00:00 slurm/eval.sbatch science easyep 48 gpqa_diamond)"
    echo "sci k48 q3 (baseline, missing): $(BITS=3 $S -t 3:00:00 slurm/eval.sbatch science easyep 48 gpqa_diamond)"
    # ^ 9745641 looped (32% of GPQA in 2 h, cancelled); rerun with N=1 sample/problem: 9749660
    ;;
  pairs)
    # H2: errn allocation vs uniform 3-bit at the same keep-count, filling the missing halves of matched pairs
    A=$WORK/alloc
    for k in 80 96; do for g in aime24 aime25 hmmt25; do
      echo "math k$k q3 [$g]: $(BITS=3 $S -t 3:00:00 slurm/eval.sbatch math easyep $k $g)"; done; done
    echo "sci k64 errn@8.8 gpqa: $(ALLOC=$A/science_easyep_k64__qerrn-science-8.8.json $S -t 3:00:00 slurm/eval.sbatch science easyep 64 gpqa_diamond)" ;;
  demos)
    # H5: how many calibration demos does the allocation need? SNR stats from the first n demos
    for d in ${@:-math medical}; do for n in 3 5 10; do
      j=$(LIMIT=$n $S -t 3:00:00 slurm/snr.sbatch $d); echo "$j" > "$IDS/snr_${d}_n$n"; echo "snr $d n=$n $j"; done; done ;;
  hyp)
    # one divergence screen per domain: H3 cross-domain stats (3x3 at 8.8 GB), H4 pruning-domain x allocation-domain,
    # H6 per-layer bits (layer), H7 usage-only (use), H8 EASY-EP scores as allocator (imp); errn + uniform q3 baselines
    A=$WORK/alloc
    declare -A BENCH=([math]=aime24 [science]=gpqa_diamond [medical]=medqa_test)
    declare -A NSEQS=([math]=30 [science]=60 [medical]=100)
    declare -A OTHER=([math]=medical [science]=medical [medical]=math)
    mk() {  # mk <objective> <stats> <budget> <stem>  -> spec
      local out="$A/$([ "$4" = full ] || echo "${4}__")q$1-$2-$3.json"
      [ -f "$out" ] || "$HF_PY" -m easyep.alloc --snr "$WORK/snr/$2.npz" --objective "$1" --budget-gb "$3" \
        $([ "$1" = imp ] && echo "--scores $WORK/scores/$2.npz") \
        $([ "$4" = full ] || echo "--keep $WORK/keep/$4.json") --out "$out" >&2
      echo "$4:$out"
    }
    for dom in ${@:-math science medical}; do
      o=${OTHER[$dom]} k64=${dom}_easyep_k64 k80=${dom}_easyep_k80 ok64=${OTHER[$dom]}_easyep_k64
      q="$k64:q3 $ok64:q3 $k80:q3 full:q3"
      for st in math science medical mix; do
        [ $st = mix ] && [ ! -f "$A/${k64}__qerrn-mix-8.8.json" ] && continue
        q="$q $(mk errn $st 8.8 $k64)"; done                          # H3 (mix only where it exists)
      q="$q $(mk errn $dom 8.8 $ok64) $(mk errn $o 8.8 $ok64)"         # H4: other-domain pruning x {own, other} stats
      for obj in layer use imp; do
        q="$q $(mk $obj $dom 8.8 $k64) $(mk $obj $dom 10.2 $k80) $(mk $obj $dom 14.5 full)"; done
      q="$q $(mk errn $dom 10.2 $k80) $(mk errn $dom 14.5 full)"
      echo "$dom hyp ($(wc -w <<<"$q") configs): $(NSEQ=${NSEQS[$dom]} $S -t 3:00:00 slurm/divquant.sbatch ${BENCH[$dom]} hyp $q)"
    done ;;
  demoscreen)
    # H5 screen once the reduced-demo SNR stats exist: errn at 8.8 GB (k64) and 14.5 GB (full) from n = 3/5/10/25 demos
    A=$WORK/alloc
    declare -A BENCH=([math]=aime24 [medical]=medqa_test)
    declare -A NSEQS=([math]=30 [medical]=100)
    for dom in ${@:-math medical}; do
      k64=${dom}_easyep_k64; q="$k64:q3 $k64:$A/${k64}__qerrn-$dom-8.8.json full:$A/qerrn-$dom-14.5.json"
      for n in 3 5 10; do
        "$HF_PY" -m easyep.alloc --snr "$WORK/snr/${dom}_n$n.npz" --objective errn --budget-gb 8.8 --keep "$WORK/keep/$k64.json" --out "$A/${k64}__qerrn-${dom}n$n-8.8.json" >&2
        "$HF_PY" -m easyep.alloc --snr "$WORK/snr/${dom}_n$n.npz" --objective errn --budget-gb 14.5 --out "$A/qerrn-${dom}n$n-14.5.json" >&2
        q="$q $k64:$A/${k64}__qerrn-${dom}n$n-8.8.json full:$A/qerrn-${dom}n$n-14.5.json"
      done
      echo "$dom demos screen: $(NSEQ=${NSEQS[$dom]} $S -t 3:00:00 slurm/divquant.sbatch ${BENCH[$dom]} demos $q)"
    done ;;
  impeval)
    # 2026-11-27: hyp screens show usage-only (use) and EASY-EP-score (imp) allocation >= errn at every budget on
    # AIME24 and MedQA. Measure pass@1 of imp (no extra calibration pass at all) and use vs the errn points.
    A=$WORK/alloc
    ev() { local a=$1 dom=$2 k=$3 lim=$4; shift 4
      local f=$A/$([ $k = full ] || echo "${dom}_easyep_k${k}__")$a.json
      for g in "$@"; do
        if [ $k = full ]; then echo "full $a [$g]: $(ALLOC=$f $S $BIG -t $lim slurm/eval.sbatch full $g)"
        else echo "$dom k$k $a [$g]: $(ALLOC=$f $S -t $lim slurm/eval.sbatch $dom easyep $k $g)"; fi; done; }
    ev qimp-medical-10.2 medical 80 1:30:00 medqa_test; ev quse-medical-10.2 medical 80 1:30:00 medqa_test
    ev qimp-medical-8.8 medical 64 1:30:00 medqa_test;  ev qimp-medical-14.5 medical full 1:30:00 medqa_test
    ev qimp-math-10.2 math 80 3:00:00 aime24 aime25 hmmt25
    ev qimp-math-8.8 math 64 3:00:00 aime24 aime25 hmmt25
    ev qimp-science-10.2 science 80 2:00:00 gpqa_diamond ;;
  impmore)
    # 2026-11-28: imp vs errn pooled -0.57 +- 0.76 over 5 pairs; add the full-model math/science imp points to
    # tighten it, and math k80 errn@11.0 to fill the 3.5-bit math column.
    A=$WORK/alloc
    ev() { local a=$1 dom=$2 k=$3 lim=$4; shift 4
      local f=$A/$([ $k = full ] || echo "${dom}_easyep_k${k}__")$a.json
      for g in "$@"; do
        if [ $k = full ]; then echo "full $a [$g]: $(ALLOC=$f $S $BIG -t $lim slurm/eval.sbatch full $g)"
        else echo "$dom k$k $a [$g]: $(ALLOC=$f $S -t $lim slurm/eval.sbatch $dom easyep $k $g)"; fi; done; }
    ev qimp-math-14.5 math full 5:00:00 aime24 aime25 hmmt25; ev qimp-science-14.5 science full 4:00:00 gpqa_diamond
    ev qerrn-math-11.0 math 80 5:00:00 aime24 aime25 hmmt25 ;;
  joint)
    # 2026-11-28: joint drop-or-quantize (easyep.alloc --drop-weight 3 --bit2-weight 2: the easyep.predict damage).
    # The solver picks the keep count M, which experts, and their bits under one objective. Screen at 7.4/8.8/10.2/
    # 11.6 GB against errn and uniform q3 at the same memory (the EASY-EP-then-allocate pipeline).
    A=$WORK/alloc
    declare -A BENCH=([math]=aime24 [science]=gpqa_diamond [medical]=medqa_test)
    declare -A NSEQS=([math]=30 [science]=60 [medical]=100)
    declare -A CAND=([7.4]="40 48 56 64" [8.8]="56 64 72 80" [10.2]="72 80 88 96" [11.6]="80 88 96 104 112")
    declare -A REF=([7.4]=48 [8.8]=64 [10.2]=80 [11.6]=96)
    for dom in ${@:-math science medical}; do
      q=""; used=" "
      for gb in 7.4 8.8 10.2 11.6; do
        log=$("$HF_PY" -m easyep.alloc --snr "$WORK/snr/$dom.npz" --objective errn --budget-gb $gb --drop-weight 3 \
          --bit2-weight 2 --scores "$WORK/scores/$dom.npz" --keep-per-layer ${CAND[$gb]} \
          --keep-out "$WORK/keep/tmp_${dom}_joint_k{M}.json" --out "$A/${dom}_joint_k{M}__qjoint-$dom-$gb.json" 2>&1)
        m=$(echo "$log" | grep -o "${dom}_joint_k[0-9]*__" | head -1 | grep -o "[0-9]*")
        echo "$dom $gb GB -> M=$m  $(echo "$log" | tail -1 | grep -o 'bits histogram.*')" >&2
        case $used in *" $m "*) echo "  M=$m already used for $dom at another budget, skipping $gb GB" >&2
          rm -f "$WORK/keep/tmp_${dom}_joint_k$m.json" "$A/${dom}_joint_k${m}__qjoint-$dom-$gb.json"; continue ;; esac
        used="$used$m "
        mv "$WORK/keep/tmp_${dom}_joint_k$m.json" "$WORK/keep/${dom}_joint_k$m.json"
        sed -i "s|keep/tmp_${dom}_joint|keep/${dom}_joint|" "$A/${dom}_joint_k${m}__qjoint-$dom-$gb.json"
        r=${dom}_easyep_k${REF[$gb]}
        q="$q ${dom}_joint_k$m:$A/${dom}_joint_k${m}__qjoint-$dom-$gb.json $r:q3"
        [ -f "$A/${r}__qerrn-$dom-$gb.json" ] && q="$q $r:$A/${r}__qerrn-$dom-$gb.json"
      done
      echo "$dom joint screen: $(NSEQ=${NSEQS[$dom]} $S -t 4:00:00 slurm/divquant.sbatch ${BENCH[$dom]} joint $q)"
    done ;;
  gptq)
    # 2026-11-28: domain-calibrated GPTQ vs generic (WikiText-2) GPTQ vs RTN, full model, matched calibration tokens.
    # Round 1: 3-bit on every benchmark (cross-domain included); 2-bit on the MCQ domains only.
    ALL="aime24 aime25 hmmt25 gpqa_diamond medqa_test"
    g() { local cal=$1 ntok=$2 b=$3 lim=$4; shift 4
      echo "g$b $cal ${ntok} [$*]: $(GPTQ=$cal GPTQ_TOKENS=$ntok BITS=$b $S $BIG -t $lim slurm/eval.sbatch full "$@")"; }
    g math 160000 3 8:00:00 $ALL;  g science 160000 3 8:00:00 $ALL;  g wikitext2 160000 3 8:00:00 $ALL
    g medical 57000 3 8:00:00 $ALL; g wikitext2 57000 3 3:00:00 medqa_test
    g medical 57000 2 4:00:00 medqa_test;    g wikitext2 57000 2 4:00:00 medqa_test
    g science 160000 2 5:00:00 gpqa_diamond; g wikitext2 160000 2 5:00:00 gpqa_diamond ;;
  healmerge)
    # 2026-11-28 round 1: does merging (instead of dropping) or distillation healing rescue aggressive pruning?
    # Targets: k48, where EASY-EP collapses on math (35.7 pooled) and MedQA drops to ~80. Compare with the existing
    # math_easyep_k48 / medical_easyep_k48 bf16 evals (paired). Heal jobs hold teacher + student: B200 only.
    M3="aime24 aime25 hmmt25"
    echo "merge math k48: $(MERGE=1 $S -t 8:00:00 slurm/eval.sbatch math easyep 48 $M3)"
    echo "merge med k48: $(MERGE=1 $S -t 3:00:00 slurm/eval.sbatch medical easyep 48 medqa_test)"
    for h in router router,attn router,attn,experts; do
      echo "heal $h math k48: $(HEAL=$h $S $BIG --constraint=b200 -t 10:00:00 slurm/eval.sbatch math easyep 48 $M3)"
    done
    echo "heal router med k48: $(HEAL=router $S $BIG --constraint=b200 -t 5:00:00 slurm/eval.sbatch medical easyep 48 medqa_test)" ;;
  healq)
    # 2026-11-28 round 2: router healing rescued bf16 math k48 (+27.6, = full_q3) but bf16 k48 is 24.8 GB > q3's 14.5.
    # Does it compose with 3-bit experts (k64 q3 = 8.8 GB, k48 q3 = 7.4 GB)? Factorial on math k64: {RTN, domain GPTQ}
    # x {no heal, heal}; RTN/no-heal = existing math_easyep_k64_q3. Router-only healing keeps experts on the grid.
    M3="aime24 aime25 hmmt25"
    H=(--constraint=b200 $BIG)
    echo "math k64 q3 heal: $(BITS=3 HEAL=router $S "${H[@]}" -t 6:00:00 slurm/eval.sbatch math easyep 64 $M3)"
    echo "math k48 q3 heal: $(BITS=3 HEAL=router $S "${H[@]}" -t 6:00:00 slurm/eval.sbatch math easyep 48 $M3)"
    echo "math k64 g3 heal: $(GPTQ=math BITS=3 HEAL=router $S "${H[@]}" -t 8:00:00 slurm/eval.sbatch math easyep 64 $M3)"
    echo "math k64 g3: $(GPTQ=math BITS=3 $S $BIG -t 8:00:00 slurm/eval.sbatch math easyep 64 $M3)"
    echo "med k48 q3 heal: $(BITS=3 HEAL=router $S "${H[@]}" -t 3:00:00 slurm/eval.sbatch medical easyep 48 medqa_test)"
    echo "sci k48 q3 heal: $(BITS=3 HEAL=router $S "${H[@]}" -t 3:00:00 slurm/eval.sbatch science easyep 48 gpqa_diamond)"
    echo "sci k48 q3 (baseline, missing): $(BITS=3 $S -t 3:00:00 slurm/eval.sbatch science easyep 48 gpqa_diamond)"
    # ^ 9745641 looped (32% of GPQA in 2 h, cancelled); rerun with N=1 sample/problem: 9749660
    ;;
  healsel)
    # 2026-11-29: is EASY-EP's advantage over gating/frequency (77 vs 8 AIME24 at k64) expert *selection* or a routing
    # artifact that router healing removes? And does healing rescue k32, where EASY-EP collapses everywhere?
    # Unhealed baselines exist (all 100% truncated). N=4 samples/problem bounds the cost if a config still loops.
    M3="aime24 aime25 hmmt25"; H=(--constraint=b200 $BIG -t 8:00:00)
    for mk in easyep:64 gating:64 frequency:64 random:64 easyep:32; do
      IFS=: read -r m k <<< "$mk"
      echo "heal $m k$k: $(N=4 HEAL=router $S "${H[@]}" slurm/eval.sbatch math $m $k $M3)"
    done ;;
  pipeline)
    # 2026-11-28: EASY-EP prune -> domain-calibrated GPTQ 3-bit -> router healing. Math k64 @ 8.8 GB: 64.6, +4.86 vs
    # k64 q3 (p=0.003), = full_q3 @ 14.5 GB. Replicate in science/medical (k64, 8.8 GB) and push math to k48 (7.4 GB).
    H=(--constraint=b200 $BIG)
    echo "math k48 g3 heal: $(GPTQ=math BITS=3 HEAL=router $S "${H[@]}" -t 7:00:00 slurm/eval.sbatch math easyep 48 aime24 aime25 hmmt25)"
    echo "sci k64 g3 heal: $(GPTQ=science BITS=3 HEAL=router $S "${H[@]}" -t 4:00:00 slurm/eval.sbatch science easyep 64 gpqa_diamond)"
    echo "med k64 g3 heal: $(GPTQ=medical GPTQ_TOKENS=57000 BITS=3 HEAL=router $S "${H[@]}" -t 4:00:00 slurm/eval.sbatch medical easyep 64 medqa_test)" ;;
  healscav)
    # 2026-11-29: condo at its 80-GPU cap (labmates' multi-day jobs) and all B200s draining -> the pipeline + healsel
    # jobs moved to preemptible scavenger on 2x H100, teacher on the 2nd GPU (HEAL_TDEV); eval runs TP=2.
    export HEAL_TDEV=cuda:1 FORCE=scavenger
    H=($BIG --gres=gpu:2 --constraint="h100|h100-nvl")
    echo "math k48 g3 heal: $(GPTQ=math BITS=3 HEAL=router $S "${H[@]}" -t 8:00:00 slurm/eval.sbatch math easyep 48 aime24 aime25 hmmt25)"
    echo "sci k64 g3 heal: $(GPTQ=science BITS=3 HEAL=router $S "${H[@]}" -t 5:00:00 slurm/eval.sbatch science easyep 64 gpqa_diamond)"
    echo "med k64 g3 heal: $(GPTQ=medical GPTQ_TOKENS=57000 BITS=3 HEAL=router $S "${H[@]}" -t 5:00:00 slurm/eval.sbatch medical easyep 64 medqa_test)"
    for mk in easyep:64 gating:64 frequency:64 random:64 easyep:32; do
      IFS=: read -r m k <<< "$mk"
      echo "heal $m k$k: $(N=4 HEAL=router $S "${H[@]}" -t 9:00:00 slurm/eval.sbatch math $m $k aime24 aime25 hmmt25)"
    done ;;
  depth)
    # 2026-11-28: looped / weight-tied layers as a third compression axis (user: "we could try it"). Screen every
    # single-layer edit (drop, tiefull = run layer L-1 twice, tiemlp = share L-1's MoE block, + a few tieexp =
    # L-1's experts under L's own router) against EASY-EP pruning at matched expert memory: tying n layers frees
    # n/48 of expert weights ~ dropping 2.67n experts/layer (k120 ~ 3 layers, k112 ~ 6, k104 ~ 9, k96 ~ 12).
    specs=""
    for l in $(seq 1 47); do specs="$specs drop:$l tiefull:$l tiemlp:$l"; done
    for l in 4 12 20 28 36 44; do specs="$specs tieexp:$l"; done
    for pair in aime24:math:16 medqa_test:medical:60; do
      IFS=: read -r b d n <<< "$pair"; refs=""
      for k in 120 112 104 96; do
        [ -f "$WORK/keep/${d}_easyep_k$k.json" ] || "$HF_PY" -m easyep.select --scores "$WORK/scores/$d.npz" \
          --method easyep --keep $k --out "$WORK/keep/${d}_easyep_k$k.json" >/dev/null
        refs="$refs ${d}_easyep_k$k"
      done
      echo "depth $b: $(NSEQ=$n $S slurm/divdepth.sbatch $b depth --configs $refs --depth $specs)"
    done ;;
  rigor-hsel-sci)
    # Replicate H-sel (router healing rescues collapsed gating/frequency) on science (GPQA-D, where gating/freq are 93-97% truncated)
    for m in easyep gating frequency; do
      echo "sci heal $m k64: $(FORCE=both JOB_NAME=e-sci-heal-$m-k64 HEAL=router $S $BIG -t 3:00:00 slurm/eval.sbatch science $m 64 gpqa_diamond)"
    done ;;
  rigor-sft)
    # Control: does router healing need teacher KL, or does plain next-token CE (no teacher model) work just as well?
    M3="aime24 aime25 hmmt25"
    echo "ce heal gating k64: $(FORCE=both JOB_NAME=e-ce-gating-k64 N=4 HEAL=router HEAL_LOSS=ce $S -t 6:00:00 slurm/eval.sbatch math gating 64 $M3)"
    echo "ce heal easyep k48: $(FORCE=both JOB_NAME=e-ce-easyep-k48 N=4 HEAL=router HEAL_LOSS=ce $S -t 6:00:00 slurm/eval.sbatch math easyep 48 $M3)" ;;
  rigor-sci2x2)
    # Close the science k64 2x2: {RTN, science-GPTQ} x {no heal, heal} (RTN/no-heal and GPTQ+heal already exist)
    echo "sci k64 g3 (no heal): $(FORCE=both JOB_NAME=e-sci-k64-g3 GPTQ=science BITS=3 $S $BIG -t 3:00:00 slurm/eval.sbatch science easyep 64 gpqa_diamond)"
    echo "sci k64 q3 + heal:    $(FORCE=both JOB_NAME=e-sci-k64-q3heal BITS=3 HEAL=router $S $BIG -t 3:00:00 slurm/eval.sbatch science easyep 64 gpqa_diamond)" ;;
  rigor-broad)
    # Missing bf16 EASY-EP baselines on shifted math (MATH-500, GSM8K) + pure-healing off-domain check (without GPTQ)
    echo "math k64 bf16 broad:  $(FORCE=both JOB_NAME=e-math-k64-broad $S -t 3:00:00 slurm/eval.sbatch math easyep 64 math500 gsm8k)"
    echo "mix k64 bf16 broad:   $(FORCE=both JOB_NAME=e-mix-k64-broad $S -t 3:00:00 slurm/eval.sbatch math,science,medical easyep 64 math500 gsm8k)"
    echo "math k64 heal offdom: $(FORCE=both JOB_NAME=e-math-k64-heal-off HEAL=router $S $BIG -t 4:00:00 slurm/eval.sbatch math easyep 64 gpqa_diamond medqa_test)" ;;
  rigor-med160k)
    # Test if medical k64 pipeline non-replication was just 57k-token data starvation (generate 100 medqa_train demos -> ~160k tokens)
    cjob=$(LIMIT=100 OUT_SUB=medical_100 FORCE=both JOB_NAME=e-calib-med100 $S -t 2:00:00 slurm/calib.sbatch medical)
    echo "calib medical 100 demos: $cjob"
    echo "After calib finishes, run: CALIB_FILE=\$WORK/calib/medical_100/medqa_train.jsonl GPTQ=medical GPTQ_TOKENS=160000 BITS=3 HEAL=router FORCE=both JOB_NAME=e-med-k64-g3heal-160k $S $BIG -t 4:00:00 slurm/eval.sbatch medical easyep 64 medqa_test" ;;
  rigor-speed)
    # Controlled same-GPU throughput comparison: full vs k64 vs k48
    echo "speed bench: $(FORCE=both JOB_NAME=e-speed-bench $S -t 1:00:00 slurm/bench_speed.sbatch math)" ;;
  *) echo "unknown stage $stage"; exit 1 ;;
esac
