#!/bin/bash
# Submit the phase-1 EASY-EP reproduction DAG. Run on the Oscar login node from ~/easyep.
#   bash slurm/run_all.sh calib  [domains...]    calibration generation + scoring (default: math medical science)
#   bash slurm/run_all.sh full                   unpruned baseline on every benchmark
#   bash slurm/run_all.sh main   [domains...]    domain-specific pruning: {easyep,gating,frequency,random} x {64,32}
#   bash slurm/run_all.sh mix                    mixed-domain pruning (Eq. 4), 64 experts
#   bash slurm/run_all.sh ablate [domain]        Table 3 ablations at 32 experts (w/o token, w/o norm, normed-h variant)
# Jobs that need scores declare afterok dependencies on the score job IDs recorded in $WORK/jobids.
set -euo pipefail
cd "$HOME/easyep"
source slurm/common.sh >/dev/null
IDS=$WORK/jobids; mkdir -p "$IDS"
S=slurm/submit.sh

dep_for() {  # dependency flag for the score job(s) of the given domains, if still pending/running
  local deps=()
  for d in "$@"; do
    [ -f "$IDS/score_$d" ] || continue
    local j; j=$(cat "$IDS/score_$d")
    squeue -h -j "$j" >/dev/null 2>&1 && [ -n "$(squeue -h -j "$j" 2>/dev/null)" ] && deps+=("$j")
  done
  [ ${#deps[@]} -gt 0 ] && echo "--dep $(IFS=:; echo "${deps[*]}")" || true
}

stage=${1:?stage}; shift || true
case $stage in
  calib)
    for d in "${@:-math medical science}"; do for dom in $d; do
      c=$($S slurm/calib.sbatch "$dom"); echo "$c" > "$IDS/calib_$dom"
      s=$($S --dep "$c" slurm/score.sbatch "$dom"); echo "$s" > "$IDS/score_$dom"
      echo "calib $dom: $c -> score $s"
    done; done ;;
  full)
    j=$($S slurm/eval.sbatch full $(eval_benches all)); echo "full: $j" ;;
  main)
    for d in "${@:-math science medical}"; do for dom in $d; do
      for k in 64 32; do for m in easyep gating frequency random; do
        j=$($S $(dep_for "$dom") slurm/eval.sbatch "$dom" "$m" "$k" $(eval_benches "$dom"))
        echo "$dom $m k$k: $j"
      done; done
    done; done ;;
  mix)
    for m in easyep gating frequency; do
      j=$($S $(dep_for math science medical) slurm/eval.sbatch math,science,medical "$m" 64 $(eval_benches all))
      echo "mix $m k64: $j"
    done ;;
  ablate)
    dom=${1:-math}
    for m in gnorm gs easyep_in; do
      j=$($S $(dep_for "$dom") slurm/eval.sbatch "$dom" "$m" 32 $(eval_benches "$dom")); echo "$dom $m k32: $j"
    done ;;
  *) echo "unknown stage $stage"; exit 1 ;;
esac
