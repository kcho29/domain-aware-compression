#!/bin/bash
# Teacher-forced per-token divergence of every pruned / reduced-top-k config vs the full model on one benchmark.
# usage: sbatch [partition flags] slurm/divergence.sbatch <bench> [extra easyep.divergence args...]
#SBATCH -J easyep-div
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 23:59:00
#SBATCH -o /oscar/scratch/%u/easyep/logs/%x-%j.out
set -euo pipefail
source "$HOME/easyep/slurm/common.sh"
BENCH=$1; shift
mkdir -p "$WORK/div"
"$HF_PY" -m easyep.divergence --model "$MODEL" --bench "$BENCH" --full-dir "$WORK/eval/full" \
  --keep-dir "$WORK/keep" --out "$WORK/div/$BENCH.npz" "$@"
