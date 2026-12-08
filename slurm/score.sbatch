#!/bin/bash
# One forward pass over the calibration demos -> per-layer/per-expert importance stats.
# usage: sbatch [partition flags] slurm/score.sbatch <domain> [mode: inp+out|inp|out]
#SBATCH -J easyep-score
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 3:00:00
#SBATCH -o /oscar/scratch/%u/easyep/logs/%x-%j.out
set -euo pipefail
source "$HOME/easyep/slurm/common.sh"
DOM=$1; MODE=${2:-inp+out}
SUFFIX=$([ "$MODE" = "inp+out" ] && echo "" || echo "_${MODE/+/}")
"$HF_PY" -m easyep.score --model "$MODEL" --calib "$WORK/calib/$DOM/$(calib_bench "$DOM").jsonl" \
  --mode "$MODE" --out "$WORK/scores/${DOM}${SUFFIX}.npz"
