#!/bin/bash
# Teacher-forced divergence screen of depth-compressed configs (dropped / looped / weight-tied layers, see
# easyep.divergence.DepthEditor) vs the full model on one benchmark, plus optional pruned references.
# usage: sbatch [partition flags] slurm/divdepth.sbatch <bench> <out-name> [--configs <keep stems>] --depth <specs>...
#SBATCH -J easyep-divd
#SBATCH -c 8
#SBATCH --mem=120G
#SBATCH -t 8:00:00
#SBATCH -o /oscar/scratch/%u/easyep/logs/%x-%j.out
set -euo pipefail
source "$HOME/easyep/slurm/common.sh"
BENCH=$1 NAME=$2; shift 2
mkdir -p "$WORK/divq"
"$HF_PY" -m easyep.divergence --model "$MODEL" --bench "$BENCH" --full-dir "$WORK/eval/full" \
  --keep-dir "$WORK/keep" --configs none --topk-configs --n-seq ${NSEQ:-16} \
  --out "$WORK/divq/${NAME}_$BENCH.npz" "$@"
