#!/bin/bash
# Partition-aware sbatch wrapper for Oscar.
# Set CONDO_ACCOUNT and CONDO_QOS to use your lab's allocation. Otherwise the default
# is scavenger (preemptible with requeue). FAST=0 also allows Max-Q GPUs.
# Set EXCLUDE to a comma-separated list of nodes to avoid on your cluster.
# usage: slurm/submit.sh [--dep JOBID[:JOBID]] <script.sbatch> [args...]
#        FORCE=condo|scavenger|gpu slurm/submit.sh ...
#        FORCE=both JOB_NAME=<unique> slurm/submit.sh ...   first twin to start cancels the other
set -euo pipefail
COMMON_FLAGS=(--parsable)
if [ "${1:-}" = "--dep" ]; then
  COMMON_FLAGS+=(--dependency=afterok:"$2")
  shift 2
fi
if [ -n "${EXCLUDE:-}" ]; then COMMON_FLAGS+=(--exclude="$EXCLUDE"); fi

choice=${FORCE:-scavenger}
if [ -z "${FORCE:-}" ] && [ -n "${CONDO_ACCOUNT:-}" ] && [ -n "${CONDO_QOS:-}" ]; then
  choice=condo
fi
if [ -z "${GPUS:-}" ]; then
  if [ "${FAST:-1}" = 1 ]; then GPUS="h100|b200"; else GPUS="h100|b200|maxq"; fi
fi
if [ -z "${SGPUS:-}" ]; then
  if [ "${FAST:-1}" = 1 ]; then SGPUS="h100|h100-nvl|b200"; else SGPUS="h100|h100-nvl|b200|maxq"; fi
fi

SCAVENGER_FLAGS=(-p gpu-scavenger --account=gpu-scavenger --qos=gpu-scavenger --gres=gpu:1 --requeue
                 --constraint="$SGPUS")
if [ "$choice" = condo ] || [ "$choice" = both ]; then
  : "${CONDO_ACCOUNT:?Set CONDO_ACCOUNT to your Slurm allocation}"
  : "${CONDO_QOS:?Set CONDO_QOS to your Slurm allocation QoS}"
  CONDO_FLAGS=(-p gpu-he --account="$CONDO_ACCOUNT" --qos="$CONDO_QOS" --gres=gpu:1 --constraint="$GPUS")
fi

echo "[submit] partition choice: $choice" >&2
case "$choice" in
  condo) FLAGS=("${CONDO_FLAGS[@]}") ;;
  scavenger) FLAGS=("${SCAVENGER_FLAGS[@]}") ;;
  gpu) FLAGS=(-p gpu --gres=gpu:2 --constraint="l40s|a6000|a40") ;;
  both)
    # common.sh (TWIN=1) lets the first copy to start cancel its counterpart.
    : "${JOB_NAME:?FORCE=both needs JOB_NAME (shared by the two copies)}"
    export TWIN=1
    c=$(sbatch "${COMMON_FLAGS[@]}" -J "$JOB_NAME" "${CONDO_FLAGS[@]}" "$@")
    s=$(sbatch "${COMMON_FLAGS[@]}" -J "$JOB_NAME" "${SCAVENGER_FLAGS[@]}" "$@")
    echo "$c:$s"
    exit 0
    ;;
  *) echo "[submit] invalid FORCE value: $choice" >&2; exit 2 ;;
esac
sbatch "${COMMON_FLAGS[@]}" "${FLAGS[@]}" "$@"
