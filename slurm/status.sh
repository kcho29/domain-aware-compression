#!/bin/bash
# One-shot status of the easyep jobs since a given time (default: last 2 days). Run on the Oscar login node.
#   bash slurm/status.sh [since]
since=${1:-$(date -d '2 days ago' +%Y-%m-%dT%H:%M)}
W=/oscar/scratch/$USER/easyep
echo "== queue"; squeue -u "$USER" -h -o "%T %l" | sort | uniq -c
echo "== running"; squeue -u "$USER" -h -t R -o "%i %j %M/%l %N" | sort
echo "== ended since $since (not COMPLETED/CANCELLED)"
sacct -u "$USER" -S "$since" -X -n -P -o JobID,JobName,State,Elapsed,NodeList \
  | grep -v -E "COMPLETED|CANCELLED|RUNNING|PENDING|REQUEUED" || true
echo "== last error lines of failed jobs"
for j in $(sacct -u "$USER" -S "$since" -X -n -P -o JobID,State | grep -E "FAILED|TIMEOUT|OUT_OF_ME|NODE_FAIL" | cut -d'|' -f1); do
  f=$(ls "$W"/logs/*-"$j".out 2>/dev/null | head -1)
  [ -n "$f" ] && echo "-- $j $(basename "$f")" && grep -E "Error|error|Traceback|Killed|TIME LIMIT" "$f" | tail -3
done
echo "== summaries written since $since"
find "$W/eval" "$W/divq" -name "*.summary.json" -newermt "$since" 2>/dev/null | sed "s|$W/||" | sort
