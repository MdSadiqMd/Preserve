#!/bin/bash
# Run the attached-object edge cases one after another (one GPU job at a time)
# and print each probe's summary. Usage: tests/edge_suite.sh <suffix> [case ...]
# Cases: cap popsicle glasses capwalk logo
# A probe that makes no log progress for 20 minutes is killed and retried once
# (audit 2026-09-21: a Metal shader compile hung the main thread indefinitely).
cd "$(dirname "$0")/.." || exit 1
suffix=$1; shift
cases=${*:-"cap popsicle glasses"}
run_with_watchdog() {
  local log=$1; shift
  uv run python "$@" > "$log" 2>&1 &
  local pid=$!
  local last_size=0 stale=0
  while kill -0 $pid 2>/dev/null; do
    sleep 30
    local size; size=$(stat -f %z "$log")
    if [ "$size" -eq "$last_size" ]; then stale=$((stale+30)); else stale=0; last_size=$size; fi
    if [ $stale -ge 1200 ]; then echo "WATCHDOG: no progress for 20 min, killing $pid" >> "$log"; kill $pid; sleep 5; return 124; fi
  done
  wait $pid
}
for c in $cases; do
  case $c in
    cap) clip=../data/boycap.mp4; prompt="remove his cap";;
    popsicle) clip=../data/boy.mp4; prompt="remove the popsicle";;
    glasses) clip=../data/manglasses.mp4; prompt="remove his glasses";;
    capwalk) clip=../data/manhat.mp4; prompt="remove his hat";;
    logo) clip=../data/logotee.mp4; prompt="remove the logo";;
  esac
  tag="$c-$suffix"; log=/tmp/probe_$tag.log
  echo "== $tag: $prompt"
  run_with_watchdog "$log" tests/edit_probe.py "$clip" "$prompt" "$tag"
  if [ $? -eq 124 ]; then echo "retrying $tag after watchdog"; run_with_watchdog "$log" tests/edit_probe.py "$clip" "$prompt" "$tag"; fi
  grep -E "ROI|wearer|keyframe_backend|via |score |residue|preservation|WATCHDOG|Traceback|Error:" "$log" | cut -c1-200
done
echo "SUITE DONE"
