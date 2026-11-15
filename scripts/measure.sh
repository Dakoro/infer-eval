#!/usr/bin/env bash
# Usage : bash scripts/measure.sh <nom> <durée_capture_s> -- <arguments de llama-batched-bench>
set -u
NAME=$1
DUR=$2
shift 3
BIN=${BIN:?faire d abord : export BIN=<dossier de llama-batched-bench>}
LOG=/tmp/bench-$NAME.log

"$BIN/llama-batched-bench" "$@" >"$LOG" 2>&1 &
BENCH=$!
sleep 10
if ! kill -0 $BENCH 2>/dev/null; then
    echo "Le bench s'est arrêté avant la mesure :"
    tail -n 20 "$LOG"
    exit 1
fi
uv run infer-gpu counters -d "$DUR" -o "results/counters/$NAME"
if kill -0 $BENCH 2>/dev/null; then
    echo "OK : bench actif pendant toute la mesure"
else echo "Attention : le bench a fini pendant la mesure (ajoute des répétitions à -npl)"; fi
wait $BENCH
tail -n 12 "$LOG"
