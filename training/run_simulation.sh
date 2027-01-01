#!/usr/bin/env bash
# Repeats the runs in RESULTS.md. About 3 hours on 4 CPU cores. Needs base.en and tts (receiver/fetch_models.sh).
# Usage: ./run_simulation.sh [work folder]    (default: training/runs)
set -euo pipefail
cd "$(dirname "$0")"
R="${1:-runs}"; mkdir -p "$R"
T="python -u -m invisitrain"
L="--epochs 10 --lr 1e-3 --no-decay"      # the lora settings RESULTS.md was made with; the defaults have changed since
run() {  # voice, tag, extra options
  local v=$1 name=v$1-$2-base.en tag=$2; shift 2
  $T train --name "$name" --data "$R/v$v" --include-simulated "$@"
  $T compare --name "$name" --data "$R/v$v" --include-simulated --report "$R/v$v-$tag.test.json"
  $T compare --name "$name" --data "$R/u$v" --split all --include-simulated --report "$R/v$v-$tag.unseen.json"
}
for v in 100 42 312; do
  [ -d "$R/v$v" ] || $T simulate --voice "$v" --takes 2 --out "$R/v$v"
  [ -d "$R/u$v" ] || $T simulate --voice "$v" --takes 1 --unseen --out "$R/u$v"
  run "$v" lora $L
  run "$v" mapper --method mapper
  run "$v" lora40 $L --max-prompts 40
  run "$v" lora120 $L --max-prompts 120
done
for v in 100 42; do run "$v" novoiced $L --no-voiced; done
for v in 100 312; do run "$v" aug $L --augment; done
