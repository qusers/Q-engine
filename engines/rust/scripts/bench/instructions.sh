#!/bin/bash
# Noise-immune screen for "less work" changes: instructions retired (and
# cycles, wall seconds) of the thrombin benchmark input, 600 steps, from
# macOS `/usr/bin/time -l`. Instruction counts repeat to about 0.03% even on
# a busy machine; wall times do not. Final acceptance still needs the
# interleaved wall-clock control (thrombin_bench.py).
#   scripts/bench/instructions.sh [binary ...]   (default: target/release/rustfep)
set -eo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
D=$ROOT/build/bench/instr_600
python3 - "$ROOT" "$D" <<'P'
import sys; sys.path.insert(0, sys.argv[1] + "/scripts/bench")
from pathlib import Path
import thrombin_bench as b
b.prepare(Path(sys.argv[2]), 600)
P
cd "$D" || exit 1
for exe in "${@:-$ROOT/target/release/rustfep}"; do
  for cfg in "1 0" "4 0" "4 1"; do
    set -- $cfg
    RUSTFEP_THREADS=$1 RUSTFEP_FAST=$2 "${RUSTFEP_TIME:-/usr/bin/time}" -l "$exe" qdyn run.inp 2>&1 >/dev/null |
      awk -v e="$exe" -v t=$1 -v f=$2 '/real/{w=$1} /instructions retired/{i=$1} /cycles elapsed/{c=$1}
        END{if (!i) {print "Missing retired instructions" > "/dev/stderr"; exit 1} printf "%s threads=%s fast=%s: %.2f G instructions, %.2f G cycles, %.2f s\n", e, t, f, i/1e9, c/1e9, w}'
  done
done
