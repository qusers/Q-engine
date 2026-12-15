#!/bin/bash
# The Python package's suite (docs/python-api.md, criteria P2-P10): builds the
# `rustfep` command and the extension (release) from the working tree into
# .venv, then runs pytest. Run it under the machine lock:
#   python3 scripts/bench/locked.py scripts/python/test.sh [pytest args]
# RUSTFEP_THREADS applies to the in-process engine runs (default 1).
set -euo pipefail
[ -d /opt/homebrew/opt/rustup/bin ] && export PATH=/opt/homebrew/opt/rustup/bin:$PATH
root=$(cd "$(dirname "$0")/../.." && pwd)
cd "$root"
[ -x .venv/bin/python ] || { uv venv -q .venv && uv pip install -q -p .venv/bin/python \
    maturin==1.16.0 numpy pytest; }
cargo build -q --release -p rustfep-cli
(cd crates/rustfep-py && VIRTUAL_ENV=$root/.venv ../../.venv/bin/maturin develop -q --release)
cd crates/rustfep-py
RUSTFEP_BIN=$root/target/release/rustfep "$root/.venv/bin/python" -m pytest -q "$@"
