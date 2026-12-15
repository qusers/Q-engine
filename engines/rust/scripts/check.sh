#!/bin/bash
# The standard verification of rustFEP (docs/test-infra.md). Runs, in order:
#
#   fmt        cargo fmt --check: workspace and crates/rustfep-py
#   clippy     cargo clippy --all-targets -D warnings: workspace and rustfep-py
#   fixtures   scripts/reference/verify_fixtures.py
#   debug      cargo test --workspace -- --include-ignored  (test profile:
#              optimised, debug assertions and overflow checks on), at
#              RUSTFEP_THREADS=1 and =4
#   release    cargo test --workspace --release -- --include-ignored
#   python     scripts/python/test.sh (the Python package's suite)
#
# Usage: scripts/check.sh [step ...]     (default: all of the above)
# Extra step, not in the default: fixture-free (scripts/ci/fixture_free.py;
# needs a tree without reference/system, as in CI).
#
# Heavy steps take the machine-wide lock themselves (scripts/bench/locked.py);
# running the whole script under locked.py also works. Stops at the first
# failing step and names it.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
[ -d /opt/homebrew/opt/rustup/bin ] && export PATH=/opt/homebrew/opt/rustup/bin:$PATH
py_manifest=crates/rustfep-py/Cargo.toml
locked() { python3 scripts/bench/locked.py "$@"; }

step_fmt() {
    cargo fmt --all --check
    cargo fmt --manifest-path "$py_manifest" --all --check
}
step_clippy() {
    locked cargo clippy --workspace --all-targets -- -D warnings
    # rustfep-py is its own workspace (built by maturin; docs/python-api.md),
    # so --workspace above does not reach it. Shares target/ to save disk.
    locked cargo clippy --manifest-path "$py_manifest" --target-dir "${CARGO_TARGET_DIR:-target}" --all-targets -- -D warnings
}
step_fixtures() { python3 scripts/reference/verify_fixtures.py; }
step_debug() {
    for n in 1 4; do
        echo "== debug pass, RUSTFEP_THREADS=$n"
        RUSTFEP_THREADS=$n locked cargo test --workspace -- --include-ignored
    done
}
step_release() { locked cargo test --workspace --release -- --include-ignored; }
step_python() { locked scripts/python/test.sh; }
step_fixture-free() { python3 scripts/ci/fixture_free.py; }

steps=("$@")
[ ${#steps[@]} -eq 0 ] && steps=(fmt clippy fixtures debug release python)
for s in "${steps[@]}"; do
    declare -F "step_$s" >/dev/null || { echo "check.sh: unknown step '$s'" >&2; exit 2; }
done
for s in "${steps[@]}"; do
    echo "== check.sh: $s"
    start=$SECONDS
    # A subshell outside any `if`, so that `set -e` holds inside the step.
    set +e
    (set -e; "step_$s")
    rc=$?
    set -e
    if [ $rc -ne 0 ]; then
        echo "== check.sh: FAILED at step '$s'" >&2
        exit 1
    fi
    echo "== check.sh: $s ok ($((SECONDS - start)) s)"
done
echo "== check.sh: all ok (${steps[*]})"
