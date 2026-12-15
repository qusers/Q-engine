"""Run a heavy command (cargo build/test, long runs) under the machine-wide
lock that the benchmark also takes, so that agents working in parallel git
worktrees do not disturb each other's timings.

  python3 scripts/bench/locked.py cargo build --release

Nested calls (a locked script that itself calls locked.py, such as
scripts/check.sh run under the lock) run directly instead of waiting on
the lock their parent holds.
"""
import fcntl
import os
import subprocess
import sys

if os.environ.get("RUSTFEP_HEAVY_LOCK_HELD") == "1":
    sys.exit(subprocess.run(sys.argv[1:]).returncode)
with open("/tmp/rustfep_heavy.lock", "w") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    env = dict(os.environ, RUSTFEP_HEAVY_LOCK_HELD="1")
    sys.exit(subprocess.run(sys.argv[1:], env=env).returncode)
