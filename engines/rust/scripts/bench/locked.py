"""Run a heavy command (cargo build/test, long runs) under the machine-wide
lock that the benchmark also takes, so that agents working in parallel git
worktrees do not disturb each other's timings.

  python3 scripts/bench/locked.py cargo build --release
"""
import fcntl
import subprocess
import sys

with open("/tmp/rustfep_heavy.lock", "w") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    sys.exit(subprocess.run(sys.argv[1:]).returncode)
