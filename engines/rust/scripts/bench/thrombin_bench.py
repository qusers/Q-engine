"""Thrombin speed benchmark (T9.0; criterion in docs/overnight-plan.md).

Relaxed thrombin with the relaxed-run input, from thrombin_relaxed.re, no
energy or trajectory output. Per-step time = (T(LONG) - T(SHORT)) /
(LONG - SHORT) from two wall-clock runs. Every round runs each
configuration once in a rotated order; medians and ranges are reported.

  python3 scripts/bench/thrombin_bench.py [--rounds 5] [--configs a,b]
      [--label name] [--short 100] [--long 600]

Configurations: q_serial, q_mpi4 (q_mpiN for any N), qgpu_cpu, rustfep_t1, rustfep_t4
(rustfep_tN for any N; rustfep_fN is the opt-in fast mode, RUSTFEP_FAST=1; rustfep_mN is the
Metal GPU path with N CPU threads, RUSTFEP_METAL=1, which needs a binary built with
`--features metal`). Results: docs/results/bench_<label>.json.

Q builds (Q's makefile, COMP=gcc, -O3) are made as in docs/performance.md:
build/qdyn-bench/src/q6/qdyn and build/qdyn-bench-mpi/src/q6/bin/q6/qdynp.
"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import platform
import shutil
import statistics
import subprocess
import time

ROOT = Path(__file__).resolve().parents[2]
SOLVATED = ROOT / "reference/system/solvated"
WORK = ROOT / "build/bench"
EXE = {
    "q_serial": [str(ROOT / "build/qdyn-bench/src/q6/qdyn"), "run.inp"],
    "q_mpi4": ["mpirun", "-np", "4", str(ROOT / "build/qdyn-bench-mpi/src/q6/bin/q6/qdynp"), "run.inp"],
    "qgpu_cpu": [str(ROOT / "build/qgpu/src/core/qgpu-cpu"), "run.inp"],
}
RUSTFEP = str(ROOT / "target/release/rustfep")


def command(config):
    """`rustfep_tN` runs target/release/rustfep on N threads (`rustfep_fN`
    in the fast mode,
    `rustfep_mN` on the Metal GPU path);
    `rustfep_tN@label` runs the copy saved by `--save label`
    (build/bench/bin/<label>/rustfep), for controlled comparisons."""
    if config.startswith(("rustfep_t", "rustfep_f", "rustfep_m")):
        config, *flags = config.split("+")
        threads, _, label = config[len("rustfep_t"):].partition("@")
        exe = str(WORK / "bin" / label / "rustfep") if label else RUSTFEP
        fast = "0" if config.startswith("rustfep_t") else "1"
        # rustfep_mN: the Metal path (docs/metal.md); explicit "0" otherwise.
        metal = "1" if config.startswith("rustfep_m") else "0"
        env = {"RUSTFEP_THREADS": threads, "RUSTFEP_FAST": fast, "RUSTFEP_METAL": metal}
        # `+name` sets RUSTFEP_NAME=1, `+name=0` RUSTFEP_NAME=0 (switches in controls).
        env.update({f"RUSTFEP_{f.partition('=')[0].upper()}": f.partition("=")[2] or "1" for f in flags})
        return [exe, "qdyn", "run.inp"], env
    if config.startswith("q_mpi"):
        return ["mpirun", "-np", config[len("q_mpi"):], EXE["q_mpi4"][-2], "run.inp"], {}
    return EXE[config], {}


def prepare(directory, steps):
    directory.mkdir(parents=True, exist_ok=True)
    text = json.loads((SOLVATED / "thrombin_relaxed.json").read_text())["input"]
    text = text.replace("steps                     5001", f"steps                     {steps}")
    assert f"steps                     {steps}" in text
    (directory / "run.inp").write_text(text)
    shutil.copyfile(SOLVATED / "thrombin.top", directory / "system.top")
    shutil.copyfile(SOLVATED / "thrombin_mid.fep", directory / "system.fep")
    shutil.copyfile(SOLVATED / "thrombin_relaxed.re", directory / "restart.re")


def timed(config, steps):
    d = WORK / f"{config.replace('@', '_').replace('+', '_').replace('=', '')}_{steps}"
    prepare(d, steps)
    cmd, env = command(config)
    start = time.perf_counter()
    with open(d / "stdout.log", "w") as out:
        r = subprocess.run(cmd, cwd=d, stdout=out, stderr=subprocess.STDOUT, env=dict(os.environ, **env))
    elapsed = time.perf_counter() - start
    if r.returncode:
        raise RuntimeError(f"{config} ({steps} steps) failed; see {d / 'stdout.log'}")
    return elapsed


def power_state():
    """Power source and Low Power Mode (macOS): both change every timing
    (on battery with Low Power Mode all programs run about 2.5x slower)."""
    try:
        batt = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout.splitlines()[0]
        low = [l.split()[-1] for l in subprocess.run(["pmset", "-g"], capture_output=True, text=True).stdout.splitlines()
               if "lowpowermode" in l]
        return {"source": batt.strip(), "lowpowermode": low[0] if low else None}
    except (OSError, IndexError):
        return None


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--rounds", type=int, default=5)
    a.add_argument("--configs", default="q_serial,q_mpi4,qgpu_cpu,rustfep_t1,rustfep_t4")
    a.add_argument("--label", default="baseline")
    a.add_argument("--short", type=int, default=100)
    a.add_argument("--long", type=int, default=600)
    a.add_argument("--save", help="copy target/release/rustfep to build/bench/bin/<SAVE> and exit")
    args = a.parse_args()
    if args.save:
        dest = WORK / "bin" / args.save
        dest.mkdir(parents=True, exist_ok=True)
        shutil.copy2(RUSTFEP, dest / "rustfep")
        print(f"saved {dest / 'rustfep'}")
        return
    # One heavy job at a time on this machine (several agents may work in
    # git worktrees): see scripts/bench/locked.py.
    lock = open("/tmp/rustfep_heavy.lock", "w")
    fcntl.flock(lock, fcntl.LOCK_EX)
    configs = args.configs.split(",")
    per_step = {c: [] for c in configs}
    for r in range(args.rounds):
        order = configs[r % len(configs):] + configs[:r % len(configs)]
        for c in order:
            t_short = timed(c, args.short)
            t_long = timed(c, args.long)
            ms = 1000 * (t_long - t_short) / (args.long - args.short)
            per_step[c].append(ms)
            print(f"round {r + 1} {c}: {ms:.2f} ms/step", flush=True)
    summary = {c: {"median_ms": statistics.median(v), "min_ms": min(v), "max_ms": max(v), "runs_ms": v}
               for c, v in per_step.items()}
    record = {"label": args.label, "workload": "relaxed thrombin, thrombin_relaxed.json input",
              "short_steps": args.short, "long_steps": args.long, "rounds": args.rounds,
              "platform": platform.platform(), "machine": platform.machine(), "power": power_state(),
              "rustfep_commit": subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                                               capture_output=True, text=True).stdout.strip(),
              "results": summary}
    out = ROOT / f"docs/results/bench_{args.label}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=1) + "\n")
    for c, s in summary.items():
        print(f"{c:12s} median {s['median_ms']:7.2f} ms/step  (range {s['min_ms']:.2f}-{s['max_ms']:.2f})")


if __name__ == "__main__":
    main()
