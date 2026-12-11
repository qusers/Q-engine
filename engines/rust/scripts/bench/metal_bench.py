"""Speed benchmark of docs/metal-12x.md: CPU fast mode against the Metal
path on the three systems of metal_systems.py.

Per-step time = (T(LONG) - T(SHORT)) / (LONG - SHORT) from two wall-clock
runs; every round runs each configuration once in a rotated order; medians
and ranges are reported, with the speed-ups the contract names. Beside it
the wall time of the LONG run (start-up included) is kept per run.

  python3 scripts/bench/metal_bench.py --label NAME [--rounds 7]
      [--configs gapsys:f1,gapsys:f4,gapsys:f10,gapsys:m1,gapsys:m4,gapsys:m10]
      [--short 200] [--long 1200] [--alt LABEL=BINARY]
  python3 scripts/bench/metal_bench.py --profile gapsys:m4 [--long 600]

Configurations `system:engine`: system linear, gapsys or beutler; engine
fN (CPU fast mode on N threads), mN (Metal with N CPU threads), tN (exact
mode); `fN@LABEL` runs the --alt binary (controls against a saved build).
The binary is target/release/rustfep of this tree, built with
`--features metal`. Results: docs/results/bench_<label>.json; run
directories: build/metal_bench/<label>/.
"""
import argparse
import datetime
import fcntl
import json
import os
from pathlib import Path
import platform
import re
import statistics
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import metal_systems as ms  # noqa: E402

ROOT = ms.ROOT
WORK = ROOT / "build/metal_bench"
RUSTFEP = ROOT / "target/release/rustfep"


def command(config, alt):
    system, engine = config.split(":")
    engine, _, label = engine.partition("@")
    kind, threads = engine[0], engine[1:]
    assert kind in "fmt" and threads.isdigit(), config
    env = {"RUSTFEP_THREADS": threads, "RUSTFEP_FAST": "0" if kind == "t" else "1",
           "RUSTFEP_METAL": "1" if kind == "m" else "0"}
    return system, [alt[label] if label else str(RUSTFEP), "qdyn", "run.inp"], env


def timed(config, steps, tag, args, extra_env=None):
    system, cmd, env = command(config, args.alt)
    d = args.work / config.replace(":", "_").replace("@", "_") / f"{steps}_{tag}"
    ms.prepare(d, system, steps)
    start = time.perf_counter()
    with open(d / "stdout.log", "w") as out, open(d / "stderr.log", "w") as err:
        r = subprocess.run(cmd, cwd=d, stdout=out, stderr=err, env=dict(os.environ, **env, **(extra_env or {})))
    elapsed = time.perf_counter() - start
    if r.returncode:
        raise RuntimeError(f"{config} ({steps} steps) failed; see {d}")
    if env["RUSTFEP_METAL"] == "1" and "Metal mode:" not in (d / "stdout.log").read_text():
        raise RuntimeError(f"{config}: the Metal path was not active; see {d}")
    return elapsed, d


def power_state():
    try:
        batt = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout.splitlines()[0]
        low = [l.split()[-1] for l in subprocess.run(["pmset", "-g"], capture_output=True, text=True).stdout.splitlines()
               if "lowpowermode" in l]
        return {"source": batt.strip(), "lowpowermode": low[0] if low else None}
    except (OSError, IndexError):
        return None


def system_state():
    """`pmset -g systemstate` (capabilities and power state), recorded at
    the start and the end of a benchmark."""
    try:
        return " | ".join(l.strip() for l in subprocess.run(["pmset", "-g", "systemstate"], capture_output=True,
                                                             text=True).stdout.splitlines()[:2])
    except OSError:
        return None


def load():
    """The four busiest other processes (%CPU, name), recorded at the
    start and the end of a benchmark: the timings assume an idle machine
    and background daemons cannot be stopped from here."""
    try:
        rows = subprocess.run(["ps", "-Ao", "pid=,pcpu=,comm=", "-r"], capture_output=True, text=True).stdout.splitlines()
    except OSError:
        return None
    out = []
    for row in rows:
        pid, cpu, name = row.split(None, 2)
        if int(pid) != os.getpid() and not name.endswith("/ps") and name != "ps":
            out.append(f"{cpu}% {name.rsplit('/', 1)[-1]}")
        if len(out) == 4:
            break
    return out


def keep_awake():
    """Holds a sleep assertion for the life of this process (`caffeinate
    -s -i -w PID`). Observed 2026-12-10 with the lid closed: a block of
    runs that spanned maintenance sleeps gave linear f4 6.5 ms/step, and
    the same binary 2.5 with this assertion held. An idle-sleep assertion
    alone (PreventUserIdleSystemSleep) did not prevent those sleeps.

    A block run in the dark wake before the first of those sleeps was as
    slow (Gapsys f4 7.4 against 2.7 ms/step) with no Sleep entry inside
    it. What slows the machine there is not established, and
    `pmset -g systemstate` read the same in both states, so sleep_events
    does not catch that case: only this assertion has been seen to avoid
    it. Read absolute times against the base binary run in the same
    rounds (--alt)."""
    try:
        return subprocess.Popen(["caffeinate", "-s", "-i", "-w", str(os.getpid())])
    except OSError:
        return None


def sleep_events(start, end):
    """The system's Sleep entries of `pmset -g log` between two epoch
    times: a benchmark that spans one is void. Their absence does not
    show that a timing is valid (see keep_awake). None if the log cannot
    be read."""
    try:
        log = subprocess.run(["pmset", "-g", "log"], capture_output=True, text=True, errors="replace").stdout
    except OSError:
        return None
    found = []
    for line in log.splitlines():
        m = re.match(r"(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d [+-]\d{4}) Sleep\s", line)
        if m and start <= datetime.datetime.strptime(m[1], "%Y-%m-%d %H:%M:%S %z").timestamp() <= end:
            found.append(" ".join(line.split())[:120])
    return found


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--rounds", type=int, default=7)
    a.add_argument("--configs", default=",".join(f"gapsys:{e}" for e in ("f1", "f4", "f10", "m1", "m4", "m10")))
    a.add_argument("--label", default="scratch")
    a.add_argument("--short", type=int, default=200)
    a.add_argument("--long", type=int, default=1200)
    a.add_argument("--alt", action="append", default=[], help="LABEL=BINARY for configurations engine@LABEL")
    a.add_argument("--profile", help="comma-separated configurations: one RUSTFEP_PROFILE=1 run each, printed")
    a.add_argument("--pause", type=float, default=0.0, help="seconds to sleep between runs (thermal cool-down)")
    args = a.parse_args()
    args.alt = dict(v.split("=", 1) for v in args.alt)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    args.work = WORK / f"{args.label}_{stamp}"
    # One heavy job at a time on this machine: scripts/bench/locked.py.
    lock = open("/tmp/rustfep_heavy.lock", "w")
    fcntl.flock(lock, fcntl.LOCK_EX)
    if args.profile:
        prof_configs = args.profile.split(",")
        for idx, c in enumerate(prof_configs):
            if idx > 0 and args.pause > 0:
                time.sleep(args.pause)
            _, d = timed(c, args.long, "profile", args, {"RUSTFEP_PROFILE": "1"})
            print(f"== {c} ({args.long} steps), {power_state()}")
            print((d / "stderr.log").read_text())
        return
    configs = args.configs.split(",")
    awake = keep_awake()
    began, state, busy = time.time(), [system_state()], [load()]
    per_step = {c: [] for c in configs}
    wall = {c: [] for c in configs}
    first_run = True
    for r in range(args.rounds):
        order = configs[r % len(configs):] + configs[:r % len(configs)]
        for c in order:
            if not first_run and args.pause > 0:
                time.sleep(args.pause)
            first_run = False
            t_short, _ = timed(c, args.short, f"r{r}", args)
            t_long, _ = timed(c, args.long, f"r{r}", args)
            v = 1000 * (t_long - t_short) / (args.long - args.short)
            per_step[c].append(v)
            wall[c].append(t_long)
            print(f"round {r + 1} {c}: {v:.3f} ms/step ({args.long} steps in {t_long:.2f} s)", flush=True)
    slept = sleep_events(began, time.time())
    state.append(system_state())
    busy.append(load())
    summary = {c: {"median_ms": statistics.median(v), "min_ms": min(v), "max_ms": max(v), "runs_ms": v,
                   "long_wall_s_median": statistics.median(wall[c]), "long_wall_s": wall[c]}
               for c, v in per_step.items()}
    record = {"label": args.label, "workload": "relaxed thrombin sphere (scripts/bench/metal_systems.py)",
              "short_steps": args.short, "long_steps": args.long, "rounds": args.rounds, "pause_s": args.pause,
              "platform": platform.platform(), "machine": platform.machine(), "power": power_state(),
              "sleep_events": slept, "sleep_assertion_held": awake is not None and awake.poll() is None,
              "system_state_start_end": state, "busiest_processes_start_end": busy,
              "rustfep_commit": subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                                               capture_output=True, text=True).stdout.strip(),
              "alt": args.alt, "results": summary}
    if slept:
        # Kept beside the runs for the record, never among the results.
        (args.work / f"bench_{args.label}.VOID.json").write_text(json.dumps(record, indent=1) + "\n")
        sys.exit(f"VOID: the machine slept {len(slept)} time(s) during the benchmark (keep it awake, "
                 f"e.g. `caffeinate -s`); first: {slept[0]}")
    out = ROOT / f"docs/results/bench_{args.label}.json"
    out.write_text(json.dumps(record, indent=1) + "\n")
    print(f"power: {record['power']}; sleep entries during the run: {slept}; sleep assertion held: "
          f"{record['sleep_assertion_held']}; system state: {state}; busiest other processes: {busy}")
    for c, s in summary.items():
        print(f"{c:14s} median {s['median_ms']:7.3f} ms/step  (range {s['min_ms']:.3f}-{s['max_ms']:.3f}); "
              f"{args.long} steps: {s['long_wall_s_median']:.2f} s")
    for system in ms.SYSTEMS:
        med = {c.split(":")[1]: s["median_ms"] for c, s in summary.items() if c.startswith(system + ":") and "@" not in c}
        cpu = {k: v for k, v in med.items() if k[0] == "f"}
        metal = {k: v for k, v in med.items() if k[0] == "m"}
        if cpu and metal:
            bm = min(metal, key=metal.get)
            bf = min(cpu, key=cpu.get)
            line = ", ".join(f"{k}/{bm} = {v / metal[bm]:.2f}" for k, v in sorted(cpu.items(), key=lambda kv: -kv[1]))
            print(f"{system}: best Metal {bm} {metal[bm]:.3f}, best CPU {bf} {cpu[bf]:.3f}; speed-ups {line}")


if __name__ == "__main__":
    main()
