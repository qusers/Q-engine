"""Criterion R2 (docs/metal-12x.md): G, 500,000 steps (1 ns) under Metal.

  python3 scripts/bench/locked.py python3 scripts/bench/metal_long_run.py run --engine metal|fast --seed S
  python3 scripts/bench/metal_long_run.py report

R2 as committed: the run completes; no nonfinite fallback that is not
replayed; resident memory at the end within 5 % of its value at 50,000
steps; ms/step of the last tenth within 5 % of the second tenth;
temperature and potential-energy means of the last 400 ps inside the range
of 8 fast-mode replicas of the same length; rollbacks and capacity
regrowths counted.

Fixed here before any run (R2 leaves them open):
- Metal: seed 7001, 4 CPU threads beside the GPU as in production. Fast:
  seeds 7101-7108, 10 threads. Maxwell velocities at 298 K from the
  relaxed benchmark restart.
- Outputs: log every 1,000 steps, energies every 50, no trajectory (the
  benchmark's 25 / 10 / 100 would write about 0.6 GB per run).
- "Block means of the last 400 ps": the mean of Temp and of Upot over
  the energy rows of steps 300,001-500,000, one number each per run; the
  Metal value must lie inside [min, max] of the 8 fast values.
- Memory and speed are sampled once a second from outside: resident set
  size by `ps`, the step by the last "== STEP" block of the log. Each
  run holds the machine lock, so nothing else of this project runs with
  it; the machine is not otherwise idle or cool (a campaign runs between
  the replicas), so the speed figure includes any thermal throttling.

Known weakness, stated before running: a new draw falls outside the range
of 8 draws of the same distribution with probability 2/9, so with two
observables the ensemble part fails for a correct engine about 40 % of
the time. The bound is not changed; a failure is read with that in mind
and the z-scores against the fast replicas are reported beside it.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import statistics as st
import subprocess
import sys
import threading
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import metal_systems as ms  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
EXE = Path(os.environ.get("P6_EXE", ROOT / "target/release/rustfep"))
SOURCE = os.environ.get("P6_SOURCE", "")
STEPS = 500_000
WORK = ROOT / "build/r2"
RESULT = ROOT / "docs/results/metal_r2_long_run.json"
METAL_SEED, FAST_SEEDS = 7001, list(range(7101, 7109))
STEP = re.compile(rb"== STEP\s+(\d+)")


def input_text(seed):
    text = ms.input_text("gapsys", STEPS, seed=seed)
    for old, new in ((f"output                    {ms.OUTPUT_INTERVAL}\n", "output                    1000\n"),
                     (f"energy                    {ms.ENERGY_INTERVAL}", "energy                    50"),
                     (f"trajectory                {ms.TRAJECTORY_INTERVAL}", "trajectory                0"),
                     ("\ntrajectory                run.dcd", "")):
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    return text


def run(engine, seed):
    d = WORK / f"{engine}_{seed}"
    if (d / "done.json").exists():
        print(f"{d}: already done")
        return
    ms.prepare(d, "gapsys", STEPS, seed=seed)
    (d / "run.inp").write_text(input_text(seed))
    env = dict(os.environ, RUSTFEP_FAST="1", RUSTFEP_METAL="1" if engine == "metal" else "0",
               RUSTFEP_THREADS="4" if engine == "metal" else "10")
    samples = []
    # time.monotonic() does not advance while the machine sleeps (the first
    # attempt slept twice for 15 minutes with the lid closed, which
    # caffeinate -i does not prevent, and wall-clock samples were useless).
    t0 = time.monotonic()
    with open(d / "stdout.log", "wb") as out:
        p = subprocess.Popen([str(EXE), "qdyn", "run.inp"], cwd=d, stdout=out, stderr=subprocess.STDOUT, env=env)

    def sample():
        while p.poll() is None:
            try:
                rss = int(subprocess.run(["ps", "-o", "rss=", "-p", str(p.pid)], capture_output=True, text=True).stdout)
                with open(d / "stdout.log", "rb") as f:
                    # A log interval is 1,000 thermostat lines, about 80 kB.
                    f.seek(max(0, f.seek(0, 2) - 262144))
                    found = STEP.findall(f.read())
                if found:
                    samples.append((time.monotonic() - t0, int(found[-1]), rss))
            except (ValueError, OSError):
                pass
            time.sleep(1.0)

    th = threading.Thread(target=sample)
    th.start()
    code = p.wait()
    th.join()
    log = (d / "stdout.log").read_text(errors="replace")
    info = {"engine": engine, "seed": seed, "returncode": code, "seconds": time.monotonic() - t0, "samples": samples,
            "metal_active": "Metal mode:" in log, "source": SOURCE,
            "executable_sha256": hashlib.sha256(EXE.read_bytes()).hexdigest(),
            "report_lines": [l for l in log.splitlines() if "GPU resident batches" in l or "GPU-resident steps" in l
                             or "rebuilds" in l or "regrow" in l.lower() or "fallback" in l.lower()
                             or "nonfinite" in l.lower() or "rollback" in l.lower()][:40]}
    assert info["metal_active"] == (engine == "metal")
    (d / "done.json").write_text(json.dumps(info) + "\n")
    print(f"{engine} {seed}: exit {code}, {info['seconds'] / 60:.1f} min")


def at(samples, step, column):
    """Linear interpolation of a sampled column at a step."""
    prev = samples[0]
    for s in samples:
        if s[1] >= step:
            if s[1] == prev[1]:
                return s[column]
            return prev[column] + (s[column] - prev[column]) * (step - prev[1]) / (s[1] - prev[1])
        prev = s
    return samples[-1][column]


def tail_means(d):
    temp, upot, last = [], [], 0
    with open(d / "energy_table.csv") as f:
        for r in csv.DictReader(f):
            last = int(r["step"])
            if last > 300_000:
                temp.append(float(r["Temp"]))
                upot.append(float(r["Upot"]))
    return st.mean(temp), st.mean(upot), last, len(temp)


def report():
    m = json.loads((WORK / f"metal_{METAL_SEED}" / "done.json").read_text())
    s = m["samples"]
    tenth = lambda a, b: (at(s, b, 0) - at(s, a, 0)) * 1000 / (b - a)
    second, last = tenth(50_000, 100_000), tenth(450_000, s[-1][1])
    rss50, rss_end = at(s, 50_000, 2), s[-1][2]
    mt, mu, mlast, n = tail_means(WORK / f"metal_{METAL_SEED}")
    fast = [tail_means(WORK / f"fast_{k}") for k in FAST_SEEDS]
    # The last energy row is the last multiple of the interval below STEPS
    # (steps count from 0); every run must end on the same row.
    assert all(f[2] == STEPS - 50 and f[3] == n for f in fast), [f[2:] for f in fast]
    ft, fu = [f[0] for f in fast], [f[1] for f in fast]
    z = lambda x, v: (x - st.mean(v)) / (st.stdev(v) * (1 + 1 / len(v)) ** 0.5)
    met = {"completes": m["returncode"] == 0 and mlast == STEPS - 50 and (WORK / f"metal_{METAL_SEED}" / "final.re").exists(),
           "memory": abs(rss_end / rss50 - 1) <= 0.05,
           "speed": abs(last / second - 1) <= 0.05,
           "temperature": min(ft) <= mt <= max(ft),
           "potential": min(fu) <= mu <= max(fu)}
    print(f"completes: {met['completes']} (last energy row at step {mlast}, exit {m['returncode']}, {m['seconds'] / 60:.1f} min)")
    print(f"memory: {rss50 / 1024:.1f} MB at 50,000 steps, {rss_end / 1024:.1f} MB at the end ({(rss_end / rss50 - 1) * 100:+.2f} %)")
    print(f"speed: second tenth {second:.4f}, last tenth {last:.4f} ms/step ({(last / second - 1) * 100:+.2f} %)")
    print(f"Temp, last 400 ps: Metal {mt:.4f}; fast [{min(ft):.4f}, {max(ft):.4f}] mean {st.mean(ft):.4f} SD {st.stdev(ft):.4f}; z {z(mt, ft):+.2f}")
    print(f"Upot, last 400 ps: Metal {mu:.2f}; fast [{min(fu):.2f}, {max(fu):.2f}] mean {st.mean(fu):.2f} SD {st.stdev(fu):.2f}; z {z(mu, fu):+.2f}")
    for l in m["report_lines"]:
        print("  log:", l.strip()[:200])
    print("R2: " + ", ".join(f"{k} {'met' if v else 'NOT met'}" for k, v in met.items()))
    RESULT.write_text(json.dumps({"criterion": "R2 (docs/metal-12x.md; protocol in scripts/bench/metal_long_run.py)",
                                  "met": met, "metal": {"temp": mt, "upot": mu, "seconds": m["seconds"],
                                                        "ms_second_tenth": second, "ms_last_tenth": last,
                                                        "rss_kb_50000": rss50, "rss_kb_end": rss_end,
                                                        "source": m["source"], "executable_sha256": m["executable_sha256"],
                                                        "report_lines": m["report_lines"]},
                                  "fast": {"seeds": FAST_SEEDS, "temp": ft, "upot": fu},
                                  "z": {"temp": z(mt, ft), "upot": z(mu, fu)}}, indent=1) + "\n")
    sys.exit(0 if all(met.values()) else 1)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("command", choices=["run", "report"])
    a.add_argument("--engine", choices=["fast", "metal"])
    a.add_argument("--seed", type=int)
    args = a.parse_args()
    if args.command == "run":
        run(args.engine, args.seed)
    else:
        report()


if __name__ == "__main__":
    main()
