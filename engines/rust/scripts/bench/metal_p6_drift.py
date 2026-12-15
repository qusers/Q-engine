"""P6 energy-drift gate on the G protocol (docs/metal-12x.md): the slope
of the total energy without a thermostat, Metal against the spread of CPU
fast-mode runs from perturbed starts.

Protocol (fixed before any run): G's input (Gapsys, 2 fs, LINCS + SETTLE,
lambda 0.5/0.5, foreign targets as the benchmark) from
thrombin_relaxed.re with Maxwell velocities at 298 K from seed 1 for every
run, `bath_coupling` 1e9 (no thermostat), 5,000 steps, energies every 10.
The first 1,000 steps are discarded (the transient of the relaxed start,
contract section "Benchmark"); the least-squares slope of Utot against
time (kcal/mol/ps) is taken over the remaining 400 rows. CPU: fast mode on
4 threads with seeds 4101-4108; their runs differ only by thread
scheduling of the reduction, which is identical in bits, so they are
made different by the seed of the velocities instead. Metal: seeds 4101,
4102, 4103. Rule (metal_gate's `metal_drift`): every Metal slope lies in
[lo - w, hi + w] where [lo, hi] is the range of the CPU slopes, w = hi - lo.

  python3 scripts/bench/metal_p6_drift.py run --engine fast|metal
  python3 scripts/bench/metal_p6_drift.py report

P6_EXE / P6_SOURCE as in metal_p6_dg.py. Runs in build/p6_drift/.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import metal_systems as ms  # noqa: E402

ROOT = ms.ROOT
# P6_SYSTEM: gapsys (default; paths and protocol unchanged) or beutler
# (--system; own work directory and result file). Both write the energy
# table the gates read.
SYSTEM = os.environ.get("P6_SYSTEM", "gapsys")
assert SYSTEM in ("gapsys", "beutler", "linear", "gapsys_qb", "beutler_qb", "linear_qb"), SYSTEM
_TAG = "" if SYSTEM == "gapsys" else f"_{SYSTEM}"
WORK = ROOT / f"build/p6_drift{_TAG}"
RUSTFEP = Path(os.environ.get("P6_EXE", ROOT / "target/release/rustfep"))
SOURCE = os.environ.get("P6_SOURCE")
RESULT = ROOT / f"docs/results/metal_p6_drift{_TAG}.json"
STEPS = 5000
DISCARD_STEPS = 1000
# linear: 1 fs, SHAKE on the solvent (added 2026-12-12: the in-tree
# `metal_drift` test drives the single-step API, which is not the
# GPU-resident path; this runs the command, which is).
DT_PS = 0.001 if SYSTEM.startswith("linear") else 0.002
SEEDS = {"fast": list(range(4101, 4109)), "metal": [4101, 4102, 4103]}


def input_text(seed):
    text = ms.input_text(SYSTEM, STEPS)
    for old, new in (("bath_coupling             10.0", "bath_coupling             1000000000.0"),
                     ("temperature               298.0\n",
                      f"temperature               298.0\nrandom_seed               {seed}\n"
                      "initial_temperature       298.0\n")):
        assert text.count(old) == 1, old
        text = text.replace(old, new, 1)
    return text


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def producer():
    git = lambda *a: subprocess.run(["git", "-C", str(ROOT), *a], capture_output=True, text=True).stdout.strip()
    return {"executable_sha256": sha256(RUSTFEP), "source": SOURCE or git("describe", "--always", "--dirty", "--abbrev=12"),
            "protocol_sha256": hashlib.sha256(input_text(0).encode()).hexdigest()}


def slope(table):
    rows = list(csv.DictReader(open(table)))
    pts = [(int(r["step"]) * DT_PS, float(r["Utot"])) for r in rows if int(r["step"]) >= DISCARD_STEPS]
    n = len(pts)
    tm = sum(t for t, _ in pts) / n
    em = sum(e for _, e in pts) / n
    sxy = sum((t - tm) * (e - em) for t, e in pts)
    sxx = sum((t - tm) ** 2 for t, _ in pts)
    return sxy / sxx, n


def run(engine, seed):
    d = WORK / f"{engine}_{seed}"
    done = d / "done.json"
    prov = producer()
    if done.exists():
        info = json.loads(done.read_text())
        if info["producer"] != prov:
            raise SystemExit(f"{d}: made by another executable or protocol")
        return info
    if prov["source"].endswith("-dirty"):
        raise SystemExit("uncommitted changes to tracked files; commit first or set P6_SOURCE for a kept binary")
    d.mkdir(parents=True, exist_ok=True)
    (d / "run.inp").write_text(input_text(seed))
    (d / "system.fep").write_text(ms.fep_text(SYSTEM))
    for name, src in (("system.top", ms.SOLVATED / "thrombin.top"), ("restart.re", ms.SOLVATED / "thrombin_relaxed.re")):
        if not (d / name).exists():
            (d / name).symlink_to(src.resolve())
    env = dict(os.environ, RUSTFEP_FAST="1", RUSTFEP_THREADS="4", RUSTFEP_METAL="1" if engine == "metal" else "0")
    cmd = [sys.executable, str(ROOT / "scripts/bench/locked.py"), str(RUSTFEP), "qdyn", "run.inp",
           "--energy-table", "energy_table.csv", "--run", "drift"]
    with open(d / "run.log", "w") as log:
        r = subprocess.run(cmd, cwd=d, stdout=log, stderr=subprocess.STDOUT, env=env)
    if r.returncode:
        raise SystemExit(f"{engine} {seed} failed (see {d / 'run.log'})")
    if (engine == "metal") != ("Metal mode:" in (d / "run.log").read_text()):
        raise SystemExit(f"{engine} {seed}: Metal path state not as requested")
    s, n = slope(d / "energy_table.csv")
    info = {"engine": engine, "seed": seed, "slope": s, "rows": n, "producer": prov,
            "table_sha256": sha256(d / "energy_table.csv")}
    done.write_text(json.dumps(info, indent=1) + "\n")
    print(f"{engine} {seed}: slope {s:9.3f} kcal/mol/ps over {n} rows", flush=True)
    return info


def report():
    got = {}
    for engine, seeds in SEEDS.items():
        got[engine] = []
        for seed in seeds:
            f = WORK / f"{engine}_{seed}/done.json"
            if not f.exists():
                raise SystemExit(f"{engine}_{seed} not finished")
            info = json.loads(f.read_text())
            if sha256(WORK / f"{engine}_{seed}/energy_table.csv") != info["table_sha256"]:
                raise SystemExit(f"{engine}_{seed}: table changed")
            got[engine].append(info)
    cpu = [i["slope"] for i in got["fast"]]
    lo, hi = min(cpu), max(cpu)
    w = hi - lo
    metal = [i["slope"] for i in got["metal"]]
    met = all(lo - w <= m <= hi + w for m in metal)
    out = {"criterion": "P6 energy drift on " + SYSTEM + " (docs/metal-12x.md)", "cpu": cpu, "metal": metal,
           "allowed": [lo - w, hi + w], "met": met,
           "producers": {e: sorted({(i["producer"]["source"], i["producer"]["executable_sha256"]) for i in v})
                         for e, v in got.items()}}
    RESULT.write_text(json.dumps(out, indent=1) + "\n")
    print(f"CPU slopes [{lo:.3f}, {hi:.3f}], allowed [{lo - w:.3f}, {hi + w:.3f}]; Metal {[round(m, 3) for m in metal]}")
    print(f"P6 drift on {SYSTEM} met: {met}")
    return met


def main():
    if "--system" in sys.argv:  # re-run with P6_SYSTEM set, before the module constants
        i = sys.argv.index("--system")
        env = dict(os.environ, P6_SYSTEM=sys.argv[i + 1])
        sys.exit(subprocess.run([sys.executable, *sys.argv[:i], *sys.argv[i + 2:]], env=env).returncode)
    a = argparse.ArgumentParser()
    a.add_argument("command", choices=["run", "report"])
    a.add_argument("--engine", choices=["fast", "metal"])
    args = a.parse_args()
    if args.command == "report":
        sys.exit(0 if report() else 1)
    for seed in SEEDS[args.engine]:
        run(args.engine, seed)


if __name__ == "__main__":
    main()
