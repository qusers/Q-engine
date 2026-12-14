"""P6 free-energy gate of docs/metal-12x.md on the G protocol (Gapsys,
2 fs, LINCS + SETTLE; scripts/bench/metal_systems.py): Metal against the
CPU fast mode, 12 seeds each.

Protocol (fixed in the contract before any run): five windows with state-2
weight lambda2 = 0, 0.25, 0.5, 0.75, 1, run in that order; each window
lists itself and its neighbours as [foreign_lambdas] (QligFEP's layout:
end windows two targets, inner ones three). Window 1 starts from
thrombin_relaxed.re with Maxwell velocities at 298 K from the replica's
seed; each later window restarts from the previous final.re. STEPS steps of
2 fs per window, energies every 10 steps. All windows append to one
energy_table.csv per replica (run labels w0..w4); `rustfep bar` with
--skip SKIP frames (100 frames, the first 1,000 steps of each window; this
covers the transient of the relaxed start) gives the replica's total dG.

Both engines on 4 CPU threads (RUSTFEP_FAST=1; RUSTFEP_METAL=1 or 0).
Rule (P6): mean difference Metal - fast within 3 combined standard errors
and SD ratio within [1/3, 3].

  python3 scripts/bench/metal_p6_dg.py run --engine metal [--seeds 4001-4012]
  python3 scripts/bench/metal_p6_dg.py run --engine fast
  python3 scripts/bench/metal_p6_dg.py report

Runs in build/p6/<engine>_<seed>/. P6_EXE=<binary> P6_SOURCE=<commit> runs a
kept copy instead of target/release/rustfep; a replica records the executable's
digest and commit in done.json and is refused on resume if they differ.
The fast replicas depend only on the CPU code, which P1/P5 keep in bits,
so they may be reused across increments while their executable's fast
mode is unchanged (the report names both executables). The summary goes to
docs/results/metal_p6_dg.json.
"""
import argparse
import concurrent.futures as cf
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import metal_systems as ms  # noqa: E402

ROOT = ms.ROOT
# P6_SYSTEM: gapsys (default; paths and protocol unchanged) or beutler
# (--system; own work directory and result file). Both write the energy
# table the gates read.
SYSTEM = os.environ.get("P6_SYSTEM", "gapsys")
assert SYSTEM in ("gapsys", "beutler", "gapsys_qb", "beutler_qb"), SYSTEM
_TAG = "" if SYSTEM == "gapsys" else f"_{SYSTEM}"
WORK = ROOT / f"build/p6{_TAG}"
RUSTFEP = Path(os.environ.get("P6_EXE", ROOT / "target/release/rustfep"))
# P6_SOURCE: the commit an executable kept under build/ was built from
# (the checkout may have moved on, or hold another agent's edits).
SOURCE = os.environ.get("P6_SOURCE")
RESULT = ROOT / f"docs/results/metal_p6_dg{_TAG}.json"
WINDOWS = [0.0, 0.25, 0.5, 0.75, 1.0]
STEPS = 5000
SKIP = 100
SEEDS = list(range(4001, 4013))
TEMPERATURE = 298.0


def window_input(k, seed):
    text = ms.input_text(SYSTEM, STEPS)
    l2 = WINDOWS[k]
    targets = WINDOWS[max(0, k - 1):k + 2]
    old = "[lambdas]\n0.500 0.500\n\n[foreign_lambdas]\n" + "\n".join(ms.FOREIGN) + "\n"
    new = (f"[lambdas]\n{1.0 - l2:.3f} {l2:.3f}\n\n[foreign_lambdas]\n"
           + "\n".join(f"{t:.3f}" for t in targets) + "\n")
    assert text.count(old) == 1
    text = text.replace(old, new)
    # The table replaces the energy file for nonlinear runs.
    text = text.replace("energy                    run.en", f"energy                    w{k}.en")
    if k == 0:
        old = "temperature               298.0\n"
        assert text.count(old) == 1
        text = text.replace(old, f"{old}random_seed               {seed}\ninitial_temperature       298.0\n")
    return text


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def producer():
    git = lambda *a: subprocess.run(["git", "-C", str(ROOT), *a], capture_output=True, text=True).stdout.strip()
    return {"executable_sha256": sha256(RUSTFEP), "source": SOURCE or git("describe", "--always", "--dirty", "--abbrev=12"),
            "protocol_sha256": hashlib.sha256("\0".join(window_input(k, 0) for k in range(5)).encode()).hexdigest(),
            "fep_sha256": hashlib.sha256(ms.fep_text(SYSTEM).encode()).hexdigest()}


def run_replica(engine, seed):
    root = WORK / f"{engine}_{seed}"
    done = root / "done.json"
    prov = producer()
    if done.exists():
        info = json.loads(done.read_text())
        if info["producer"] != prov:
            raise SystemExit(f"{root}: made by another executable or protocol; move it aside to rerun")
        return info
    if prov["source"].endswith("-dirty"):
        raise SystemExit("the checkout has uncommitted changes to tracked files; commit first")
    root.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, RUSTFEP_FAST="1", RUSTFEP_THREADS="4",
               RUSTFEP_METAL="1" if engine == "metal" else "0")
    start = time.time()
    for k in range(len(WINDOWS)):
        d = root / f"w{k}"
        d.mkdir(exist_ok=True)
        (d / "run.inp").write_text(window_input(k, seed))
        (d / "system.fep").write_text(ms.fep_text(SYSTEM))
        for name, src in (("system.top", ms.SOLVATED / "thrombin.top"),
                          ("restart.re", ms.SOLVATED / "thrombin_relaxed.re" if k == 0 else root / f"w{k - 1}/final.re")):
            if not (d / name).exists():
                (d / name).symlink_to(src.resolve())
        cmd = [sys.executable, str(ROOT / "scripts/bench/locked.py"), str(RUSTFEP), "qdyn", "run.inp",
               "--energy-table", str(root / "energy_table.csv"), "--run", f"w{k}"]
        with open(d / "run.log", "w") as log:
            r = subprocess.run(cmd, cwd=d, stdout=log, stderr=subprocess.STDOUT, env=env)
        if r.returncode:
            raise SystemExit(f"{engine} {seed} window {k} failed (see {d / 'run.log'})")
        if (engine == "metal") != ("Metal mode:" in (d / "run.log").read_text()):
            raise SystemExit(f"{engine} {seed} window {k}: Metal path state not as requested")
    r = subprocess.run([str(RUSTFEP), "bar", "energy_table.csv", "-T", str(TEMPERATURE), "--skip", str(SKIP),
                        "-o", "foreign_bar"], cwd=root, capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(f"{engine} {seed}: bar failed: {r.stderr}")
    dg = json.loads((root / "foreign_bar.json").read_text())["total_delta_g_kcal"]
    info = {"engine": engine, "seed": seed, "dg": dg, "seconds": time.time() - start, "producer": prov,
            "table_sha256": sha256(root / "energy_table.csv")}
    done.write_text(json.dumps(info, indent=1) + "\n")
    print(f"{engine} {seed}: dG {dg:.3f} kcal/mol ({info['seconds'] / 60:.1f} min)", flush=True)
    return info


def report():
    rows = {}
    for engine in ("metal", "fast"):
        rows[engine] = []
        for seed in SEEDS:
            done = WORK / f"{engine}_{seed}/done.json"
            if not done.exists():
                raise SystemExit(f"{engine}_{seed} is not finished")
            info = json.loads(done.read_text())
            if sha256(WORK / f"{engine}_{seed}/energy_table.csv") != info["table_sha256"]:
                raise SystemExit(f"{engine}_{seed}: table changed since it was recorded")
            rows[engine].append(info)
    producers = {e: {(r["producer"]["source"], r["producer"]["executable_sha256"]) for r in v} for e, v in rows.items()}
    if any(len(p) != 1 for p in producers.values()):
        raise SystemExit(f"replicas of one engine come from several executables: {producers}")
    m = [r["dg"] for r in rows["metal"]]
    f = [r["dg"] for r in rows["fast"]]
    mm, mf, sm, sf = statistics.mean(m), statistics.mean(f), statistics.stdev(m), statistics.stdev(f)
    bound = 3 * math.sqrt(sm ** 2 / len(m) + sf ** 2 / len(f))
    ratio = sm / sf if sf else math.inf
    met = abs(mm - mf) <= bound and 1 / 3 <= ratio <= 3
    summary = {"criterion": "P6 free energy on " + SYSTEM + " (docs/metal-12x.md)", "windows": WINDOWS, "steps": STEPS,
               "skip_frames": SKIP, "metal": {"producer": sorted(producers["metal"]), "dg": m},
               "fast": {"producer": sorted(producers["fast"]), "dg": f},
               "metal_mean": mm, "metal_sd": sm, "fast_mean": mf, "fast_sd": sf, "difference": mm - mf,
               "bound": bound, "sd_ratio": ratio, "met": met}
    RESULT.write_text(json.dumps(summary, indent=1) + "\n")
    print(f"Metal {mm:.3f} ± {sm:.3f}, fast {mf:.3f} ± {sf:.3f}; |diff| {abs(mm - mf):.3f} <= {bound:.3f}: "
          f"{abs(mm - mf) <= bound}; SD ratio {ratio:.2f}")
    print(f"P6 free energy on {SYSTEM} met: {met}")
    return met


def main():
    if "--system" in sys.argv:  # re-run with P6_SYSTEM set, before the module constants
        i = sys.argv.index("--system")
        env = dict(os.environ, P6_SYSTEM=sys.argv[i + 1])
        sys.exit(subprocess.run([sys.executable, *sys.argv[:i], *sys.argv[i + 2:]], env=env).returncode)
    a = argparse.ArgumentParser()
    a.add_argument("command", choices=["run", "report", "inputs"])
    a.add_argument("--engine", choices=["metal", "fast"])
    a.add_argument("--seeds")
    a.add_argument("--jobs", type=int, default=1)
    args = a.parse_args()
    seeds = SEEDS
    if args.seeds:
        lo, _, hi = args.seeds.partition("-")
        seeds = list(range(int(lo), int(hi or lo) + 1))
    if args.command == "inputs":
        for k in range(len(WINDOWS)):
            print(f"--- window {k}\n{window_input(k, seeds[0])}")
        return
    if args.command == "report":
        sys.exit(0 if report() else 1)
    if not args.engine:
        raise SystemExit("run needs --engine")
    if args.jobs > 1:
        os.environ["RUSTFEP_HEAVY_LOCK_HELD"] = "1"
        with cf.ThreadPoolExecutor(max_workers=args.jobs) as pool:
            futs = [pool.submit(run_replica, args.engine, seed) for seed in seeds]
            for f in futs:
                f.result()
    else:
        for seed in seeds:
            run_replica(args.engine, seed)


if __name__ == "__main__":
    main()
