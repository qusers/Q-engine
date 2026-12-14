"""End-to-end thrombin free energy, Q against rustFEP (T7.6; criterion in
docs/overnight-plan.md, written before evaluation).

Protocol: solvated thrombin (thrombin.top, FEPm_thrombin.fep as
thrombin_mid.fep, its restraints) with the relaxed-run settings frozen in
reference/system/solvated/thrombin_relaxed.json. Five sequential windows
(lambda_1 = 1, 0.75, 0.5, 0.25, 0), 5,000 steps of 1 fs each, energy every
10 steps. Window 1 starts from thrombin_relaxed.re with Maxwell velocities
from the replica's seed; each later window restarts from the previous
final.re. Every replica is analysed by Q's qfep (kT 0.592, 100 frames
skipped).

  python3 scripts/reference/thrombin_dg.py run [--jobs N]   # all replicas
  python3 scripts/reference/thrombin_dg.py report           # criterion
  python3 scripts/reference/thrombin_dg.py fast             # T9.4 (d): fast mode
  python3 scripts/reference/thrombin_dg.py fast-report
  python3 scripts/reference/thrombin_dg.py metal [--seeds 2001-2012]   # T10 (f): Metal path
  python3 scripts/reference/thrombin_dg.py metal-report

Runs live in build/t76/<engine>_<seed>/w<k>/; the summary is written to
docs/results/thrombin_dg.json.
"""
import argparse
import hashlib
import concurrent.futures as cf
import json
import math
import os
from pathlib import Path
import platform
import shutil
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/reference"))
from q_revision import REVISION  # noqa: E402

SOLVATED = ROOT / "reference/system/solvated"
WORK = ROOT / "build/t76"
QDYN = ROOT / "build/qdyn/src/q6/qdyn"
QFEP = ROOT / "build/qdyn/src/q6/qfep"
RUSTFEP = Path(os.environ.get("P6_EXE", ROOT / "target/release/rustfep"))
# P6_SOURCE: commit an executable kept under build/ was built from
# (docs/metal-12x.md); the checkout may have moved on since.
SOURCE = os.environ.get("P6_SOURCE")
RESULT = ROOT / "docs/results/thrombin_dg.json"

WINDOWS = [1.0, 0.75, 0.5, 0.25, 0.0]
STEPS = 5000
ENERGY = 10
KT = 0.592
SKIP = 100
Q_SEEDS = list(range(1001, 1011))
R_SEEDS = list(range(2001, 2007))
IDENTITY_SEED = 1001
REPLICAS = [("q", s) for s in Q_SEEDS] + [("rustfep", s) for s in R_SEEDS] + [("rustfep", IDENTITY_SEED)]
# Seed-swap audit (after T7.6): each engine on the other engine's seeds.
CROSS = [("rustfep", s) for s in Q_SEEDS if s != IDENTITY_SEED] + [("q", s) for s in R_SEEDS]
FAST = [("rustfep_fast", s) for s in R_SEEDS]
FAST_RESULT = ROOT / "docs/results/thrombin_dg_fast.json"
# T10 (f) (docs/metal.md): the Metal path on 4 CPU threads, against the
# recorded Q replicas and the recorded fast-mode replicas of the same seeds.
METAL_SEEDS = list(range(2001, 2013))
METAL_RESULT = ROOT / "docs/results/thrombin_dg_metal.json"
METAL_VS_FAST_RESULT = ROOT / "docs/results/thrombin_dg_metal_vs_fast.json"
FAST12_RESULT = ROOT / "docs/results/thrombin_dg_fast_12.json"
HPC_RESULT = ROOT / "docs/results/thrombin_dg_hpc.json"
METAL_HPC_SEEDS = list(range(3001, 3041))
METAL_HPC_RESULT = ROOT / "docs/results/thrombin_dg_metal_hpc.json"
CROSS_RESULT = ROOT / "docs/results/thrombin_dg_cross.json"


def window_input(k, seed):
    base = json.loads((SOLVATED / "thrombin_relaxed.json").read_text())["input"]
    text = base.replace("steps                     5001", f"steps                     {STEPS}")
    text = text.replace("energy                    0", f"energy                    {ENERGY}")
    text = text.replace("final                     final.re", "final                     final.re\nenergy                    run.en")
    l1 = WINDOWS[k]
    text = text.replace("[lambdas]\n0.500 0.500", f"[lambdas]\n{l1:.3f} {1.0 - l1:.3f}")
    if k == 0:
        text = text.replace("temperature               298.0\n",
                            f"temperature               298.0\nrandom_seed               {seed}\n"
                            "initial_temperature       298.0\n", 1)
    assert f"{l1:.3f} {1.0 - l1:.3f}" in text and f"energy                    {ENERGY}" in text
    return text


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def provenance(engine, seed):
    """What produced a replica: the executable's digest and source revision,
    the effective protocol (every window's input) and the input files.
    Recorded in done.json and checked on resume and in the Metal reports
    (review of the metal branch, finding 9). The Q engine records qdyn's
    digest; its revision is the pinned Q reference."""
    exe = QDYN if engine == "q" else RUSTFEP
    git = lambda *a: subprocess.run(["git", "-C", str(ROOT), *a], capture_output=True, text=True).stdout.strip()
    inputs = {name: sha256(SOLVATED / name) for name in ("thrombin.top", "thrombin_mid.fep", "thrombin_relaxed.re")}
    protocol = hashlib.sha256("\0".join(window_input(k, seed) for k in range(len(WINDOWS))).encode()).hexdigest()
    return {"executable": str(exe), "executable_sha256": sha256(exe),
            "source": REVISION if engine == "q" else (SOURCE or git("describe", "--always", "--dirty", "--abbrev=12")),
            "protocol_sha256": protocol, "inputs_sha256": inputs}


def outputs(root):
    return {f"w{k}/{name}": sha256(root / f"w{k}" / name)
            for k in range(len(WINDOWS)) for name in ("run.en", "final.re")}


def checked_manifest(engine, seed, expected=None):
    """The done.json of a finished replica, after checking that its outputs
    are the recorded ones and, with `expected`, that the same executable,
    protocol and inputs produced it."""
    root = WORK / f"{engine}_{seed}"
    info = json.loads((root / "done.json").read_text())
    if "provenance" not in info:
        raise SystemExit(f"{root}: no provenance record (made before it was kept); "
                         "move the directory aside and run the replica again")
    if info["outputs_sha256"] != outputs(root):
        raise SystemExit(f"{root}: outputs differ from those recorded when it finished")
    if expected is not None and info["provenance"] != expected:
        diff = {k: (info["provenance"].get(k), v) for k, v in expected.items() if info["provenance"].get(k) != v}
        raise SystemExit(f"{root}: produced by another executable, protocol or input: {diff}; "
                         "move the directory aside to run it again")
    return info


def run_replica(engine, seed):
    root = WORK / f"{engine}_{seed}"
    done = root / "done.json"
    prov = provenance(engine, seed)
    if done.exists():
        info = json.loads(done.read_text())
        if "provenance" not in info and engine != "rustfep_metal":
            # Replicas of the earlier gates were recorded without it.
            print(f"warning: {root} has no provenance record; reused as before", file=sys.stderr)
            return info
        return checked_manifest(engine, seed, prov)
    if engine != "q" and prov["source"].endswith("-dirty"):
        raise RuntimeError(f"{engine} seed {seed}: the checkout has uncommitted changes; commit first "
                           "so that the replica names the source of its executable")
    start = time.time()
    for k in range(len(WINDOWS)):
        d = root / f"w{k}"
        d.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(SOLVATED / "thrombin.top", d / "system.top")
        shutil.copyfile(SOLVATED / "thrombin_mid.fep", d / "system.fep")
        src = SOLVATED / "thrombin_relaxed.re" if k == 0 else root / f"w{k - 1}" / "final.re"
        shutil.copyfile(src, d / "restart.re")
        (d / "run.inp").write_text(window_input(k, seed))
        cmd = [str(QDYN), "run.inp"] if engine == "q" else [str(RUSTFEP), "qdyn", "run.inp"]
        # rustfep_fast: the opt-in fast threaded mode on 4 threads (T9.4 d).
        # "rustfep" is the exact mode (the command's default is the fast mode).
        env = (dict(os.environ, RUSTFEP_FAST="1", RUSTFEP_THREADS="4", RUSTFEP_METAL="0") if engine == "rustfep_fast"
               else dict(os.environ, RUSTFEP_FAST="1", RUSTFEP_THREADS="4", RUSTFEP_METAL="1") if engine == "rustfep_metal"
               else dict(os.environ, RUSTFEP_FAST="0", RUSTFEP_METAL="0"))
        if engine == "rustfep_metal":
            # One heavy job at a time on this machine (scripts/bench/locked.py).
            cmd = [sys.executable, str(ROOT / "scripts/bench/locked.py"), *cmd]
        with open(d / "run.log", "w") as log:
            r = subprocess.run(cmd, cwd=d, stdout=log, stderr=subprocess.STDOUT, env=env)
        if r.returncode:
            raise RuntimeError(f"{engine} seed {seed} window {k} failed (see {d / 'run.log'})")
        if engine == "rustfep_metal" and "Metal mode:" not in (d / "run.log").read_text():
            raise RuntimeError(f"{engine} seed {seed} window {k}: the Metal path was not active")
    if provenance(engine, seed) != prov:
        raise RuntimeError(f"{engine} seed {seed}: the executable or inputs changed during the run")
    info = {"engine": engine, "seed": seed, "seconds": time.time() - start, "provenance": prov,
            "outputs_sha256": outputs(root)}
    done.write_text(json.dumps(info, indent=1) + "\n")
    return info


def qfep(engine, seed):
    root = WORK / f"{engine}_{seed}"
    # Quoted: qfep reads names list-directed, where an unquoted '/' ends the record.
    files = [f"'w{k}/run.en'" for k in range(len(WINDOWS))]
    stdin = "\n".join([str(len(files)), "2 0", f"{KT} {SKIP}", "50", "10", "0.0", "0", "1 -1", *files]) + "\n"
    out = subprocess.run([str(QFEP)], input=stdin, cwd=root, text=True, capture_output=True, check=True).stdout
    (root / "qfep.inp").write_text(stdin)
    (root / "qfep.out").write_text(out)
    lines = out.splitlines()

    def last_row(header, column):
        i = next(n for n, line in enumerate(lines) if line.startswith(header))
        rows = []
        for line in lines[i + 2:]:
            w = line.split()
            if not w or line.startswith("#"):
                break
            rows.append(w)
        assert len(rows) == len(WINDOWS), header
        return float(rows[-1][column])

    return {"zwanzig": last_row("# Part 1", 5), "ti": last_row("# Part 4", 2),
            "os": last_row("# Part 5", 2), "bar": last_row("# Part 6", 2)}


def cross_report():
    """For every seed run by both engines: are all five run.en and
    final.re byte-identical, and the qfep results equal?"""
    seeds = sorted(set(Q_SEEDS) | set(R_SEEDS))
    rows = []
    for seed in seeds:
        files = []
        for k in range(len(WINDOWS)):
            for name in ("run.en", "final.re"):
                a = (WORK / f"q_{seed}" / f"w{k}" / name).read_bytes()
                b = (WORK / f"rustfep_{seed}" / f"w{k}" / name).read_bytes()
                files.append(a == b)
        q, r = qfep("q", seed), qfep("rustfep", seed)
        rows.append({"seed": seed, "files_identical": sum(files), "files": len(files), "q": q, "rustfep": r,
                     "qfep_equal": q == r})
        print(f"seed {seed}: {sum(files)}/{len(files)} files identical; BAR Q {q['bar']:.3f} rustFEP {r['bar']:.3f}")
    ok = all(r["files_identical"] == r["files"] for r in rows)
    CROSS_RESULT.write_text(json.dumps({"q_revision": REVISION, "seeds": seeds, "rows": rows, "all_identical": ok},
                                       indent=1) + "\n")
    print(f"all {len(seeds)} seeds byte-identical across engines: {ok}")


def run(jobs, replicas=REPLICAS):
    for exe in (QDYN, QFEP, RUSTFEP):
        if not exe.exists():
            raise SystemExit(f"missing {exe}: build the reference (README) and `cargo build --release`")
    with cf.ThreadPoolExecutor(max_workers=jobs) as pool:
        futures = {pool.submit(run_replica, e, s): (e, s) for e, s in replicas}
        for f in cf.as_completed(futures):
            e, s = futures[f]
            info = f.result()
            print(f"{e} seed {s}: {info['seconds'] / 60:.1f} min", flush=True)


def report(fast=False):
    """T7.6, or with `fast` T9.4 (d): the fast-mode replicas (FAST) take the
    place of the rustFEP replicas; the identity replica is Q's own pair."""
    rows = []
    for engine, seed in (FAST + [r for r in REPLICAS if r[0] == "q" or r[1] == IDENTITY_SEED] if fast else REPLICAS):
        rows.append({"engine": engine, "seed": seed, **qfep(engine, seed),
                     "minutes": json.loads((WORK / f"{engine}_{seed}" / "done.json").read_text())["seconds"] / 60})
    identity = []
    for k in range(len(WINDOWS)):
        for name in ("run.en", "final.re"):
            a = (WORK / f"q_{IDENTITY_SEED}" / f"w{k}" / name).read_bytes()
            b = (WORK / f"rustfep_{IDENTITY_SEED}" / f"w{k}" / name).read_bytes()
            identity.append({"window": k, "file": name, "identical": a == b})
    q = [r for r in rows if r["engine"] == "q"]
    rs = [r for r in rows if r["engine"] == ("rustfep_fast" if fast else "rustfep") and r["seed"] in R_SEEDS]
    stats = {}
    for key in ("bar", "zwanzig", "ti", "os"):
        qv, rv = [r[key] for r in q], [r[key] for r in rs]
        mq, mr = statistics.mean(qv), statistics.mean(rv)
        sq, sr = statistics.stdev(qv), statistics.stdev(rv)
        bound = 3 * math.sqrt(sq ** 2 / len(qv) + sr ** 2 / len(rv))
        stats[key] = {"q_mean": mq, "q_sd": sq, "q_min": min(qv), "q_max": max(qv), "rustfep_mean": mr,
                      "rustfep_sd": sr, "difference": mr - mq, "bound": bound,
                      "mean_ok": abs(mr - mq) <= bound, "sd_ratio": sr / sq if sq else math.inf,
                      "sd_ok": (1 / 3) <= (sr / sq if sq else math.inf) <= 3}
    determinism = all(i["identical"] for i in identity)
    statistics_ok = all(stats[k]["mean_ok"] and stats[k]["sd_ok"] for k in ("bar", "zwanzig"))
    summary = {"criterion": "T9.4 (d): fast mode, 4 threads (docs/overnight-plan.md)" if fast else "T7.6 (docs/overnight-plan.md)", "q_revision": REVISION, "platform": platform.platform(),
               "windows": WINDOWS, "steps_per_window": STEPS, "energy_interval": ENERGY, "kT": KT, "skip": SKIP,
               "replicas": rows, "identity_seed": IDENTITY_SEED, "identity": identity, "statistics": stats,
               "determinism_ok": determinism, "statistics_ok": statistics_ok, "met": determinism and statistics_ok}
    RESULT.parent.mkdir(parents=True, exist_ok=True)
    (FAST_RESULT if fast else RESULT).write_text(json.dumps(summary, indent=1) + "\n")
    for r in rows:
        print(f"{r['engine']:8s} {r['seed']}: BAR {r['bar']:8.3f}  Zwanzig {r['zwanzig']:8.3f}  "
              f"TI {r['ti']:8.3f}  OS {r['os']:8.3f}  ({r['minutes']:.1f} min)")
    for key, s in stats.items():
        print(f"{key:8s} Q {s['q_mean']:.3f} ± {s['q_sd']:.3f}  rustFEP {s['rustfep_mean']:.3f} ± {s['rustfep_sd']:.3f}"
              f"  |diff| {abs(s['difference']):.3f} <= {s['bound']:.3f}: {s['mean_ok']}  sd ratio {s['sd_ratio']:.2f}")
    print(f"determinism (seed {IDENTITY_SEED}): {determinism}; statistics: {statistics_ok}; met: {summary['met']}")


def compare(ours, ref, sd_range):
    """The T7.6 rule for one estimator: mean difference within 3 combined
    standard errors, and the SD ratio within `sd_range`."""
    mo, mr = statistics.mean(ours), statistics.mean(ref)
    so, sr = statistics.stdev(ours), statistics.stdev(ref)
    bound = 3 * math.sqrt(so ** 2 / len(ours) + sr ** 2 / len(ref))
    ratio = so / sr if sr else math.inf
    return {"metal_mean": mo, "metal_sd": so, "n_metal": len(ours), "ref_mean": mr, "ref_sd": sr, "n_ref": len(ref),
            "difference": mo - mr, "bound": bound, "mean_ok": abs(mo - mr) <= bound, "sd_ratio": ratio,
            "sd_range": list(sd_range), "sd_ok": sd_range[0] <= ratio <= sd_range[1]}


def metal_report(hpc=False):
    """T10 (f) (docs/metal.md). Default: 12 Metal replicas (seeds 2001-2012)
    against the 10 recorded Q replicas and the 12 recorded fast-mode
    replicas, SD ratio within [1/3, 3]. `hpc`: the extended gate, seeds
    3001-3040 against the 40 exact and 40 fast replicas of
    thrombin_dg_hpc.json with T9.5's SD bounds [0.63, 1.59]. The reference
    values are the recorded ones (their runs are not repeated here)."""
    seeds = METAL_HPC_SEEDS if hpc else METAL_SEEDS
    rows, producers = [], set()
    for seed in seeds:
        done = WORK / f"rustfep_metal_{seed}" / "done.json"
        if not done.exists():
            raise SystemExit(f"replica rustfep_metal_{seed} is not finished")
        info = checked_manifest("rustfep_metal", seed)
        p = info["provenance"]
        producers.add((p["source"], p["executable_sha256"]))
        rows.append({"engine": "rustfep_metal", "seed": seed, **qfep("rustfep_metal", seed),
                     "minutes": info["seconds"] / 60, "source": p["source"]})
    # The report names the producer of the replicas, not the checkout it
    # runs in; one gate is one executable.
    if len(producers) != 1:
        raise SystemExit(f"the replicas come from {len(producers)} executables: {sorted(producers)}")
    (source, digest), = producers
    if hpc:
        recorded = json.loads(HPC_RESULT.read_text())["replicas"]
        refs = {"exact_hpc": [r for r in recorded if r["engine"] == "rustfep"],
                "fast_hpc": [r for r in recorded if r["engine"] == "rustfep_fast"]}
        sd_range = (0.63, 1.59)
    else:
        refs = {"q": [r for r in json.loads(RESULT.read_text())["replicas"] if r["engine"] == "q"],
                "fast": json.loads(FAST12_RESULT.read_text())["replicas"]}
        sd_range = (1 / 3, 3)
    assert all(len(v) == n for v, n in zip(refs.values(), (40, 40) if hpc else (10, 12))), {k: len(v) for k, v in refs.items()}
    stats = {name: {key: compare([r[key] for r in rows], [r[key] for r in ref], sd_range)
                    for key in ("bar", "zwanzig", "ti", "os")} for name, ref in refs.items()}
    met = all(stats[name][key]["mean_ok"] and stats[name][key]["sd_ok"] for name in refs for key in ("bar", "zwanzig"))
    summary = {"criterion": "T10 (f) extended: Metal path against the habrok replicas (docs/metal.md)" if hpc
               else "T10 (f): Metal path, 4 CPU threads (docs/metal.md)",
               "q_revision": REVISION, "platform": platform.platform(),
               "rustfep_commit": source, "executable_sha256": digest,
               "qfep_sha256": sha256(QFEP),
               "windows": WINDOWS, "steps_per_window": STEPS, "energy_interval": ENERGY, "kT": KT, "skip": SKIP,
               "replicas": rows, "references": {k: [{"seed": r["seed"], "bar": r["bar"], "zwanzig": r["zwanzig"]} for r in v]
                                                for k, v in refs.items()},
               "statistics": stats, "met": met}
    (METAL_HPC_RESULT if hpc else METAL_RESULT).write_text(json.dumps(summary, indent=1) + "\n")
    for r in rows:
        print(f"{r['engine']} {r['seed']}: BAR {r['bar']:8.3f}  Zwanzig {r['zwanzig']:8.3f}  "
              f"TI {r['ti']:8.3f}  OS {r['os']:8.3f}  ({r['minutes']:.1f} min)")
    for name, per in stats.items():
        for key, s in per.items():
            print(f"{key:8s} vs {name:9s} Metal {s['metal_mean']:.3f} ± {s['metal_sd']:.3f}  ref {s['ref_mean']:.3f} ± {s['ref_sd']:.3f}"
                  f"  |diff| {abs(s['difference']):.3f} <= {s['bound']:.3f}: {s['mean_ok']}  sd ratio {s['sd_ratio']:.2f}: {s['sd_ok']}")
    print(f"T10 (f){' extended' if hpc else ''} met: {met}")
    return met


def metal_vs_fast_report():
    """Same-build 12-seed BAR gate on linear: rustfep_metal against rustfep_fast
    (seeds 2001-2012) from the same executable in WORK."""
    seeds = METAL_SEEDS
    rows, producers = {}, {}
    for eng in ("rustfep_metal", "rustfep_fast"):
        rows[eng], producers[eng] = [], set()
        for seed in seeds:
            done = WORK / f"{eng}_{seed}" / "done.json"
            if not done.exists():
                raise SystemExit(f"replica {eng}_{seed} is not finished")
            info = checked_manifest(eng, seed)
            p = info["provenance"]
            producers[eng].add((p["source"], p["executable_sha256"]))
            rows[eng].append({"engine": eng, "seed": seed, **qfep(eng, seed),
                              "minutes": info["seconds"] / 60, "source": p["source"]})
        if len(producers[eng]) != 1:
            raise SystemExit(f"{eng} replicas come from {len(producers[eng])} executables: {sorted(producers[eng])}")
    if producers["rustfep_metal"] != producers["rustfep_fast"]:
        raise SystemExit(f"metal and fast replicas come from different executables: {producers}")
    (source, digest), = producers["rustfep_metal"]
    sd_range = (1 / 3, 3)
    stats = {key: compare([r[key] for r in rows["rustfep_metal"]], [r[key] for r in rows["rustfep_fast"]], sd_range)
             for key in ("bar", "zwanzig", "ti", "os")}
    met = all(stats[key]["mean_ok"] and stats[key]["sd_ok"] for key in ("bar", "zwanzig"))
    summary = {"criterion": "Tier B linear 12-seed BAR: Metal against same-build CPU fast (docs/metal-precision.md)",
               "q_revision": REVISION, "platform": platform.platform(),
               "rustfep_commit": source, "executable_sha256": digest,
               "qfep_sha256": sha256(QFEP),
               "windows": WINDOWS, "steps_per_window": STEPS, "energy_interval": ENERGY, "kT": KT, "skip": SKIP,
               "metal_replicas": rows["rustfep_metal"], "fast_replicas": rows["rustfep_fast"],
               "statistics": stats, "met": met}
    METAL_VS_FAST_RESULT.write_text(json.dumps(summary, indent=1) + "\n")
    for eng in ("rustfep_metal", "rustfep_fast"):
        for r in rows[eng]:
            print(f"{r['engine']:13s} {r['seed']}: BAR {r['bar']:8.3f}  Zwanzig {r['zwanzig']:8.3f}  "
                  f"TI {r['ti']:8.3f}  OS {r['os']:8.3f}  ({r['minutes']:.1f} min)")
    for key, s in stats.items():
        print(f"{key:8s} Metal {s['metal_mean']:.3f} ± {s['metal_sd']:.3f}  fast {s['ref_mean']:.3f} ± {s['ref_sd']:.3f}"
              f"  |diff| {abs(s['difference']):.3f} <= {s['bound']:.3f}: {s['mean_ok']}  sd ratio {s['sd_ratio']:.2f}: {s['sd_ok']}")
    print(f"Tier B linear (Metal vs same-build fast) met: {met}")
    return met


def seed_list(text, default):
    if not text:
        return default
    lo, _, hi = text.partition("-")
    return list(range(int(lo), int(hi or lo) + 1))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["run", "report", "cross", "cross-report", "fast", "fast-report",
                                            "metal", "metal-report", "metal-vs-fast-report", "metal-hpc-report"])
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--seeds", help="metal/fast: seed range, e.g. 2001-2012 (default for metal) or 3001-3040")
    a = parser.parse_args()
    if a.command == "metal":
        return run(1, [("rustfep_metal", s) for s in seed_list(a.seeds, METAL_SEEDS)])
    # A failed comparison is a failed command.
    if a.command == "metal-report":
        sys.exit(0 if metal_report() else 1)
    if a.command == "metal-vs-fast-report":
        sys.exit(0 if metal_vs_fast_report() else 1)
    if a.command == "metal-hpc-report":
        sys.exit(0 if metal_report(hpc=True) else 1)
    if a.command == "run":
        run(a.jobs)
    elif a.command == "cross":
        run(a.jobs, CROSS)
    elif a.command == "fast":
        run(a.jobs if a.seeds else 1, [("rustfep_fast", s) for s in seed_list(a.seeds, R_SEEDS)])
    elif a.command == "fast-report":
        report(fast=True)
    elif a.command == "cross-report":
        cross_report()
    else:
        report()


if __name__ == "__main__":
    main()
