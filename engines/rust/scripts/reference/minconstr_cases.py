"""Fixtures of docs/minimise-constraints.md: FIRE and steepest descent under
Q dev's constraint rules (LINCS, SETTLE, strict SHAKE).

Reference binary (built from `git archive` by
`python3 scripts/reference/fire_q_build.py <Q> fix`):

  build/fire-fix/qfix_ref/src/q6/qdyn   Q dev FIRE_REVISION (= DEV_REVISION)
      + reference/q6/fire-constraint-projection.patch (corrected FIRE, local,
      not upstream), 1ba96fe8 reverted, inert Q_FIRE_DUMP hook.

and, for the record of Q dev's own FIRE (item A, not compared):

  build/fire/qdev_ref/src/q6/qdyn       the same without the FIRE patch
      (`fire_q_build.py <Q> ref`).

Constraint sets (dev keys, constrain_solvent on), each without and with
constrain_hydrogens (`_h`):
  shake        SHAKE SHAKE
  lincs        LINCS SHAKE  (steepest descent: LINCS LINCS, see the doc)
  settle       SHAKE SETTLE
  lincs_settle LINCS SETTLE

Cases (writes reference/system/minconstr/<case>/{run.inp, run.en, final.re,
fire.txt} and cases.json):
  na_fire_<set>[_h]       Na+-benzene-water, FIRE 200 steps/phase, 30 MD steps
  na_sd_<set>             steepest descent, 8 steps/phase, 30 MD steps
  na_fire_lincs_settle_h_restart   from na_fire_lincs_settle_h's final.re
  thr_fire_<set>[_h]      solvated thrombin, FIRE 40 steps/phase, 10 MD steps
  thr_sd_<set>            steepest descent, 40 steps/phase, 10 MD steps
  thr_fire_lincs_settle_h_restart
  thr_fire_freeze_lincs   minimize_freeze_qatoms on with LINCS on the ligand's
                          bonds to hydrogen: Q's stop message is recorded
Records only (cases.json): Q's outcome of steepest descent on the `_h` sets
(rustFEP refuses them; max constraint violation of the minimised structure
from a steps-0 run, and whether the MD completes), and Q dev's unpatched
FIRE on the Na `_h` sets.

  python3 scripts/bench/locked.py python3 scripts/reference/minconstr_cases.py

The provenance of the Q patches under reference/q6/ is recorded in
reference/PROVENANCE.md.
"""
import hashlib
import json
import math
import platform
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/reference"))
import q_restart  # noqa: E402
from constraint_cases import NA_BASE, SEED, keys  # noqa: E402
from q_revision import FIRE_FIX_LOCAL_COMMIT, FIRE_FIX_PATCH, FIRE_REVISION, DEV_REVERTED  # noqa: E402
from qdyn_reference import FLAGS  # noqa: E402

QFIX = ROOT / "build/fire-fix/qfix_ref/src/q6/qdyn"
QDEV = ROOT / "build/fire/qdev_ref/src/q6/qdyn"
FIX = ROOT / "reference/system"
OUT = FIX / "minconstr"
RUNS = ROOT / "build/minconstr/runs"

SETS = {
    "shake": "SHAKE SHAKE",
    "lincs": "LINCS SHAKE",
    "settle": "SHAKE SETTLE",
    "lincs_settle": "LINCS SETTLE",
}
SD_SETS = dict(SETS, lincs="LINCS LINCS")

NA_TOP = FIX / "sphere/na_water_shake_constraints.top"
NA_FEP_SHAKE = FIX / "sphere/na_water_shake_constraints.fep"
NA_FEP_PLAIN = FIX / "sphere/na_water_minimize.fep"
THR_TOP = FIX / "solvated/thrombin.top"
THR_FEP = FIX / "solvated/thrombin_mid.fep"
THR_RESTART = FIX / "qdyn/thrombin_seed/final.re"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def constraint_keys(algorithm, hydrogens):
    return keys(constrain_solvent="on", constrain_hydrogens="on" if hydrogens else "off",
                constraint_algorithm=algorithm)


def minimise_keys(method, steps, freeze=False):
    kv = {"minimize": "on", "minimize_method": method, "max_minimize_steps": steps}
    if method == "SD":
        kv.update(minimize_tolerance="0.0001", minimize_step_size="0.002")
    if freeze:
        kv["minimize_freeze_qatoms"] = "on"
    return keys(**kv)


def na_input(constraints, minimise, steps=30, restart=False):
    text = NA_BASE.format(steps=steps, stepsize=0.5, seed="" if restart else SEED,
                          constraints=minimise + constraints,
                          restart="restart                   restart.re\n" if restart else "",
                          fep="fep                       system.fep\n")
    text = text.replace("trajectory                10\n", "trajectory                0\n")
    text = text.replace("trajectory                run.dcd\n", "")
    return text + "\n[lambdas]\n0.500 0.500\n"


def thr_input(constraints, minimise, steps=10, restart_new_velocities=True):
    text = (FIX / "qdyn/thrombin_restart/run.inp").read_text()
    head, tail = text.split("lrf                       off\n", 1)
    head = head.split("shake_solvent")[0].replace("steps                     30",
                                                  f"steps                     {steps}")
    head = head.replace("stepsize                  0.1", "stepsize                  0.5")
    tail = tail.replace("energy                    10", "energy                    5")
    tail = tail.replace("trajectory                run.dcd\n", "")
    for line in tail.splitlines():
        if line.startswith("trajectory ") and "run.dcd" not in line:
            tail = tail.replace(line + "\n", "trajectory                0\n")
    seed = SEED if restart_new_velocities else ""
    return head + seed + minimise + constraints + "lrf                       off\n" + tail


def run(executable, name, inp, files, env=None, expect_ok=True):
    directory = RUNS / name
    if directory.exists():
        shutil.rmtree(directory)
    directory.mkdir(parents=True)
    for target, source in files.items():
        if isinstance(source, bytes):
            (directory / target).write_bytes(source)
        else:
            shutil.copyfile(source, directory / target)
    (directory / "run.inp").write_text(inp)
    proc = subprocess.run([str(executable), "run.inp"], cwd=directory, capture_output=True, text=True,
                          env=env, timeout=14400)
    (directory / "q.log").write_text(proc.stdout + proc.stderr)
    ok = proc.returncode == 0 and "terminated normally" in proc.stdout
    if expect_ok and not ok:
        raise RuntimeError(f"{name}: qdyn failed\n{proc.stdout[-3000:]}{proc.stderr[-2000:]}")
    return directory, proc.stdout, ok


def fire_block(log):
    lines = log.splitlines()
    start = [i for i, l in enumerate(lines) if l.startswith("Fast inertial relaxation engine")]
    end = [i for i, l in enumerate(lines) if l.startswith("Pair list rebuilds")]
    if not start:
        return None
    return "\n".join(lines[start[0]:end[-1] + 1]) + "\n"


def keep(record, name, directory, log, extra=None):
    target = OUT / name
    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True)
    files = {}
    for f in ["run.inp", "run.en", "final.re"]:
        shutil.copyfile(directory / f, target / f)
        files[f] = sha(target / f)
    block = fire_block(log)
    if block:
        (target / "fire.txt").write_text(block)
        files["fire.txt"] = sha(target / "fire.txt")
    echo = [l.rstrip() for l in log.splitlines() if l.startswith(("Constraint algorithms", "Constraints by solver"))]
    record["cases"][name] = {"files": files, "echo": echo, **(extra or {})}
    print(name, "ok", echo[-1] if echo else "")


def q_outcome(log, ok):
    """Termination and the largest temperature Q printed."""
    temps = []
    for line in log.splitlines():
        if line.startswith("Temperature at step") and "T_tot=" in line:
            try:
                temps.append(float(line.split("T_tot=")[1].split()[0]))
            except ValueError:
                temps.append(float("nan"))
    reason = [l.strip() for l in log.splitlines() if "Terminating due to" in l or "ERROR" in l]
    return {"terminated_normally": ok,
            "max_temperature": max(temps) if temps and all(math.isfinite(t) for t in temps) else None,
            "reason": reason[-1] if reason else None}


def main():
    OUT.mkdir(exist_ok=True)
    one = NA_FEP_SHAKE.read_text().replace("7 10 4.30 4.40\n", "")
    assert one != NA_FEP_SHAKE.read_text()
    (OUT / "na_c1c2.fep").write_text(one)
    record = {
        "q_revision": FIRE_REVISION,
        "q_patch": f"{FIRE_FIX_PATCH} (sha256 {sha(ROOT / FIRE_FIX_PATCH)}, = local commit "
                   f"{FIRE_FIX_LOCAL_COMMIT}, not upstream); {DEV_REVERTED} reverted in md.f90; "
                   "inert Q_FIRE_DUMP hook",
        "built_by": "scripts/reference/fire_q_build.py <Q> fix",
        "qdyn_sha256": sha(QFIX), "q_dev_unpatched_fire_qdyn_sha256": sha(QDEV),
        "compiler": subprocess.check_output(["gfortran", "--version"], text=True).splitlines()[0],
        "flags": FLAGS, "platform": platform.platform(),
        "sources": {str(p.relative_to(FIX)): sha(p)
                    for p in (NA_TOP, NA_FEP_SHAKE, NA_FEP_PLAIN, THR_TOP, THR_FEP, THR_RESTART)},
        "cases": {}, "records": {},
    }
    na_fire_files = {"system.top": NA_TOP, "system.fep": OUT / "na_c1c2.fep"}
    na_sd_files = {"system.top": NA_TOP, "system.fep": NA_FEP_PLAIN}
    thr_files = {"system.top": THR_TOP, "system.fep": THR_FEP, "restart.re": THR_RESTART}

    # Na+ system.
    for s, alg in SETS.items():
        for h in (False, True):
            name = f"na_fire_{s}{'_h' if h else ''}"
            inp = na_input(constraint_keys(alg, h), minimise_keys("FIRE", 200))
            d, log, _ = run(QFIX, name, inp, na_fire_files)
            keep(record, name, d, log)
    for s, alg in SD_SETS.items():
        name = f"na_sd_{s}"
        d, log, _ = run(QFIX, name, na_input(constraint_keys(alg, False), minimise_keys("SD", 8)), na_sd_files)
        keep(record, name, d, log)
    restart = OUT / "na_fire_lincs_settle_h/final.re"
    name = "na_fire_lincs_settle_h_restart"
    d, log, _ = run(QFIX, name, na_input(constraint_keys("LINCS SETTLE", True), minimise_keys("FIRE", 200),
                                         restart=True), dict(na_fire_files, **{"restart.re": restart}))
    keep(record, name, d, log, {"restart_from": "na_fire_lincs_settle_h"})

    # Records: Q's steepest descent on the sets rustFEP refuses, and Q dev's
    # own (uncorrected) FIRE.
    for s, alg in SETS.items():
        name = f"na_sd_{s}_h"
        inp = na_input(constraint_keys(alg, True), minimise_keys("SD", 8))
        _, log, ok = run(QFIX, name, inp, na_sd_files, expect_ok=False)
        d0, _, ok0 = run(QFIX, name + "_steps0", inp.replace("steps                     30",
                                                              "steps                     0"),
                         na_sd_files, expect_ok=False)
        rec = {"md": q_outcome(log, ok), "minimised_restart": None}
        if ok0:
            x, _, _ = q_restart.read(d0 / "final.re")
            np_path = RUNS / f"{name}.minimised.f64"
            np_path.write_bytes(x.astype("<f8").tobytes())
            rec["minimised_restart"] = str(np_path.relative_to(ROOT))
        record["records"][name] = rec
        print(name, rec)
    for s, alg in SETS.items():
        name = f"na_fire_{s}_h_qdev_unpatched"
        _, log, ok = run(QDEV, name, na_input(constraint_keys(alg, True), minimise_keys("FIRE", 200)),
                         na_fire_files, expect_ok=False)
        block = fire_block(log) or ""
        last = [l for l in block.splitlines() if l.startswith(("FIRE converged", ">>> WARNING: FIRE", "Energy after"))]
        record["records"][name] = {"md": q_outcome(log, ok), "fire_end": last}
        print(name, record["records"][name])

    # Thrombin.
    for s, alg in SETS.items():
        for h in (False, True):
            name = f"thr_fire_{s}{'_h' if h else ''}"
            d, log, _ = run(QFIX, name, thr_input(constraint_keys(alg, h), minimise_keys("FIRE", 40)), thr_files)
            keep(record, name, d, log, {"restart_from": "qdyn/thrombin_seed"})
    for s, alg in SD_SETS.items():
        name = f"thr_sd_{s}"
        d, log, _ = run(QFIX, name, thr_input(constraint_keys(alg, False), minimise_keys("SD", 40)), thr_files)
        keep(record, name, d, log, {"restart_from": "qdyn/thrombin_seed"})
    # Frozen Q-atoms with constrain_hydrogens and LINCS: the ligand's bonds
    # to hydrogen are LINCS constraints, so patched Q stops.
    name = "thr_fire_freeze_lincs"
    d, log, ok = run(QFIX, name, thr_input(constraint_keys("LINCS SETTLE", True), minimise_keys("FIRE", 40, True)),
                     thr_files, expect_ok=False)
    assert not ok
    target = OUT / name
    target.mkdir(exist_ok=True)
    shutil.copyfile(d / "run.inp", target / "run.inp")
    record["cases"][name] = {"q_outcome": q_outcome(log, ok), "files": {"run.inp": sha(target / "run.inp")}}
    print(name, record["cases"][name]["q_outcome"])
    name = "thr_fire_lincs_settle_h_restart"
    d, log, _ = run(QFIX, name, thr_input(constraint_keys("LINCS SETTLE", True), minimise_keys("FIRE", 40),
                                          restart_new_velocities=False),
                    dict(thr_files, **{"restart.re": OUT / "thr_fire_lincs_settle_h/final.re"}))
    keep(record, name, d, log, {"restart_from": "thr_fire_lincs_settle_h"})

    (OUT / "cases.json").write_text(json.dumps(record, indent=1) + "\n")


if __name__ == "__main__":
    main()
