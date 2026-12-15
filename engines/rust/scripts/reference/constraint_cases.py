"""Q `dev` constraint-solver fixtures (specifications/lincs-settle.md; not Q fixtures).

Builds serial qdyn from `git archive` of Q `dev` (DEV_REVISION) twice:

  build/qdyn-dev    1ba96fe8 reverted in md.f90 ("patched": bonded-force
                    rounding as in Q main; nothing else changed)
  build/qdyn-dev0   the pin unchanged ("unpatched")

and runs each case from its own input files, as a user would. For every case
it keeps run.inp, run.en, run.dcd, final.re and Q's constraint echo lines
(`Constrain ... = on/off`, `Constraint algorithms = ...`, `Constraints by
solver: ...`). For the strict-SHAKE case it also runs Q main's qdyn
(build/qdyn, existing pipeline) and records whether its outputs differ.

Cases (Na+ benzene water sphere unless stated; inputs from the frozen fixture
sphere/na_water_shake_constraints.{top,fep}; 60 steps of 0.5 fs, energy every
5, trajectory every 10, seed 112):

  shake_strict_l{0,5,10}  legacy shake_solvent/shake_solute on (SHAKE SHAKE)
  settle_shake_l{0,5,10}  constraint_algorithm SHAKE SETTLE, constrain_solute on
  default_h_l{0,5,10}     constrain_hydrogens on, no algorithm (LINCS SETTLE)
  default_h_hh            the same with the H7-H10 FEP constraint: Q dev stops
                          (LINCS failure); the reason is kept
  lincs_solute            constraint_algorithm LINCS SETTLE, constrain_solute on
  lincs_water             constraint_algorithm lincs lincs, constrain_hydrogens on
  lincs_water_restart     from lincs_water's final.re, no new velocities
  (settle_shake_l5 is also run with the unpatched build; whether its files
  differ is recorded. A solute-free water.top crashes Q main and Q dev.)
  thrombin_lincs          solvated thrombin from qdyn/thrombin_seed/final.re,
                          new velocities, constrain_hydrogens on, LINCS SETTLE,
                          40 steps of 0.5 fs

Writes reference/system/constraints/<case>/... and cases.json.

Usage: python3 scripts/reference/constraint_cases.py /absolute/path/to/Q
"""
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/reference"))
import q_revision  # noqa: E402
import qdyn_reference as qr  # noqa: E402

OUT = ROOT / "reference/system/constraints"
FIXTURES = ROOT / "reference/system"
SOURCES = ["sizes", "misc", "nrgy", "mpiglob", "prmfile", "index", "topo", "mask", "trj", "qatom",
           "lincs", "settle", "md", "qdyn"]
ECHO = ("Constrain ", "Constraint algorithms", "Constraints by solver")

NA_BASE = """[MD]
steps                     {steps}
stepsize                  {stepsize}
temperature               300.0
bath_coupling             100.0
{seed}{constraints}lrf                       off

[cut-offs]
solute_solvent            99.0
solute_solute             99.0
solvent_solvent           99.0
q_atom                    99.0
lrf                       99.0

[sphere]
shell_force               10.0
shell_radius              20

[solvent]
radial_force              60.0
polarisation              on
polarisation_force        20.0
charge_correction         off

[intervals]
output                    1
non_bond                  1
energy                    5
trajectory                10

[files]
topology                  system.top
{restart}final                     final.re
trajectory                run.dcd
energy                    run.en
{fep}"""

SEED = "random_seed               112\ninitial_temperature       300.0\n"
LAMBDAS = {"l0": (1.0, 0.0), "l5": (0.5, 0.5), "l10": (0.0, 1.0)}


def keys(**kv):
    return "".join(f"{k:<26}{v}\n" for k, v in kv.items())


NA_CASES = {
    "shake_strict": keys(shake_solvent="on", shake_hydrogens="off", shake_solute="on"),
    "settle_shake": keys(constrain_solvent="on", constrain_solute="on",
                         constraint_algorithm="SHAKE SETTLE"),
    "default_h": keys(constrain_hydrogens="on"),
    "lincs_solute": keys(constrain_solute="on", constraint_algorithm="LINCS SETTLE"),
    "lincs_water": keys(constrain_hydrogens="on", constraint_algorithm="lincs lincs"),
}
WINDOWED = ("shake_strict", "settle_shake", "default_h")
# LINCS cases use only the C1-C2 FEP constraint: Q dev's LINCS fails on the
# synthetic H7-H10 one (kept as the failure case default_h_hh).
LINCS_CASES = ("default_h", "lincs_solute", "lincs_water")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build(q, directory, revert):
    """Serial qdyn from `git archive` of DEV_REVISION (1ba96fe8 reverted in
    md.f90 when `revert`)."""
    if directory.exists():
        shutil.rmtree(directory)
    directory.mkdir(parents=True)
    archive = subprocess.run(["git", "-C", str(q), "archive", q_revision.DEV_REVISION, "src/q6"],
                             check=True, capture_output=True).stdout
    subprocess.run(["tar", "-x", "-C", str(directory)], input=archive, check=True)
    patch = None
    if revert:
        patch = subprocess.run(["git", "-C", str(q), "diff", f"{q_revision.DEV_REVERTED}^",
                                q_revision.DEV_REVERTED, "--", "src/q6/md.f90"],
                               check=True, capture_output=True).stdout
        subprocess.run(["patch", "-R", "-p1"], input=patch, cwd=directory, check=True,
                       capture_output=True)
    compiler = shutil.which(os.environ.get("FC", "gfortran"))
    src = directory / "src/q6"
    for name in SOURCES:
        subprocess.run([compiler, *qr.FLAGS, "-c", f"{name}.f90"], cwd=src, check=True,
                       capture_output=True)
    link = []
    if platform.system() == "Darwin":
        sdk = subprocess.check_output(["xcrun", "--show-sdk-path"], text=True).strip()
        link = ["-isysroot", sdk, "-L" + str(Path(sdk) / "usr/lib")]
    subprocess.run([compiler, *qr.FLAGS, *[f"{n}.o" for n in SOURCES], *link, "-o", "qdyn"],
                   cwd=src, check=True, capture_output=True)
    return src / "qdyn", {
        "revision": q_revision.DEV_REVISION,
        "reverted": q_revision.DEV_REVERTED if revert else None,
        "revert_sha256": hashlib.sha256(patch).hexdigest() if patch else None,
        "compiler": subprocess.check_output([compiler, "--version"], text=True).splitlines()[0],
        "flags": qr.FLAGS, "platform": platform.platform()}


def run_q(executable, directory, fail=False):
    """Q's echo lines; with `fail`, Q must stop abnormally and the reason
    (`Terminating due to ...`) is appended."""
    log = subprocess.run([str(executable), "run.inp"], cwd=directory, text=True,
                         capture_output=True, timeout=7200)
    (directory / "qdyn.log").write_text(log.stdout)
    echo = [line.rstrip() for line in log.stdout.splitlines() if line.startswith(ECHO)]
    if fail:
        reason = [line.rstrip() for line in log.stdout.splitlines()
                  if line.startswith("Terminating due to")]
        if not log.returncode or len(reason) != 1:
            raise RuntimeError(f"qdyn did not fail as expected in {directory}")
        return echo + reason
    if log.returncode or "terminated normally" not in log.stdout:
        raise RuntimeError(f"qdyn failed in {directory}:\n{log.stdout[-3000:]}{log.stderr}")
    return echo


def prepare(name, inp, files):
    directory = ROOT / "build/constraint-runs" / name
    if directory.exists():
        shutil.rmtree(directory)
    directory.mkdir(parents=True)
    for target, source in files.items():
        if isinstance(source, bytes):
            (directory / target).write_bytes(source)
        else:
            shutil.copyfile(source, directory / target)
    (directory / "run.inp").write_text(inp)
    return directory


def na_input(constraints, lambdas, restart=False):
    text = NA_BASE.format(steps=60, stepsize=0.5, seed="" if restart else SEED,
                          constraints=constraints,
                          restart="restart                   restart.re\n" if restart else "",
                          fep="fep                       system.fep\n")
    return text + "\n[lambdas]\n" + " ".join(f"{v:.3f}" for v in lambdas) + "\n"


def keep(name, directory, record, echo, extra=None):
    target = OUT / name
    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True)
    files = {}
    for f in ["run.inp", "run.en", "run.dcd", "final.re", "system.top", "system.fep", "restart.re"]:
        if (directory / f).exists():
            shutil.copyfile(directory / f, target / f)
            files[f] = sha(target / f)
    record["cases"][name] = {"echo": echo, "files": files, **(extra or {})}


def main():
    q = Path(sys.argv[1]).resolve()
    dev, dev_info = build(q, ROOT / "build/qdyn-dev", revert=True)
    dev0, dev0_info = build(q, ROOT / "build/qdyn-dev0", revert=False)
    main_exe, main_info = qr.build(q)
    record = {"q_dev": dev_info, "q_dev_unpatched": dev0_info,
              "q_main": {"revision": qr.REVISION, **main_info}, "cases": {}}
    na_top = FIXTURES / "sphere/na_water_shake_constraints.top"
    na_fep = FIXTURES / "sphere/na_water_shake_constraints.fep"
    na_files = {"system.top": na_top, "system.fep": na_fep}
    text = na_fep.read_text()
    one = text.replace("7 10 4.30 4.40\n", "")
    if one == text:
        raise RuntimeError("H7-H10 constraint not found in the FEP fixture")
    lincs_files = {"system.top": na_top, "system.fep": one.encode()}

    for case, constraints in NA_CASES.items():
        windows = LAMBDAS if case in WINDOWED else {"l5": LAMBDAS["l5"]}
        for tag, lambdas in windows.items():
            name = f"{case}_{tag}" if case in WINDOWED else case
            files = lincs_files if case in LINCS_CASES else na_files
            directory = prepare(name, na_input(constraints, lambdas), files)
            echo = run_q(dev, directory)
            extra = {}
            if case == "shake_strict":
                # The same input with Q main: do the two revisions differ?
                mdir = prepare(name + "_main", na_input(constraints, lambdas), na_files)
                run_q(main_exe, mdir)
                extra["q_main_identical"] = {
                    f: sha(mdir / f) == sha(directory / f) for f in ["run.en", "run.dcd", "final.re"]}
            keep(name, directory, record, echo, extra)
            print(name, echo[-1] if echo else "", extra)

    # Q dev's LINCS fails on the H7-H10 FEP constraint (initial velocity
    # projection): the reason is recorded, there are no outputs to compare.
    directory = prepare("default_h_hh", na_input(NA_CASES["default_h"], LAMBDAS["l0"]), na_files)
    keep("default_h_hh", directory, record, run_q(dev, directory, fail=True))
    for f in ["run.en", "run.dcd", "final.re"]:
        (OUT / "default_h_hh" / f).unlink(missing_ok=True)
        record["cases"]["default_h_hh"]["files"].pop(f, None)

    # Restart without new velocities: initial LINCS projection of restart x.
    restart = OUT / "lincs_water/final.re"
    directory = prepare("lincs_water_restart",
                        na_input(NA_CASES["lincs_water"], LAMBDAS["l5"], restart=True),
                        dict(lincs_files, **{"restart.re": restart}))
    keep("lincs_water_restart", directory, record, run_q(dev, directory),
         {"restart_from": "lincs_water"})

    # The unpatched build on a SETTLE case: Q main and Q dev both crash on a
    # solute-free topology (water.top, SIGSEGV at the step-5 pair list), so
    # no system without torsions is available; record whether 1ba96fe8
    # changes this one.
    directory = prepare("settle_shake_l5_unpatched", na_input(NA_CASES["settle_shake"], LAMBDAS["l5"]),
                        na_files)
    run_q(dev0, directory)
    record["cases"]["settle_shake_l5"]["unpatched_identical"] = {
        f: sha(directory / f) == record["cases"]["settle_shake_l5"]["files"][f]
        for f in ["run.en", "run.dcd", "final.re"]}
    print("unpatched", record["cases"]["settle_shake_l5"]["unpatched_identical"])

    # Solvated thrombin: thousands of LINCS constraints plus SETTLE.
    text = (FIXTURES / "qdyn/thrombin_restart/run.inp").read_text()
    head, tail = text.split("lrf                       off\n", 1)
    head = head.split("shake_solvent")[0].replace("steps                     30",
                                                  "steps                     40")
    head = head.replace("stepsize                  0.1", "stepsize                  0.5")
    inp = head + SEED + keys(constrain_hydrogens="on", constraint_algorithm="LINCS SETTLE") \
        + "lrf                       off\n" + tail.replace("energy                    10",
                                                            "energy                    5")
    directory = prepare("thrombin_lincs", inp, {
        "system.top": FIXTURES / "solvated/thrombin.top",
        "system.fep": FIXTURES / "solvated/thrombin_mid.fep",
        "restart.re": FIXTURES / "qdyn/thrombin_seed/final.re"})
    echo = run_q(dev, directory)
    keep("thrombin_lincs", directory, record, echo, {"restart_from": "qdyn/thrombin_seed"})
    print("thrombin_lincs", echo[-1] if echo else "")

    (OUT / "cases.json").write_text(json.dumps(record, indent=1) + "\n")


if __name__ == "__main__":
    main()
