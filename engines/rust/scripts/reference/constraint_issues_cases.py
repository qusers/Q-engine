"""Q fixtures and evidence for the constraint issues (docs/constraints-issues.md).

Issue #9 (SETTLE reference):

  crash/<program>_<case>  single-variable runs that isolate why Q stops on the
                          solute-free water.top (return code and last lines
                          recorded, no outputs kept): water.top or the Na+
                          sphere, with or without an energy file, with or
                          without an FEP file; for Q dev (unpatched pin) and
                          Q main (reference build).
  water_settle            water.top (Q test data, 1141 HOH, no solute),
                          constrain_solvent on (Q dev default: SETTLE), 60
                          steps of 0.5 fs, trajectory every 10, no energy
                          file; run.dcd and final.re from the UNPATCHED Q dev
                          build, and whether the patched build is identical.

Binaries: build/qdyn-dev0 (Q dev pin), build/qdyn-dev (1ba96fe8 reverted),
built from `git archive` by constraint_cases.build; build/qdyn (Q main,
existing pipeline). Writes reference/system/constraints-issues/<case>/ and
cases.json.

Usage: python3 scripts/reference/constraint_issues_cases.py /absolute/path/to/Q
"""
import json
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/reference"))
import constraint_cases as cc  # noqa: E402
import q_revision  # noqa: E402
import qdyn_reference as qr  # noqa: E402

OUT = ROOT / "reference/system/constraints-issues"
RUNS = ROOT / "build/issues-runs"
FIXTURES = ROOT / "reference/system"

WATER_BASE = cc.NA_BASE.replace("{fep}", "")


def water_input(energy):
    text = WATER_BASE.format(steps=60, stepsize=0.5, seed=cc.SEED,
                             constraints=cc.keys(constrain_solvent="on"), restart="")
    if not energy:
        text = text.replace("energy                    5\n", "").replace(
            "energy                    run.en\n", "")
    return text


def prepare(name, inp, files):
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
    return directory


def attempt(executable, directory):
    log = subprocess.run([str(executable), "run.inp"], cwd=directory, text=True,
                         capture_output=True, timeout=3600)
    (directory / "qdyn.log").write_text(log.stdout + log.stderr)
    ok = log.returncode == 0 and "terminated normally" in log.stdout
    steps = [line for line in log.stdout.splitlines() if "Energy summary at step" in line]
    return {"returncode": log.returncode, "terminated_normally": ok,
            "last_energy_summary": steps[-1].strip("= ").strip() if steps else None}


def main():
    q = Path(sys.argv[1]).resolve()
    dev, dev_info = cc.build(q, ROOT / "build/qdyn-dev", revert=True)
    dev0, dev0_info = cc.build(q, ROOT / "build/qdyn-dev0", revert=False)
    main_exe, main_info = qr.build(q)
    water = subprocess.run(["git", "-C", str(q), "show",
                            f"{q_revision.DEV_REVISION}:test/data/topology/water.top"],
                           check=True, capture_output=True).stdout
    na_top = FIXTURES / "sphere/na_water_shake_constraints.top"
    na_fep = FIXTURES / "sphere/na_water_shake_constraints.fep"
    record = {"q_dev": dev_info, "q_dev_unpatched": dev0_info,
              "q_main": {"revision": qr.REVISION, **main_info},
              "water_top": {"source": f"{q_revision.DEV_REVISION}:test/data/topology/water.top",
                            "sha256": cc.hashlib.sha256(water).hexdigest()},
              "crash": {}, "cases": {}}

    # Issue #9: what makes Q stop on water.top? One variable at a time.
    na_base = cc.NA_BASE.format(steps=60, stepsize=0.5, seed=cc.SEED,
                                constraints=cc.keys(shake_solvent="on"), restart="", fep="{fep}")
    variants = {
        "water_energy_nofep": (water_input(True), {"system.top": water}),
        "water_noenergy_nofep": (water_input(False), {"system.top": water}),
        "na_energy_nofep": (na_base.format(fep=""), {"system.top": na_top}),
        "na_energy_fep": (na_base.format(fep="fep                       system.fep\n")
                          + "\n[lambdas]\n1.000 0.000\n",
                          {"system.top": na_top, "system.fep": na_fep}),
    }
    for program, exe in (("dev", dev0), ("main", main_exe)):
        for case, (inp, files) in variants.items():
            if program == "main":
                inp = inp.replace("constrain_solvent         on", "shake_solvent             on")
            directory = prepare(f"crash_{program}_{case}", inp, files)
            record["crash"][f"{program}_{case}"] = attempt(exe, directory)
            print(program, case, record["crash"][f"{program}_{case}"])

    # Water-only SETTLE against the unpatched Q dev build.
    inp = water_input(False)
    directory = prepare("water_settle", inp, {"system.top": water})
    echo = cc.run_q(dev0, directory)
    patched = prepare("water_settle_patched", inp, {"system.top": water})
    cc.run_q(dev, patched)
    target = OUT / "water_settle"
    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True)
    files = {}
    for f in ["run.inp", "run.dcd", "final.re", "system.top"]:
        shutil.copyfile(directory / f, target / f)
        files[f] = cc.sha(target / f)
    record["cases"]["water_settle"] = {
        "build": "q_dev_unpatched", "echo": echo, "files": files,
        "patched_identical": {f: cc.sha(patched / f) == files[f] for f in ["run.dcd", "final.re"]}}
    print("water_settle", echo, record["cases"]["water_settle"]["patched_identical"])

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "cases.json").write_text(json.dumps(record, indent=1) + "\n")


if __name__ == "__main__":
    main()
