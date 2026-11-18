"""Fixture cases for the qdyn driver (T7.7; not Q fixtures).

Q runs each case from its own input files, as a user would, with energy and
trajectory output; Q's run.inp, run.en, run.dcd and final.re are kept:

  vacuum_seed       benzene (arithmetic) FEP at lambda (0.5, 0.5) from the
      topology coordinates and seed 112, 2,500 steps of 1 fs (backup
      restarts at steps 0, 1000 and 2000, overwritten by the final one)
  vacuum_restart    500 steps from vacuum_seed's final.re, no new velocities
  thrombin_seed     solvated thrombin (lambda 0.5, restraints), 100 steps of
      0.1 fs; the final pot_energy (step 100) updates the polarisation
      theta_corr written to final.re
  thrombin_restart  30 steps from thrombin_seed's final.re (theta_corr loaded)

Writes reference/system/qdyn/<case>/{run.inp,run.en,run.dcd,final.re} and
reference/system/qdyn/cases.json.

Usage: python3 scripts/reference/qdyn_cases.py /absolute/path/to/Q
"""
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/reference"))
import qdyn_reference as qr  # noqa: E402

OUT = ROOT / "reference/system/qdyn"
VACUUM = dict(qr.RUN_WINDOWS, steps=2500)
THROMBIN = dict(qr.THROMBIN_RUN, steps=100, energy=10)

CASES = {
    "vacuum_seed": {"system": "vacuum", "run": VACUUM, "interval": 250},
    "vacuum_restart": {"system": "vacuum", "run": dict(VACUUM, steps=500), "interval": 100,
                       "restart": "vacuum_seed"},
    "thrombin_seed": {"system": "thrombin", "run": THROMBIN, "interval": 50},
    "thrombin_restart": {"system": "thrombin", "run": dict(THROMBIN, steps=30), "interval": 10,
                         "restart": "thrombin_seed"},
}


def run(executable, q, name, spec):
    original = qr.MD_INPUT
    qr.MD_INPUT = original.replace(
        "trajectory                0\n", f"trajectory                {spec['interval']}\n"
    ).replace("final                     final.re\n",
              "final                     final.re\ntrajectory                run.dcd\n")
    run_spec = dict(spec["run"])
    if "restart" in spec:
        run_spec["restart"] = OUT / spec["restart"] / "final.re"
    try:
        if spec["system"] == "thrombin":
            fep = (qr.BUILD / "test/data/inputs" / qr.THROMBIN_FEP).read_text()
            text, inp, _ = qr.run_case(executable, q, f"qdyn_{name}", qr.THROMBIN, run_spec, fep,
                                       qr.THROMBIN_LAMBDAS, dump=False)
            expected = qr.REFERENCE / "solvated/thrombin.top"
        else:
            fs = qr.FEP_CASES["benzene_fep_arithmetic_synthetic"]
            fep = qr.fep_for(fs, qr.CASES[fs["base"]])
            text, inp, _ = qr.run_case(executable, q, f"qdyn_{name}", qr.CASES[fs["base"]], run_spec, fep,
                                       (0.5, 0.5), dump=False)
            expected = qr.REFERENCE / "benzene_arithmetic_synthetic.top"
            if fep != (qr.REFERENCE / "fep/benzene_fep_arithmetic_synthetic.fep").read_text():
                raise RuntimeError("FEP text differs from the frozen fixture")
    finally:
        qr.MD_INPUT = original
    if text != expected.read_text():
        raise RuntimeError(f"{name}: topology differs from the frozen fixture {expected.name}")
    return qr.BUILD / "runs" / f"qdyn_{name}"


def main():
    q = Path(sys.argv[1]).resolve()
    executable, _ = qr.build(q)
    record = {"q_revision": qr.REVISION, "cases": {}}
    for name, spec in CASES.items():
        directory = run(executable, q, name, spec)
        target = OUT / name
        target.mkdir(parents=True, exist_ok=True)
        for f in ["run.inp", "run.en", "run.dcd", "final.re"]:
            shutil.copyfile(directory / f, target / f)
        record["cases"][name] = {k: v for k, v in spec.items() if k != "run"} | {
            "run": {k: str(v) if isinstance(v, Path) else v for k, v in spec["run"].items()}}
        print(f"{name}: " + ", ".join(f"{f} {(target / f).stat().st_size}" for f in
                                      ["run.en", "run.dcd", "final.re"]))
    (OUT / "cases.json").write_text(json.dumps(record, indent=1) + "\n")


if __name__ == "__main__":
    main()
