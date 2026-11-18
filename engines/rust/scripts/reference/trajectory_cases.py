"""Fixture cases for qdyn's trajectory output (T7.3b; not Q fixtures).

Each case runs the reference qdyn from the topology coordinates and the input
seed with a trajectory interval and `[trajectory_atoms]` rows, and keeps the
DCD file Q writes:

  na_benzene_all     Na+benzene in vacuum, no mask rows (Q stores 'all');
      50 steps every 7, so no final frame after the loop
  benzene_masks      benzene in vacuum, 40 steps every 10 (final frame
      written after the loop); rows exercise SYBYL (benzene's SYBYL names are blank,
      so `sybyl 1` matches none and `not sybyl 1` all), NOT, HEAVY, a single
      atom and an invalid row (8 of 12 atoms)
  thrombin_masks     solvated thrombin (FEP at lambda 0.5, restraints), 10
      steps of 0.1 fs every 5; rows exercise EXCLUDED, RESTRAINED, SOLUTE and
      residue ranges

Writes reference/system/trajectory/<case>.json (input, Q revision) and
<case>.dcd.

Usage: python3 scripts/reference/trajectory_cases.py /absolute/path/to/Q
"""
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/reference"))
import qdyn_reference as qr  # noqa: E402

OUT = ROOT / "reference/system/trajectory"

CASES = {
    "na_benzene_all": {"base": "na_benzene_geometric", "run": dict(qr.RUN, steps=50), "interval": 7,
                       "rows": []},
    "benzene_masks": {"base": "benzene_geometric", "run": dict(qr.RUN, steps=40), "interval": 10,
                      "rows": ["sybyl 1 1 3", "SYBYL x", "heavy 5 8", "bogus 4", "11",
                               "not sybyl 1 2 4", "not heavy 8 9"]},
    "thrombin_masks": {"base": "thrombin", "run": dict(qr.THROMBIN_RUN, steps=10), "interval": 5,
                       "rows": ["restrained 1 400", "not excluded heavy 401 900", "residue 3 5",
                                "not solute 4900 4930", "excluded not heavy 1 20000"]},
}


def run(executable, q, name, spec):
    original = qr.MD_INPUT
    rows = "".join(f"{r}\n" for r in spec["rows"])
    section = f"\n[trajectory_atoms]\n{rows}" if rows else ""
    qr.MD_INPUT = original.replace(
        "trajectory                0\n", f"trajectory                {spec['interval']}\n{section}"
    ).replace("final                     final.re\n",
              "final                     final.re\ntrajectory                run.dcd\n")
    assert qr.MD_INPUT != original
    try:
        if spec["base"] == "thrombin":
            fep = (qr.BUILD / "test/data/inputs" / qr.THROMBIN_FEP).read_text()
            text, inp, _ = qr.run_case(executable, q, f"trj_{name}", qr.THROMBIN, spec["run"], fep,
                                       qr.THROMBIN_LAMBDAS, dump=False)
        else:
            text, inp, _ = qr.run_case(executable, q, f"trj_{name}", qr.CASES[spec["base"]], spec["run"],
                                       dump=False)
    finally:
        qr.MD_INPUT = original
    return text, inp


def main():
    q = Path(sys.argv[1]).resolve()
    executable, _ = qr.build(q)
    OUT.mkdir(parents=True, exist_ok=True)
    for name, spec in CASES.items():
        text, inp = run(executable, q, name, spec)
        directory = qr.BUILD / "runs" / f"trj_{name}"
        shutil.copyfile(directory / "run.dcd", OUT / f"{name}.dcd")
        record = {"case": name, "q_revision": qr.REVISION, "synthetic": True, "base": spec["base"],
                  "topology_sha256": qr.sha(text.encode()), "input": inp,
                  "dcd_sha256": qr.sha(OUT / f"{name}.dcd")}
        (OUT / f"{name}.json").write_text(json.dumps(record, indent=1) + "\n")
        log = (directory / "qdyn.log").read_text()
        count = [line for line in log.splitlines() if "will be written to the trajectory" in line]
        print(f"{name}: {(OUT / f'{name}.dcd').stat().st_size} bytes; {count}")


if __name__ == "__main__":
    main()
