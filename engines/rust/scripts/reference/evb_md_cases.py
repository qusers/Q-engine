"""Fixture cases for EVB in qdyn (T7.2; not Q fixtures): off-diagonal
elements and angle/torsion/improper couplings to Morse bonds.

Benzene in vacuum (Q test data benzene-vacuum.top, geometric) with a
two-state FEP derived from the T2.2 fixture bonded/benzene_morse.fep:
bond type 3 (Morse) is added and the C1-H7 and C2-H8 bonds become Morse in
both states (types 2 and 3), as Q requires for coupled bonds. Couplings:
angles 1 (2-1-7) and 2 (1-2-8) to bonds 1 and 2; torsions 1 (7-1-2-3) and
2 (7-1-2-8) to bonds 1 and 2; improper 1 (6-7-1-2) to bond 1 with third
field 1. Off-diagonals: states 1-2 with Q atoms 1-7 (A 50, mu 0.5) and 2-8
(A 20, mu 1.0). Runs at qdyn_reference.LAMBDAS (a, b, mid), RUN_FEP (100
steps of 0.5 fs) with energy output every 5 steps.

Writes reference/system/evb/benzene_evb.fep, benzene_evb_<label>.json
(Q's dump: frames with energies, per-state EQ, x, v, d), and
benzene_evb_<label>.inp / .en (the run's input and Q's energy file).

Only the T7.2 build applies qimproper-sign.patch after the dump patch
to correct the flag-1 Morse gradient (docs/q-bonded-gradients.md),
then applies the same planar patch as the T2.2 bonded cases (#49).

Usage: python3 scripts/reference/evb_md_cases.py /absolute/path/to/Q

The provenance of the Q patches under reference/q6/ is recorded in
reference/PROVENANCE.md.
"""
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/reference"))
import qdyn_reference as qr  # noqa: E402

OUT = ROOT / "reference/system/evb"
SOURCE = ROOT / "reference/system/bonded/benzene_morse.fep"


def evb_fep(text):
    def replace(old, new):
        nonlocal text
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    replace("! bendFEP synthetic perturbation (not a Q fixture): two-state bonded changes.",
            "! rustFEP synthetic EVB case (not a Q fixture): Morse bonds, couplings and\n"
            "! off-diagonals, derived from bonded/benzene_morse.fep (T7.2).")
    replace("2 90.0 1.9 1.12\n", "2 90.0 1.9 1.12\n3 100.0 2.1 1.10\n")
    replace("[change_bonds]\n1 7 1 2\n2 8 1 2\n", "[change_bonds]\n1 7 2 3\n2 8 3 2\n")
    text = text.rstrip("\n") + """

[angle_couplings]
1 1
2 2

[torsion_couplings]
1 1
2 2

[improper_couplings]
1 1 1

[off_diagonals]
1 2 1 7 50.0 0.5
1 2 2 8 20.0 1.0
"""
    return text


def main():
    q = Path(sys.argv[1]).resolve()
    directory = ROOT / "build/qdyn-evb-planar"
    patch = ROOT / "reference/q6/qimproper-sign.patch"
    executable, hashes = qr.planar_build(q, directory, sign_patch=patch)
    OUT.mkdir(parents=True, exist_ok=True)
    fep = evb_fep(SOURCE.read_text())
    (OUT / "benzene_evb.fep").write_text(fep)
    run = dict(qr.RUN_FEP, energy=5)
    for label, lambdas in qr.LAMBDAS.items():
        name = f"benzene_evb_{label}"
        text, inp, dump = qr.run_case(executable, q, name, qr.CASES["benzene_geometric"], run, fep, lambdas,
                                      build_dir=directory)
        frames = [{"step": f["step"], "energies": f["energies"], "eq": f["eq"], "x": f["x"], "v": f["v"],
                   "d": f["d"]} for f in dump["frames"]]
        record = {"case": name, "q_revision": qr.REVISION, "synthetic": True, "base": "benzene_geometric",
                  **hashes,
                  "topology_sha256": qr.sha(text.encode()), "fep": "benzene_evb.fep", "input": inp, "run": run,
                  "lambdas": lambdas, "natom": dump["natom"], "frames": frames}
        (OUT / f"{name}.json").write_text(json.dumps(record, indent=1) + "\n")
        (OUT / f"{name}.inp").write_text(inp)
        shutil.copyfile(directory / "runs" / name / "run.en", OUT / f"{name}.en")
        print(f"{name}: {len(frames)} frames, energy file {(OUT / f'{name}.en').stat().st_size} bytes")


if __name__ == "__main__":
    main()
