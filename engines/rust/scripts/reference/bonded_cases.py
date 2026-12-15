"""Fixture cases for harmonic impropers and Urey–Bradley terms (T2.1b).

Q's bundled small topologies are all AMBER type (`FF_TYPE 2`, periodic
impropers). These synthetic variants of test/data/topology/benzene-vacuum.top
(not Q fixtures) select Q's other bonded code paths:

  benzene_gromos   FF_TYPE 1: harmonic impropers
  benzene_charmm   FF_TYPE 3: harmonic impropers plus Urey–Bradley terms
                   (parameters added to both angle types)
  benzene_morse    FEP case (T2.2): bendFEP's two-state bonded change on
                   all-Q benzene with Q bond type 2 made a Morse bond, run at
                   the three weight vectors of qdyn_reference.LAMBDAS
                   using the separate planar Q-atom build (#49)

The ordinary cases use qdyn_reference.RUN and write .top and .json
files to reference/system/bonded/. Morse uses qdyn_reference.RUN_FEP
and writes a .fep input and one .json record per weight vector.

Usage: python3 scripts/reference/bonded_cases.py /absolute/path/to/Q
"""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/reference"))
import qdyn_reference as qr  # noqa: E402

OUT = ROOT / "reference/system/bonded"
UREY = {1: "20.0 2.4", 2: "15.0 2.1"}


def variant(text, ff_type, urey):
    lines = text.split("\n")
    lines = [f"FF_TYPE    {ff_type}" if line.startswith("FF_TYPE") else line for line in lines]
    if urey:
        k = next(i for i, line in enumerate(lines) if "No. of angle codes" in line)
        count = int(lines[k].split()[0])
        for j in range(k + 1, k + 1 + count):
            # Fields: code, force constant, angle, Urey-Bradley force constant
            # and distance (zero in the base topology).
            fields = lines[j].split()
            lines[j] = " ".join(fields[:3] + UREY[int(fields[0])].split())
    return "\n".join(lines)


def main():
    q = Path(sys.argv[1]).resolve()
    executable, _ = qr.build(q)
    OUT.mkdir(parents=True, exist_ok=True)
    base = (qr.BUILD / "test/data/topology/benzene-vacuum.top").read_text()
    for name, ff_type, urey in [("benzene_gromos", 1, False), ("benzene_charmm", 3, True)]:
        top_name = f"rustfep_{name}.top"
        (qr.BUILD / "test/data/topology" / top_name).write_text(variant(base, ff_type, urey))
        case = {"topology": top_name, "variant": None}
        text, inp, dump = qr.run_case(executable, q, name, case, qr.RUN)
        (OUT / f"{name}.top").write_text(text)
        record = {"case": name, "q_revision": qr.REVISION, "synthetic": True,
                  "source_topology": "test/data/topology/benzene-vacuum.top", "ff_type": ff_type,
                  "urey_bradley": UREY if urey else None, "input": inp, "run": qr.RUN, **dump}
        (OUT / f"{name}.json").write_text(json.dumps(record, indent=1) + "\n")
        print(f"{name}: {len(dump['frames'])} frames")
    # Two-state Morse (type 2) and harmonic (type 1) Q bonds.
    executable, hashes = qr.planar_build(q)
    case = qr.CASES["benzene_geometric"]
    fep = qr.bonded_fep_text("geometric", base).replace("2 600.0 1.12", "2 90.0 1.9 1.12")
    assert "2 90.0 1.9 1.12" in fep
    (OUT / "benzene_morse.fep").write_text(fep)
    for label, lambdas in qr.LAMBDAS.items():
        text, inp, dump = qr.run_case(executable, q, f"benzene_morse_{label}", case, qr.RUN_FEP, fep, lambdas,
                                      build_dir=qr.PLANAR_BUILD)
        for frame in dump["frames"][1:]:
            for key in ["dnb", "dbond", "dangle", "dtorsion", "dimproper", "dqq", "dqp"]:
                del frame[key]
        record = {"case": f"benzene_morse_{label}", "q_revision": qr.REVISION, "synthetic": True,
                  **hashes, "base": "benzene_geometric", "input": inp, "run": qr.RUN_FEP, "lambdas": lambdas, **dump}
        (OUT / f"benzene_morse_{label}.json").write_text(json.dumps(record, indent=1) + "\n")
        print(f"benzene_morse_{label}: {len(dump['frames'])} frames")


if __name__ == "__main__":
    main()
