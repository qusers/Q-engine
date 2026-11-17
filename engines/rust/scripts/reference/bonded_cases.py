"""Fixture cases for harmonic impropers and Urey–Bradley terms (T2.1b).

Q's bundled small topologies are all AMBER type (`FF_TYPE 2`, periodic
impropers). These synthetic variants of test/data/topology/benzene-vacuum.top
(not Q fixtures) select Q's other bonded code paths:

  benzene_gromos   FF_TYPE 1: harmonic impropers
  benzene_charmm   FF_TYPE 3: harmonic impropers plus Urey–Bradley terms
                   (parameters added to both angle types)

Each runs the reference qdyn (bendFEP patch, built by qdyn_reference.py) for
qdyn_reference.RUN and writes reference/system/bonded/<case>.{top,json} in the
same form as the vacuum fixtures.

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


if __name__ == "__main__":
    main()
