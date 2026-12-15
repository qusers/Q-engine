"""Fixture cases for Q pair extras (T3.3): per-state exclusions, soft pairs,
el_scale and library charges (not Q fixtures).

Built on bendFEP's synthetic FEP texts (qdyn_reference.fep_text and
na_fep_text) with extra sections:

  benzene_extras_{geometric,arithmetic}   all-Q benzene; [soft_pairs] 1-10
      and 7-10 (exponential repulsion), [el_scale] 2-11 and 7-12 (a 1-4
      pair), [excluded_pairs] 1-4 (state 1 only) and 7-10 (state 2 only)
  benzene_libcharges_{geometric,arithmetic}   qq_use_library_charges on
  na_exclusions_geometric   Na+ the only Q atom; [excluded_pairs] Na-C1 and
      C1-C4 (two ordinary atoms) in all states, which Q adds to the
      ordinary exclusion lists

Each runs the reference qdyn at qdyn_reference.LAMBDAS (RUN_FEP) and writes
reference/system/qpairs/<case>.fep and <case>_<label>.json.

Usage: python3 scripts/reference/qpair_cases.py /absolute/path/to/Q
"""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/reference"))
import qdyn_reference as qr  # noqa: E402

OUT = ROOT / "reference/system/qpairs"

EXTRAS = """
[soft_pairs]
1 10
7 10

[el_scale]
2 11 0.5 0.25
7 12 1.0 0.0

[excluded_pairs]
1 4 1 0
7 10 0 1
"""


def cases():
    out = []
    for kind in ["geometric", "arithmetic"]:
        base = "benzene_geometric" if kind == "geometric" else "benzene_arithmetic_synthetic"
        fep = qr.fep_text(kind)
        out.append((f"benzene_extras_{kind}", base, fep + EXTRAS))
        out.append((f"benzene_libcharges_{kind}", base,
                    fep.replace("states 2", "states 2\nqq_use_library_charges on")))
    na = qr.na_fep_text("geometric") + "\n[excluded_pairs]\n1 13 1 1\n1 4 1 1\n"
    out.append(("na_exclusions_geometric", "na_benzene_geometric", na))
    return out


def main():
    q = Path(sys.argv[1]).resolve()
    executable, _ = qr.build(q)
    OUT.mkdir(parents=True, exist_ok=True)
    for name, base, fep in cases():
        assert "states 2" in fep
        (OUT / f"{name}.fep").write_text(fep)
        for label, lambdas in qr.LAMBDAS.items():
            text, inp, dump = qr.run_case(executable, q, f"{name}_{label}", qr.CASES[base], qr.RUN_FEP, fep, lambdas)
            for frame in dump["frames"][1:]:
                for key in ["dnb", "dbond", "dangle", "dtorsion", "dimproper", "dqq", "dqp"]:
                    del frame[key]
            record = {"case": f"{name}_{label}", "q_revision": qr.REVISION, "synthetic": True, "base": base,
                      "input": inp, "run": qr.RUN_FEP, "lambdas": lambdas, **dump}
            (OUT / f"{name}_{label}.json").write_text(json.dumps(record, indent=1) + "\n")
            print(f"{name}_{label}: {len(dump['frames'])} frames")


if __name__ == "__main__":
    main()
