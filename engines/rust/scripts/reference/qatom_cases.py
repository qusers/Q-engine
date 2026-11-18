"""Fixture cases for Q-atom options (T7.1; not Q fixtures). System as
solvent_cases.py: Na+ and benzene in a water sphere (Na-benzene-water.top,
geometric, SPC; switching atoms on in the topology), lambda (0.5, 0.5),
0.5 fs, no SHAKE, from the topology coordinates and seed 112, 40 steps,
dumps every 5.

  na_water_rcq       q_atom 3.0 (< exclusion radius: Q lists rebuilt with
      the others), non_bond 5, nbqplist, Na+ FEP with Q-atom types; the
      solute centre is moved onto the benzene atom farthest from the
      switching atom, so the benzene group's switching atom lies outside
      the cut-off while other atoms lie inside
  na_water_rcq_lis2  as above with the topology's switching atoms off
      (nbqplis2, nbpplis2, nbpwlis2), and an FEP file with charges only
      (no [change_atoms]: qvdw_flag off, library LJ for the Q atom)
  na_water_polar     99 A cut-offs, type-2 (polar) LJ pairs between the
      Na+, benzene carbon and water oxygen types

Writes reference/system/qatom/<case>.{json,f64,top,fep} (frames: x, v, d,
dpw, dww per dumped frame) and <case>_driver.{inp,en}.

Usage: python3 scripts/reference/qatom_cases.py /absolute/path/to/Q
"""
import json
from pathlib import Path
import shutil
import struct
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/reference"))
import qdyn_reference as qr  # noqa: E402

OUT = ROOT / "reference/system/qatom"
BASE_TOP = "Na-benzene-water.top"
LAMBDAS = (0.5, 0.5)
RUN = {"steps": 41, "stepsize": 0.5, "temperature": 300.0, "tau": 100.0, "seed": 112}
STRIDE = 5
DRIVER = 50
RCQ = 3.0


def switch_off(text):
    lines = text.splitlines()
    k = next(i for i, line in enumerate(lines) if "switch atoms flag" in line)
    words = lines[k].split("=")[0].split()
    assert words[2] == "1", lines[k]
    lines[k] = lines[k].replace(f"{words[0]}       {words[1]}       1 =", f"{words[0]}       {words[1]}       0 =", 1)
    assert lines[k].split("=")[0].split()[2] == "0", lines[k]
    return "\n".join(lines) + "\n"


def polar(text, pairs):
    lines = text.splitlines()
    k = next(i for i, line in enumerate(lines) if "No. of type-2 vdW interactions" in line)
    assert lines[k].split()[0] == "0"
    lines[k] = lines[k].replace("       0 = No. of type-2", f"{len(pairs):8d} = No. of type-2", 1)
    return "\n".join(lines[:k + 1] + [f"{a:6d}{b:6d}" for a, b in pairs] + lines[k + 1:]) + "\n"


def recentre(text, top):
    """Move the solute centre onto the benzene atom farthest from the
    switching atom (atom 1), so a small q_atom cut-off separates nbqplist
    (switching atom outside) from nbqplis2 (other atoms inside)."""
    import math
    c = top.coordinates
    far = max(range(12), key=lambda i: math.dist(c[i], c[0]))
    lines = text.splitlines()
    k = next(i for i, line in enumerate(lines) if "= Solute centre" in line)
    lines[k] = "".join(f"{v:8.3f}" for v in c[far]) + " = Solute centre"
    return "\n".join(lines) + "\n"


def charges_only_fep():
    return """! Synthetic (rustFEP T7.1): discharge Na+ with the topology's LJ
! (no [change_atoms], so qvdw_flag is off).
[FEP]
states 2

[atoms]
1 13

[change_charges]
1 1.0 0.0
"""


def main():
    q = Path(sys.argv[1]).resolve()
    executable, _ = qr.build(q)
    import q_topology
    OUT.mkdir(parents=True, exist_ok=True)
    src = qr.BUILD / "test/data/topology" / BASE_TOP
    base = src.read_text()
    top = q_topology.read(src)
    ns = top.nat_solute
    na, c, ow = top.iac[ns - 1], top.iac[0], top.iac[ns]
    cases = {
        "na_water_rcq": (recentre(base, top), qr.na_fep_text("geometric"), RCQ, 5),
        "na_water_rcq_lis2": (switch_off(recentre(base, top)), charges_only_fep(), RCQ, 5),
        "na_water_polar": (polar(base, [(na, c), (na, ow), (c, ow)]), qr.na_fep_text("geometric"), 99.0, 1),
    }
    original = qr.MD_INPUT
    for name, (text, fep, rcq, non_bond) in cases.items():
        (qr.BUILD / "test/data/topology" / f"{name}.top").write_text(text)
        case = {"topology": f"{name}.top", "variant": None}
        run = dict(RUN, non_bond=non_bond)
        qr.MD_INPUT = original.replace("q_atom                    99.0", f"q_atom                    {rcq}")
        try:
            used, inp, dump = qr.run_case(executable, q, name, case, run, fep, LAMBDAS,
                                          dump_env={"BENDFEP_DUMP_STRIDE": str(STRIDE)})
            _, dinp, _ = qr.run_case(executable, q, f"{name}_driver", case, dict(run, steps=DRIVER, energy=5),
                                     fep, LAMBDAS, dump=False)
        finally:
            qr.MD_INPUT = original
        assert used == text
        frames, values = [], []
        for f in dump["frames"]:
            frames.append({"step": f["step"], "energies": f["energies"], "eq": f["eq"],
                           "pair_counts": f["pair_counts"]})
            for key in ("x", "v", "d", "dpw", "dww"):
                arr = f[key]["gradient"] if isinstance(f[key], dict) else f[key]
                values += [v for row in arr for v in row]
        (OUT / f"{name}.top").write_text(text)
        (OUT / f"{name}.fep").write_text(fep)
        (OUT / f"{name}.f64").write_bytes(struct.pack(f"<{len(values)}d", *values))
        record = {"case": name, "q_revision": qr.REVISION, "synthetic": True, "topology": f"{name}.top",
                  "source_topology": f"test/data/topology/{BASE_TOP}", "topology_sha256": qr.sha(text.encode()),
                  "fep": f"{name}.fep", "input": inp, "run": run, "lambdas": LAMBDAS, "q_atom_cutoff": rcq,
                  "natom": dump["natom"], "nat_solute": dump["nat_solute"], "dump_stride": STRIDE,
                  "layout": "per frame: x, v, d, dpw, dww [natom][3]", "frames": frames}
        (OUT / f"{name}.json").write_text(json.dumps(record, indent=1) + "\n")
        (OUT / f"{name}_driver.inp").write_text(dinp)
        shutil.copyfile(qr.BUILD / "runs" / f"{name}_driver" / "run.en", OUT / f"{name}_driver.en")
        print(f"{name}: {len(frames)} frames; nbqp {[f['pair_counts']['nbqp'] for f in frames]}; "
              f"nbqw {[f['pair_counts']['nbqw'] for f in frames]}")


if __name__ == "__main__":
    main()
