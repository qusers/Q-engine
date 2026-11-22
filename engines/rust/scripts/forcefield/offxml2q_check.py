"""Check `rustfep offxml2q` (EXPERIMENTAL, internal) and compare QligFEP's
openff2Q.py on the 40 Sage fixture ligands (criterion F8,
docs/forcefield-import.md).

For each `reference/system/ff_openmm/sage_*.sdf` (charges in the SDF):

1. `rustfep offxml2q` -> LIG.lib/.prm/.pdb -> Q's qprep -> q.top
2. `rustfep prep --ligand` -> ours.top (validated against OpenMM, F4)
3. `compare_topologies q.top ours.top --harmonise --round-like-qprep`:
   must be identical (the export is exact up to qprep's own rounding),
   and the unrounded differences are reported.
4. QligFEP's OpenFF2Q (from a Q checkout, charges taken from the SDF
   instead of NAGL/AM1-BCC so only parameters differ) -> qprep -> q2.top,
   compared with ours.top for the non-Coulomb components.

    PYTHONPATH=<Q checkout>/src ~/micromamba/envs/qligfep_new/bin/python \
        scripts/forcefield/offxml2q_check.py <qprep> <out dir>
"""

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUSTFEP = ROOT / "target/release/rustfep"
COMPARE = ROOT / "target/release/examples/compare_topologies"
FIX = ROOT / "reference/system/ff_openmm"


def run(cmd, cwd):
    return subprocess.run([str(c) for c in cmd], cwd=cwd, text=True, capture_output=True)


def energies(out):
    res = {}
    for line in out.splitlines():
        m = re.match(r"(\w+)\s+(-?[\d.]+|inf|NaN)\s+(-?[\d.]+|inf|NaN)\s+diff\s+(-?[\d.]+|NaN)", line)
        if m:
            res[m.group(1)] = float(m.group(4))
    return res


def qprep(qprep_bin, d, lib, prm, pdb, top):
    (d / "qprep.inp").write_text(
        f"rl {lib}\nrprm {prm}\nrp {pdb}\nboundary 1 0 0 0 999\nmaketop q\nwritetop {top}\nq\n")
    return run([qprep_bin, "qprep.inp"], d)


def openff2q(sdf, d, ff):
    """QligFEP's converter with the SDF's charges (no NAGL/AM1-BCC)."""
    import numpy as np
    from QligFEP.openff2Q import OpenFF2Q

    OpenFF2Q._assign_charge = lambda self, m: np.array([c.m for c in m.partial_charges])
    OpenFF2Q._set_nagl = lambda self, nagl=False, nagl_model=None: setattr(self, "nagl", None)
    local = d / "lig.sdf"
    shutil.copy(sdf, local)
    conv = OpenFF2Q(str(local), reindex_hydrogens=False, nagl=False, forcefield=ff)
    conv.process_ligands()
    conv.write_ligand_files()
    return d / "lig.lib", d / "lig.prm", d / "lig.pdb"


def main():
    qprep_bin, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    rows = {}
    for sdf in sorted(FIX.glob("sage_*.sdf")):
        name = sdf.stem
        ff = "openff-2.2.1.offxml" if "2.2.1" in name else "openff-2.3.0.offxml"
        d = out / name
        d.mkdir(exist_ok=True)
        row = {}
        r = run([RUSTFEP, "offxml2q", "--ligand", sdf, "--offxml", ff.replace(".offxml", ""), "-o", "LIG"], d)
        if r.returncode:
            row["error"] = r.stderr
            rows[name] = row
            continue
        qprep(qprep_bin, d, "LIG.lib", "LIG.prm", "LIG.pdb", "q.top")
        run([RUSTFEP, "prep", "--ligand", sdf, "--offxml", ff.replace(".offxml", ""), "--sphere", "999", "-o", "ours.top"], d)
        exact = energies(run([COMPARE, "q.top", "ours.top", "--harmonise", "--round-like-qprep"], d).stdout)
        raw = energies(run([COMPARE, "q.top", "ours.top", "--harmonise"], d).stdout)
        row["rustfep_exact"] = exact
        row["rustfep_raw"] = raw
        row["rustfep_exact_jitter"] = energies(
            run([COMPARE, "q.top", "ours.top", "--harmonise", "--round-like-qprep", "--jitter", "0.15"], d).stdout)
        if not exact:
            row["error"] = "comparison failed: " + (d / "qprep.inp").read_text()
            rows[name] = row
            print(name, "comparison failed")
            continue
        try:
            lib, prm, pdb = openff2q(sdf, d, ff)
            res2 = qprep(qprep_bin, d, lib.name, prm.name, pdb.name, "q2.top")
            if (d / "q2.top").exists():
                row["openff2q"] = energies(run([COMPARE, "q2.top", "ours.top", "--harmonise"], d).stdout)
                row["openff2q_jitter"] = energies(
                    run([COMPARE, "q2.top", "ours.top", "--harmonise", "--jitter", "0.15"], d).stdout)
            else:
                row["openff2q_error"] = res2.stdout[-500:]
        except Exception as e:  # noqa: BLE001 - report and continue
            row["openff2q_error"] = repr(e)[:300]
        rows[name] = row
        o2 = row.get("openff2q_jitter", {})
        ej = row["rustfep_exact_jitter"]
        print(f"{name}: rustFEP exact max |d| {max(abs(v) for v in exact.values()):.4f} "
              f"(jittered {max(abs(v) for v in ej.values()):.4f}); "
              f"raw total {raw.get('total', float('nan')):+.4f}; openff2Q-ours jittered: "
              + " ".join(f"{k} {o2.get(k, float('nan')):+.3f}" for k in ("bond", "angle", "torsion", "improper", "vdw")))
    (out / "summary.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
