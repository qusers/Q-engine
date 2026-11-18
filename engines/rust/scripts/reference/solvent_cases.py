"""Fixture cases for the geometric-rule solvent kernels (T4.1b, T4.4; not
Q fixtures).

Na+ and benzene in a 20 A water sphere (Q test data Na-benzene-water.top,
geometric rule, SPC water), with bendFEP's synthetic Na+ FEP file
(qdyn_reference.na_fep_text("geometric")) at lambda (0.5, 0.5), sphere and
polarisation restraints, 0.5 fs, no SHAKE, from the topology coordinates and
seed 112. Q dumps every DUMP_STRIDE steps over STEPS steps:

  na_water_geometric         99 A cut-offs (SPC kernels)
  na_water_geometric_cut     10 A cut-offs, switching atoms as in the topology
  na_water_3atom             synthetic solvent_type 1 variant: the water
      hydrogen type gets nonzero LJ (sqrt A = 3.0, sqrt B = 0.3 in all three
      sets), so Q uses nonbond_3atomsolvent and nonbond_qw_3atom

and a short driver run per case (DRIVER steps, energy every 5) whose run.en
is kept.

Writes reference/system/solvent/<case>.json (input, frame metadata, Q's
energies, per-state EQ and pair counts), <case>.f64 (per dumped frame:
x, v, d, DPW, DWW, each natom*3 binary64, little endian), <case>.top (the
topology Q ran), na_water.fep, and <case>_driver.inp / <case>_driver.en.

Usage: python3 scripts/reference/solvent_cases.py /absolute/path/to/Q
"""
import json
from pathlib import Path
import shutil
import struct
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/reference"))
import qdyn_reference as qr  # noqa: E402

OUT = ROOT / "reference/system/solvent"
BASE_TOP = "Na-benzene-water.top"
STEPS = 40
DUMP_STRIDE = 10
DRIVER = 50
RUN = {"steps": STEPS + 1, "stepsize": 0.5, "temperature": 300.0, "tau": 100.0, "seed": 112}
LAMBDAS = (0.5, 0.5)
H_LJ = (3.0, 0.3)

CASES = {
    "na_water_geometric": {"variant": None, "run": {}},
    "na_water_geometric_cut": {"variant": None, "run": {"cutoff": 10.0}},
    "na_water_3atom": {"variant": "3atom", "run": {}},
}


def three_atom_variant(text):
    """solvent_type 1 and nonzero LJ on the water hydrogen type."""
    lines = text.splitlines()
    k = next(i for i, line in enumerate(lines) if "= solvent type" in line)
    assert lines[k].split()[0] == "0"
    lines[k] = lines[k].replace("0 = solvent type", "1 = solvent type", 1)
    path = qr.BUILD / "test/data/topology" / BASE_TOP
    import q_topology
    top = q_topology.read(path)
    h_type = top.iac[top.nat_solute + 1]
    for header, value in [("sqrt (Aii) normal:", H_LJ[0]), ("sqrt (Bii) normal:", H_LJ[1]),
                          ("sqrt (Aii) polar:", H_LJ[0]), ("sqrt (Bii) polar:", H_LJ[1]),
                          ("sqrt (Aii) 1-4:", H_LJ[0]), ("sqrt (Bii) 1-4:", H_LJ[1])]:
        start = next(i for i, line in enumerate(lines) if line.strip() == header)
        values, i = [], start + 1
        while len(values) < 114:
            values.extend(float(v) for v in lines[i].split())
            i += 1
        values[h_type - 1] = value
        lines = qr._replace_array(lines, header, values)
    return "\n".join(lines) + "\n"


def topology_case(name, spec):
    if spec["variant"] == "3atom":
        source = qr.BUILD / "test/data/topology" / BASE_TOP
        synthetic = f"{name}.top"
        (qr.BUILD / "test/data/topology" / synthetic).write_text(three_atom_variant(source.read_text()))
        return {"topology": synthetic, "variant": None}
    return {"topology": BASE_TOP, "variant": None}


def main():
    q = Path(sys.argv[1]).resolve()
    executable, _ = qr.build(q)
    OUT.mkdir(parents=True, exist_ok=True)
    fep = qr.na_fep_text("geometric")
    (OUT / "na_water.fep").write_text(fep)
    for name, spec in CASES.items():
        case = topology_case(name, spec)
        run = dict(RUN, **spec["run"])
        text, inp, dump = qr.run_case(executable, q, name, case, run, fep, LAMBDAS,
                                      dump_env={"BENDFEP_DUMP_STRIDE": str(DUMP_STRIDE)})
        (OUT / f"{name}.top").write_text(text)
        frames, values = [], []
        for f in dump["frames"]:
            frames.append({"step": f["step"], "energies": f["energies"], "eq": f["eq"],
                           "pair_counts": f["pair_counts"]})
            for key in ("x", "v", "d", "dpw", "dww"):
                arr = f[key]["gradient"] if isinstance(f[key], dict) else f[key]
                values += [c for row in arr for c in row]
            frames[-1]["dpw_energy"] = f["dpw"]["energy"]
            frames[-1]["dww_energy"] = f["dww"]["energy"]
        (OUT / f"{name}.f64").write_bytes(struct.pack(f"<{len(values)}d", *values))
        record = {"case": name, "q_revision": qr.REVISION, "synthetic": True,
                  "topology": f"{name}.top", "source_topology": f"test/data/topology/{BASE_TOP}",
                  "topology_sha256": qr.sha(text.encode()), "fep": "na_water.fep", "input": inp,
                  "run": run, "lambdas": LAMBDAS, "natom": dump["natom"], "nat_solute": dump["nat_solute"],
                  "dump_stride": DUMP_STRIDE, "layout": "per frame: x, v, d, dpw, dww [natom][3]",
                  "frames": frames}
        (OUT / f"{name}.json").write_text(json.dumps(record, indent=1) + "\n")
        print(f"{name}: {len(frames)} frames, steps {[f['step'] for f in frames]}")
        # Driver run: seed, energy file.
        drv = dict(run, steps=DRIVER, energy=5)
        _, dinp, _ = qr.run_case(executable, q, f"{name}_driver", case, drv, fep, LAMBDAS, dump=False)
        (OUT / f"{name}_driver.inp").write_text(dinp)
        shutil.copyfile(qr.BUILD / "runs" / f"{name}_driver" / "run.en", OUT / f"{name}_driver.en")


if __name__ == "__main__":
    main()
