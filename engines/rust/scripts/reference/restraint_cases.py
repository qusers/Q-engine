"""Fixture cases for input restraints and the Born correction (T6.2; not Q
fixtures). System as solvent_cases.py: Na+ and benzene in a water sphere
(Na-benzene-water.top, geometric, SPC), the synthetic Na+ FEP at lambda
(0.5, 0.5), 0.5 fs, no SHAKE, from the topology coordinates and seed 112.

  na_water_restraints  every restraint section (RESTRAINTS below): sequence
      restraints to topology positions, geometric centre and mass centre;
      atom restraints (state 0, 1 and 2) to targets offset from the topology
      coordinates; distance restraints by number and res:atom; angle
      restraints; wall restraints (Morse well inside, harmonic outside).
      40 steps, dumps every 10.
  na_water_born        charge_correction on (crgQtot 0.5 from the Na+
      charge 1 -> 0), water polarisation; 220 steps, dumps every 20, across
      the theta_corr updates at steps 100 and 200.

Each case also has a driver run from the seed (energy file kept; for
na_water_born also final.re with theta_corr).

Writes reference/system/restraints/<case>.json (input, frame metadata,
energies, EQ, shell state), <case>.f64 (per dumped frame: x, v, d,
each natom*3 binary64), <case>.top, na_water.fep, <case>_driver.inp,
<case>_driver.en (and na_water_born_driver.re).

The T6.2 build alone applies sequence-centre.patch to Q's p_restrain
after the dump patch (docs/sequence-centre.md). No other terms change.

Usage: python3 scripts/reference/restraint_cases.py /absolute/path/to/Q

The provenance of the Q patches under reference/q6/ is recorded in
reference/PROVENANCE.md.
"""
import json
from pathlib import Path
import shutil
import struct
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/reference"))
import qdyn_reference as qr  # noqa: E402

OUT = ROOT / "reference/system/restraints"
BASE_TOP = "Na-benzene-water.top"
LAMBDAS = (0.5, 0.5)
BASE_RUN = {"stepsize": 0.5, "temperature": 300.0, "tau": 100.0, "seed": 112}


def restraint_text(top):
    """Restraint sections with targets near the topology coordinates."""
    c = top.coordinates

    def target(atom, dx, dy, dz):
        x, y, z = c[atom - 1]
        return f"{x + dx:.4f} {y + dy:.4f} {z + dz:.4f}"
    water_o = top.nat_solute + 1
    return f"""[sequence_restraints]
1 12 1.0 0 0
1 6 5.0 0 1
1 12 2.0 1 2

[atom_restraints]
13 {target(13, 0.3, -0.2, 0.1)} 2.0 2.0 2.0 0
5 {target(5, 0.5, 0.0, 0.0)} 1.0 3.0 1.0 2
{water_o} {target(water_o, -0.4, 0.2, 0.3)} 1.0 1.0 1.0 1

[distance_restraints]
1 13 2.0 2.5 5.0 2
1:3 2:1 1.0 2.0 3.0 0
4 10 0.5 1.0 2.0 1

[angle_restraints]
1 2 3 100.0 10.0 0
13 1 4 60.0 2.0 1

[wall_restraints]
1 13 1.5 5.0 1.5 0.5 1
{water_o} {water_o + 299} 10.0 2.0 1.0 0.2 0
"""


CASES = {
    "na_water_restraints": {"run": dict(BASE_RUN, steps=41), "stride": 10, "born": False, "restraints": True,
                            "driver": 50},
    "na_water_born": {"run": dict(BASE_RUN, steps=221), "stride": 20, "born": True, "restraints": False,
                      "driver": 220},
}


def main():
    q = Path(sys.argv[1]).resolve()
    qr.BUILD = ROOT / "build/qdyn-restraints"
    patch = ROOT / "reference/q6/sequence-centre.patch"
    executable, build = qr.build(q, extra_patch=patch)
    import q_topology
    OUT.mkdir(parents=True, exist_ok=True)
    fep = qr.na_fep_text("geometric")
    (OUT / "na_water.fep").write_text(fep)
    top = q_topology.read(qr.BUILD / "test/data/topology" / BASE_TOP)
    original = qr.MD_INPUT
    for name, spec in CASES.items():
        case = {"topology": BASE_TOP, "variant": None}
        if spec["restraints"]:
            rfile = f"{name}_restraints.inp"
            (qr.BUILD / "test/data/inputs" / rfile).write_text(restraint_text(top))
            case["restraints"] = rfile
        if spec["born"]:
            qr.MD_INPUT = original.replace("charge_correction         off", "charge_correction         on")
            assert qr.MD_INPUT != original
        try:
            text, inp, dump = qr.run_case(executable, q, name, case, spec["run"], fep, LAMBDAS,
                                          dump_env={"BENDFEP_DUMP_STRIDE": str(spec["stride"]),
                                                    **({"BENDFEP_DUMP_STATE": "1", "BENDFEP_DUMP_MINIMAL": "1"} if spec["born"] else {})})
            frames, values = [], []
            for f in dump["frames"]:
                frames.append({"step": f["step"], "energies": f["energies"], "eq": f["eq"],
                               "pair_counts": f["pair_counts"], "wshell": f.get("wshell")})
                for key in ("x", "v", "d"):
                    values += [c for row in f[key] for c in row]
            drv = dict(spec["run"], steps=spec["driver"], energy=5 if not spec["born"] else 10)
            _, dinp, _ = qr.run_case(executable, q, f"{name}_driver", case, drv, fep, LAMBDAS, dump=False)
        finally:
            qr.MD_INPUT = original
        (OUT / f"{name}.top").write_text(text)
        (OUT / f"{name}.f64").write_bytes(struct.pack(f"<{len(values)}d", *values))
        record = {"case": name, "q_revision": qr.REVISION, "synthetic": True, "topology": f"{name}.top",
                  "patch_sha256": build["patch_sha256"], "sequence_centre_patch_sha256": build["extra_patch_sha256"],
                  "source_topology": f"test/data/topology/{BASE_TOP}", "topology_sha256": qr.sha(text.encode()),
                  "fep": "na_water.fep", "input": inp, "run": spec["run"], "lambdas": LAMBDAS,
                  "natom": dump["natom"], "nat_solute": dump["nat_solute"], "dump_stride": spec["stride"],
                  "layout": "per frame: x, v, d [natom][3]", "frames": frames}
        (OUT / f"{name}.json").write_text(json.dumps(record, indent=1) + "\n")
        (OUT / f"{name}_driver.inp").write_text(dinp)
        run_dir = qr.BUILD / "runs" / f"{name}_driver"
        shutil.copyfile(run_dir / "run.en", OUT / f"{name}_driver.en")
        shutil.copyfile(run_dir / "final.re", OUT / f"{name}_driver.re")
        print(f"{name}: {len(frames)} frames, steps {[f['step'] for f in frames]}")


if __name__ == "__main__":
    main()
