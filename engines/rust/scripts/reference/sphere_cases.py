"""Spherical-boundary fixture cases for the remaining checklist rows (T8;
not Q fixtures). Q main builds and runs each case from its own input; dumps
come from bendFEP's qdyn.patch (frames: x, v, d, dpw, dww).

  thrombin_exclude_bonded  T8.2: solvated thrombin (QGPU test data, lambda
      0.5, restraints) with `exclude_bonded on`, 20 steps of 0.1 fs, dumps
      every 10; 6,827 torsions and 306 impropers have only excluded atoms
  na_water_shake_constraints  T8.3: Na+-benzene-water sphere (geometric,
      SPC), Na+ discharge FEP plus [shake_constraints] that override the
      C1-C2 bond constraint and add an H7-H10 constraint (lambda-weighted
      distances), shake_solute and shake_solvent on, 40 steps of 0.5 fs
  na_water_implicit_rstr  T8.3: the same system with benzene sequence
      restraints taken from a restraint file (implicit_rstr_from_file 1)
      whose benzene is displaced by 0.3 A from the topology coordinates
  na_water_minimize*, thrombin_minimize  T8.4: Q main's two-phase
      minimisation before MD (every minimisation pot_energy call is dumped
      at step 0); Q's minimisation log lines are kept (minimize_log)

Each case also has a driver run (energy every 5 steps). Writes
reference/system/sphere/<case>.{json,f64,top,fep} and
<case>_driver.{inp,en,re} (plus extra input files).

Usage: python3 scripts/reference/sphere_cases.py /absolute/path/to/Q
"""
import json
from pathlib import Path
import shutil
import struct
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/reference"))
import qdyn_reference as qr  # noqa: E402

OUT = ROOT / "reference/system/sphere"
LAMBDAS = (0.5, 0.5)
NA_TOP = "Na-benzene-water.top"
NA_RUN = {"steps": 41, "stepsize": 0.5, "temperature": 300.0, "tau": 100.0, "seed": 112}
THROMBIN_RUN = dict(qr.THROMBIN_RUN, steps=21)


def shake_fep():
    return qr.na_fep_text("geometric") + """
[shake_constraints]
1 2 1.39 1.45
7 10 4.30 4.40
"""


def sequence_restraints():
    return "[sequence_restraints]\n1 12 5.0 0\n"


def displaced_restraint_file(path, top):
    """A restart-format file: topology coordinates with benzene moved by
    +0.3 A along x (velocities zero)."""
    import q_restart
    x = [list(c) for c in top.coordinates]
    for i in range(12):
        x[i][0] += 0.3
    q_restart.write(path, x, [[0.0, 0.0, 0.0] for _ in x])


def minimize(steps, tolerance, step):
    return [("[MD]\n", f"[MD]\nminimize                  on\nmax_minimize_steps        {steps}\n"
                        f"minimize_tolerance        {tolerance}\nminimize_step_size        {step}\n")]


def cases(top_na):
    na = (qr.BUILD / "test/data/topology" / NA_TOP).read_text()
    thrombin_fep = (qr.BUILD / "test/data/inputs" / qr.THROMBIN_FEP).read_text()
    return {
        "thrombin_exclude_bonded": {
            "case": qr.THROMBIN, "fep": thrombin_fep, "run": THROMBIN_RUN, "stride": 10, "driver": 20,
            "md": [("shell_radius              20\n", "shell_radius              20\nexclude_bonded            on\n")],
        },
        "na_water_shake_constraints": {
            "top": na, "fep": shake_fep(), "run": dict(NA_RUN, shake=(1, 0, 1)), "stride": 10, "driver": 50,
        },
        "na_water_implicit_rstr": {
            "top": na, "fep": qr.na_fep_text("geometric"), "run": NA_RUN, "stride": 10, "driver": 50,
            "restraints": sequence_restraints(),
            "md": [("final                     final.re\n",
                    "final                     final.re\nrestraint                 rstr.re\n")],
            "files": {"rstr.re": lambda path: displaced_restraint_file(path, top_na)},
        },
        # T8.4: both phases run to max_minimize_steps (lists rebuilt in phase
        # 2 at iteration 6), then MD; _converge: phase 1 converges at once and
        # phase 2 after a few steps; _phase1: phase 1 converges after a few
        # steps; thrombin: protein with excluded atoms, force capping.
        "na_water_minimize": {
            "top": na, "fep": qr.na_fep_text("geometric"), "run": dict(NA_RUN, steps=21, non_bond=5),
            "stride": 10, "driver": 30, "md": minimize(8, 0.0001, 0.002),
        },
        "na_water_minimize_converge": {
            "top": na, "fep": qr.na_fep_text("geometric"), "run": dict(NA_RUN, steps=21, non_bond=5),
            "stride": 10, "driver": 30, "md": minimize(30, 8.2, 0.002),
        },
        "na_water_minimize_phase1": {
            "top": na, "fep": qr.na_fep_text("geometric"), "run": dict(NA_RUN, steps=21, non_bond=5),
            "stride": 10, "driver": 30, "md": minimize(8, 0.36, 0.002),
        },
        "thrombin_minimize": {
            "case": qr.THROMBIN, "fep": thrombin_fep, "run": THROMBIN_RUN, "stride": 10, "driver": 20,
            "md": minimize(5, 0.0001, 0.001),
        },
    }


def main():
    q = Path(sys.argv[1]).resolve()
    executable, _ = qr.build(q)
    import q_topology
    OUT.mkdir(parents=True, exist_ok=True)
    top_na = q_topology.read(qr.BUILD / "test/data/topology" / NA_TOP)
    original = qr.MD_INPUT
    for name, spec in cases(top_na).items():
        if "top" in spec:
            (qr.BUILD / "test/data/topology" / f"{name}.top").write_text(spec["top"])
            case = {"topology": f"{name}.top", "variant": None}
        else:
            case = dict(spec["case"])
        if "restraints" in spec:
            (qr.BUILD / "test/data/inputs" / f"{name}_restraints.inp").write_text(spec["restraints"])
            case["restraints"] = f"{name}_restraints.inp"
        md = original
        for old, new in spec.get("md", []):
            assert md.count(old) == 1, old
            md = md.replace(old, new)
        for run_name in (name, f"{name}_driver"):
            for fname, make in spec.get("files", {}).items():
                (qr.BUILD / "runs" / run_name).mkdir(parents=True, exist_ok=True)
                make(qr.BUILD / "runs" / run_name / fname)
        qr.MD_INPUT = md
        try:
            text, inp, dump = qr.run_case(executable, q, name, case, spec["run"], spec["fep"], LAMBDAS,
                                          dump_env={"BENDFEP_DUMP_STRIDE": str(spec["stride"])})
            _, dinp, _ = qr.run_case(executable, q, f"{name}_driver", case,
                                     dict(spec["run"], steps=spec["driver"], energy=5), spec["fep"], LAMBDAS,
                                     dump=False)
        finally:
            qr.MD_INPUT = original
        frames, values = [], []
        for f in dump["frames"]:
            frames.append({"step": f["step"], "energies": f["energies"], "eq": f["eq"],
                           "pair_counts": f["pair_counts"]})
            for key in ("x", "v", "d", "dpw", "dww"):
                arr = f[key]["gradient"] if isinstance(f[key], dict) else f[key]
                values += [v for row in arr for v in row]
        (OUT / f"{name}.top").write_text(text)
        (OUT / f"{name}.fep").write_text(spec["fep"])
        (OUT / f"{name}.f64").write_bytes(struct.pack(f"<{len(values)}d", *values))
        extra = {}
        if "restraints" in case:
            extra["restraints"] = (qr.BUILD / "test/data/inputs" / case["restraints"]).read_text()
        for fname in spec.get("files", {}):
            shutil.copyfile(qr.BUILD / "runs" / name / fname, OUT / f"{name}.{fname}")
            extra.setdefault("files", []).append(fname)
        record = {"case": name, "q_revision": qr.REVISION, "synthetic": True, "topology": f"{name}.top",
                  "topology_sha256": qr.sha(text.encode()), "fep": f"{name}.fep", "input": inp,
                  "run": {k: v for k, v in spec["run"].items()}, "lambdas": LAMBDAS, "natom": dump["natom"],
                  "nat_solute": dump["nat_solute"], "dump_stride": spec["stride"],
                  "layout": "per frame: x, v, d, dpw, dww [natom][3]", "frames": frames, **extra}
        log = (qr.BUILD / "runs" / name / "qdyn.log").read_text().splitlines()
        if any(line.startswith("Two-phase steepest descent") for line in log):
            first = next(i for i, line in enumerate(log) if line.startswith("Two-phase steepest descent"))
            final = next(i for i, line in enumerate(log) if line.startswith("Phase 2 final total energy"))
            record["minimize_log"] = log[first:final + 1]
        (OUT / f"{name}.json").write_text(json.dumps(record, indent=1) + "\n")
        (OUT / f"{name}_driver.inp").write_text(dinp)
        run_dir = qr.BUILD / "runs" / f"{name}_driver"
        shutil.copyfile(run_dir / "run.en", OUT / f"{name}_driver.en")
        shutil.copyfile(run_dir / "final.re", OUT / f"{name}_driver.re")
        print(f"{name}: {len(frames)} frames; counts {frames[0]['pair_counts']}")


if __name__ == "__main__":
    main()
