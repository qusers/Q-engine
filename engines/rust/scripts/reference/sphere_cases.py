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

  na_water_force_rms  T8.6: force_rms on; Q's log SUM lines (with the RMS
      force) of the driver run are kept
  na_water_neq_*  T8.5: [lambda_scaling] switching of the Na+ discharge
      (default sigmoidal from state 1, sigmoidal L 4 from state 2, linear),
      run with build/qdyn-neq (qdyn.patch + rustfep-neq.patch, which prints
      bit-exact RUSTFEP_NEQ/RUSTFEP_NEQW records per pot_energy call and
      step); Q's work lines ("At step ...") of the driver log are kept

Each case also has a driver run (energy every 5 steps). Writes
reference/system/sphere/<case>.{json,f64,top,fep} and
<case>_driver.{inp,en,re} (plus extra input files).

Usage: python3 scripts/reference/sphere_cases.py /absolute/path/to/Q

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


NEQ_PATCHES = [ROOT / "reference/q6/qdyn.patch", ROOT / "reference/q6/rustfep-neq.patch"]
NEQ_BUILD = ROOT / "build/qdyn-neq"


def build_patched(q, directory, patches):
    """qdyn from the reference revision with `patches`, in its own directory."""
    import io
    import os
    import platform
    import subprocess
    import tarfile
    directory.mkdir(parents=True, exist_ok=True)
    archive = qr.git(q, "archive", qr.REVISION, "src/q6", text=False)
    with tarfile.open(fileobj=io.BytesIO(archive)) as bundle:
        bundle.extractall(directory, filter="data")
    for patch in patches:
        subprocess.run(["patch", "-p1", "-s", "-i", str(patch)], cwd=directory, check=True)
    compiler = shutil.which(os.environ.get("FC", "gfortran"))
    src = directory / "src/q6"
    for name in qr.SOURCES:
        subprocess.run([compiler, *qr.FLAGS, "-c", f"{name}.f90"], cwd=src, check=True, capture_output=True)
    link = []
    if platform.system() == "Darwin":
        sdk = subprocess.check_output(["xcrun", "--show-sdk-path"], text=True).strip()
        link = ["-isysroot", sdk, "-L" + str(Path(sdk) / "usr/lib")]
    subprocess.run([compiler, *qr.FLAGS, *[f"{n}.o" for n in qr.SOURCES], *link, "-o", "qdyn"],
                   cwd=src, check=True, capture_output=True)
    return src / "qdyn"


def neq_records(name):
    """RUSTFEP_NEQ (per pot_energy: step, lambda 1, lambda 2, dlambda,
    dU/dlambda) and RUSTFEP_NEQW (per step: work) bit patterns."""
    calls, work = [], []
    for line in (qr.BUILD / "runs" / name / "qdyn.log").read_text().splitlines():
        w = line.split()
        if line.startswith("RUSTFEP_NEQW"):
            work.append({"step": int(w[1]), "work": w[2].lower()})
        elif line.startswith("RUSTFEP_NEQ"):
            calls.append({"step": int(w[1]), "lambda": [w[2].lower(), w[3].lower()], "dlambda": w[4].lower(),
                          "du_dlambda": w[5].lower()})
    return {"calls": calls, "work": work}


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
        "na_water_neq_sigmoidal": {
            "top": na, "fep": qr.na_fep_text("geometric"), "run": NA_RUN, "stride": 10, "driver": 50,
            "lambdas": (1.0, 0.0), "restraints": "[lambda_scaling]\n", "neq": True,
        },
        "na_water_neq_sigmoid_l4": {
            "top": na, "fep": qr.na_fep_text("geometric"), "run": NA_RUN, "stride": 10, "driver": 50,
            "lambdas": (0.0, 1.0), "restraints": "[lambda_scaling]\nscaling_parameter sigmoidal\nL_sigmoid 4\n",
            "neq": True,
        },
        "na_water_neq_linear": {
            "top": na, "fep": qr.na_fep_text("geometric"), "run": NA_RUN, "stride": 10, "driver": 50,
            "lambdas": (1.0, 0.0), "restraints": "[lambda_scaling]\nscaling_parameter linear\n", "neq": True,
        },
        # T8.6: Q prints the RMS force in its log's SUM line.
        "na_water_force_rms": {
            "top": na, "fep": qr.na_fep_text("geometric"), "run": NA_RUN, "stride": 10, "driver": 50,
            "md": [("[MD]\n", "[MD]\nforce_rms                 on\n")],
        },
        "thrombin_minimize": {
            "case": qr.THROMBIN, "fep": thrombin_fep, "run": THROMBIN_RUN, "stride": 10, "driver": 20,
            "md": minimize(5, 0.0001, 0.001),
        },
    }


def thrombin_tfree(executable, q):
    """Audit case: Q's own Tfree, Tfree_solute and Tfree_solvent at full
    precision for every step (light dump mode) of 30 thrombin steps with
    solvent SHAKE and separate scaling, with x and v at step 0. Older
    fixtures store a Python (fsum) recomputation instead."""
    name = "thrombin_tfree"
    fep = (qr.BUILD / "test/data/inputs" / qr.THROMBIN_FEP).read_text()
    run = dict(qr.THROMBIN_RUN, steps=31, shake=(1, 0, 0), separate=True)
    env = {"BENDFEP_DUMP_STRIDE": "1", "BENDFEP_DUMP_MINIMAL": "1", "BENDFEP_DUMP_STATE": "1",
           "BENDFEP_DUMP_LIGHT": "1000"}
    text, inp, dump = qr.run_case(executable, q, name, dict(qr.THROMBIN), run, fep, LAMBDAS, dump_env=env)
    temps = [{"step": f["step"], **f["temperatures"]} for f in dump["frames"]]
    first = dump["frames"][0]
    values = [v for key in ("x", "v") for row in first[key] for v in row]
    (OUT / f"{name}.f64").write_bytes(struct.pack(f"<{len(values)}d", *values))
    (OUT / f"{name}.top").write_text(text)
    (OUT / f"{name}.fep").write_text(fep)
    record = {"case": name, "q_revision": qr.REVISION, "synthetic": True, "topology": f"{name}.top",
              "topology_sha256": qr.sha(text.encode()), "fep": f"{name}.fep", "input": inp, "run": run,
              "lambdas": LAMBDAS, "natom": dump["natom"], "layout": "step 0: x, v [natom][3]",
              "temperatures": temps}
    (OUT / f"{name}.json").write_text(json.dumps(record, indent=1) + "\n")
    print(f"{name}: Q temperatures for {len(temps)} steps")


def main():
    q = Path(sys.argv[1]).resolve()
    executable, _ = qr.build(q)
    neq_executable = build_patched(q, NEQ_BUILD, NEQ_PATCHES)
    import q_topology
    OUT.mkdir(parents=True, exist_ok=True)
    top_na = q_topology.read(qr.BUILD / "test/data/topology" / NA_TOP)
    thrombin_tfree(executable, q)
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
        exe = neq_executable if spec.get("neq") else executable
        lambdas = spec.get("lambdas", LAMBDAS)
        try:
            text, inp, dump = qr.run_case(exe, q, name, case, spec["run"], spec["fep"], lambdas,
                                          dump_env={"BENDFEP_DUMP_STRIDE": str(spec["stride"])})
            _, dinp, _ = qr.run_case(exe, q, f"{name}_driver", case,
                                     dict(spec["run"], steps=spec["driver"], energy=5), spec["fep"], lambdas,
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
                  "run": {k: v for k, v in spec["run"].items()}, "lambdas": lambdas, "natom": dump["natom"],
                  "nat_solute": dump["nat_solute"], "dump_stride": spec["stride"],
                  "layout": "per frame: x, v, d, dpw, dww [natom][3]", "frames": frames, **extra}
        log = (qr.BUILD / "runs" / name / "qdyn.log").read_text().splitlines()
        if any(line.startswith("Two-phase steepest descent") for line in log):
            first = next(i for i, line in enumerate(log) if line.startswith("Two-phase steepest descent"))
            final = next(i for i, line in enumerate(log) if line.startswith("Phase 2 final total energy"))
            record["minimize_log"] = log[first:final + 1]
        if "force_rms" in md:
            dlog = (qr.BUILD / "runs" / f"{name}_driver" / "qdyn.log").read_text().splitlines()
            record["driver_sum_lines"] = [line for line in dlog if line.startswith("SUM ")]
        if spec.get("neq"):
            record["patches"] = [str(p.relative_to(ROOT)) for p in NEQ_PATCHES]
            record["neq"] = neq_records(name)
            record["driver_neq"] = neq_records(f"{name}_driver")
            dlog = (qr.BUILD / "runs" / f"{name}_driver" / "qdyn.log").read_text().splitlines()
            record["driver_work_lines"] = [line for line in dlog if line.startswith("At step ")]
        (OUT / f"{name}.json").write_text(json.dumps(record, indent=1) + "\n")
        (OUT / f"{name}_driver.inp").write_text(dinp)
        run_dir = qr.BUILD / "runs" / f"{name}_driver"
        shutil.copyfile(run_dir / "run.en", OUT / f"{name}_driver.en")
        shutil.copyfile(run_dir / "final.re", OUT / f"{name}_driver.re")
        print(f"{name}: {len(frames)} frames; counts {frames[0]['pair_counts']}")


if __name__ == "__main__":
    main()
