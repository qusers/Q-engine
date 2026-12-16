"""Fixtures for the nonlinear soft-core port (specifications/softcore-nonlinear.md).

Reference: Q branch `feature/softcore-charge-changing` at SOFTCORE_REVISION
(scripts/reference/q_revision.py), exported with `git archive` into
build/qdyn-softcore, patched with reference/q6/qdyn-softcore.patch (the
BENDFEP_DUMP full-precision dump ported to the branch, with per-state Q-water
gradients DQW added) and compiled with the flags of qdyn_reference.py. Test
data (topologies) from DATA_REVISION as for every other fixture.

System: Q test data `Na-benzene-water.top` (benzene and Na+ in a 20 A SPC
water sphere, geometric rule; Na+ gives Q-ordinary pairs outside the Q-Q
list) with the branch's own engine-test perturbation
(test/q6/test_foreign_work.py at SOFTCORE_REVISION): four benzene atoms
(C1, C4, H7, H10) annihilated to DUM, [softcore] activation flags on in
state 1. The arithmetic variant converts the topology LJ tables with the
branch's `arithmetic_topology` and uses its arithmetic carbon type; the
geometric variant uses `geometric_carbon()`. Charge-changing cases change
the two carbons' state-2 charges to -0.5 e (the branch's
test/q6/test_charge_changing.py) and use its Born solvent settings.

No constraints (the branch's LINCS/SETTLE and stricter SHAKE belong to other
ports), 10 A cut-offs, LRF on, q_atom 99, 0.5 fs, Berendsen 300 K from
Maxwell velocities (seed 112).

Writes reference/system/softcore/:
  <case>.json   input, FEP, frame metadata, energies, per-state EQ and DQ
                energies, pair counts, q_revision and patch hash
  <case>.f64    per dumped frame: x, v, d [natom*3], then per state DQQ, DQP
                [nat_solute*3] and DQW [natom*3] (binary64, little endian)
  <case>.top    the topology Q ran (once per rule: na_benzene_water_<rule>.top)
  <driver>.inp/.en/.en.fhe/.log  energy-file and foreign-work driver runs
  standard_offset_<rev>.json  frame-0 Q energies of a STANDARD arithmetic
                case with nonzero soft-core alphas, from the branch and from
                Q main (REVISION): the Q-solute offset indexing fix.

Usage: python3 scripts/reference/softcore_cases.py /absolute/path/to/Q

The provenance of the Q patches under reference/q6/ and of
scripts/reference/softcore_grid.f90 is recorded in reference/PROVENANCE.md.
"""
import io
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import struct
import subprocess
import sys
import tarfile

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/reference"))
import qdyn_reference as qr  # noqa: E402
from q_revision import DATA_REVISION, REVISION, SOFTCORE_BRANCH, SOFTCORE_REVISION  # noqa: E402

OUT = ROOT / "reference/system/softcore"
BUILD = ROOT / "build/qdyn-softcore"
PATCH = ROOT / "reference/q6/qdyn-softcore.patch"
SOURCES = ["sizes", "misc", "nrgy", "mpiglob", "prmfile", "index", "topo", "mask", "trj", "qsoftcore",
           "qatom", "lincs", "settle", "boundary_corrections", "md", "qdyn"]
QFEP_SOURCES = ["sizes", "misc", "nrgy", "parse", "qfep"]
BASE_TOP = "Na-benzene-water.top"
STEPS = 20
STRIDE = 10
DRIVER_STEPS = 50
ENERGY = 5
FOREIGN = (0.0, 0.0001, 0.5, 0.9999, 1.0)
BORN_SOLVENT = {
    "polarization": "on",
    "charge_correction": "off",
    "polarization_adaptation": "off",
    "polarization_zero_offsets": "on",
    "perstate_born_correction": "on",
    "born_dielectric": "80.0",
}


# --- From the branch's test/q6/test_foreign_work.py (SOFTCORE_REVISION) ---
def arithmetic_topology(text):
    text = re.sub(r"1 = vdW combination rule", "2 = vdW combination rule", text)
    pattern = r"sqrt \(Aii\) ([^:]+):\n(.*?)sqrt \(Bii\) \1:\n(.*?)(?=sqrt \(Aii\)|\s+0 = No. of type-2)"

    def convert(match):
        a = np.fromstring(match[2], sep=" ")
        b = np.fromstring(match[3], sep=" ")
        radius, epsilon = np.zeros_like(a), np.zeros_like(b)
        real = (a > 0) & (b > 0)
        radius[real] = (2 * (a[real] / b[real]) ** 2) ** (1 / 6) / 2
        epsilon[real] = b[real] ** 4 / (4 * a[real] ** 2)
        return (f"Rmin/2 {match[1]}:\n" + " ".join(map(str, radius)) + "\n"
                + f"epsilon {match[1]}:\n" + " ".join(map(str, epsilon)) + "\n")

    text, count = re.subn(pattern, convert, text, flags=re.S)
    assert count == 3
    return text


def geometric_carbon(rmin=3.8, epsilon=0.1, epsilon14=0.05):
    return (math.sqrt(epsilon) * rmin**6, math.sqrt(2 * epsilon) * rmin**3,
            math.sqrt(epsilon14) * rmin**6, math.sqrt(2 * epsilon14) * rmin**3)


def fep_text(method, rule, charge=False, softcore=("1 1 0", "2 1 0", "3 1 0", "4 1 0"), extra="",
             max_potential="off"):
    if rule in ("geometric", "3atom"):
        a, b, a14, b14 = geometric_carbon()
        carbon = f"C {a:.4f} {b:.4f} 0 0 {a14:.4f} {b14:.4f} 12.011"
    else:
        carbon = "C 1.9 0.1 0 0 1.9 0.05 12.011"
    c2 = "-0.5" if charge else "0"
    return f"""[FEP]
states 2
softcore_method {method}
softcore_use_max_potential {max_potential}
{extra}[atoms]
1 1
2 4
3 7
4 10
[atom_types]
{carbon}
H 0 0 0 0 0 0 1.008
DUM 0 0 0 0 0 0 1.008
[change_atoms]
1 C DUM
2 C DUM
3 H DUM
4 H DUM
[change_charges]
1 -0.115 {c2}
2 -0.115 {c2}
3 0.115 0
4 0.115 0
[softcore]
""" + "".join(line + "\n" for line in softcore)
# --- end of the branch's test inputs ---


def md_input(lambda2, steps, solvent=None, energy=0, foreign=None, mode=None, seed=112):
    solvent = solvent or {"polarization": "on", "charge_correction": "off"}
    text = f"""[MD]
steps {steps}
stepsize 0.5
temperature 300
bath_coupling 100
random_seed {seed}
initial_temperature 300
shake_solvent off
shake_hydrogens off
shake_solute off
lrf on
"""
    if mode:
        text += f"foreign_hamiltonian_mode {mode}\n"
    text += """[cut-offs]
solute_solute 10
solute_solvent 10
solvent_solvent 10
q_atom 99
lrf 99
[sphere]
shell_radius 18
shell_force 10
[solvent]
""" + "".join(f"{k} {v}\n" for k, v in solvent.items()) + f"""[intervals]
non_bond 10
output 5
energy {energy}
trajectory 0
[files]
topology system.top
fep system.fep
final final.re
""" + ("energy run.en\n" if energy else "") + f"""[lambdas]
{1 - lambda2:.12f} {lambda2:.12f}
"""
    if foreign:
        text += "[foreign_lambdas]\n" + "".join(f"{v}\n" for v in foreign)
    return text


def sha(data):
    return qr.sha(data)


def git(q, *args, text=True):
    return subprocess.run(["git", "-C", str(q), *args], check=True, capture_output=True, text=text).stdout


def flags_and_link():
    link = []
    if platform.system() == "Darwin":
        sdk = subprocess.check_output(["xcrun", "--show-sdk-path"], text=True).strip()
        link = ["-isysroot", sdk, "-L" + str(Path(sdk) / "usr/lib")]
    return link


def build(q):
    BUILD.mkdir(parents=True, exist_ok=True)
    for rev, paths in ((SOFTCORE_REVISION, ["src/q6"]), (DATA_REVISION, ["test/data/topology"])):
        archive = git(q, "archive", rev, *paths, text=False)
        with tarfile.open(fileobj=io.BytesIO(archive)) as bundle:
            bundle.extractall(BUILD, filter="data")
    subprocess.run(["patch", "-p1", "-i", str(PATCH)], cwd=BUILD, check=True, capture_output=True)
    compiler = shutil.which(os.environ.get("FC", "gfortran"))
    src = BUILD / "src/q6"
    link = flags_and_link()
    for name in SOURCES:
        subprocess.run([compiler, *qr.FLAGS, "-c", f"{name}.f90"], cwd=src, check=True, capture_output=True)
    subprocess.run([compiler, *qr.FLAGS, *[f"{n}.o" for n in SOURCES], *link, "-o", "qdyn"],
                   cwd=src, check=True, capture_output=True)
    for name in QFEP_SOURCES:
        subprocess.run([compiler, *qr.FLAGS, "-c", f"{name}.f90"], cwd=src, check=True, capture_output=True)
    subprocess.run([compiler, *qr.FLAGS, *[f"{n}.o" for n in QFEP_SOURCES], *link, "-o", "qfep"],
                   cwd=src, check=True, capture_output=True)
    # The branch's analytic soft-core checks (make test-softcore).
    subprocess.run([compiler, *qr.FLAGS, "qsoftcore.o", "test_softcore.f90", *link, "-o", "test_softcore"],
                   cwd=src, check=True, capture_output=True)
    grid = ROOT / "scripts/reference/softcore_grid.f90"
    subprocess.run([compiler, *qr.FLAGS, "qsoftcore.o", str(grid), *link, "-o", "softcore_grid"],
                   cwd=src, check=True, capture_output=True)
    return src, subprocess.check_output([compiler, "--version"], text=True).splitlines()[0]


def topology(rule):
    text = (BUILD / "test/data/topology" / BASE_TOP).read_text()
    if rule == "3atom":
        # solvent_cases.py's synthetic three-atom solvent (geometric).
        import solvent_cases
        qr.export(Q_PATH, qr.BUILD)
        return solvent_cases.three_atom_variant(text)
    return arithmetic_topology(text) if rule == "arithmetic" else text


def run(executable, name, top, fep, inp, dump=True, check=True):
    directory = BUILD / "runs" / name
    if directory.exists():
        shutil.rmtree(directory)
    directory.mkdir(parents=True)
    (directory / "system.top").write_text(top)
    (directory / "system.fep").write_text(fep)
    (directory / "run.inp").write_text(inp)
    env = dict(os.environ, BENDFEP_DUMP="dump.txt", BENDFEP_DUMP_STRIDE=str(STRIDE)) if dump else dict(os.environ)
    log = subprocess.run([str(executable), "run.inp"], cwd=directory, env=env, text=True,
                         capture_output=True, timeout=3600)
    (directory / "qdyn.log").write_text(log.stdout + log.stderr)
    if check and (log.returncode or "terminated normally" not in log.stdout):
        raise RuntimeError(f"qdyn failed for {name}:\n{log.stdout[-3000:]}{log.stderr}")
    return directory, log


def parse_dump(text):
    """The full (non-minimal) BENDFEP_DUMP of the softcore patch."""
    lines = text.splitlines()
    pos = 0

    def take():
        nonlocal pos
        pos += 1
        return lines[pos - 1]

    natom, nat_solute, rule = map(int, take().split()[1:])
    take()
    for _ in range(int(take().split()[1])):
        take()
    for _ in range(int(take().split()[1])):
        take()
    nqat, nstates = map(int, take().split()[1:])
    take()
    take()
    nbqq = []
    for _ in range(nstates):
        n = int(take().split()[2])
        nbqq.append([take().split() for _ in range(n)])
    nqp = int(take().split()[1])
    for _ in range(nqp):
        take()
    take()  # SCLOOKUP header
    while lines[pos] != "END":
        take()
    take()

    def vec():
        values = []
        while len(values) < 3 * natom:
            values.extend(float(v) for v in take().split())
        return values

    frames = []
    while pos < len(lines):
        step = int(take().split()[1])
        e = [float(v) for v in take().split()[1:]]
        w = take().split()
        frame = {"step": step,
                 "energies": dict(zip(["pp_el", "pp_vdw", "bond", "angle", "torsion", "improper", "restraint",
                                       "lrf", "potential", "qx"], e)),
                 "pair_counts": dict(zip(["nbpp", "nbpw", "nbww", "nbww_true", "nbqp", "nbqw"], map(int, w[14:20])))}
        frame["energies"].update(zip(["pw_el", "pw_vdw", "ww_el", "ww_vdw", "w_bond", "w_angle", "w_torsion",
                                      "w_improper", "r_fix", "r_shell", "r_protein", "r_solvent_radial",
                                      "r_water_pol"], map(float, w[1:14])))
        vectors = {}
        for key in ["X", "V", "D"]:
            assert take().strip() == key
            vectors[key] = vec()
        while not lines[pos].startswith("EQ"):
            w = take().split()
            frame.setdefault("terms", {})[w[0]] = [float(v) for v in w[1:]]
            vec()
        frame["eq"] = []
        for _ in range(nstates):
            w = take().split()
            frame["eq"].append(dict(zip(["lambda", "total", "q_bond", "q_angle", "q_torsion", "q_improper",
                                         "qq_el", "qq_vdw", "qp_el", "qp_vdw", "qw_el", "qw_vdw",
                                         "restraint"], map(float, w[2:]))))
        frame["dq"] = []
        for istate in range(1, nstates + 1):
            state = {}
            while (pos < len(lines) and lines[pos].startswith(("DQQ", "DQP", "DQW"))
                   and int(lines[pos].split()[1]) == istate):
                w = take().split()
                key = w[0]
                state[key.lower()] = [float(v) for v in w[2:]]
                vectors[f"{key}{w[1]}"] = vec()
            frame["dq"].append(state)
        frame["vectors"] = vectors
        frames.append(frame)
    return {"natom": natom, "nat_solute": nat_solute, "rule": rule, "nqat": nqat,
            "nbqq_sizes": [len(s) for s in nbqq], "frames": frames}


def store_case(name, rule, fep, inp, dump, extra=None):
    ns = dump["nat_solute"]
    values = []
    frames = []
    for f in dump["frames"]:
        v = f.pop("vectors")
        values += v["X"] + v["V"] + v["D"]
        for s in (1, 2):
            values += v[f"DQQ{s}"][:3 * ns] + v[f"DQP{s}"][:3 * ns] + v[f"DQW{s}"]
            assert not any(v[f"DQQ{s}"][3 * ns:]) and not any(v[f"DQP{s}"][3 * ns:])
        frames.append(f)
    (OUT / f"{name}.f64").write_bytes(struct.pack(f"<{len(values)}d", *values))
    record = {"case": name, "q_branch": SOFTCORE_BRANCH, "q_revision": SOFTCORE_REVISION,
              "patch_sha256": sha(PATCH.read_bytes()), "synthetic": True,
              "topology": f"na_benzene_water_{rule}.top", "source_topology": f"test/data/topology/{BASE_TOP}",
              "fep": fep, "input": inp, "natom": dump["natom"], "nat_solute": ns, "nqat": dump["nqat"],
              "nbqq_sizes": dump["nbqq_sizes"], "dump_stride": STRIDE,
              "layout": "per frame: x, v, d [natom*3]; per state: dqq, dqp [nat_solute*3], dqw [natom*3]",
              "frames": frames}
    record.update(extra or {})
    (OUT / f"{name}.json").write_text(json.dumps(record, indent=1) + "\n")


Q_PATH = None
CASES = {}
for method in ("gapsys", "beutler"):
    for rule in ("arithmetic", "geometric"):
        for lam in (0.0, 0.5, 1.0):
            CASES[f"{method}_{rule}_l{int(lam * 100):03d}"] = dict(method=method, rule=rule, lam=lam)
    for rule in ("arithmetic", "geometric"):
        CASES[f"{method}_{rule}_charge_l050"] = dict(method=method, rule=rule, lam=0.5, charge=True)
    CASES[f"{method}_3atom_l050"] = dict(method=method, rule="3atom", lam=0.5)

DRIVERS = {
    "drv_gapsys_arithmetic_correction": dict(method="gapsys", rule="arithmetic", lam=0.5, mode=None),
    "drv_gapsys_geometric_direct": dict(method="gapsys", rule="geometric", lam=0.0001, mode="direct"),
    "drv_beutler_arithmetic_validate": dict(method="beutler", rule="arithmetic", lam=0.9999, mode="validate"),
    "drv_beutler_geometric_correction": dict(method="beutler", rule="geometric", lam=0.0, mode=None),
    "drv_gapsys_arithmetic_charge": dict(method="gapsys", rule="arithmetic", lam=0.5, mode="validate",
                                         charge=True),
    "drv_beutler_geometric_charge": dict(method="beutler", rule="geometric", lam=1.0, mode=None, charge=True),
}


def standard_offset(src, main_executable):
    """STANDARD arithmetic soft-core with maximum-potential alphas (the
    lookup then depends on the partner type): Q-solute entries of the Q-Q
    list read sc_lookup at natyps (Q main) or at the partner's type
    (branch, 26befc72)."""
    rule = "arithmetic"
    # The Q hydrogens get LJ (they pair with carbons, whose lookup column
    # differs from the last topology type's; the carbons pair only with
    # hydrogens, whose columns equal it).
    fep = fep_text("STANDARD", rule, softcore=("1 20 0", "2 20 0", "3 5 0", "4 5 0"),
                   max_potential="on").replace("H 0 0 0 0 0 0 1.008", "H 1.2 0.03 0 0 1.2 0.015 1.008")
    inp = md_input(0.5, 1)
    out = {}
    for label, executable in (("branch", src / "qdyn"), ("main", main_executable)):
        directory, _ = run(executable, f"standard_offset_{label}", topology(rule), fep, inp)
        frames = parse_dump((directory / "dump.txt").read_text())["frames"]
        out[label] = {"eq": frames[0]["eq"], "dq": frames[0]["dq"]}
    record = {"case": "standard_offset", "fep": fep, "input": inp, "topology": f"na_benzene_water_{rule}.top",
              "q_revisions": {"branch": SOFTCORE_REVISION, "main": REVISION},
              "note": "frame 0 only (steps 1); same Maxwell start in both builds", **out}
    (OUT / "standard_offset.json").write_text(json.dumps(record, indent=1) + "\n")
    print("standard_offset: qp_el branch", [s["qp_el"] for s in out["branch"]["eq"]],
          "main", [s["qp_el"] for s in out["main"]["eq"]])


def main():
    global Q_PATH
    q = Q_PATH = Path(sys.argv[1]).resolve()
    only = sys.argv[2:]
    src, compiler = build(q)
    OUT.mkdir(parents=True, exist_ok=True)
    for rule in ("arithmetic", "geometric", "3atom"):
        (OUT / f"na_benzene_water_{rule}.top").write_text(topology(rule))
    grid = subprocess.run([str(src / "softcore_grid")], check=True, capture_output=True, text=True).stdout
    (OUT / "softcore_grid.txt").write_text(grid)
    tests = subprocess.run([str(src / "test_softcore")], capture_output=True, text=True)
    print("branch test_softcore exit", tests.returncode, tests.stdout.strip().splitlines()[-1:])
    for name, c in CASES.items():
        if only and name not in only:
            continue
        fep = fep_text(c["method"], c["rule"], c.get("charge", False))
        inp = md_input(c["lam"], STEPS + 1, solvent=BORN_SOLVENT if c.get("charge") else None)
        directory, _ = run(src / "qdyn", name, topology(c["rule"]), fep, inp)
        dump = parse_dump((directory / "dump.txt").read_text())
        store_case(name, c["rule"], fep, inp, dump, {"compiler": compiler})
        print(name, [f["step"] for f in dump["frames"]], dump["nbqq_sizes"])
    for name, c in DRIVERS.items():
        if only and name not in only:
            continue
        fep = fep_text(c["method"], c["rule"], c.get("charge", False))
        inp = md_input(c["lam"], DRIVER_STEPS, solvent=BORN_SOLVENT if c.get("charge") else None,
                       energy=ENERGY, foreign=FOREIGN, mode=c["mode"])
        directory, _ = run(src / "qdyn", name, topology(c["rule"]), fep, inp, dump=False)
        (OUT / f"{name}.inp").write_text(inp)
        (OUT / f"{name}.fep").write_text(fep)
        shutil.copyfile(directory / "run.en", OUT / f"{name}.en")
        shutil.copyfile(directory / "run.en.fhe", OUT / f"{name}.en.fhe")
        shutil.copyfile(directory / "qdyn.log", OUT / f"{name}.log")
        print(name, "fhe rows", sum(1 for l in (directory / "run.en.fhe").read_text().splitlines()
                                    if not l.startswith("#")))
    if not only or "standard_offset" in only:
        main_executable, _ = qr.build(q)
        standard_offset(src, main_executable)
    (OUT / "provenance.json").write_text(json.dumps({
        "q_branch": SOFTCORE_BRANCH, "q_revision": SOFTCORE_REVISION, "data_revision": DATA_REVISION,
        "main_revision": REVISION, "patch": "reference/q6/qdyn-softcore.patch",
        "patch_sha256": sha(PATCH.read_bytes()), "compiler": compiler, "flags": qr.FLAGS,
        "q_source_blobs": {f"src/q6/{n}.f90": git(q, "rev-parse", f"{SOFTCORE_REVISION}:src/q6/{n}.f90").strip()
                           for n in SOURCES + ["qfep"]}}, indent=1) + "\n")


if __name__ == "__main__":
    main()
