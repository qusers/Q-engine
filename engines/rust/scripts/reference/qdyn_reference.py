"""Build a patched serial qdyn from pinned Q and freeze full-system references.

The build exports `src/q6` from the pinned Q main revision with `git archive`
(the Q checkout is never modified), applies reference/q6/qdyn.patch,
and compiles without fast-math or contraction. The patch only (1) types the
no-op signal stub so modern gfortran accepts it and (2) adds an opt-in
full-precision dump (BENDFEP_DUMP; historical name) of energies, coordinates, velocities, the
total gradient, per-component gradients recomputed by Q's own routines, and
Q's solute pair list. Only the two synthetic bonded FEP cases here
use the separate planar Q-atom build (#49).

Usage:
  python3 scripts/reference/qdyn_reference.py /absolute/path/to/Q            # all but thrombin
  python3 scripts/reference/qdyn_reference.py /absolute/path/to/Q thrombin   # thrombin only
Tests never regenerate fixtures.

The Q patches under reference/q6/ are not in this repository; see
reference/PROVENANCE.md.
"""
import hashlib
import io
import json
import math
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tarfile

ROOT = Path(__file__).resolve().parents[2]

from q_revision import DATA_REVISION, REVISION  # noqa: E402
REFERENCE = ROOT / "reference/system"
PATCH = ROOT / "reference/q6/qdyn.patch"
BUILD = ROOT / "build/qdyn"
PLANAR_BUILD = ROOT / "build/qdyn-planar"
PLANAR_PATCH = ROOT / "reference/q6/q-planar.patch"
SOURCES = ["sizes", "misc", "nrgy", "mpiglob", "prmfile", "index", "topo", "mask", "trj", "qatom", "md", "qdyn"]
FLAGS = ["-O2", "-fno-fast-math", "-ffp-contract=off", "-std=legacy", "-fallow-argument-mismatch",
         "-ffree-line-length-none", "-cpp"]

# Arithmetic parameters for the synthetic benzene variant, OPLS-AA aromatic
# C (sigma 3.55 A, epsilon 0.07) and H (2.42 A, 0.03) converted to Q's R*
# = sigma*2^(1/6)/2. The 1-4 set halves epsilon. These are not Q fixtures.
ARITHMETIC = {"C": (1.99237, 0.07), "H": (1.35823, 0.03), "Na": (1.6, 0.1)}

MD_INPUT = """[MD]
steps                     {steps}
stepsize                  {stepsize}
temperature               {temperature}
bath_coupling             {tau}
random_seed               {seed}
initial_temperature       {temperature}
shake_solvent             {shake_solvent}
shake_hydrogens           {shake_hydrogens}
shake_solute              {shake_solute}
lrf                       {lrf}
{separate}
[cut-offs]
solute_solvent            {cutoff}
solute_solute             {cutoff}
solvent_solvent           {cutoff}
q_atom                    99.0
lrf                       99.0

[sphere]
shell_force               10.0
shell_radius              20

[solvent]
radial_force              60.0
polarisation              on
polarisation_force        20.0
charge_correction         off

[intervals]
output                    1
non_bond                  {non_bond}
energy                    {energy}
trajectory                0

[files]
topology                  {topology}
final                     final.re
{energy_file}"""

CASES = {
    "benzene_geometric": {"topology": "benzene-vacuum.top", "variant": None},
    "benzene_arithmetic_synthetic": {"topology": "benzene-vacuum.top", "variant": "arithmetic"},
    "na_benzene_geometric": {"topology": "Na-benzene-vacuum.top", "variant": None},
    "na_benzene_arithmetic_synthetic": {"topology": "Na-benzene-vacuum.top", "variant": "arithmetic"},
    # 98-atom dual-topology ligand system (QGPU test data, rule 1). Without its
    # FEP file both ligand copies interact fully (energies ~ -1e11 kcal/mol),
    # so it is only a base for FEP cases; only the snapshot run is frozen.
    "dualtop_vacuum": {"topology": "dualtop_vacuum.top", "variant": None, "runs": [""], "fep_only": True},
}
RUN = {"steps": 20, "stepsize": 1.0, "temperature": 300.0, "tau": 100.0, "seed": 112}
# Near-NVE trajectory: Q always applies Berendsen scaling; with a 1e12 fs
# coupling time its factor differs from 1 by ~1e-13, far below F32 resolution.
# Only energies, x, v and total d are kept for these frames.
RUN_NVE = {"steps": 200, "stepsize": 0.5, "temperature": 300.0, "tau": 1e12, "seed": 112}
RUNS = {"": RUN, "_nve": RUN_NVE}

# FEP runs: all 12 benzene atoms are Q atoms. Each runs 100 near-NVE steps
# of 0.5 fs from the same initial state at three weight vectors. Component
# gradients (incl. unweighted per-state Q-Q/Q-P) are kept for frame 0 only.
RUN_FEP = {"steps": 100, "stepsize": 0.5, "temperature": 300.0, "tau": 1e12, "seed": 112}
LAMBDAS = {"a": (1.0, 0.0), "b": (0.0, 1.0), "mid": (0.5, 0.5)}


def fep_text(kind):
    """FEP inputs: the bundled identical-state file, or labelled synthetic ones.

    Synthetic state B removes every charge and gives hydrogens a smaller,
    weaker LJ type (HX), so B-A has electrostatic and van der Waals parts.
    Type columns: A_n B_n A_polar B_polar A_14 B_14 mass (geometric:
    sqrt(A), sqrt(B); arithmetic: R*, epsilon). Masses equal the topology's.
    """
    if kind.startswith("bundled"):
        return None
    if kind.startswith("na_sc_"):
        return na_softcore_fep_text(kind[6:], maximum=False)
    if kind.startswith("na_max_"):
        return na_softcore_fep_text(kind[7:], maximum=True)
    if kind.startswith("bz_sc_"):
        return benzene_softcore_fep_text(kind[6:])
    if kind.startswith("na_"):
        return na_fep_text(kind[3:])
    types = {"geometric": {"C": "1059.13 23.67 0.0 0.0 748.92 16.74", "H": "69.58 4.91 0.0 0.0 49.20 3.47",
                           "HX": "40.00 3.00 0.0 0.0 28.28 2.12"},
             "arithmetic": {"C": "1.99237 0.07 0.0 0.0 1.99237 0.035", "H": "1.35823 0.03 0.0 0.0 1.35823 0.015",
                            "HX": "1.20000 0.02 0.0 0.0 1.20000 0.01"}}[kind]
    masses = {"C": "12.0110", "H": "1.0080", "HX": "1.0080"}
    lines = ["! bendFEP synthetic perturbation (not a Q fixture): discharge benzene and",
             "! shrink hydrogen LJ in state B. Generated by scripts/qdyn_reference.py.",
             "[FEP]", "states 2", "", "[atoms]"] + [f"{k} {k}" for k in range(1, 13)]
    lines += ["", "[atom_types]"] + [f"{t} {v} {masses[t]}" for t, v in types.items()]
    lines += ["", "[change_charges]"] + [f"{k} {-0.115 if k <= 6 else 0.115:.4f} 0.0000" for k in range(1, 13)]
    lines += ["", "[change_atoms]"] + [f"{k} {'C' if k <= 6 else 'H'} {'C' if k <= 6 else 'HX'}" for k in range(1, 13)]
    return "\n".join(lines) + "\n"


def bonded_fep_text(kind, topology_text):
    """Synthetic two-state bonded change on all-Q benzene (not a Q fixture).

    Charges and atom types are equal in both states; state B stretches and
    softens every C-H bond, softens and narrows every C-C-H angle, changes
    the torsions involving H7 and one improper (central pair 7-1). qdyn's
    Q impropers are harmonic, so the redefined improper also changes form.
    """
    from q_topology import read as read_topology
    topology = BUILD / f"benzene_bonded_{kind}.top"
    topology.write_text(topology_text)
    top = read_topology(topology)
    types = {"geometric": {"C": "1059.13 23.67 0.0 0.0 748.92 16.74", "H": "69.58 4.91 0.0 0.0 49.20 3.47"},
             "arithmetic": {"C": "1.99237 0.07 0.0 0.0 1.99237 0.035",
                            "H": "1.35823 0.03 0.0 0.0 1.35823 0.015"}}[kind]
    hydrogens = {k for k in range(1, 13) if top.masses[top.iac[k - 1] - 1] < 4.0}
    lines = ["! bendFEP synthetic perturbation (not a Q fixture): two-state bonded changes.",
             "! Generated by scripts/qdyn_reference.py.", "[FEP]", "states 2", "", "[atoms]"]
    lines += [f"{k} {k}" for k in range(1, 13)]
    lines += ["", "[atom_types]"] + [f"{t} {v} {'1.0080' if t == 'H' else '12.0110'}" for t, v in types.items()]
    lines += ["", "[change_charges]"] + [f"{k} {top.charges[k - 1]:.4f} {top.charges[k - 1]:.4f}" for k in range(1, 13)]
    lines += ["", "[change_atoms]"] + [f"{k} {'H' if k in hydrogens else 'C'} {'H' if k in hydrogens else 'C'}"
                                       for k in range(1, 13)]
    lines += ["", "[bond_types]", "1 734.0 1.08", "2 600.0 1.12", "", "[change_bonds]"]
    lines += [f"{i} {j} 1 2" for i, j, _ in top.bonds if i in hydrogens or j in hydrogens]
    lines += ["", "[angle_types]", "1 70.0 120.0", "2 55.0 117.0", "", "[change_angles]"]
    lines += [f"{i} {j} {k} 1 2" for i, j, k, _ in top.angles if i in hydrogens or k in hydrogens]
    lines += ["", "[torsion_types]", "1 3.625 -2.0 180.0", "2 2.5 -2.0 180.0", "", "[change_torsions]"]
    seen = set()
    for i, j, k, l, code in top.torsions:
        if 7 in (i, l) and code == 2 and (i, j, k, l) not in seen:
            seen.add((i, j, k, l))
            lines.append(f"{i} {j} {k} {l} 1 2")
    lines += ["", "[improper_types]", "1 1.1 180.0", "2 2.0 180.0", "", "[change_impropers]"]
    lines += [f"{i} {j} {k} {l} 1 2" for i, j, k, l, _ in top.impropers if {j, k} == {7, 1}]
    return "\n".join(lines) + "\n"


def na_softcore_fep_text(kind, maximum):
    """Na+ discharge with softcore in state B: explicit alpha 20 A^6, or
    softcore_use_max_potential with a 30 kcal/mol maximum (synthetic)."""
    text = na_fep_text(kind)
    if maximum:
        text = text.replace("states 2", "states 2\nsoftcore_use_max_potential on")
        return text + "\n[softcore]\n1 0.0 30.0\n"
    return text + "\n[softcore]\n1 0.0 20.0\n"


def benzene_softcore_fep_text(kind):
    """Benzene discharge with Q-Q softcore: hydrogens get alpha 4 A^6 in
    state B (synthetic); Q-Q pairs take the larger value of the two atoms."""
    text = fep_text(kind)
    return text + "\n[softcore]\n" + "\n".join(f"{k} 0.0 {4.0 if k > 6 else 0.0}" for k in range(1, 13)) + "\n"


def na_fep_text(kind):
    """Synthetic Na+ discharge near benzene: state B has charge 0 and a weaker
    LJ attraction (SODX). Na (topology atom 13) is the only Q atom, so all its
    interactions are Q-ordinary pairs. Masses equal the topology's."""
    types = {"geometric": {"SOD": "1036.9613 6.8099 0.0 0.0 733.2424 4.8153",
                           "SODX": "1036.9613 3.0000 0.0 0.0 733.2424 2.1213"},
             "arithmetic": {"SOD": "1.60000 0.10 0.0 0.0 1.60000 0.05",
                            "SODX": "1.60000 0.03 0.0 0.0 1.60000 0.015"}}[kind]
    lines = ["! bendFEP synthetic perturbation (not a Q fixture): discharge Na+ and weaken",
             "! its LJ attraction in state B. Generated by scripts/qdyn_reference.py.",
             "[FEP]", "states 2", "", "[atoms]", "1 13", "", "[atom_types]"]
    lines += [f"{t} {v} 22.9898" for t, v in types.items()]
    lines += ["", "[change_charges]", "1 1.0 0.0", "", "[change_atoms]", "1 SOD SODX"]
    return "\n".join(lines) + "\n"


# Sampling windows for free-energy estimation (synthetic perturbations only):
# 4 ps per window at 1 fs with Berendsen coupling (tau 100 fs, 300 K), all
# windows starting from the same topology coordinates and seed-112 velocities.
# qdyn writes energies every 5 steps; qfep from the same archive analyses them.
RUN_WINDOWS = {"steps": 4000, "stepsize": 1.0, "temperature": 300.0, "tau": 100.0, "seed": 112, "energy": 5}
WINDOWS = [(1.0, 0.0), (0.75, 0.25), (0.5, 0.5), (0.25, 0.75), (0.0, 1.0)]
QFEP_KT = 0.596
# Window cases whose trajectories decorrelate from rustFEP's: Q's sampled
# configurations are frozen every FRAME_STRIDE steps for re-evaluation.
FRAME_WINDOWS = {"dualtop_bundled"}
FRAME_STRIDE = 25
QFEP_SKIP = 100
QFEP_SOURCES = ["sizes", "misc", "nrgy", "parse", "qfep"]


def write_energy_file(path, frames):
    """qdyn put_ene format: per state `i, q_energies` (15 binary64), then an
    empty off-diagonal record. Only lambda and total are nonzero here."""
    import struct
    out = bytearray()

    def record(body):
        out.extend(struct.pack("<i", len(body)) + body + struct.pack("<i", len(body)))
    for states in frames:
        for index, (lam, total) in enumerate(states, start=1):
            record(struct.pack("<i15d", index, lam, total, *([0.0] * 13)))
        record(b"")
    Path(path).write_bytes(bytes(out))


def synthetic_windows(seed=20261110):
    """Gaussian state energies with large, window-dependent gaps (kcal/mol).

    E_1 ~ N(0, 1); E_2 = E_1 + gap, gap ~ N(mu_w, sigma_w). This exercises
    qfep's estimators where they differ, without any dynamics."""
    import random
    rng = random.Random(seed)
    windows = []
    for k, (l1, l2) in enumerate(WINDOWS):
        mu, sigma = -4.0 + 1.5 * k, 0.8 + 0.3 * k
        frames = []
        for _ in range(600):
            e1 = rng.gauss(0.0, 1.0)
            frames.append([(l1, e1), (l2, e1 + rng.gauss(mu, sigma))])
        windows.append(frames)
    return windows


def qfep_input(files):
    return "\n".join([str(len(files)), "2 0", f"{QFEP_KT} {QFEP_SKIP}", "50", "10", "0.0", "0", "1 -1", *files]) + "\n"


FEP_CASES = {
    "benzene_qq_identical": {"base": "benzene_geometric", "fep": "bundled"},
    "benzene_fep_geometric_synthetic": {"base": "benzene_geometric", "fep": "geometric"},
    "benzene_fep_arithmetic_synthetic": {"base": "benzene_arithmetic_synthetic", "fep": "arithmetic"},
    "na_qp_identical": {"base": "na_benzene_geometric", "fep": "bundled_na"},
    "na_fep_geometric_synthetic": {"base": "na_benzene_geometric", "fep": "na_geometric"},
    "na_fep_arithmetic_synthetic": {"base": "na_benzene_arithmetic_synthetic", "fep": "na_arithmetic"},
    "benzene_bonded_geometric_synthetic": {"base": "benzene_geometric", "fep": "bonded_geometric"},
    "benzene_bonded_arithmetic_synthetic": {"base": "benzene_arithmetic_synthetic", "fep": "bonded_arithmetic"},
    "na_softcore_arithmetic_synthetic": {"base": "na_benzene_arithmetic_synthetic", "fep": "na_sc_arithmetic"},
    "na_maxpot_arithmetic_synthetic": {"base": "na_benzene_arithmetic_synthetic", "fep": "na_max_arithmetic"},
    "benzene_softcore_geometric_synthetic": {"base": "benzene_geometric", "fep": "bz_sc_geometric"},
    # Real Q FEP input (QGPU test data): dual-topology 1h1q -> 28 ligand
    # perturbation in vacuum, all 98 atoms Q atoms, explicit softcore (its
    # max-potential option is misspelled; see q_fep.py). Frames are
    # thinned to steps 0-10 and every 10th step.
    "dualtop_bundled": {"base": "dualtop_vacuum", "fep": "bundled_dualtop",
                        "keep_steps": set(range(11)) | set(range(0, 101, 10))},
}
SAMPLED = ["benzene_fep_geometric_synthetic", "benzene_fep_arithmetic_synthetic",
           "na_fep_geometric_synthetic", "na_fep_arithmetic_synthetic",
           "na_softcore_arithmetic_synthetic", "na_maxpot_arithmetic_synthetic", "dualtop_bundled"]


def sha(data):
    return hashlib.sha256(data if isinstance(data, bytes) else Path(data).read_bytes()).hexdigest()


def git(q, *args, text=True):
    return subprocess.run(["git", "-C", str(q), *args], check=True, capture_output=True, text=text).stdout


def export(q, directory):
    # Fortran sources from the reference revision, test data from DATA_REVISION.
    for rev, paths in ((REVISION, ["src/q6"]), (DATA_REVISION, ["test/data/topology", "test/data/inputs"])):
        archive = git(q, "archive", rev, *paths, text=False)
        with tarfile.open(fileobj=io.BytesIO(archive)) as bundle:
            bundle.extractall(directory, filter="data")


def build(q, *, extra_patch=None, planar_dir=None):
    # Rebuilt in place: the archive overwrites the (patched) sources, objects
    # are recompiled and each run rewrites its own files. Nothing is removed.
    directory = planar_dir or BUILD
    directory.mkdir(parents=True, exist_ok=True)
    export(q, directory)
    patches = [PATCH] if extra_patch is None else [PATCH, extra_patch]
    if planar_dir:
        patches.append(PLANAR_PATCH)
    for patch in patches:
        subprocess.run(["patch", "-p1", "-i", str(patch)], cwd=directory, check=True, capture_output=True)
    compiler = shutil.which(os.environ.get("FC", "gfortran"))
    src = directory / "src/q6"
    for name in SOURCES:
        subprocess.run([compiler, *FLAGS, "-c", f"{name}.f90"], cwd=src, check=True, capture_output=True)
    link = []
    if platform.system() == "Darwin":
        sdk = subprocess.check_output(["xcrun", "--show-sdk-path"], text=True).strip()
        link = ["-isysroot", sdk, "-L" + str(Path(sdk) / "usr/lib")]
    subprocess.run([compiler, *FLAGS, *[f"{n}.o" for n in SOURCES], *link, "-o", "qdyn"],
                   cwd=src, check=True, capture_output=True)
    return src / "qdyn", {
        "compiler": subprocess.check_output([compiler, "--version"], text=True).splitlines()[0],
        "flags": FLAGS, "platform": platform.platform(), "patch_sha256": sha(PATCH),
        **({"extra_patch_sha256": sha(extra_patch)} if extra_patch else {}),
        **({"q_planar_patch_sha256": sha(PLANAR_PATCH)} if planar_dir else {})}


def planar_build(q, directory=PLANAR_BUILD, *, sign_patch=None):
    """Keep the dump-only build and its manifest independent of #49."""
    executable, info = build(q, extra_patch=sign_patch, planar_dir=directory)
    hashes = {key: info[key] for key in ("patch_sha256", "q_planar_patch_sha256")}
    if sign_patch:
        hashes["qimproper_sign_patch_sha256"] = info["extra_patch_sha256"]
    return executable, hashes


def _replace_array(lines, header, values):
    start = next(k for k, line in enumerate(lines) if line.strip() == header)
    n = len(values)
    count, end = 0, start + 1
    while count < n:
        count += len(lines[end].split())
        end += 1
    formatted = [" ".join(f"{v:9.5f}" for v in values[k:k + 8]) for k in range(0, n, 8)]
    return lines[:start + 1] + formatted + lines[end:]


def arithmetic_variant(text):
    """Synthetic rule-2 variant: same topology, LJ sets replaced by R*/epsilon
    (types chosen by mass: H < 4, Na > 20, otherwise C)."""
    lines = text.splitlines()
    k = next(i for i, line in enumerate(lines) if "vdW combination rule" in line)
    lines[k] = lines[k].replace("1 = vdW", "2 = vdW", 1)
    m = next(i for i, line in enumerate(lines) if line.strip() == "Masses:")
    masses = []
    i = m + 1
    while len(masses) < 114:
        masses.extend(float(v) for v in lines[i].split())
        i += 1
    kinds = ["H" if mass < 4.0 else "Na" if mass > 20.0 else "C" for mass in masses]
    radius = [ARITHMETIC[k][0] for k in kinds]
    eps = [ARITHMETIC[k][1] for k in kinds]
    for name, values in [("sqrt (Aii) normal:", radius), ("sqrt (Bii) normal:", eps),
                         ("sqrt (Aii) polar:", radius), ("sqrt (Bii) polar:", eps),
                         ("sqrt (Aii) 1-4:", radius), ("sqrt (Bii) 1-4:", [e / 2 for e in eps])]:
        lines = _replace_array(lines, name, values)
    return "\n".join(lines) + "\n"


def switch_variant(text):
    """Synthetic: set the topology's switch-atom flag (charge-group line) to 1,
    so Q uses nbpplist/nbpwlist instead of the any-atom lists."""
    lines = text.splitlines()
    hits = [k for k, line in enumerate(lines) if "No. of charge groups" in line]
    if len(hits) != 1:
        raise RuntimeError("Charge-group header line not found")
    words = lines[hits[0]].split()
    if words[2] != "0":
        raise RuntimeError("Switch-atom flag is not 0")
    lines[hits[0]] = lines[hits[0]].replace(f"{words[1]:>8}{words[2]:>8}", f"{words[1]:>8}{'1':>8}", 1)
    if lines[hits[0]].split()[2] != "1":
        raise RuntimeError("Switch-atom flag edit failed")
    return "\n".join(lines) + "\n"


def fep_for(spec, case):
    """FEP file text for a FEP case: bundled QGPU file or a synthetic one."""
    if spec["fep"].startswith("bonded_"):
        text = (BUILD / "test/data/topology" / case["topology"]).read_text()
        if case["variant"] == "arithmetic":
            text = arithmetic_variant(text)
        return bonded_fep_text(spec["fep"][7:], text)
    fep = fep_text(spec["fep"])
    if fep is None:
        bundled = {"bundled": "FEP_benzene.fep", "bundled_na": "FEP_Na.fep",
                   "bundled_dualtop": "dualtop.fep"}[spec["fep"]]
        fep = (BUILD / "test/data/inputs" / bundled).read_text()
    return fep


def sc_lookup_digest(entries):
    """SHA-256 of the canonical nonzero sc_lookup listing (iq col state repr)."""
    text = "".join(f"{a} {b} {c} {float(v)!r}\n" for a, b, c, v in sorted(entries))
    return hashlib.sha256(text.encode()).hexdigest()


def parse_dump(text):
    lines = text.splitlines()
    pos = 0

    def take():
        nonlocal pos
        pos += 1
        return lines[pos - 1]

    natom, nat_solute, rule = map(int, take().split()[1:])
    stride, minimal, solvated = map(int, take().split()[1:])
    excl = [int(take()) for _ in range(int(take().split()[1]))]
    npair = int(take().split()[1])
    pairs = [list(map(int, take().split())) for _ in range(npair)]
    qatoms = None
    if pos < len(lines) and lines[pos].startswith("NQAT"):
        nqat, nstates = map(int, take().split()[1:])
        iqseq = list(map(int, take().split()))
        lambdas = [float(v) for v in take().split()[1:]]
        qq = []
        for _ in range(nstates):
            words = take().split()
            qq.append([[int(w[0]), int(w[1]), int(w[2]), int(w[3]), float(w[4])]
                       for w in (take().split() for _ in range(int(words[2])))])
        nqp = int(take().split()[1])
        qp = [list(map(int, take().split())) for _ in range(nqp)]
        words = take().split()
        assert words[0] == "SCLOOKUP"
        sc = []
        while lines[pos] != "END":
            w = take().split()
            sc.append([int(w[0]), int(w[1]), int(w[2]), float(w[3])])
        take()
        qatoms = {"nqat": nqat, "nstates": nstates, "iqseq": iqseq, "lambdas": lambdas,
                  "nbqq": qq, "nbqp": qp, "natyps": int(words[2]), "sc_lookup": sc}

    def vectors():
        values = []
        while len(values) < 3 * natom:
            values.extend(float(v) for v in take().split())
        return [values[3 * k:3 * k + 3] for k in range(natom)]

    frames = []
    E2 = ["pw_el", "pw_vdw", "ww_el", "ww_vdw", "w_bond", "w_angle", "w_torsion", "w_improper", "r_fix", "r_shell",
          "r_protein", "r_solvent_radial", "r_water_pol"]
    COUNTS = ["nbpp", "nbpw", "nbww", "nbww_true", "nbqp", "nbqw"]
    EQKEYS = ["lambda", "total", "q_bond", "q_angle", "q_torsion", "q_improper", "qq_el", "qq_vdw", "qp_el", "qp_vdw",
              "qw_el", "qw_vdw", "restraint"]
    while pos < len(lines):
        step = int(take().split()[1])
        e = [float(v) for v in take().split()[1:]]
        frame = {"step": step, "energies": dict(zip(
            ["pp_el", "pp_vdw", "bond", "angle", "torsion", "improper", "restraint", "lrf", "potential", "qx"], e))}
        w = take().split()
        assert w[0] == "E2"
        frame["energies"].update(zip(E2, map(float, w[1:14])))
        frame["pair_counts"] = dict(zip(COUNTS, map(int, w[14:20])))
        if minimal:
            full = True
            if lines[pos].startswith("T "):                # light mode: temperatures every step
                w = take().split()
                full = w[1] == "1"
                frame["temperatures"] = dict(zip(["Tfree", "Tfree_solute", "Tfree_solvent"], map(float, w[2:5])))
            if full:
                assert take().strip() == "X"
                frame["x"] = vectors()
            if pos < len(lines) and lines[pos].startswith("WSHELL"):      # light mode, no coordinates
                w = take().split()
                frame["wshell"] = []
                for _ in range(int(w[1])):
                    w = take().split()
                    frame["wshell"].append(dict(zip(["n_insh", "rout", "dr", "cstb", "theta_corr", "avtheta",
                                                     "avn_insh"], [int(w[0])] + [float(v) for v in w[1:]])))
                if pos < len(lines) and lines[pos].startswith("SHAKE"):
                    w = [int(v) for v in take().split()[1:]]
                    frame["shake"] = dict(zip(["constraints", "molecules", "ndegf", "ndegfree", "last"], w[:5]),
                                          initial=w[5:7])
            elif pos < len(lines) and lines[pos].strip() == "V":
                take()
                frame["v"] = vectors()
                assert take().strip() == "D"
                frame["d"] = vectors()
                w = take().split()
                assert w[0] == "WSHELL"
                frame["wshell"] = []
                for _ in range(int(w[1])):
                    w = take().split()
                    frame["wshell"].append(dict(zip(["n_insh", "rout", "dr", "cstb", "theta_corr", "avtheta",
                                                     "avn_insh"], [int(w[0])] + [float(v) for v in w[1:]])))
                if pos < len(lines) and lines[pos].startswith("SHAKE"):
                    w = [int(v) for v in take().split()[1:]]
                    frame["shake"] = dict(zip(["constraints", "molecules", "ndegf", "ndegfree", "last"], w[:5]),
                                          initial=w[5:7])
            frame["eq"] = []
            for _ in range(qatoms["nstates"] if qatoms else 0):
                w = take().split()
                frame["eq"].append(dict(zip(EQKEYS, map(float, w[2:]))))
            frames.append(frame)
            continue
        for key in ["X", "V", "D"]:
            assert take().strip() == key
            frame[key.lower()] = vectors()
        for key in ["DNB", "DBOND", "DANGLE", "DTORSION", "DIMPROPER"]:
            words = take().split()
            assert words[0] == key
            frame[key.lower()] = {"energy": [float(v) for v in words[1:]], "gradient": vectors()}
        if pos < len(lines) and lines[pos].startswith("DLRF"):
            words = take().split()
            frame["dlrf"] = {"energy": [float(v) for v in words[1:]], "gradient": vectors()}
        if solvated:
            for key in ["DPW", "DWW", "DWBONDED", "DFIXSHELL", "DRADIAL", "DWATPOL"]:
                words = take().split()
                assert words[0] == key
                frame[key.lower()] = {"energy": [float(v) for v in words[1:]], "gradient": vectors()}
        if qatoms:
            frame["eq"] = []
            for _ in range(qatoms["nstates"]):
                w = take().split()
                assert w[0] == "EQ"
                frame["eq"].append(dict(zip(["lambda", "total", "q_bond", "q_angle", "q_torsion", "q_improper",
                                             "qq_el", "qq_vdw", "qp_el", "qp_vdw", "qw_el", "qw_vdw",
                                             "restraint"], map(float, w[2:]))))
            frame["dqq"], frame["dqp"] = [], []
            for _ in range(qatoms["nstates"]):
                for key in ["DQQ", "DQP"]:
                    w = take().split()
                    assert w[0] == key
                    frame[key.lower()].append({"energy": [float(v) for v in w[2:]], "gradient": vectors()})
        frames.append(frame)
    out = {"natom": natom, "nat_solute": nat_solute, "rule": rule, "excluded_atoms": excl, "pairs": pairs,
           "frames": frames}
    if qatoms:
        out["qatoms"] = qatoms
    return out


def run_case(executable, q, name, case, run=RUN, fep=None, lambdas=None, dump=True, dump_env=None,
             *, build_dir=None):
    root = build_dir or BUILD
    directory = root / "runs" / name
    directory.mkdir(parents=True, exist_ok=True)
    source = root / "test/data/topology" / case["topology"]
    text = source.read_text()
    if case["variant"] == "arithmetic":
        text = arithmetic_variant(text)
    if case["variant"] == "switch":
        text = switch_variant(text)
    topology = directory / "system.top"
    topology.write_text(text)
    inp = MD_INPUT.format(topology="system.top", energy=run.get("energy", 0),
                          energy_file="energy                    run.en\n" if run.get("energy") else "",
                          cutoff=run.get("cutoff", 99.0), non_bond=run.get("non_bond", 1),
                          lrf=run.get("lrf", "off"),
                          separate="separate_scaling          on\n" if run.get("separate") else "",
                          **dict(zip(("shake_solvent", "shake_hydrogens", "shake_solute"),
                                     ("on" if flag else "off" for flag in run.get("shake", (0, 0, 0))))),
                          **{k: v for k, v in run.items() if k not in ("energy", "cutoff", "non_bond", "lrf", "shake", "separate", "restart")})
    if run.get("restart"):
        # Continue from a Q restart file: no Maxwell velocities, no initial shaking.
        shutil.copyfile(run["restart"], directory / "restart.re")
        kept = [line for line in inp.splitlines() if not line.startswith(("random_seed", "initial_temperature"))]
        inp = "\n".join(kept).replace("final                     final.re",
                                      "restart                   restart.re\nfinal                     final.re") + "\n"
    if fep is not None:
        (directory / "system.fep").write_text(fep)
        inp += "fep                       system.fep\n\n[lambdas]\n" + " ".join(f"{l:.3f}" for l in lambdas) + "\n"
    if case.get("restraints"):
        inp += "\n" + (root / "test/data/inputs" / case["restraints"]).read_text()
    (directory / "run.inp").write_text(inp)
    env = dict(os.environ, BENDFEP_DUMP="dump.txt", **(dump_env or {})) if dump else dict(os.environ)
    log = subprocess.run([str(executable), "run.inp"], cwd=directory, env=env, text=True,
                         capture_output=True, timeout=3600)
    (directory / "qdyn.log").write_text(log.stdout)
    if log.returncode or "terminated normally" not in log.stdout:
        raise RuntimeError(f"qdyn failed for {name}:\n{log.stdout[-3000:]}{log.stderr}")
    if not dump:
        return text, inp, None
    return text, inp, parse_dump((directory / "dump.txt").read_text())


# Solvated static gate (QGPU thrombin test data, arithmetic rule, sphere 25 A,
# 104 dual-topology Q atoms, 99 A cutoffs). Q ships no thrombin MD input; this
# one uses MD_INPUT with the bundled FEP file and restraints at lambda 0.5.
# Full dumps every THROMBIN_STRIDE steps; rustFEP re-evaluates Q's frames.
THROMBIN = {"topology": "thrombin.top", "variant": None, "restraints": "restraints_thrombin.inp"}
THROMBIN_FEP = "FEPm_thrombin.fep"
THROMBIN_RUN = {"steps": 20, "stepsize": 0.1, "temperature": 300.0, "tau": 100.0, "seed": 112}
THROMBIN_STRIDE = 10
THROMBIN_LAMBDAS = (0.5, 0.5)


def pair_digest(pairs):
    """SHA-256 of the canonical solute pair listing `i j class` (i < j, sorted)."""
    text = "".join(f"{i} {j} {c}\n" for i, j, c in sorted((min(i, j), max(i, j), c) for i, j, c in pairs))
    return hashlib.sha256(text.encode()).hexdigest()


def thrombin(executable, q):
    """Freeze Q's thrombin frames: energies, pair-list identity, solute
    coordinates and component gradients (binary64, little endian).

    Per frame the binary file holds x for all atoms; for solute atoms the
    solute-solute pair gradient and the bond, angle, torsion and improper
    gradients; then for all atoms Q's solute-water (DPW), water-water (DWW)
    and solvent bonded (DWBONDED) gradients, and the weighted Q-atom
    nonbonded gradient (Q-Q + Q-ordinary + Q-water): sum_s lambda_s DQP_s on
    ordinary solute atoms, DNB - DPW - DWW on waters and DNB - DPW - DWW +
    sum_s lambda_s DQQ_s on Q atoms (pp and pw vanish there; Q's
    pot_energy_nonbonds, hence DNB, excludes Q-Q). The pair gradient is DNB - DPW - sum_s lambda_s DQP_s, valid on
    ordinary solute atoms (Q-Q, Q-water and water-water never touch them); it
    is stored as NaN on Q atoms."""
    import struct
    sys.path.insert(0, str(ROOT / "scripts/reference"))
    import q_fep
    import q_topology
    fep = (BUILD / "test/data/inputs" / THROMBIN_FEP).read_text()
    text, inp, dump = run_case(executable, q, "thrombin_mid", THROMBIN, THROMBIN_RUN, fep, THROMBIN_LAMBDAS,
                               dump_env={"BENDFEP_DUMP_STRIDE": str(THROMBIN_STRIDE)})
    top = q_topology.read(BUILD / "runs/thrombin_mid/system.top")
    qatoms = dump["qatoms"]["iqseq"]
    python = q_topology.ordinary_pairs(top, qatoms=qatoms)
    q_pairs = {(min(i, j), max(i, j)): c for i, j, c in dump["pairs"]}
    if len(q_pairs) != len(dump["pairs"]) or q_pairs != python:
        raise RuntimeError("Python solute pair list differs from Q's nbpp")
    feps = BUILD / "runs/thrombin_mid/system.fep"
    qf = q_fep.read(feps)
    if sorted(q_fep.qp_pairs(top, qf)) != sorted(tuple(p) for p in dump["qatoms"]["nbqp"]):
        raise RuntimeError("Python Q-ordinary list differs from Q's nbqp")
    for mine, theirs in zip(q_fep.qq_pairs(top, qf), dump["qatoms"]["nbqq"]):
        if sorted(mine) != sorted((min(a, c), max(a, c), code, sc) for a, _, c, code, sc in theirs):
            raise RuntimeError("Python Q-Q list differs from Q's nbqq")
    if sorted(dump["excluded_atoms"]) != sorted(top.excluded):
        raise RuntimeError("Topology excluded atoms differ from Q's")
    counts = {f["step"]: f["pair_counts"] for f in dump["frames"]}
    if any(c["nbpp"] != len(q_pairs) for c in counts.values()):
        raise RuntimeError("Solute pair count changes between frames")
    lam = dump["qatoms"]["lambdas"]
    n = dump["nat_solute"]
    qset = set(qatoms)
    values = []
    for f in dump["frames"]:
        values += [v for atom in f["x"] for v in atom]
        pp = [[f["dnb"]["gradient"][k][c] - f["dpw"]["gradient"][k][c]
               - sum(l * d["gradient"][k][c] for l, d in zip(lam, f["dqp"])) for c in range(3)]
              if k + 1 not in qset else [math.nan] * 3 for k in range(n)]
        values += [v for atom in pp for v in atom]
        for key in ["dbond", "dangle", "dtorsion", "dimproper"]:
            values += [v for atom in f[key]["gradient"][:n] for v in atom]
        for key in ["dpw", "dww", "dwbonded"]:
            values += [v for atom in f[key]["gradient"] for v in atom]
        for k in range(dump["natom"]):
            if k < n and k + 1 not in qset:
                g = [sum(l * d["gradient"][k][c] for l, d in zip(lam, f["dqp"])) for c in range(3)]
            else:
                g = [f["dnb"]["gradient"][k][c] - f["dpw"]["gradient"][k][c] - f["dww"]["gradient"][k][c]
                     + (sum(l * d["gradient"][k][c] for l, d in zip(lam, f["dqq"])) if k + 1 in qset else 0.0)
                     for c in range(3)]
            values += g
    target = REFERENCE / "solvated"
    target.mkdir(exist_ok=True)
    (target / "thrombin_mid.f64").write_bytes(struct.pack(f"<{len(values)}d", *values))
    (target / "thrombin_mid.fep").write_text(fep)
    (target / "thrombin.top").write_text(text)
    frames = [{"step": f["step"], "energies": f["energies"], "pair_counts": f["pair_counts"], "eq": f["eq"],
               "component_energies": {k: f[k]["energy"] for k in ["dnb", "dbond", "dangle", "dtorsion", "dimproper",
                                                                   "dpw", "dww", "dwbonded"]}} for f in dump["frames"]]
    record = {"case": "thrombin_mid", "q_revision": REVISION, "source_topology": "test/data/topology/thrombin.top",
              "source_topology_blob": git(q, "rev-parse", f"{DATA_REVISION}:test/data/topology/thrombin.top").strip(),
              "topology_sha256": sha(text.encode()), "fep_sha256": sha(fep.encode()), "input": inp,
              "run": THROMBIN_RUN, "dump_stride": THROMBIN_STRIDE, "lambdas": lam,
              "natom": dump["natom"], "nat_solute": n, "rule": dump["rule"], "qatoms": qatoms,
              "excluded_atoms": dump["excluded_atoms"], "nbpp": len(q_pairs),
              "nbpp_sha256": pair_digest(dump["pairs"]), "nbqp": len(dump["qatoms"]["nbqp"]),
              "nbqq": [len(s) for s in dump["qatoms"]["nbqq"]],
              "nbqp_sha256": hashlib.sha256(repr(sorted(tuple(p) for p in dump["qatoms"]["nbqp"])).encode()).hexdigest(),
              "nbqq_sha256": [hashlib.sha256(repr(sorted((min(a, c), max(a, c), code, sc) for a, _, c, code, sc in q))
                                             .encode()).hexdigest() for q in dump["qatoms"]["nbqq"]],
              "sc_lookup_count": len(dump["qatoms"]["sc_lookup"]),
              "sc_lookup_sha256": sc_lookup_digest(dump["qatoms"]["sc_lookup"]),
              "binary": {"file": "thrombin_mid.f64", "sha256": sha(target / "thrombin_mid.f64"),
                         "layout": "per frame: x [natom][3]; pp, bond, angle, torsion, improper "
                                   "gradients [nat_solute][3]; pw, ww, solvent bonded gradients "
                                   "[natom][3]; weighted Q nonbonded gradient [natom][3]; float64 little endian"},
              "frames": frames}
    (target / "thrombin_mid.json").write_text(json.dumps(record, indent=1) + "\n")
    print(f"thrombin_mid: {len(frames)} frames, {len(q_pairs)} solute pairs")
    thrombin_restraints(dump, top, inp, target)


# Restraint-gradient closure: D minus every dumped component must vanish on
# atoms outside the sequence/distance restraints (relative to the gross sum).
CLOSURE_TOL = 1e-12


def startup_log(text):
    """Effective restraint settings echoed by qdyn (the input template's
    `polarisation*` keys are not Q's spelling, so Q uses its defaults)."""
    import re
    def value(pattern):
        m = re.search(pattern, text)
        if not m:
            raise RuntimeError(f"qdyn log lacks {pattern!r}")
        return m.group(1)
    return {"rexcl_i": float(value(r"Radius of inner restrained shell\s*=\s*(\S+)")),
            "fk_pshell": float(value(r"Shell restraint force constant\s*=\s*(\S+)")),
            "nshellats": int(value(r"Found\s+(\d+) solute atoms in the restrained shell")),
            "rwat": float(value(r"Target water sphere radius\s*=\s*(\S+)")),
            "fk_wsphere": float(value(r"Surface inward harmonic force constant\s*=\s*(\S+)")),
            "Dwmz_printed": float(value(r"Surface attraction well depth\s*=\s*(\S+)")),
            "awmz_printed": float(value(r"Surface attraction well width\s*=\s*(\S+)")),
            "water_polarization": value(r"Water polarization restraints\s*:\s*(.+)").strip(),
            "fkwpol": float(value(r"Radial polarization force constant\s*=\s*(\S+)")),
            "fkwpol_defaulted": "Solvent polarization force constant set to default" in text,
            "initial_Tfree_printed": float(value(r"Initial temperatures are : Ttot =\s*\S+ Tfree =\s*(\S+)"))}


def thrombin_restraints(dump, top, inp, target):
    """Freeze Q's restraint terms on the thrombin frames (thrombin_restraints.*).

    Per frame, [natom][3] binary64: V; Q's total D; the fix+shell, solvent
    radial and water polarisation gradients (DFIXSHELL, DRADIAL, DWATPOL); and
    the sequence+distance (p_restrain) gradient, which Q does not dump: the
    residual D - (DNB + sum_s lambda_s DQQ_s + DBOND + DANGLE + DTORSION +
    DIMPROPER + DWBONDED + DFIXSHELL + DRADIAL + DWATPOL). Q-atom bonded terms
    are zero here (checked), LRF is off. The residual is checked to vanish
    outside the restrained atoms; the JSON records Tfree from V (temperature()
    semantics) and Q's startup echo."""
    import struct
    import numpy as np
    sys.path.insert(0, str(ROOT / "scripts/reference"))
    import q_restraints
    log = startup_log((BUILD / "runs/thrombin_mid/qdyn.log").read_text())
    seq, dist = q_restraints.read_restraints(inp)
    restrained = set()
    for i, j, *_ in seq:
        restrained |= set(range(i, j + 1))
    for i, j, *_ in dist:
        restrained |= {i, j}
    lam = dump["qatoms"]["lambdas"]
    mask = np.array([k + 1 not in restrained for k in range(dump["natom"])])
    values, frames = [], []
    for f in dump["frames"]:
        if any(abs(e[k]) for e in f["eq"] for k in ["q_bond", "q_angle", "q_torsion", "q_improper"]):
            raise RuntimeError("Q-atom bonded energy is nonzero; the residual would omit it")
        parts = [np.array(f[k]["gradient"]) for k in ["dnb", "dbond", "dangle", "dtorsion", "dimproper",
                                                        "dwbonded", "dfixshell", "dradial", "dwatpol"]]
        parts += [l * np.array(d["gradient"]) for l, d in zip(lam, f["dqq"])]
        total = np.array(f["d"])
        residual = total - sum(parts)
        gross = np.abs(total) + sum(np.abs(p) for p in parts)
        closure = float(np.max(np.abs(residual[mask]) / np.maximum(gross[mask], 1e-300)))
        if closure > CLOSURE_TOL:
            raise RuntimeError(f"Gradient closure fails at step {f['step']}: {closure}")
        for a in [f["v"], f["d"], f["dfixshell"]["gradient"], f["dradial"]["gradient"], f["dwatpol"]["gradient"],
                  residual]:
            values += [float(v) for row in np.asarray(a) for v in row]
        frames.append({"step": f["step"], "Tfree": q_restraints.tfree(top, f["v"]),
                       "closure_max_relative": closure,
                       "residual_max_unrestrained": float(np.max(np.abs(residual[mask]))),
                       "component_energies": {k: f[k]["energy"] for k in ["dfixshell", "dradial", "dwatpol"]}})
    (target / "thrombin_restraints.f64").write_bytes(struct.pack(f"<{len(values)}d", *values))
    record = {"case": "thrombin_mid", "q_revision": REVISION, "startup": log,
              "sequence_restraints": seq, "distance_restraints": dist,
              "binary": {"file": "thrombin_restraints.f64", "sha256": sha(target / "thrombin_restraints.f64"),
                         "layout": "per frame: v, D, DFIXSHELL, DRADIAL, DWATPOL, p_restrain residual "
                                   "[natom][3]; float64 little endian"},
              "frames": frames}
    (target / "thrombin_restraints.json").write_text(json.dumps(record, indent=1) + "\n")
    print(f"thrombin_restraints: closure {max(f['closure_max_relative'] for f in frames):.2e}, "
          f"Tfree {[round(f['Tfree'], 2) for f in frames]}")


# Restrained dynamics gate: Q's own trajectory with per-step state. The run
# has one step more than the gate so that the state after the last gated step
# (x, half-step v) is dumped by the following force call.
DYNAMICS_STEPS = 120
DYNAMICS_SEGMENT = 20
DYNAMICS_TOL = 1e-9


LRF_TOL = 1e-8


SHAKE_TOL = 1e-10


def thrombin_dynamics(executable, q, name="thrombin_dynamics", steps=DYNAMICS_STEPS, extra=None,
                      segment=DYNAMICS_SEGMENT):
    """Freeze Q's thrombin trajectory (`name`.*; `extra` adds run settings
    such as cutoffs, then each list-update step also records the Python
    group-pair counts and cutoff margin, checked against Q's atom-pair
    counts): per step the
    energies, Tfree and kinetic energy of the velocities entering the step
    (temperature() semantics), the shell state after the force call, and
    from Q's coordinates the smallest rc margin and within-shell theta gap;
    x, v, D at every DYNAMICS_SEGMENT steps (binary64). Checks at every step
    that the Python Q-arithmetic plan reproduces Q's shell state bitwise and
    Q's water polarisation and radial energies.

    With `shake` (solvent, hydrogens, solute flags) in `extra`, also checked:
    Q's constraint and degree-of-freedom counts against scripts/reference/q_shake.py,
    Q's step-0 coordinates against the replica's x-shaking of the topology
    coordinates, and at every step the replica's update (Berendsen factor,
    leap-frog, SHAKE, velocities) of Q's state against Q's next state, with
    equal iteration totals. Each frame records Q's iteration total of that
    step's SHAKE call and the smallest relative distance of a convergence
    decision from its threshold."""
    import struct
    import numpy as np
    sys.path.insert(0, str(ROOT / "scripts/reference"))
    import q_restraints
    import q_topology
    from q_num import f32
    fep = (BUILD / "test/data/inputs" / THROMBIN_FEP).read_text()
    run = dict(THROMBIN_RUN, steps=steps + 1, **(extra or {}))
    text, inp, dump = run_case(executable, q, name, THROMBIN, run, fep, THROMBIN_LAMBDAS,
                               dump_env={"BENDFEP_DUMP_STRIDE": "1", "BENDFEP_DUMP_MINIMAL": "1",
                                         "BENDFEP_DUMP_STATE": "1"})
    top = q_topology.read(BUILD / f"runs/{name}/system.top")
    if text != (REFERENCE / "solvated/thrombin.top").read_text():
        raise RuntimeError("Dynamics topology differs from the frozen thrombin topology")
    log = startup_log((BUILD / f"runs/{name}/qdyn.log").read_text())
    k, depth, width = q_restraints.radial_parameters(top.sphere["rwat"], log["fk_wsphere"])
    mass = q_restraints.masses(top)
    centre = np.array(top.sphere["xwcent"])
    cons, ndegfree, shake_record = None, None, None
    if run.get("shake"):
        import q_shake
        cons = q_shake.constraints(top, *map(bool, run["shake"]))
        ndegfree, mols, winv = cons["ndegfree"], cons["molecules"], q_shake.winv(top)
        empty = sum(1 for m in mols if not m)
        dt = q_shake.Q_TIME_UNIT * run["stepsize"]
        split = (top.nat_solute, ndegfree - cons["ndegfree_solvent"], cons["ndegfree_solvent"]) \
            if run.get("separate") else None
        if split and 0 in split[1:]:
            raise RuntimeError("Q turns separate scaling off when a degree-of-freedom count is zero")
        first = dump["frames"][0]
        if [first["shake"][key] for key in ("constraints", "molecules", "ndegf", "ndegfree")] != \
                [cons[key] for key in ("count", "listed_molecules", "ndegf", "ndegfree")]:
            raise RuntimeError(f"Python SHAKE setup differs from Q's: {first['shake']}")
        x0, total, margin = q_shake.shake(top.coordinates, top.coordinates, mols, winv)
        shake_record = {"flags": list(run["shake"]), "constraints": cons["count"],
                        "listed_molecules": cons["listed_molecules"], "empty_molecules": empty,
                        "removed_bonds": len(cons["bonds"]), "cleared_angles": len(cons["angles"]),
                        "ndegf": cons["ndegf"], "ndegfree": ndegfree,
                        **({"separate": {"nat_solute": split[0], "ndegfree_solute": split[1],
                                         "ndegfree_solvent": split[2]}} if split else {}),
                        "initial_iterations": first["shake"]["initial"],
                        "initial_x_margin": margin,
                        "initial_x_error": float(np.abs(x0 - np.array(first["x"])).max()),
                        "initial_x_shift": float(np.abs(x0 - np.array(top.coordinates)).max())}
        if total + empty != first["shake"]["initial"][0] or shake_record["initial_x_error"] > SHAKE_TOL:
            raise RuntimeError(f"Python initial x-shaking differs from Q's: {total + empty}, {shake_record}")
    keys = ["theta_corr", "avtheta", "avn_insh"]
    state, frames, values, worst = None, [], [], {"watpol": 0.0, "radial": 0.0}
    for index, f in enumerate(dump["frames"]):
        step = f["step"]
        x, v = np.array(f["x"]), np.array(f["v"])
        tfree = q_restraints.tfree(top, v, ndegfree)
        plan, ws = q_restraints.watpol_plan(top, x, step, log["fkwpol"], state=state)
        mine = [{key: float(s[key]) for key in keys} | {"n_insh": s["n_insh"]} for s in plan["state"]]
        theirs = [{key: s[key] for key in keys} | {"n_insh": s["n_insh"]} for s in f["wshell"]]
        if mine != theirs:
            raise RuntimeError(f"Python shell state differs from Q's at step {step}: {mine} vs {theirs}")
        state = {key: [s[key] for s in f["wshell"]] for key in keys}
        u, _ = q_restraints.watpol(top, x, plan, ws, log["fkwpol"])
        worst["watpol"] = max(worst["watpol"], abs(math.fsum(u) - f["energies"]["r_water_pol"]))
        u, _, _ = q_restraints.radial(top, x, tfree, k, depth, width)
        worst["radial"] = max(worst["radial"], abs(math.fsum(u) - f["energies"]["r_solvent_radial"]))
        limits = sorted({float(f32(s["rout"])) for s in f["wshell"]}
                        | {float(f32(f["wshell"][-1]["rout"] - f["wshell"][-1]["dr"]))})
        rc = np.array([np.linalg.norm(x[o - 1] - centre) for o, _, _ in ws if o not in top.excluded])
        margin = float(min(np.abs(rc - limit).min() for limit in limits))
        gap = min((float(np.diff(sorted(plan["angles"][i] for i in g)).min()) for g in plan["groups"] if len(g) > 1),
                  default=math.inf)
        frames.append({"step": step, "energies": f["energies"], "eq": f["eq"], "Tfree": tfree,
                       "kinetic": math.fsum(0.5 * mass * (v * v).sum(1)), "wshell": f["wshell"],
                       "rc_margin": margin, "theta_gap": gap})
        if cons and index + 1 < len(dump["frames"]):
            after = dump["frames"][index + 1]
            xs, vs, total, decision, shift = q_shake.step(top, x, v, f["d"], mols, winv, dt,
                                                          run["stepsize"] / run["tau"], run["temperature"],
                                                          ndegfree, mass, split=split, ndegf=cons["ndegf"])
            if split:
                frames[-1]["Tfree_solute"], frames[-1]["Tfree_solvent"] = q_shake.split_tfree(top, v, split, mass)
            if total + empty != after["shake"]["last"]:
                raise RuntimeError(f"Python SHAKE iterations differ from Q's at step {step}")
            worst["shake_x"] = max(worst.get("shake_x", 0.0), float(np.abs(xs - np.array(after["x"])).max()))
            worst["shake_v"] = max(worst.get("shake_v", 0.0), float(np.abs(vs - np.array(after["v"])).max()))
            frames[-1]["shake"] = {"iterations": after["shake"]["last"], "margin": decision, "max_shift": shift}
        if extra and step <= steps:      # the trailing frame is Q's final energy call (lists rebuilt)
            frames[-1]["pair_counts"] = f["pair_counts"]
            if step % extra["non_bond"] == 0:
                rc = extra["cutoff"]
                lists = q_topology.group_lists(top, x, rc, rc, rc, qatoms=dump["qatoms"]["iqseq"])
                frames[-1]["lists"] = {"group_counts": lists["group_counts"], "margin": lists["margin"]}
                current = lists["counts"]
                if extra.get("lrf") == "on":
                    import q_lrf
                    lrf_fields = q_lrf.fields(top, x, lists, qatoms=dump["qatoms"]["iqseq"])
            if extra.get("lrf") == "on":      # frozen fields, current coordinates
                e_lrf = math.fsum(q_lrf.taylor(top, x, lrf_fields, qatoms=dump["qatoms"]["iqseq"])[0])
                worst["lrf"] = max(worst.get("lrf", 0.0), abs(e_lrf - f["energies"]["lrf"]))
            if any(current[key] != f["pair_counts"][key] for key in current):
                raise RuntimeError(f"Python pair counts differ from Q's at step {step}")
        if step % segment == 0:
            for a in (f["x"], f["v"], f["d"]):
                values += [c for row in a for c in row]
    if max(worst["watpol"], worst["radial"]) > DYNAMICS_TOL or worst.get("lrf", 0.0) > LRF_TOL:
        raise RuntimeError(f"Reference restraint or LRF energies differ from Q's: {worst}")
    if max(worst.get("shake_x", 0.0), worst.get("shake_v", 0.0)) > SHAKE_TOL:
        raise RuntimeError(f"Reference SHAKE update differs from Q's: {worst}")
    target = REFERENCE / "solvated"
    (target / f"{name}.f64").write_bytes(struct.pack(f"<{len(values)}d", *values))
    record = {"case": name, "q_revision": REVISION, "topology_sha256": sha(text.encode()),
              "fep_sha256": sha(fep.encode()), "input": inp, "run": run, "lambdas": dump["qatoms"]["lambdas"],
              "natom": dump["natom"], "gated_steps": steps, "segment": segment, "startup": log,
              **({"shake": shake_record} if shake_record else {}),
              "reference_checks": {"shell_state": "bitwise at every step", **worst},
              "binary": {"file": f"{name}.f64", "sha256": sha(target / f"{name}.f64"),
                         "layout": "per checkpoint (every `segment` steps): x, v (half-step velocities entering "
                                   "the step), D [natom][3]; float64 little endian"},
              "frames": frames}
    (target / f"{name}.json").write_text(json.dumps(record, indent=1) + "\n")
    print(f"{name}: {len(frames)} steps, reference errors {worst}, "
          f"min rc margin {min(f['rc_margin'] for f in frames):.2e}, "
          f"min theta gap {min(f['theta_gap'] for f in frames):.2e}")


# Cutoff gate: Q's sphere cutoffs (10 A solute/solvent lists, all-covering
# Q-atom lists, LRF off) with lists rebuilt every CUTOFF["non_bond"] steps.
CUTOFF = {"cutoff": 10.0, "non_bond": 10}
CUTOFF_DYNAMICS_STEPS = 40
THROMBIN_SWITCH = dict(THROMBIN, variant="switch")


def thrombin_cutoff(executable, q, prefix="thrombin_cut", settings=CUTOFF):
    """Freeze Q's thrombin frames with cutoffs (thrombin_cut.*, any-atom
    lists, steps 0/10/20; thrombin_cut_switch.*, synthetic switch-atom
    variant, steps 0/10) and the cutoff trajectory (thrombin_cut_dynamics.*);
    with `lrf on` in the settings (prefix thrombin_lrf) the binaries also hold
    DLRF, the ordinary pair gradient excludes it, and the binary64 LRF
    reference is checked against Q's E%LRF and DLRF.

    Static binaries per frame, [natom][3] binary64: x; the ordinary pair
    gradient (pp + pw + ww: DNB - sum_s lambda_s DQP_s on ordinary solute
    atoms, DPW + DWW on waters, NaN on Q atoms); DPW; DWW. Checked here: the
    Python group lists give Q's atom-pair counts on every frame and Q's
    dumped solute pair list at step 0."""
    import struct
    import numpy as np
    sys.path.insert(0, str(ROOT / "scripts/reference"))
    import q_topology
    fep = (BUILD / "test/data/inputs" / THROMBIN_FEP).read_text()
    target = REFERENCE / "solvated"
    rc = settings["cutoff"]
    lrf = settings.get("lrf") == "on"
    for name, case, steps in [(prefix, THROMBIN, 21), (prefix + "_switch", THROMBIN_SWITCH, 11)]:
        run = dict(THROMBIN_RUN, steps=steps, **settings)
        text, inp, dump = run_case(executable, q, name, case, run, fep, THROMBIN_LAMBDAS,
                                   dump_env={"BENDFEP_DUMP_STRIDE": str(settings["non_bond"])})
        top = q_topology.read(BUILD / f"runs/{name}/system.top")
        qatoms = dump["qatoms"]["iqseq"]
        qset, n, lam = set(qatoms), dump["nat_solute"], dump["qatoms"]["lambdas"]
        values, frames = [], []
        for f in dump["frames"]:
            x = np.array(f["x"])
            lists = q_topology.group_lists(top, x, rc, rc, rc, qatoms=qatoms)
            if any(lists["counts"][key] != f["pair_counts"][key] for key in lists["counts"]):
                raise RuntimeError(f"{name}: Python pair counts differ from Q's at step {f['step']}")
            if f["step"] == 0:
                q_pairs = {(min(i, j), max(i, j)): c for i, j, c in dump["pairs"]}
                if len(q_pairs) != len(dump["pairs"]) or q_pairs != lists["pp"]:
                    raise RuntimeError(f"{name}: Python solute pair list differs from Q's nbpp")
            dnb, dpw, dww = (np.array(f[key]["gradient"]) for key in ("dnb", "dpw", "dww"))
            g = dpw + dww
            g[:n] = dnb[:n] - sum(l * np.array(d["gradient"])[:n] for l, d in zip(lam, f["dqp"]))
            arrays = [x, g, dpw, dww]
            entry = {"step": f["step"], "energies": f["energies"], "pair_counts": f["pair_counts"],
                     "group_counts": lists["group_counts"], "margin": lists["margin"]}
            if lrf:
                import q_lrf
                dlrf = np.array(f["dlrf"]["gradient"])
                g[:n] -= dlrf[:n]                        # DNB includes lrf_taylor
                arrays.append(dlrf)
                e, gl = q_lrf.taylor(top, x, q_lrf.fields(top, x, lists, qatoms=qatoms), qatoms=qatoms)
                errors = {"energy": abs(math.fsum(e) - f["energies"]["lrf"]),
                          "dump_energy": abs(f["dlrf"]["energy"][0] - f["energies"]["lrf"]),
                          "gradient": float(np.abs(gl - dlrf).max())}
                if max(errors.values()) > LRF_TOL:
                    raise RuntimeError(f"{name}: LRF reference differs from Q's at step {f['step']}: {errors}")
                entry["lrf_reference_errors"] = errors
            g[np.array(sorted(qset)) - 1] = np.nan
            for a in arrays:
                values += [float(v) for row in a for v in row]
            frames.append(entry)
        (target / f"{name}.f64").write_bytes(struct.pack(f"<{len(values)}d", *values))
        if case["variant"]:
            (target / f"{name}.top").write_text(text)
        elif text != (target / "thrombin.top").read_text():
            raise RuntimeError("Cutoff topology differs from the frozen thrombin topology")
        record = {"case": name, "q_revision": REVISION, "variant": case["variant"],
                  "synthetic": case["variant"] is not None, "topology_sha256": sha(text.encode()),
                  "fep_sha256": sha(fep.encode()), "input": inp, "run": run, "dump_stride": settings["non_bond"],
                  "lambdas": lam, "natom": dump["natom"], "nat_solute": n, "qatoms": qatoms,
                  "switch_atoms": top.switch_atoms, "nbpp_sha256": pair_digest(dump["pairs"]),
                  "binary": {"file": f"{name}.f64", "sha256": sha(target / f"{name}.f64"),
                             "layout": "per frame: x, ordinary pair gradient (NaN on Q atoms), DPW, DWW"
                                       + (", DLRF" if lrf else "") + " [natom][3]; float64 little endian"},
                  "frames": frames}
        (target / f"{name}.json").write_text(json.dumps(record, indent=1) + "\n")
        print(f"{name}: {len(frames)} frames, counts {[f['pair_counts']['nbpp'] for f in frames]}, "
              f"min margin {min(f['margin'] for f in frames):.2e}")
    thrombin_dynamics(executable, q, prefix + "_dynamics", CUTOFF_DYNAMICS_STEPS, settings)


# LRF gate: the cutoff runs with Q's local reaction field (lrf cutoff 99 A).
LRF = dict(CUTOFF, lrf="on")

# SHAKE gate: the LRF run with constraints. Solvent only is QligFEP's scheme
# up to 1 fs; all three flags its 2 fs scheme. The kernel run takes 0.5 fs
# steps so that molecules need several passes (the unrelaxed test structure
# fails Q's own SHAKE at 1 fs).
SHAKE_SOLVENT = dict(LRF, shake=(1, 0, 0))
SHAKE_ALL = dict(LRF, shake=(1, 1, 1))
SHAKE_KERNEL = dict(SHAKE_ALL, stepsize=0.5)
SHAKE_SEPARATE = dict(SHAKE_SOLVENT, separate=True)      # QligFEP: separate_scaling on
SHAKE_KERNEL_STEPS = 4


def thrombin_shake(executable, q):
    thrombin_dynamics(executable, q, "thrombin_shake_dynamics", CUTOFF_DYNAMICS_STEPS, SHAKE_SOLVENT)
    thrombin_dynamics(executable, q, "thrombin_shake_all_dynamics", CUTOFF_DYNAMICS_STEPS, SHAKE_ALL)
    thrombin_dynamics(executable, q, "thrombin_shake_kernel", SHAKE_KERNEL_STEPS, SHAKE_KERNEL, segment=1)
    thrombin_dynamics(executable, q, "thrombin_separate_dynamics", CUTOFF_DYNAMICS_STEPS, SHAKE_SEPARATE)


# Relaxed-run gate: a
# shortened QligFEP relaxation in Q, then RELAXED_RUNS production runs of
# RELAXED_STEPS steps from its restart file, all but the first with
# velocities perturbed by RELAXED_PERTURBATION (relative, normal, seeded).
RELAXED_BASE = dict(LRF, non_bond=25, shake=(1, 0, 0), separate=True, seed=112)
RELAXED_STAGES = [("eq1", 10000, 0.1, 1.0, 0.2), ("eq2", 2000, 1.0, 50.0, 1.0), ("eq3", 2000, 1.0, 150.0, 1.0),
                  ("eq4", 2000, 1.0, 275.0, 1.0), ("eq5", 5000, 1.0, 298.0, 10.0)]   # name steps dt T tau
RELAXED_RUN = dict(RELAXED_BASE, stepsize=1.0, temperature=298.0, tau=10.0)
RELAXED_STEPS = 5000
RELAXED_BLOCK = 250
RELAXED_RUNS = 17
RELAXED_PERTURBATION = 1e-6
RELAXED_SEED = 20261112
RELAXED_OBSERVABLES = ["potential", "gap", "tfree", "tfree_solute", "tfree_solvent", "lrf", "water_pol",
                       "shell_1", "shell_2", "shell_3"]


def relaxed_series(dump, steps):
    """Per-step observables of a light-mode dump, [steps][observable].
    Energies and shell populations are those of the force call of step s;
    temperatures those of the velocities leaving step s (Q's temperature
    call entering step s + 1), which is what rustFEP reports with step s."""
    frames = dump["frames"]
    out = []
    for s in range(steps):
        f, after = frames[s], frames[s + 1]
        if f["step"] != s or len(f["wshell"]) != 3:
            raise RuntimeError("Unexpected light dump frame")
        e, t = f["energies"], after["temperatures"]
        out.append([e["potential"], f["eq"][1]["total"] - f["eq"][0]["total"], t["Tfree"], t["Tfree_solute"],
                    t["Tfree_solvent"], e["lrf"], e["r_water_pol"]] + [float(w["n_insh"]) for w in f["wshell"]])
    return out


def thrombin_relaxed(executable, q):
    """Freeze the relaxed thrombin restart file (thrombin_relaxed.re), the
    block means of every Q run and the unperturbed run's per-step series
    and step-0 state (thrombin_relaxed.json/.f64)."""
    import struct
    from concurrent.futures import ThreadPoolExecutor
    import numpy as np
    sys.path.insert(0, str(ROOT / "scripts/reference"))
    import q_restart
    fep = (BUILD / "test/data/inputs" / THROMBIN_FEP).read_text()
    target = REFERENCE / "solvated"
    previous = None
    for name, steps, dt, temp, tau in RELAXED_STAGES:
        run = dict(RELAXED_BASE, steps=steps, stepsize=dt, temperature=temp, tau=tau)
        if previous:
            run["restart"] = str(previous)
        text, _, _ = run_case(executable, q, "relax_" + name, THROMBIN, run, fep, THROMBIN_LAMBDAS, dump=False)
        previous = BUILD / "runs" / ("relax_" + name) / "final.re"
    if text != (target / "thrombin.top").read_text():
        raise RuntimeError("Relaxation topology differs from the frozen thrombin topology")
    frozen = target / "thrombin_relaxed.re"
    reproduced = frozen.exists()
    if reproduced and frozen.read_bytes() != previous.read_bytes():
        # Re-freezing is deliberate only (e.g. a new Q reference revision).
        if os.environ.get("RUSTFEP_REFREEZE_RELAXED") != "1":
            raise RuntimeError("The relaxation no longer reproduces the frozen restart file "
                               "(set RUSTFEP_REFREEZE_RELAXED=1 to re-freeze it deliberately)")
        print("thrombin_relaxed: re-freezing thrombin_relaxed.re from this Q revision")
        reproduced = False
    frozen.write_bytes(previous.read_bytes())
    x0, v0, theta = q_restart.read(frozen)
    starts = BUILD / "runs/relaxed_starts"
    starts.mkdir(parents=True, exist_ok=True)

    def production(k):
        v = v0
        if k:
            v = v0 * (1.0 + RELAXED_PERTURBATION * np.random.default_rng(RELAXED_SEED + k).standard_normal(v0.shape))
        start = starts / f"run{k}.re"
        q_restart.write(start, x0, v, theta)
        run = dict(RELAXED_RUN, steps=RELAXED_STEPS + 1, restart=str(start))
        _, inp, dump = run_case(executable, q, f"relaxed_run{k}", THROMBIN, run, fep, THROMBIN_LAMBDAS,
                                dump_env={"BENDFEP_DUMP_STRIDE": "1", "BENDFEP_DUMP_MINIMAL": "1",
                                          "BENDFEP_DUMP_STATE": "1", "BENDFEP_DUMP_LIGHT": str(RELAXED_STEPS)})
        first = dump["frames"][0]
        return inp, np.array(relaxed_series(dump, RELAXED_STEPS)), first, dump["qatoms"]["lambdas"]

    with ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 1)) as pool:
        results = list(pool.map(production, range(RELAXED_RUNS)))
    inp, series, first, lambdas = results[0]
    if not (np.array_equal(np.array(first["x"]), x0) and np.array_equal(np.array(first["v"]), v0)):
        raise RuntimeError("The unperturbed run does not start from the restart file's state")
    blocks = RELAXED_STEPS // RELAXED_BLOCK
    means = [[[float(r[1][b * RELAXED_BLOCK:(b + 1) * RELAXED_BLOCK, o].mean()) for o in range(series.shape[1])]
              for b in range(blocks)] for r in results]
    whole = [[float(r[1][:, o].mean()) for o in range(series.shape[1])] for r in results]
    values = [float(v) for row in series for v in row] + [float(c) for row in first["d"] for c in row]
    (target / "thrombin_relaxed.f64").write_bytes(struct.pack(f"<{len(values)}d", *values))
    record = {"case": "thrombin_relaxed", "q_revision": REVISION,
              "topology_sha256": sha(text.encode()), "fep_sha256": sha(fep.encode()),
              "relaxation": {"base": RELAXED_BASE, "stages": [list(stage) for stage in RELAXED_STAGES],
                             "stage_columns": ["name", "steps", "stepsize_fs", "temperature_K", "tau_fs"],
                             "restart_file": "thrombin_relaxed.re", "restart_sha256": sha(frozen),
                             "reproduced_frozen_file": reproduced, "theta_corr": theta},
              "input": inp, "run": {k: v for k, v in RELAXED_RUN.items()}, "steps": RELAXED_STEPS,
              "block": RELAXED_BLOCK, "runs": RELAXED_RUNS, "perturbation": RELAXED_PERTURBATION,
              "perturbation_seed": RELAXED_SEED, "lambdas": lambdas, "observables": RELAXED_OBSERVABLES,
              "startup": startup_log((BUILD / "runs/relaxed_run0/qdyn.log").read_text()),
              "start": {"energies": first["energies"], "eq": first["eq"], "wshell": first["wshell"],
                        "shake": first.get("shake"), "pair_counts": first["pair_counts"]},
              "binary": {"file": "thrombin_relaxed.f64", "sha256": sha(target / "thrombin_relaxed.f64"),
                         "layout": "run 0 per step [steps][observables], then D at step 0 [natom][3]; "
                                   "float64 little endian"},
              "block_means": means, "run_means": whole}
    (target / "thrombin_relaxed.json").write_text(json.dumps(record, indent=1) + "\n")
    spread = np.ptp(np.array(means)[:, :, 0], axis=0)
    print(f"thrombin_relaxed: {RELAXED_RUNS} runs, restart reproduced: {reproduced}, potential block-mean range "
          f"first/last block {spread[0]:.3e}/{spread[-1]:.3e}")


def main():
    q = Path(sys.argv[1]).resolve()
    executable, compiler = build(q)
    if sys.argv[2:] == ["thrombin"]:
        thrombin(executable, q)
        thrombin_dynamics(executable, q)
        thrombin_cutoff(executable, q)
        thrombin_cutoff(executable, q, "thrombin_lrf", LRF)
        thrombin_shake(executable, q)
        return
    if sys.argv[2:] == ["shake"]:
        thrombin_shake(executable, q)
        return
    if sys.argv[2:] == ["relaxed"]:
        thrombin_relaxed(executable, q)
        return
    if sys.argv[2:] == ["cutoff"]:
        thrombin_cutoff(executable, q)
        return
    if sys.argv[2:] == ["lrf"]:
        thrombin_cutoff(executable, q, "thrombin_lrf", LRF)
        return
    REFERENCE.mkdir(parents=True, exist_ok=True)
    for (name, case), (suffix, run) in [(c, r) for c in CASES.items() for r in RUNS.items()
                                        if r[0] in c[1].get("runs", RUNS)]:
        text, inp, dump = run_case(executable, q, name + suffix, case, run)
        if suffix:
            for frame in dump["frames"]:
                for key in ["dnb", "dbond", "dangle", "dtorsion", "dimproper"]:
                    del frame[key]
        else:
            (REFERENCE / f"{name}.top").write_text(text)
        record = {
            "case": name + suffix, "q_revision": REVISION,
            "source_topology": "test/data/topology/" + case["topology"],
            "source_topology_blob": git(q, "rev-parse", f"{DATA_REVISION}:test/data/topology/{case['topology']}").strip(),
            "synthetic": case["variant"] is not None,
            "variant": case["variant"], "arithmetic_parameters": ARITHMETIC if case["variant"] else None,
            "topology_sha256": sha(text.encode()), "input": inp, "run": run,
            "q_source_blobs": {f"src/q6/{n}.f90": git(q, "rev-parse", f"{REVISION}:src/q6/{n}.f90").strip()
                               for n in SOURCES},
            **dump}
        (REFERENCE / f"{name}{suffix}.json").write_text(json.dumps(record, indent=1) + "\n")
        print(f"{name}: {len(dump['frames'])} frames, {len(dump['pairs'])} pairs")
    fep_dir = REFERENCE / "fep"
    fep_dir.mkdir(exist_ok=True)
    planar_executable, planar_hashes = planar_build(q)
    for name, spec in FEP_CASES.items():
        planar = spec["fep"] in ("bonded_geometric", "bonded_arithmetic")
        case = CASES[spec["base"]]
        fep = fep_for(spec, case)
        (fep_dir / f"{name}.fep").write_text(fep)
        for label, lambdas in LAMBDAS.items():
            text, inp, dump = run_case(planar_executable if planar else executable, q, f"{name}_{label}",
                                       case, RUN_FEP, fep, lambdas, build_dir=PLANAR_BUILD if planar else BUILD)
            for frame in dump["frames"][1:]:
                for key in ["dnb", "dbond", "dangle", "dtorsion", "dimproper", "dqq", "dqp"]:
                    del frame[key]
            if "keep_steps" in spec:
                dump["frames"] = [f for f in dump["frames"] if f["step"] in spec["keep_steps"]]
            # Large lookups are frozen as a digest of the canonical listing.
            sc = dump["qatoms"]["sc_lookup"]
            dump["qatoms"]["sc_lookup_count"] = len(sc)
            dump["qatoms"]["sc_lookup_sha256"] = sc_lookup_digest(sc)
            if len(sc) > 2000:
                del dump["qatoms"]["sc_lookup"]
            record = {"case": f"{name}_{label}", "q_revision": REVISION, "base": spec["base"],
                      **(planar_hashes if planar else {}),
                      "synthetic_fep": not spec["fep"].startswith("bundled"), "fep_sha256": sha(fep.encode()),
                      "topology_sha256": sha(text.encode()), "input": inp, "run": RUN_FEP,
                      "lambdas": lambdas, **dump}
            (fep_dir / f"{name}_{label}.json").write_text(json.dumps(record, indent=1) + "\n")
            print(f"{name}_{label}: {len(dump['frames'])} frames")
    src = BUILD / "src/q6"
    for name in QFEP_SOURCES:
        subprocess.run([shutil.which(os.environ.get("FC", "gfortran")), *FLAGS, "-c", f"{name}.f90"],
                       cwd=src, check=True, capture_output=True)
    link = []
    if platform.system() == "Darwin":
        sdk = subprocess.check_output(["xcrun", "--show-sdk-path"], text=True).strip()
        link = ["-isysroot", sdk, "-L" + str(Path(sdk) / "usr/lib")]
    subprocess.run([shutil.which(os.environ.get("FC", "gfortran")), *FLAGS, *[f"{n}.o" for n in QFEP_SOURCES],
                    *link, "-o", "qfep"], cwd=src, check=True, capture_output=True)
    window_dir = REFERENCE / "windows"
    window_dir.mkdir(exist_ok=True)
    for name in SAMPLED:
        spec = FEP_CASES[name]
        fep = fep_for(spec, CASES[spec["base"]])
        files = []
        for k, lambdas in enumerate(WINDOWS):
            sampled = name in FRAME_WINDOWS
            text, inp, dump = run_case(executable, q, f"{name}_w{k}", CASES[spec["base"]], RUN_WINDOWS, fep,
                                       lambdas, dump=sampled,
                                       dump_env={"BENDFEP_DUMP_STRIDE": str(FRAME_STRIDE), "BENDFEP_DUMP_MINIMAL": "1"})
            if sampled:
                # Q's own sampled configurations: binary64 coordinates (little
                # endian, frame-major) and per-state EQ in JSON.
                import struct
                coords = [v for f in dump["frames"] for atom in f["x"] for v in atom]
                (window_dir / f"{name}_w{k}.x.f64").write_bytes(struct.pack(f"<{len(coords)}d", *coords))
                (window_dir / f"{name}_w{k}.frames.json").write_text(json.dumps(
                    {"stride": FRAME_STRIDE, "natom": dump["natom"], "steps": [f["step"] for f in dump["frames"]],
                     "eq": [f["eq"] for f in dump["frames"]]}) + "\n")
            target = window_dir / f"{name}_w{k}.en"
            shutil.copyfile(BUILD / "runs" / f"{name}_w{k}" / "run.en", target)
            files.append(target.name)
        stdin = qfep_input(files)
        out = subprocess.run([str(src / "qfep")], input=stdin, cwd=window_dir, text=True,
                             capture_output=True, check=True, timeout=120).stdout
        (window_dir / f"{name}.qfep.inp").write_text(stdin)
        (window_dir / f"{name}.qfep.out").write_text(out)
        record = {"case": name, "q_revision": REVISION, "fep_sha256": sha(fep.encode()), "run": RUN_WINDOWS,
                  "windows": WINDOWS, "input": inp, "qfep_flags": FLAGS,
                  "qfep_source_blob": git(q, "rev-parse", f"{REVISION}:src/q6/qfep.f90").strip(),
                  "energy_files": {f: sha(window_dir / f) for f in files}, "kT": QFEP_KT, "skip": QFEP_SKIP}
        (window_dir / f"{name}.json").write_text(json.dumps(record, indent=1) + "\n")
        print(f"{name}: windows and qfep done")
    files = []
    for k, frames in enumerate(synthetic_windows()):
        write_energy_file(window_dir / f"synthetic_gaussian_w{k}.en", frames)
        files.append(f"synthetic_gaussian_w{k}.en")
    stdin = qfep_input(files)
    out = subprocess.run([str(src / "qfep")], input=stdin, cwd=window_dir, text=True,
                         capture_output=True, check=True, timeout=120).stdout
    (window_dir / "synthetic_gaussian.qfep.inp").write_text(stdin)
    (window_dir / "synthetic_gaussian.qfep.out").write_text(out)
    (window_dir / "synthetic_gaussian.json").write_text(json.dumps(
        {"case": "synthetic_gaussian", "q_revision": REVISION, "windows": WINDOWS, "seed": 20261110,
         "qfep_flags": FLAGS, "qfep_source_blob": git(q, "rev-parse", f"{REVISION}:src/q6/qfep.f90").strip(),
         "energy_files": {f: sha(window_dir / f) for f in files}, "kT": QFEP_KT, "skip": QFEP_SKIP}, indent=1) + "\n")
    # Build/patch identity lives in one manifest, so a patch revision does not
    # rewrite every fixture's metadata.
    (REFERENCE / "manifest.json").write_text(json.dumps(
        {"q_revision": REVISION, "build": compiler, "patch_sha256": sha(PATCH)}, indent=1) + "\n")
    (ROOT / "reference/q6/LICENSE").write_text(git(q, "show", f"{REVISION}:LICENSE"))


if __name__ == "__main__":
    main()
