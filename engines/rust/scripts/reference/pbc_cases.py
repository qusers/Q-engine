"""Periodic-box fixture cases (T7.5a-c; not Q fixtures).

Q main's own qprep (built from `git archive` of src/q6) solvates Q's test
ligand (test/q6/test1/prep: lig.pdb, lig.lib, qoplsaa.lib/.prm) in a cubic
TIP3P box (`boundary 2 9.911 4.984 -2.011 24 24 24`, `solvate 1 HOH`).
A synthetic two-state FEP makes the first ten ligand atoms Q atoms whose
charges vanish in state 2 ([PBC] switching_atom 1, required in a box) (with Q-atom LJ types copied from the topology,
or library LJ for the arithmetic case). lambda (0.5, 0.5), 10 A cut-offs,
non_bond 5, solute and solvent put back in the box, 0.5 fs, no SHAKE, seed
112, 40 steps, dumps every 10 (full components).

  lig_box_geometric        geometric rule, SPC water, switching atoms on
  lig_box_geometric_lis2   same with switching atoms off
  lig_box_arithmetic       synthetic rule-2 variant (sets by mass), library LJ
  lig_box_3atom            synthetic solvent_type 1 (water H LJ nonzero)
  lig_box_geometric_lrf    lig_box_geometric with LRF (rcLRF 12 A; T7.5b)

T7.5c cases run with build/qdyn-npt (qdyn.patch + rustfep-mcvolume.patch,
which prints a bit-exact RUSTFEP_MCV record per volume move):

  lig_box_npt              geometric, constant pressure (max_volume_displ
                           100, volume_change 5, after Maxwell)
  lig_box_npt_lrf          the same with LRF
  lig_box_npt_arithmetic   arithmetic variant at constant pressure
  lig_box_npt_restart      from Q's lig_box_npt driver restart (randm seeded
                           by pressure_seed)
  lig_box_control          control_box 23.5 A, 12 A cut-offs, put-back off
                           (Q crashes with put-back on); deliberately harsh:
                           it exposes Q's stale inv_boxl
  lig_box_restart_box      NVT from Q's geometric driver restart with the
                           box set to 23.5 A (stale inv_boxl after prep_coord)

Writes reference/system/pbc/<case>.{json,f64,top,fep} (frames: x, v, d,
dpw, dww per dumped frame) and <case>_driver.{inp,en,re}.

Usage: python3 scripts/reference/pbc_cases.py /absolute/path/to/Q

The provenance of the Q patches under reference/q6/ is recorded in
reference/PROVENANCE.md.
"""
import json
import os
from pathlib import Path
import platform
import shutil
import struct
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/reference"))
import qdyn_reference as qr  # noqa: E402

OUT = ROOT / "reference/system/pbc"
QPREP_SOURCES = ["sizes", "misc", "nrgy", "mpiglob", "prmfile", "index", "topo", "mask", "trj", "parse",
                 "maskmanip", "prefs", "prep", "avetr", "qprep"]
PREP_FILES = ["lig.lib", "lig.pdb", "qoplsaa.lib", "qoplsaa.prm"]
QPREP_INPUT = """rl lig.lib
rl qoplsaa.lib
rff qoplsaa.prm
rp lig.pdb
boundary 2 9.911 4.984 -2.011 24.0 24.0 24.0
solvate 1 HOH
mt lig_box
wt lig_box.top
q
"""
NQ = 10
LAMBDAS = (0.5, 0.5)
RUN = {"steps": 41, "stepsize": 0.5, "temperature": 300.0, "tau": 100.0, "seed": 112, "non_bond": 5}
# Template fields that only the T7.5c cases set (kept out of the recorded run
# so the NVT fixtures stay byte-identical).
PBC_DEFAULTS = {"pbc": "constant_pressure         off", "volume": "", "put": "on", "rc": "10.0"}
STRIDE = 10
DRIVER = 50

PBC_INPUT = """[MD]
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
solute_solvent            {rc}
solute_solute             {rc}
solvent_solvent           {rc}
q_atom                    {rc}
lrf                       12.0

[PBC]
rigid_box_center          off
{pbc}
put_solvent_back_in_box   {put}
put_solute_back_in_box    {put}

[intervals]
output                    1
non_bond                  {non_bond}{volume}
energy                    {energy}
trajectory                0

[files]
topology                  {topology}
final                     final.re
{energy_file}"""


def build_qprep(q):
    qr.build(q)  # exports src/q6 at the reference revision into qr.BUILD
    src = qr.BUILD / "src/q6"
    compiler = shutil.which(os.environ.get("FC", "gfortran"))
    for name in QPREP_SOURCES:
        subprocess.run([compiler, *qr.FLAGS, "-c", f"{name}.f90"], cwd=src, check=True, capture_output=True)
    link = []
    if platform.system() == "Darwin":
        sdk = subprocess.check_output(["xcrun", "--show-sdk-path"], text=True).strip()
        link = ["-isysroot", sdk, "-L" + str(Path(sdk) / "usr/lib")]
    subprocess.run([compiler, *qr.FLAGS, *[f"{n}.o" for n in QPREP_SOURCES], *link, "-o", "qprep"],
                   cwd=src, check=True, capture_output=True)
    return src / "qprep"


def box_topology(q, qprep):
    work = qr.BUILD / "runs/pbc_prep"
    work.mkdir(parents=True, exist_ok=True)
    for f in PREP_FILES:
        (work / f).write_bytes(qr.git(q, "show", f"{qr.REVISION}:test/q6/test1/prep/{f}", text=False))
    (work / "box.inp").write_text(QPREP_INPUT)
    log = subprocess.run([str(qprep), "box.inp"], cwd=work, capture_output=True, text=True, timeout=600)
    (work / "qprep.log").write_text(log.stdout)
    if log.returncode or not (work / "lig_box.top").exists():
        raise RuntimeError(f"qprep failed:\n{log.stdout[-2000:]}")
    return (work / "lig_box.top").read_text()


def lj_arrays(lines, natyps):
    out = {}
    for header in ["sqrt (Aii) normal:", "sqrt (Bii) normal:", "sqrt (Aii) polar:", "sqrt (Bii) polar:",
                   "sqrt (Aii) 1-4:", "sqrt (Bii) 1-4:", "Masses:"]:
        start = next(i for i, line in enumerate(lines) if line.strip() == header)
        values, i = [], start + 1
        while len(values) < natyps:
            values.extend(float(v) for v in lines[i].split())
            i += 1
        out[header] = values
    return out


def natyps_of(lines):
    return int(next(line for line in lines if "= No. of atom types" in line).split()[0])


def arithmetic_variant(text):
    """Rule 2 with R*/epsilon by mass (H < 4, O 14-17, else C), as
    qdyn_reference.arithmetic_variant but for any number of types."""
    lines = text.splitlines()
    k = next(i for i, line in enumerate(lines) if "vdW combination rule" in line)
    lines[k] = lines[k].replace("1 = vdW", "2 = vdW", 1)
    n = natyps_of(lines)
    masses = lj_arrays(lines, n)["Masses:"]
    kind = ["H" if m < 4.0 else "O" if 14.0 < m < 17.0 else "C" for m in masses]
    table = {"H": (1.0, 0.03), "O": (1.77, 0.152), "C": (1.99, 0.07)}
    radius = [table[t][0] for t in kind]
    eps = [table[t][1] for t in kind]
    for name, values in [("sqrt (Aii) normal:", radius), ("sqrt (Bii) normal:", eps),
                         ("sqrt (Aii) polar:", radius), ("sqrt (Bii) polar:", eps),
                         ("sqrt (Aii) 1-4:", radius), ("sqrt (Bii) 1-4:", [e / 2 for e in eps])]:
        lines = qr._replace_array(lines, name, values)
    return "\n".join(lines) + "\n"


def three_atom_variant(text, h_type):
    lines = text.splitlines()
    k = next(i for i, line in enumerate(lines) if "= solvent type" in line)
    lines[k] = lines[k].replace("0 = solvent type", "1 = solvent type", 1)
    n = natyps_of(lines)
    for header, value in [("sqrt (Aii) normal:", 3.0), ("sqrt (Bii) normal:", 0.3), ("sqrt (Aii) polar:", 3.0),
                          ("sqrt (Bii) polar:", 0.3), ("sqrt (Aii) 1-4:", 3.0), ("sqrt (Bii) 1-4:", 0.3)]:
        values = lj_arrays(lines, n)[header]
        values[h_type - 1] = value
        lines = qr._replace_array(lines, header, values)
    return "\n".join(lines) + "\n"


def switch_off(text):
    lines = text.splitlines()
    k = next(i for i, line in enumerate(lines) if "switch atoms flag" in line)
    head, tail = lines[k].split("=", 1)
    words = head.split()
    assert words[2] == "1"
    lines[k] = f"{int(words[0]):8d}{int(words[1]):8d}{0:8d} =" + tail
    return "\n".join(lines) + "\n"


def fep_text(top, with_types):
    """Two states: Q atoms 1..NQ keep their charges in state 1 and lose
    them in state 2; optionally Q-atom types copied from the topology."""
    lines = ["! rustFEP synthetic two-state perturbation of Q's test ligand (T7.5).",
             "[FEP]", "states 2", "", "[PBC]", "switching_atom 1", "", "[atoms]"] + [f"{i} {i}" for i in range(1, NQ + 1)]
    lines += ["", "[change_charges]"] + [f"{i} {top.charges[i - 1]:.4f} 0.0000" for i in range(1, NQ + 1)]
    if with_types:
        t = top.iac[:NQ]
        lines += ["", "[atom_types]"]
        for k in sorted(set(t)):
            a = [top.avdw[s][k - 1] for s in range(3)]
            b = [top.bvdw[s][k - 1] for s in range(3)]
            lines.append(f"T{k} {a[0]:.4f} {b[0]:.4f} 0.0 0.0 {a[2]:.4f} {b[2]:.4f} {top.masses[k - 1]:.4f}")
        lines += ["", "[change_atoms]"] + [f"{i} T{t[i - 1]} T{t[i - 1]}" for i in range(1, NQ + 1)]
    return "\n".join(lines) + "\n"


NPT = """constant_pressure         on
max_volume_displ          {displ}
pressure_seed             {pseed}
pressure                  1.0"""
NPT_RUN = {"pbc": NPT.format(displ=100.0, pseed=4711), "volume": "\nvolume_change             5"}
CONTROL = "constant_pressure         off\ncontrol_box               {0} {0} {0}"
NPT_PATCHES = [ROOT / "reference/q6/qdyn.patch", ROOT / "reference/q6/rustfep-mcvolume.patch"]
NPT_BUILD = ROOT / "build/qdyn-npt"


def build_npt(q):
    """qdyn with bendFEP's dump patch plus rustFEP's MC_volume record
    (`RUSTFEP_MCV` lines on stdout), in its own build directory."""
    import io
    import tarfile
    NPT_BUILD.mkdir(parents=True, exist_ok=True)
    archive = qr.git(q, "archive", qr.REVISION, "src/q6", text=False)
    with tarfile.open(fileobj=io.BytesIO(archive)) as bundle:
        bundle.extractall(NPT_BUILD, filter="data")
    for patch in NPT_PATCHES:
        subprocess.run(["patch", "-p1", "-s", "-i", str(patch)], cwd=NPT_BUILD, check=True)
    compiler = shutil.which(os.environ.get("FC", "gfortran"))
    src = NPT_BUILD / "src/q6"
    for name in qr.SOURCES:
        subprocess.run([compiler, *qr.FLAGS, "-c", f"{name}.f90"], cwd=src, check=True, capture_output=True)
    link = []
    if platform.system() == "Darwin":
        sdk = subprocess.check_output(["xcrun", "--show-sdk-path"], text=True).strip()
        link = ["-isysroot", sdk, "-L" + str(Path(sdk) / "usr/lib")]
    subprocess.run([compiler, *qr.FLAGS, *[f"{n}.o" for n in qr.SOURCES], *link, "-o", "qdyn"],
                   cwd=src, check=True, capture_output=True)
    return src / "qdyn"


def boxed_restart(source, target, length):
    """Copy of a periodic Q restart file with the box lengths (third record,
    three binary64) set to `length` (box centre kept)."""
    data = Path(source).read_bytes()
    pos, out, k = 0, bytearray(), 0
    while pos < len(data):
        (n,) = struct.unpack_from("<i", data, pos)
        body = data[pos + 4:pos + 4 + n]
        if k == 2:
            assert n == 24
            body = struct.pack("<3d", length, length, length)
        out += struct.pack("<i", n) + body + struct.pack("<i", n)
        pos, k = pos + n + 8, k + 1
    assert k == 4
    Path(target).write_bytes(bytes(out))


def mc_records(name):
    """Q's RUSTFEP_MCV lines of a run: step, decision and bit patterns."""
    keys = ["old_box", "new_box", "old_potential", "new_potential", "delta_v", "delta_w", "box_center"]
    out = []
    for line in (qr.BUILD / "runs" / name / "qdyn.log").read_text().splitlines():
        if not line.startswith("RUSTFEP_MCV"):
            continue
        w = line.split()
        bits = w[3:]
        assert len(bits) == 13, line
        rec = {"step": int(w[1]), "accepted": w[2] == "T"}
        groups = [bits[0:3], bits[3:6], bits[6], bits[7], bits[8], bits[9], bits[10:13]]
        rec.update({k: [b.lower() for b in g] if isinstance(g, list) else g.lower() for k, g in zip(keys, groups)})
        out.append(rec)
    return out


def main():
    q = Path(sys.argv[1]).resolve()
    qprep = build_qprep(q)
    executable = qr.BUILD / "src/q6/qdyn"
    npt_executable = build_npt(q)
    import q_topology
    base = box_topology(q, qprep)
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = qr.BUILD / "test/data/topology/lig_box.top"
    tmp.write_text(base)
    top = q_topology.read(tmp)
    h_type = top.iac[top.nat_solute + 1]
    lrf = {"lrf": "on"}
    # name: (topology, FEP, run overrides, T7.5c case)
    cases = {
        "lig_box_geometric": (base, fep_text(top, True), {}, False),
        "lig_box_geometric_lis2": (switch_off(base), fep_text(top, True), {}, False),
        "lig_box_arithmetic": (arithmetic_variant(base), fep_text(top, False), {}, False),
        "lig_box_3atom": (three_atom_variant(base, h_type), fep_text(top, True), {}, False),
        "lig_box_geometric_lrf": (base, fep_text(top, True), lrf, False),
        # T7.5c: constant pressure (MC_volume every 5 steps) and control_box.
        "lig_box_npt": (base, fep_text(top, True), NPT_RUN, True),
        "lig_box_npt_lrf": (base, fep_text(top, True), dict(NPT_RUN, **lrf), True),
        "lig_box_npt_arithmetic": (arithmetic_variant(base), fep_text(top, False), NPT_RUN, True),
        "lig_box_npt_restart": (base, fep_text(top, True), NPT_RUN, True),
        # Put-back off: Q main's prep_sim calls put_back_in_box before mass and
        # mol_mass are allocated, and qdyn crashes (SIGSEGV) with it on.
        # 23.5 A (from 24.817 A) with 12 A cut-offs: Q keeps the topology's
        # inv_boxl, so pairs 11.75-12.4 A apart along an axis interact at
        # d instead of 23.5 - d.
        "lig_box_control": (base, fep_text(top, True),
                            {"pbc": CONTROL.format(23.5), "put": "off", "rc": "12.0"}, True),
        # NVT from Q's geometric driver restart with the box set to 23.5 A:
        # prep_coord reads the box but keeps the topology's inv_boxl.
        "lig_box_restart_box": (base, fep_text(top, True), {"put": "off", "rc": "12.0"}, True),
    }
    original = qr.MD_INPUT
    for name, (text, fep, extra, t75c) in cases.items():
        (qr.BUILD / "test/data/topology" / f"{name}.top").write_text(text)
        case = {"topology": f"{name}.top", "variant": None}
        run = dict(RUN, **extra)
        if name == "lig_box_npt_restart":
            # From Q's NPT driver restart: no Maxwell, so randm is seeded by
            # pressure_seed at the first volume move.
            run["restart"] = str(qr.BUILD / "runs/lig_box_npt_driver/final.re")
        if name == "lig_box_restart_box":
            run["restart"] = str(qr.BUILD / "runs/lig_box_restart_box.re")
            boxed_restart(qr.BUILD / "runs/lig_box_geometric_driver/final.re", run["restart"], 23.5)
        exe = npt_executable if t75c else executable
        qr.MD_INPUT = PBC_INPUT
        try:
            used, inp, dump = qr.run_case(exe, q, name, case, dict(PBC_DEFAULTS, **run), fep, LAMBDAS,
                                          dump_env={"BENDFEP_DUMP_STRIDE": str(STRIDE)})
            _, dinp, _ = qr.run_case(exe, q, f"{name}_driver", case,
                                     dict(PBC_DEFAULTS, **dict(run, steps=DRIVER, energy=5)),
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
        if run.get("restart"):
            shutil.copyfile(run["restart"], OUT / f"{name}.re")
            run["restart"] = f"{name}.re"
        record = {"case": name, "q_revision": qr.REVISION, "synthetic": True, "topology": f"{name}.top",
                  "source": "qprep of test/q6/test1/prep (QPREP_INPUT)", "qprep_input": QPREP_INPUT,
                  "topology_sha256": qr.sha(text.encode()), "fep": f"{name}.fep", "input": inp, "run": run,
                  "lambdas": LAMBDAS, "natom": dump["natom"], "nat_solute": dump["nat_solute"],
                  "dump_stride": STRIDE, "layout": "per frame: x, v, d, dpw, dww [natom][3]", "frames": frames}
        if t75c:
            record["patches"] = [str(p.relative_to(ROOT)) for p in NPT_PATCHES]
            record["mc_volume"] = mc_records(name)
            record["driver_mc_volume"] = mc_records(f"{name}_driver")
        (OUT / f"{name}.json").write_text(json.dumps(record, indent=1) + "\n")
        (OUT / f"{name}_driver.inp").write_text(dinp)
        run_dir = qr.BUILD / "runs" / f"{name}_driver"
        shutil.copyfile(run_dir / "run.en", OUT / f"{name}_driver.en")
        shutil.copyfile(run_dir / "final.re", OUT / f"{name}_driver.re")
        mc = record.get("driver_mc_volume", [])
        print(f"{name}: {len(frames)} frames; counts {frames[0]['pair_counts']}; "
              f"volume moves {sum(r['accepted'] for r in mc)}/{len(mc)} accepted")


if __name__ == "__main__":
    main()
