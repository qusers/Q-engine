"""Nonlinear soft-core together with Q dev constraint rules
(specifications/softcore-constraints.md; not Q fixtures).

Reference: Q branch `feature/softcore-charge-changing` at SOFTCORE_REVISION,
which contains Q `dev` DEV_REVISION (checked here: ancestry, and the
constraint sources unchanged between the two). Built exactly as
softcore_cases.py builds it (git archive + reference/q6/qdyn-softcore.patch,
qdyn_reference.FLAGS), into build/qdyn-softcons. 1ba96fe8 is NOT reverted:
rustFEP applies it with the nonlinear methods.

System: softcore_cases.py's Na+/benzene/SPC sphere with its charge-changing
perturbation (C1, C4, H7, H10 -> DUM; the carbons to -0.5 e) and the Born
solvent settings; 50 steps of 1 fs, energy every 5, trajectory every 25,
foreign targets 0, 0.25, 0.5, 0.75, 1. Case list in the doc and in CASES.

Writes reference/system/softcore-constraints/:
  cases.json                    provenance, checks, per-case echo, frame data
  <rule>.top                    topologies (arithmetic, geometric)
  <case>/run.inp, system.fep, run.en, run.en.fhe, run.dcd, final.re
         [restart.re]           for the restart cases (copy of rst_seed's)
  <case>/dump.f64               dumped cases: per frame x, v, d [natom*3]

Usage: python3 scripts/reference/softcore_constraint_cases.py /absolute/path/to/Q
Run directories under build/softcons-runs are overwritten, never removed.

The provenance of the Q patches under reference/q6/ is recorded in
reference/PROVENANCE.md.
"""
import hashlib
import json
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/reference"))
import qdyn_reference as qr  # noqa: E402
import softcore_cases as sc  # noqa: E402
from q_revision import (DATA_REVISION, DEV_REVISION, SOFTCORE_BRANCH,  # noqa: E402
                        SOFTCORE_REVISION)

OUT = ROOT / "reference/system/softcore-constraints"
BUILD = ROOT / "build/qdyn-softcons"
RUNS = ROOT / "build/softcons-runs"
STEPS = 50
STRIDE = 25
FOREIGN = (0.0, 0.25, 0.5, 0.75, 1.0)
ECHO = ("Constrain ", "Constraint algorithms", "Constraints by solver")
ADAPTIVE = {"polarization": "on", "charge_correction": "off",
            "perstate_born_correction": "on", "born_dielectric": "80.0"}

SETS = {
    "shake": "constrain_solvent on\nconstrain_solute on\nconstraint_algorithm SHAKE SHAKE\n",
    "lincs": "constrain_solvent on\nconstrain_solute on\nconstraint_algorithm LINCS LINCS\n",
    "settle": "constrain_solvent on\nconstrain_solute off\nconstraint_algorithm SHAKE SETTLE\n",
    "lincs_settle": "constrain_hydrogens on\nconstraint_algorithm LINCS SETTLE\n",
}
LEGACY = "shake_solvent on\nshake_hydrogens off\nshake_solute on\n"

CASES = {}
for method in ("gapsys", "beutler"):
    for cset in SETS:
        for lam in (0.0, 0.25, 0.5, 0.75, 1.0):
            CASES[f"{method}_{cset}_l{int(lam * 100):03d}"] = dict(
                method=method, rule="arithmetic", lam=lam, keys=SETS[cset], dump=lam in (0.0, 0.5, 1.0))
    CASES[f"{method}_geometric_lincs_settle_l050"] = dict(
        method=method, rule="geometric", lam=0.5, keys=SETS["lincs_settle"], dump=True)
CASES["gapsys_lincs_settle_validate_l050"] = dict(method="gapsys", rule="arithmetic", lam=0.5,
                                                  keys=SETS["lincs_settle"], mode="validate")
CASES["beutler_shake_direct_l050"] = dict(method="beutler", rule="arithmetic", lam=0.5,
                                          keys=SETS["shake"], mode="direct")
# Q adapts the offsets every itdis_update = 100 steps: the seed runs 100.
CASES["rst_seed"] = dict(method="gapsys", rule="arithmetic", lam=0.5, keys=SETS["lincs_settle"],
                         solvent=ADAPTIVE, steps=100)
CASES["rst_adaptive"] = dict(method="gapsys", rule="arithmetic", lam=0.5, keys=SETS["lincs_settle"],
                             solvent=ADAPTIVE, restart="rst_seed")
CASES["rst_zero"] = dict(method="gapsys", rule="arithmetic", lam=0.5, keys=SETS["lincs_settle"],
                         restart="rst_seed")
CASES["gapsys_legacy_keys_l050"] = dict(method="gapsys", rule="arithmetic", lam=0.5, keys=LEGACY)
CASES["gapsys_no_keys_l050"] = dict(method="gapsys", rule="arithmetic", lam=0.5, keys="")


def md_input(c):
    solvent = c.get("solvent", sc.BORN_SOLVENT)
    restart = c.get("restart")
    text = f"""[MD]
steps {c.get('steps', STEPS)}
stepsize 1.0
temperature 300
bath_coupling 100
""" + ("" if restart else "random_seed 112\ninitial_temperature 300\n") + c["keys"] + "lrf on\n"
    if c.get("mode"):
        text += f"foreign_hamiltonian_mode {c['mode']}\n"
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
non_bond 25
output 5
energy 5
trajectory {STRIDE}
[files]
topology system.top
fep system.fep
""" + ("restart restart.re\n" if restart else "") + f"""final final.re
energy run.en
trajectory run.dcd
[lambdas]
{1 - c['lam']:.12f} {c['lam']:.12f}
[foreign_lambdas]
""" + "".join(f"{v}\n" for v in FOREIGN)
    return text


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def git(q, *args):
    return subprocess.run(["git", "-C", str(q), *args], check=True, capture_output=True, text=True).stdout


def routine(text, name):
    m = re.search(rf"^(?:subroutine|(?:integer |logical )?function) {name}\b.*?^end (?:subroutine|function) {name}\b",
                  text, flags=re.S | re.M)
    if not m:
        raise RuntimeError(f"{name} not found")
    return m.group(0)


def reference_checks(q):
    """SC1: the soft-core pin contains Q dev and leaves its constraint code alone."""
    ancestor = subprocess.run(["git", "-C", str(q), "merge-base", "--is-ancestor", DEV_REVISION,
                               SOFTCORE_REVISION]).returncode == 0
    files = git(q, "diff", "--name-only", DEV_REVISION, SOFTCORE_REVISION, "--",
                "src/q6/lincs.f90", "src/q6/lincs_mpi.f90", "src/q6/settle.f90").split()
    dev_md, sc_md = (git(q, "show", f"{r}:src/q6/md.f90") for r in (DEV_REVISION, SOFTCORE_REVISION))
    names = ["apply_constraints", "shake", "init_lincs", "init_settle"]
    same = {n: routine(dev_md, n) == routine(sc_md, n) for n in names}
    branches = git(q, "branch", "-r", "--contains", SOFTCORE_REVISION).split()
    record = {"dev_is_ancestor": ancestor, "constraint_files_changed": files,
              "md_routines_identical": same, "remote_branches_containing_pin": branches,
              "commits_after_dev": git(q, "rev-list", "--count", f"{DEV_REVISION}..{SOFTCORE_REVISION}").strip()}
    if not ancestor or files or not all(same.values()):
        raise RuntimeError(f"reference check failed: {record}")
    return record


def build(q):
    sc.BUILD = BUILD
    exe = BUILD / "src/q6/qdyn"
    if not exe.exists():
        sc.build(q)
    compiler = subprocess.check_output([shutil.which("gfortran"), "--version"], text=True).splitlines()[0]
    return exe, compiler


def run(exe, name, top, fep, inp, restart=None, dump=False):
    d = RUNS / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "system.top").write_text(top)
    (d / "system.fep").write_text(fep)
    (d / "run.inp").write_text(inp)
    if restart:
        shutil.copyfile(restart, d / "restart.re")
    env = dict(__import__("os").environ)
    if dump:
        env.update(BENDFEP_DUMP="dump.txt", BENDFEP_DUMP_STRIDE=str(STRIDE))
    else:
        env.pop("BENDFEP_DUMP", None)
    log = subprocess.run([str(exe), "run.inp"], cwd=d, env=env, text=True, capture_output=True, timeout=3600)
    (d / "qdyn.log").write_text(log.stdout + log.stderr)
    if log.returncode or "terminated normally" not in log.stdout:
        raise RuntimeError(f"qdyn failed for {name}:\n{log.stdout[-3000:]}{log.stderr}")
    echo = [line.rstrip() for line in log.stdout.splitlines() if line.startswith(ECHO)]
    return d, echo


def main():
    q = Path(sys.argv[1]).resolve()
    only = sys.argv[2:]
    checks = reference_checks(q)
    exe, compiler = build(q)
    OUT.mkdir(parents=True, exist_ok=True)
    tops = {}
    for rule in ("arithmetic", "geometric"):
        tops[rule] = sc.topology(rule)
        (OUT / f"{rule}.top").write_text(tops[rule])
    old = OUT / "cases.json"
    record = json.loads(old.read_text()) if only and old.exists() else {"cases": {}}
    record.update({
        "q_branch": SOFTCORE_BRANCH, "q_revision": SOFTCORE_REVISION, "contains_dev_revision": DEV_REVISION,
        "constructed_merge": False, "data_revision": DATA_REVISION, "patch": "reference/q6/qdyn-softcore.patch",
        "patch_sha256": sc.sha(sc.PATCH.read_bytes()), "compiler": compiler, "flags": qr.FLAGS,
        "reference_checks": checks, "steps": STEPS, "dump_stride": STRIDE, "foreign": FOREIGN})
    for name, c in CASES.items():
        if only and name not in only:
            continue
        fep = sc.fep_text(c["method"], c["rule"], charge=True)
        inp = md_input(c)
        restart = OUT / c["restart"] / "final.re" if c.get("restart") else None
        d, echo = run(exe, name, tops[c["rule"]], fep, inp, restart, c.get("dump", False))
        target = OUT / name
        target.mkdir(exist_ok=True)
        files = {}
        for f in ["run.inp", "system.fep", "run.en", "run.en.fhe", "run.dcd", "final.re", "restart.re"]:
            if (d / f).exists():
                shutil.copyfile(d / f, target / f)
                files[f] = sha(target / f)
        entry = {"rule": c["rule"], "topology": f"{c['rule']}.top", "echo": echo, "files": files}
        if c.get("restart"):
            entry["restart_from"] = c["restart"]
        if c.get("dump"):
            dump = sc.parse_dump((d / "dump.txt").read_text())
            values, frames = [], []
            for f in dump["frames"]:
                v = f.pop("vectors")
                values += v["X"] + v["V"] + v["D"]
                frames.append({k: f[k] for k in ("step", "energies", "pair_counts", "eq")})
            (target / "dump.f64").write_bytes(struct.pack(f"<{len(values)}d", *values))
            files["dump.f64"] = sha(target / "dump.f64")
            entry.update(frames=frames, nbqq_sizes=dump["nbqq_sizes"],
                         layout="per frame: x, v, d [natom*3] (binary64, little endian)")
        record["cases"][name] = entry
        print(name, echo[-1] if echo else "", [f["step"] for f in entry.get("frames", [])])
    (OUT / "cases.json").write_text(json.dumps(record, indent=1) + "\n")


if __name__ == "__main__":
    main()
