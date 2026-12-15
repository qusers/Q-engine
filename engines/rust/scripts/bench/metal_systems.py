"""The three benchmark systems of docs/metal-12x.md, all the relaxed
thrombin sphere (thrombin.top, thrombin_relaxed.re, the relaxed-run input
of thrombin_relaxed.json) with a campaign's output intervals (log block
every 25 steps, energies every 10, trajectory every 100):

  linear   thrombin_mid.fep as it is (Q's linear soft-core), Q main's
           rules: 1 fs, SHAKE on the solvent; energy file run.en
  gapsys   the T15 campaign's production protocol: softcore_method GAPSYS,
           activation flags from the linear alphas, [foreign_lambdas]
           0.408 0.500 0.592, 2 fs, LINCS on the bonds to hydrogen, SETTLE
           water (Q dev's constraint keys)
  beutler  the same with softcore_method BEUTLER

`prepare(directory, system, steps)` makes a new run directory with run.inp,
system.fep and links to the topology and the restart. The nonlinear
systems write their energies to energy_table.csv
(specifications/foreign-work-table.md).
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOLVATED = ROOT / "reference/system/solvated"
SYSTEMS = (
    "linear",
    "gapsys",
    "beutler",
    "linear_qb",
    "gapsys_qb",
    "beutler_qb",
    "linear_3s",
    "gapsys_neq",
    "linear_neq",
)
# Note: `beutler_neq` is intentionally absent from `SYSTEMS`: CPU `md/nonlinear.rs`
# itself refuses Beutler NEQ ("nonlinear softcore NEQ lambda scaling is implemented
# for GAPSYS only (BEUTLER is not supported)").
FOREIGN = ("0.408", "0.500", "0.592")
OUTPUT_INTERVAL = 25
ENERGY_INTERVAL = 10
TRAJECTORY_INTERVAL = 100

# Perturbed heavy-atom Q bonded terms on thrombin ligand 1 (atoms 4806..4823,
# equilibrium geometry verified in thrombin_relaxed.re): 1 Morse bond (4806-4807)
# + 3 harmonic bonds, 4 angles (1 coupled to Morse bond 1), 3 torsions
# (1 coupled to Morse bond 1), and 2 impropers (1 coupled to Morse bond 1).
QB_SECTION = """
[bond_types]
1   85.0   1.63   1.477
2   75.0   1.60   1.500
3  404.6   1.529
4  360.0   1.545
5  430.5   1.534
6  460.0   1.515
7  478.6   1.510
8  500.0   1.495

[change_bonds]
4806 4807 1 2
4807 4808 3 4
4807 4810 5 6
4810 4811 7 8

[angle_types]
1  133.67  109.941
2  115.00  112.000
3  120.00  108.500
4  140.00  111.000
5  168.92  120.086
6  155.00  121.500

[change_angles]
4806 4807 4808 1 2
4806 4807 4810 1 3
4808 4807 4810 1 4
4807 4808 4809 5 6

[torsion_types]
1  -0.459   2.0    0.0
2  -0.350   2.0    0.0
3   0.217   3.0    0.0
4   0.300   3.0    0.0
5   2.101  -2.0  180.0
6   1.800  -2.0  180.0

[change_torsions]
4806 4807 4808 4809 1 2
4806 4807 4808 4817 3 4
4807 4808 4817 4818 5 6

[improper_types]
1   5.300  180.0
2   4.200  180.0
3   5.300  180.0
4   6.100  180.0

[change_impropers]
4807 4808 4809 4817 1 2
4810 4811 4812 4813 3 4

[angle_couplings]
1 1

[torsion_couplings]
1 1

[improper_couplings]
1 1 0
"""


def _linear_3s_fep(text):
    """Extend 2-state thrombin_mid.fep to a 3-state linear FEP where state 3
    is a half-charged intermediate on ligand 1 (ligand 2 remains dummy, so the
    two superimposed ligands never overlap as real atoms simultaneously)."""
    assert text.count("states 2") == 1
    out = []
    section = None
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("[") and s.endswith("]"):
            section = s.lower()
            out.append(line)
            continue
        if section == "[fep]" and s == "states 2":
            out.append("states 3")
            continue
        p = line.split()
        if section == "[change_charges]" and len(p) == 3 and p[0].isdigit():
            q1, q2 = float(p[1]), float(p[2])
            q3 = 0.5 * q1
            out.append(f"{p[0]:<8} {q1:9.4f} {q2:9.4f} {q3:9.4f}")
            continue
        if section == "[softcore]" and len(p) == 3 and p[0].isdigit():
            a1, a2 = float(p[1]), float(p[2])
            a3 = 0.5 * a1
            out.append(f"{p[0]:<12} {a1:6.2f} {a2:6.2f} {a3:6.2f}")
            continue
        if section == "[change_atoms]" and len(p) == 3 and p[0].isdigit():
            out.append(f"{p[0]:<8} {p[1]:<12} {p[2]:<12} {p[1]}")
            continue
        out.append(line)
    return "\n".join(out) + "\n"


def fep_text(system):
    base = system.removesuffix("_qb").removesuffix("_neq")
    text = (SOLVATED / "thrombin_mid.fep").read_text()
    if system == "linear_3s":
        return _linear_3s_fep(text)
    if base == "linear":
        return text + (QB_SECTION if system.endswith("_qb") else "")
    flag = "softcore_use_max_potential on"
    assert text.count(flag) == 1
    text = text.replace(flag, f"softcore_method {base.upper()}\nsoftcore_use_max_potential off")
    head, rest = text.split("[softcore]\n")
    body, tail = rest.split("[change_atoms]")
    lines = []
    for line in body.splitlines():
        p = line.split()
        if len(p) == 3:
            # Linear: alpha of state 1 and 2 (nonzero where the atom is a
            # dummy in that state). Nonlinear: activation flag of the state
            # in which the atom is real and vanishes in the other.
            on = [int(float(p[2]) != 0.0), int(float(p[1]) != 0.0)]
            line = f"{p[0]:<12} {on[0]} {on[1]}"
        lines.append(line)
    out = head + "[softcore]\n" + "\n".join(lines) + "\n[change_atoms]" + tail
    return out + (QB_SECTION if system.endswith("_qb") else "")


def input_text(system, steps, *, direction="fwd", seed=None):
    text = json.loads((SOLVATED / "thrombin_relaxed.json").read_text())["input"]

    def sub(old, new):
        nonlocal text
        assert text.count(old) == 1, old
        text = text.replace(old, new)

    sub("steps                     5001", f"steps                     {steps}")
    if seed is not None:
        sub(
            "temperature               298.0\n",
            f"temperature               298.0\ninitial_temperature       298.0\nrandom_seed               {int(seed)}\n",
        )
    sub("output                    1\n", f"output                    {OUTPUT_INTERVAL}\n")
    sub("energy                    0", f"energy                    {ENERGY_INTERVAL}")
    sub("trajectory                0", f"trajectory                {TRAJECTORY_INTERVAL}")
    sub("final                     final.re",
        "final                     final.re\nenergy                    run.en\ntrajectory                run.dcd")
    is_neq = system.endswith("_neq")
    if direction in ("fwd", "forward"):
        neq_lam = "1.000 0.000"
    elif direction in ("rev", "backward"):
        neq_lam = "0.000 1.000"
    else:
        raise ValueError(f"unknown direction: {direction!r}")
    if system == "linear_3s":
        sub("[lambdas]\n0.500 0.500\n", "[lambdas]\n0.500 0.300 0.200\n")
    elif is_neq:
        if not system.startswith("linear"):
            sub("stepsize                  1.0", "stepsize                  2.0")
            sub("shake_solvent             on", "constrain_solvent         on")
            sub("shake_hydrogens           off", "constrain_hydrogens       on")
            sub("shake_solute              off", "constraint_algorithm      LINCS SETTLE\nconstrain_solute          off")
        sub(
            "[lambdas]\n0.500 0.500\n",
            f"[lambdas]\n{neq_lam}\n\n[lambda_scaling]\nscaling_parameter         sigmoidal\nL_sigmoid                 8.0\n",
        )
    elif not system.startswith("linear"):
        # T15's production input (scripts/neq/t15_provenance.py): Q dev's
        # constraint keys, which also select Q dev's constraint rules, as
        # the nonlinear soft-core requires (specifications/lincs-settle.md).
        sub("stepsize                  1.0", "stepsize                  2.0")
        sub("shake_solvent             on", "constrain_solvent         on")
        sub("shake_hydrogens           off", "constrain_hydrogens       on")
        sub("shake_solute              off", "constraint_algorithm      LINCS SETTLE\nconstrain_solute          off")
        sub("[lambdas]\n0.500 0.500\n", "[lambdas]\n0.500 0.500\n\n[foreign_lambdas]\n" + "\n".join(FOREIGN) + "\n")
    return text


def prepare(directory, system, steps, *, direction="fwd", seed=None):
    """A new run directory (it must not exist: the energy table refuses a
    repeated run label, and nothing here removes files). The topology and
    the restart are symlinks to the fixtures."""
    assert system in SYSTEMS, system
    directory.mkdir(parents=True, exist_ok=False)
    (directory / "run.inp").write_text(input_text(system, steps, direction=direction, seed=seed))
    (directory / "system.fep").write_text(fep_text(system))
    (directory / "system.top").symlink_to((SOLVATED / "thrombin.top").resolve())
    (directory / "restart.re").symlink_to((SOLVATED / "thrombin_relaxed.re").resolve())
