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
(docs/foreign-work-table.md).
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOLVATED = ROOT / "reference/system/solvated"
SYSTEMS = ("linear", "gapsys", "beutler")
FOREIGN = ("0.408", "0.500", "0.592")
OUTPUT_INTERVAL = 25
ENERGY_INTERVAL = 10
TRAJECTORY_INTERVAL = 100


def fep_text(system):
    text = (SOLVATED / "thrombin_mid.fep").read_text()
    if system == "linear":
        return text
    flag = "softcore_use_max_potential on"
    assert text.count(flag) == 1
    text = text.replace(flag, f"softcore_method {system.upper()}\nsoftcore_use_max_potential off")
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
    return head + "[softcore]\n" + "\n".join(lines) + "\n[change_atoms]" + tail


def input_text(system, steps):
    text = json.loads((SOLVATED / "thrombin_relaxed.json").read_text())["input"]

    def sub(old, new):
        nonlocal text
        assert text.count(old) == 1, old
        text = text.replace(old, new)

    sub("steps                     5001", f"steps                     {steps}")
    sub("output                    1\n", f"output                    {OUTPUT_INTERVAL}\n")
    sub("energy                    0", f"energy                    {ENERGY_INTERVAL}")
    sub("trajectory                0", f"trajectory                {TRAJECTORY_INTERVAL}")
    sub("final                     final.re",
        "final                     final.re\nenergy                    run.en\ntrajectory                run.dcd")
    if system != "linear":
        # T15's production input (scripts/neq/t15_provenance.py): Q dev's
        # constraint keys, which also select Q dev's constraint rules, as
        # the nonlinear soft-core requires (docs/lincs-settle.md).
        sub("stepsize                  1.0", "stepsize                  2.0")
        sub("shake_solvent             on", "constrain_solvent         on")
        sub("shake_hydrogens           off", "constrain_hydrogens       on")
        sub("shake_solute              off", "constraint_algorithm      LINCS SETTLE\nconstrain_solute          off")
        sub("[lambdas]\n0.500 0.500\n", "[lambdas]\n0.500 0.500\n\n[foreign_lambdas]\n" + "\n".join(FOREIGN) + "\n")
    return text


def prepare(directory, system, steps):
    """A new run directory (it must not exist: the energy table refuses a
    repeated run label, and nothing here removes files). The topology and
    the restart are symlinks to the fixtures."""
    assert system in SYSTEMS, system
    directory.mkdir(parents=True, exist_ok=False)
    (directory / "run.inp").write_text(input_text(system, steps))
    (directory / "system.fep").write_text(fep_text(system))
    (directory / "system.top").symlink_to((SOLVATED / "thrombin.top").resolve())
    (directory / "restart.re").symlink_to((SOLVATED / "thrombin_relaxed.re").resolve())
