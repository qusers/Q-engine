"""The three benchmark systems of docs/metal-12x.md, all the relaxed
thrombin sphere (thrombin.top, thrombin_relaxed.re, the relaxed-run input
of thrombin_relaxed.json):

  linear   thrombin_mid.fep as it is (Q's linear soft-core); no energy output
  gapsys   softcore_method GAPSYS, activation flags from the linear alphas,
           [foreign_lambdas] 0.408 0.500 0.592, energy every 10 steps
  beutler  the same with softcore_method BEUTLER

`prepare(directory, system, steps)` makes a new run directory with run.inp,
system.fep and links to the topology and the restart. The nonlinear systems write their energies to
energy_table.csv (docs/foreign-work-table.md).
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOLVATED = ROOT / "reference/system/solvated"
SYSTEMS = ("linear", "gapsys", "beutler")
FOREIGN = ("0.408", "0.500", "0.592")
ENERGY_INTERVAL = 10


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


def input_text(system, steps, energy=None):
    """`energy`: interval of the energy output (default: none for linear,
    ENERGY_INTERVAL for the nonlinear systems, which need it for their
    foreign works)."""
    text = json.loads((SOLVATED / "thrombin_relaxed.json").read_text())["input"]

    def sub(old, new):
        nonlocal text
        assert text.count(old) == 1, old
        text = text.replace(old, new)

    sub("steps                     5001", f"steps                     {steps}")
    if energy is None and system != "linear":
        energy = ENERGY_INTERVAL
    if energy:
        sub("energy                    0", f"energy                    {energy}")
        sub("final                     final.re", "final                     final.re\nenergy                    run.en")
    if system != "linear":
        # The nonlinear soft-core is a Q dev feature and runs under Q dev's
        # constraint rules (docs/lincs-settle.md): with the legacy shake_*
        # keys that is strict SHAKE on the solvent, as in the linear run.
        sub("[MD]\n", "[MD]\nconstraint_rules          dev\n")
        sub("[lambdas]\n0.500 0.500\n", "[lambdas]\n0.500 0.500\n\n[foreign_lambdas]\n" + "\n".join(FOREIGN) + "\n")
    return text


def prepare(directory, system, steps, energy=None):
    """A new run directory (it must not exist: the energy table refuses a
    repeated run label, and nothing here removes files). The topology and
    the restart are symlinks to the fixtures."""
    assert system in SYSTEMS, system
    directory.mkdir(parents=True, exist_ok=False)
    (directory / "run.inp").write_text(input_text(system, steps, energy))
    (directory / "system.fep").write_text(fep_text(system))
    (directory / "system.top").symlink_to((SOLVATED / "thrombin.top").resolve())
    (directory / "restart.re").symlink_to((SOLVATED / "thrombin_relaxed.re").resolve())
