"""Energy-drift measurements for issue #11 (docs/constraints-issues.md, I11.1
and I11.2).

The C8 system: Na+-benzene-water sphere (frozen fixture
sphere/na_water_shake_constraints.top, no FEP file), polarisation off,
bath_coupling 1e9 fs (effectively NVE), 99 A cut-offs, seed 112,
initial_temperature 300, output every step, 2 ps. Each variant changes one
setting from that baseline and is run by one or more programs:

  rustfep   target/release/rustfep (main rules unless the keys are dev keys;
            the CLI default fast mode); rustfep_exact: RUSTFEP_FAST=0
  q_main    build/qdyn (Q main reference build, existing pipeline)
  q_dev     build/qdyn-dev (Q dev pin, 1ba96fe8 reverted)

The total energy per step is taken from each program's own log (Q: the
`SUM total` column of every energy summary; rustFEP: `Utot` of every step
block). Drift = least-squares slope in kcal/mol/ps over the run; also the
detrended standard deviation and the first and last totals.

Usage: python3 scripts/reference/drift_cases.py <variant>[,<variant>...] <program>[,...]
       (variants and programs: see VARIANTS and PROGRAMS; `all` for every one)
Writes build/drift/<program>_<variant>/ and appends results to
build/drift/results.jsonl.
"""
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
TOP = ROOT / "reference/system/sphere/na_water_shake_constraints.top"
OUT = ROOT / "build/drift"

PROGRAMS = {
    "rustfep": [str(ROOT / "target/release/rustfep"), "qdyn"],
    # The CLI defaults to the fast mode; the exact mode reproduces Q main.
    "rustfep_exact": [str(ROOT / "target/release/rustfep"), "qdyn"],
    "q_main": [str(ROOT / "build/qdyn/src/q6/qdyn")],
    "q_dev": [str(ROOT / "build/qdyn-dev/src/q6/qdyn")],
}

BASE = dict(
    steps=2000, stepsize=1.0, tau=1.0e9, radial=60.0, shell=10.0, polarisation="off",
    # The C8 test wrote `polarisation`; Q (and rustFEP) only read
    # `polarization`, so the baseline keeps Q's default (restraint on).
    polkey="polarisation",
    constraints="shake_solvent             on\nshake_hydrogens           on\n",
    restart=None, extra_md="",
)

MAIN_SHAKE = "shake_solvent             on\nshake_hydrogens           on\n"
VARIANTS = {
    "base": {},
    "dt05": dict(steps=4000, stepsize=0.5),
    "dt025": dict(steps=8000, stepsize=0.25),
    "dt2": dict(steps=1000, stepsize=2.0),
    "noradial": dict(radial=0.0),
    "noshell": dict(shell=0.0),
    "norestraint": dict(radial=0.0, shell=0.0),
    "noconstraints_dt025": dict(steps=8000, stepsize=0.25, constraints="shake_solvent             off\n"),
    "noconstraints_dt05": dict(steps=4000, stepsize=0.5, constraints="shake_solvent             off\n"),
    "strict": dict(constraints="constraint_rules          dev\n" + MAIN_SHAKE),
    "settle": dict(constraints="constrain_hydrogens       on\nconstraint_algorithm      SHAKE SETTLE\n"),
    "lincs": dict(constraints="constrain_hydrogens       on\n"),
}
# The same with the water-polarisation restraint really off.
NOPOL = dict(polkey="polarization", polarisation="off")
VARIANTS.update({f"nopol_{k}" if k != "base" else "nopol": dict(v, **NOPOL)
                 for k, v in list(VARIANTS.items())})

TEMPLATE = """[MD]
steps                     {steps}
stepsize                  {stepsize}
temperature               300.0
bath_coupling             {tau}
{seed}{constraints}{extra_md}lrf                       off

[cut-offs]
solute_solvent            99.0
solute_solute             99.0
solvent_solvent           99.0
q_atom                    99.0
lrf                       99.0

[sphere]
shell_force               {shell}
shell_radius              20

[solvent]
radial_force              {radial}
{polkey:<26}{polarisation}
polarisation_force        20.0
charge_correction         off

[intervals]
output                    1
non_bond                  1

[files]
topology                  system.top
{restart}final                     final.re
"""


def text(settings, program):
    s = dict(BASE, **settings)
    constraints = s["constraints"]
    if not program.startswith("rustfep"):
        # Q ignores rustFEP's constraint_rules key; Q dev applies its own rules.
        constraints = constraints.replace("constraint_rules          dev\n", "")
    seed = "" if s["restart"] else "random_seed               112\ninitial_temperature       300.0\n"
    restart = "restart                   restart.re\n" if s["restart"] else ""
    return TEMPLATE.format(steps=s["steps"], stepsize=s["stepsize"], tau=s["tau"], seed=seed,
                           constraints=constraints, extra_md=s["extra_md"], shell=s["shell"],
                           radial=s["radial"], polarisation=s["polarisation"], polkey=s["polkey"],
                           restart=restart)


def totals(log, program):
    if program.startswith("rustfep"):
        return [float(m) for m in re.findall(r"^Utot\t(\S+)$", log, re.M)]
    return [float(m) for m in re.findall(r"^SUM\s+(\S+)\s+\S+\s+\S+$", log, re.M)]


def fit(values, dt_fs):
    n = len(values)
    t = [i * dt_fs / 1000.0 for i in range(n)]
    mt, mv = sum(t) / n, sum(values) / n
    sxx = sum((a - mt) ** 2 for a in t)
    slope = sum((a - mt) * (b - mv) for a, b in zip(t, values)) / sxx
    sd = (sum((b - mv - slope * (a - mt)) ** 2 for a, b in zip(t, values)) / n) ** 0.5
    return slope, sd


def run(variant, program):
    settings = VARIANTS[variant]
    directory = OUT / f"{program}_{variant}"
    if directory.exists():
        shutil.rmtree(directory)
    directory.mkdir(parents=True)
    shutil.copyfile(TOP, directory / "system.top")
    if settings.get("restart"):
        shutil.copyfile(settings["restart"], directory / "restart.re")
    (directory / "run.inp").write_text(text(settings, program))
    env = dict(os.environ, RUSTFEP_FAST="0") if program == "rustfep_exact" else None
    proc = subprocess.run([*PROGRAMS[program], "run.inp"], cwd=directory, capture_output=True,
                          text=True, timeout=7200, env=env)
    (directory / "log").write_text(proc.stdout + proc.stderr)
    values = totals(proc.stdout, program)
    dt = dict(BASE, **settings)["stepsize"]
    result = {"variant": variant, "program": program, "returncode": proc.returncode,
              "points": len(values)}
    if len(values) > 10:
        slope, sd = fit(values, dt)
        result.update(slope=round(slope, 3), sd=round(sd, 3), first=values[0], last=values[-1])
    with open(OUT / "results.jsonl", "a") as f:
        f.write(json.dumps(result) + "\n")
    print(json.dumps(result), flush=True)
    return result


def main():
    variants = list(VARIANTS) if sys.argv[1] == "all" else sys.argv[1].split(",")
    programs = list(PROGRAMS) if sys.argv[2] == "all" else sys.argv[2].split(",")
    OUT.mkdir(parents=True, exist_ok=True)
    for program in programs:
        for variant in variants:
            run(variant, program)


if __name__ == "__main__":
    main()
