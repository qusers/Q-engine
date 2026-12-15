"""A notebook-style walk through the rustfep Python API (docs/python-api.md).

Runs on the vacuum benzene FEP fixture of the rustFEP repository:

    python crates/rustfep-py/examples/fep_windows.py [workdir]

Each "# %%" block is one notebook cell.
"""

# %% Setup: a folder with a topology, an FEP file and a qdyn input
import os
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np

import rustfep

repo = Path(__file__).resolve().parents[3]
system = Path(
    os.environ.get("RUSTFEP_REFERENCE")
    or os.environ.get("Q_FIXTURES_DIR")
    or (repo / "reference" / "system")
)
work = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(tempfile.mkdtemp(prefix="rustfep_"))
work.mkdir(parents=True, exist_ok=True)
shutil.copy(system / "benzene_arithmetic_synthetic.top", work / "system.top")
shutil.copy(system / "fep/benzene_fep_arithmetic_synthetic.fep", work / "system.fep")
shutil.copy(system / "qdyn/vacuum_seed/run.inp", work / "eq.inp")

# Threads and the fast/exact mode are process-wide: set them before the first run
# (or use RUSTFEP_THREADS / RUSTFEP_FAST, which take precedence). The default mode is the
# `rustfep qdyn` default.
if "RUSTFEP_THREADS" not in os.environ:
    rustfep.set_threads(1)

# %% Load once: topology, FEP file and restart file are read here, and only here
engine = rustfep.Engine(work / "eq.inp")
print(engine.n_atoms, "atoms,", engine.n_states, "states, lambdas", engine.lambdas)

# %% Equilibrate at lambda = (0.5, 0.5): 1000 steps, energies in memory only
engine.update_config(steps=1000, energy=10, energy_file="", trajectory_file="", final_file="")
eq = engine.run()
print(f"equilibration: {eq.n_frames} frames, final Upot {eq.final_upot:.3f}, "
      f"T {eq.final_temperature:.1f} K")

# %% FEP windows in memory, each continuing from the previous one (no files)
lambdas = [(0.5, 0.5), (0.25, 0.75), (0.0, 1.0)]
results = {}
table = work / "energy_table.csv"
for k, lam in enumerate(lambdas):
    engine.update_config(lambdas=lam, steps=2000, energy=5)
    r = engine.run()
    name = f"md_{round(lam[0] * 1000):04d}_{round(lam[1] * 1000):04d}.en"
    results[name] = r
    # one table for the whole campaign, labelled as qfep names the run; rerunning the
    # example replaces the window's earlier rows ("continue" would add more sampling)
    r.append_csv(table, run=name.removesuffix(".en"), if_exists="replace")
    gap = r.q_energy[:, 0] - r.q_energy[:, 1]
    print(f"window {lam}: mean gap {gap.mean():8.3f} kcal/mol over {r.n_frames} frames")

# %% Free energy with qfep, from the energies in memory
qfep_input = "\n".join([
    str(len(results)),    # number of energy files
    "2 0",                # states, off-diagonal elements
    "0.596 100",          # kT, frames to skip
    "50",                 # bins
    "10",                 # minimum points per bin
    "0.0",                # alpha
    "0",                  # couplings
    "1 -1",               # linear combination of states
    *results,             # file names: from lambda_1 = 0.5 down to 0
]) + "\n"
report = rustfep.qfep(qfep_input, results, workdir=work)   # also writes energies.csv (Q dev)
# the same text as `rustfep qfep < qfep.inp`; Part 1 is the FEP summary
print(report[report.index("# Part 1"):report.index("# Part 2")])

# %% Energies and forces of the current frame, and the state
frame = engine.compute()
print("Q energies now:", frame.q_energy, "max |F|:", np.abs(frame.forces).max())
state = engine.get_state()              # coords, velocities, box, theta_corr
engine.write_restart("after_windows.re")  # a Q restart file (relative to workdir)

# %% The energy table: pandas-friendly
try:
    import pandas as pd
    df = pd.read_csv(table)
    print(df.groupby("run")[["SUM_1", "SUM_2", "Temp"]].mean())
except ImportError:
    print(table.read_text().splitlines()[0][:200], "...")
print("work folder:", work)
