"""The Q revision every reference fixture is built from (one place).

Fortran reference: Q `main` (user, 2026-11-18: the Fortran implementation is
the guide; fetch and pull from main). Before this the fixtures came from
c783d27062f47e256edf3b82ba8d842290e5240e (`feature/qgpu`), whose Fortran is
older than main's (see docs/startup-handoff.md, re-baseline).
"""
REVISION = "ebb00769cc91e6c1cb1c9eccf4be4adb97ce743a"

# Test data (topologies, FEP and restraint inputs under test/data/). Q main
# carries only part of it (no thrombin or cdk2 systems); the QGPU branch
# carries all of it, and every file present in both is byte-identical
# (checked 2026-11-18). Data only: no code is taken from this revision.
DATA_REVISION = "c783d27062f47e256edf3b82ba8d842290e5240e"

# Python API design references (feat/python-api; design only, no numerics
# and no code taken). Q `feature/persistent-qdyn` (persistent qdyn, Python
# FortranEngine, RunResult) and Q `feature/qgpu_support_python_api`
# (QGPU's Python API, PR #139: energy.RunResult, engine.Engine, fep.py,
# run_walk.py). Both pins were the branch tips on 2026-11-21.
PERSISTENT_QDYN_BRANCH = "feature/persistent-qdyn"
PERSISTENT_QDYN_REVISION = "fe6a98480fc784ba564ae08f3cab4fa8f84501cf"
QGPU_PYTHON_API_BRANCH = "feature/qgpu_support_python_api"
QGPU_PYTHON_API_REVISION = "cd41722fde2de8b85c147f779243f47aa9456711"

# Q `dev` (branch tip fetched 2026-11-21): the reference for features ported
# from dev only (docs/qfep-energies-csv.md and the parallel dev ports). Q main
# stays the reference for everything else.
DEV_REVISION = "74f4739c2acb502dab698df8d50c74b91452438d"
