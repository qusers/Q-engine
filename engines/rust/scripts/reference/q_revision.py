"""The Q revision every reference fixture is built from (one place).

Fortran reference: Q `main` (user, 2026-11-18: the Fortran implementation is
the guide; fetch and pull from main). Before this the fixtures came from
c783d27062f47e256edf3b82ba8d842290e5240e (`feature/qgpu`), whose Fortran is
older than main's.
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

# Q `dev` for the constraint solvers only (LINCS, SETTLE, strict SHAKE;
# specifications/lincs-settle.md). `origin/dev` was at this commit on 2026-11-21.
# Reference builds revert 1ba96fe8 (bonded singularity handling) in md.f90
# unless stated otherwise; see scripts/reference/constraint_cases.py.
DEV_BRANCH = "dev"
DEV_REVERTED = "1ba96fe85373cbf769dc1af9373fa0776ca46c1b"

# QGPU constraint solvers for the follow-up issues #9/#10 (docs/
# constraints-issues.md): CPU LINCS (src/core/cpu/src/cpu_lincs.cpp) and the
# CUDA SETTLE kernel (src/core/cuda/src/cuda_settle.cu). `feature/qgpu` was
# at this commit when the work was assigned (2026-11-21); the pin is kept.
QGPU_CONSTRAINTS_BRANCH = "feature/qgpu"
QGPU_CONSTRAINTS_REVISION = "0d616a7c2518b85b4e52c53b64eb9b8e08bfc0c8"

# Nonlinear soft-core (Gapsys/Beutler), per-state Born term and foreign-work
# output: Q branch `feature/softcore-charge-changing`, pinned here
# (specifications/softcore-nonlinear.md). Used only by scripts/reference/softcore_cases.py.
SOFTCORE_BRANCH = "feature/softcore-charge-changing"
SOFTCORE_REVISION = "998f7498a4a0c4848b244ac68a5e763c48fdbd1b"

# FIRE minimiser and the removal of `excluded_thermostat frozen`
# (specifications/fire-minimiser.md, branch feat/fire-minimiser): Q branch `dev`,
# pinned here (Q dev has moved on since; the pin is deliberate). Only the
# FIRE code path, the SHAKE solver it calls and the frozen-option removal
# are taken from this revision.
FIRE_BRANCH = "dev"
FIRE_REVISION = "74f4739c2acb502dab698df8d50c74b91452438d"

# The corrected FIRE (fixes defects D1-D3 of specifications/fire-minimiser.md):
# Q dev FIRE_REVISION plus reference/q6/fire-constraint-projection.patch
# (exact constraint projection; not in this repository, see reference/PROVENANCE.md).
# The patch is not upstream: it equals local commit 3932ff16 on branch
# fix/fire-constraint-projection of the developer's Q checkout, which was not
# pushed. rustFEP's FIRE is bit-identical to Q dev + this patch (with 1ba96fe8
# reverted, as for FIRE_REVISION's fixtures).
FIRE_FIX_PATCH = "reference/q6/fire-constraint-projection.patch"
FIRE_FIX_LOCAL_COMMIT = "3932ff168758c2385a82cb85138828617730a52f"
