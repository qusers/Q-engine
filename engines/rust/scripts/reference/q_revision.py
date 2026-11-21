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

# Q `dev` for the constraint solvers only (LINCS, SETTLE, strict SHAKE;
# docs/lincs-settle.md). `origin/dev` was at this commit on 2026-11-21.
# Reference builds revert 1ba96fe8 (bonded singularity handling) in md.f90
# unless stated otherwise; see scripts/reference/constraint_cases.py.
DEV_BRANCH = "dev"
DEV_REVISION = "74f4739c2acb502dab698df8d50c74b91452438d"
DEV_REVERTED = "1ba96fe85373cbf769dc1af9373fa0776ca46c1b"

# QGPU constraint solvers for the follow-up issues #9/#10 (docs/
# constraints-issues.md): CPU LINCS (src/core/cpu/src/cpu_lincs.cpp) and the
# CUDA SETTLE kernel (src/core/cuda/src/cuda_settle.cu). `feature/qgpu` was
# at this commit when the work was assigned (2026-11-21); the pin is kept.
QGPU_CONSTRAINTS_BRANCH = "feature/qgpu"
QGPU_CONSTRAINTS_REVISION = "0d616a7c2518b85b4e52c53b64eb9b8e08bfc0c8"
