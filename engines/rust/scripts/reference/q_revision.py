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

# Nonlinear soft-core (Gapsys/Beutler), per-state Born term and foreign-work
# output: Q branch `feature/softcore-charge-changing`, pinned here
# (docs/softcore-nonlinear.md). Used only by scripts/reference/softcore_cases.py.
SOFTCORE_BRANCH = "feature/softcore-charge-changing"
SOFTCORE_REVISION = "998f7498a4a0c4848b244ac68a5e763c48fdbd1b"
