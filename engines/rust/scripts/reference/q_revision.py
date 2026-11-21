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

# FIRE minimiser and the removal of `excluded_thermostat frozen`
# (docs/fire-minimiser.md, branch feat/fire-minimiser): Q branch `dev`,
# pinned here (Q dev has moved on since; the pin is deliberate). Only the
# FIRE code path, the SHAKE solver it calls and the frozen-option removal
# are taken from this revision.
FIRE_BRANCH = "dev"
FIRE_REVISION = "74f4739c2acb502dab698df8d50c74b91452438d"

# The corrected FIRE (docs/fire-fix.md, Part 2): Q dev FIRE_REVISION plus
# reference/q6/fire-constraint-projection.patch (exact constraint projection).
# The patch is not upstream: it equals local commit 3932ff16 on branch
# fix/fire-constraint-projection of the developer's Q checkout, which was not
# pushed. rustFEP's FIRE is bit-identical to Q dev + this patch (with 1ba96fe8
# reverted, as for FIRE_REVISION's fixtures).
FIRE_FIX_PATCH = "reference/q6/fire-constraint-projection.patch"
FIRE_FIX_LOCAL_COMMIT = "3932ff168758c2385a82cb85138828617730a52f"
