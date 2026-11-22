"""Check regenerated reference fixtures against reference/fixtures.sha256.

Usage: python3 scripts/reference/verify_fixtures.py
Exit status 0 only if every listed file exists and matches, and no unlisted
file is present under reference/system/ (except the build copies in q6/ and
the OpenMM force-field fixtures in ff_openmm/, which are generated together
and checked against each other; see docs/forcefield-import.md).
"""
import hashlib
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
SYSTEM = ROOT / "reference/system"


def main():
    expected = {}
    for line in (ROOT / "reference/fixtures.sha256").read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        expected[name] = digest
    present = {str(p.relative_to(SYSTEM)) for p in SYSTEM.rglob("*") if p.is_file()
               and p.relative_to(SYSTEM).parts[0] not in ("q6", "ff_openmm")} if SYSTEM.exists() else set()
    missing = sorted(set(expected) - present)
    extra = sorted(present - set(expected))
    wrong = sorted(n for n in set(expected) & present
                   if hashlib.sha256((SYSTEM / n).read_bytes()).hexdigest() != expected[n])
    for label, names in (("missing", missing), ("unexpected", extra), ("mismatch", wrong)):
        for name in names:
            print(f"{label}: {name}")
    print(f"{len(expected) - len(missing) - len(wrong)}/{len(expected)} fixtures match")
    return 1 if missing or extra or wrong else 0


if __name__ == "__main__":
    sys.exit(main())
