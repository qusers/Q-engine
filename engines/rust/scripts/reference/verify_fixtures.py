"""Check regenerated reference fixtures against reference/fixtures.sha256.

Usage: python3 scripts/reference/verify_fixtures.py
The fixture root is found as by rustfep::reference: $RUSTFEP_REFERENCE, then
$Q_FIXTURES_DIR (the first that is set and not empty), then reference/system/.
Exit status 0 only if every listed file exists and matches, and no unlisted
file is present under the fixture root (except the build copies in q6/).
"""
import hashlib
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
SYSTEM = next((Path(d) for d in (os.environ.get(v) for v in ("RUSTFEP_REFERENCE", "Q_FIXTURES_DIR"))
               if d), ROOT / "reference/system")


def main():
    expected = {}
    for line in (ROOT / "reference/fixtures.sha256").read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        expected[name] = digest
    present = {str(p.relative_to(SYSTEM)) for p in SYSTEM.rglob("*") if p.is_file()
               and p.relative_to(SYSTEM).parts[0] != "q6"} if SYSTEM.exists() else set()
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
