"""Reference SMIRNOFF parameter labels for criterion F2
(docs/forcefield-import.md).

For every molecule of reference/system/ff/corpus.sdf (written by
smarts_reference.py) and each Sage file in reference/system/ff/, record the
parameter id that OpenFF Toolkit's ForceField.label_molecules assigns to
each interaction (keys as the toolkit's ValenceDict/ImproperDict), plus the
library charges where they cover the molecule. Output:
reference/system/ff/smirnoff_labels.json (deterministic).

    ~/micromamba/envs/qligfep_new_ref/bin/python -I scripts/forcefield/smirnoff_labels.py
"""

import json
from pathlib import Path

import openff.toolkit
import rdkit
from openff.toolkit import ForceField, Molecule

ROOT = Path(__file__).resolve().parents[2]
FF_DIR = ROOT / "reference/system/ff"
FILES = [
    "openff-2.2.1.offxml",
    "openff_unconstrained-2.2.1.offxml",
    "openff-2.3.0.offxml",
    "openff_unconstrained-2.3.0.offxml",
]
HANDLERS = ["Bonds", "Angles", "ProperTorsions", "ImproperTorsions", "vdW", "Constraints"]


def main():
    mols = Molecule.from_file(str(FF_DIR / "corpus.sdf"), "SDF", allow_undefined_stereo=True)
    out = {
        "openff_toolkit": openff.toolkit.__version__,
        "rdkit": rdkit.__version__,
        "molecules": len(mols),
        "forcefields": {},
    }
    for f in FILES:
        ff = ForceField(str(FF_DIR / f), load_plugins=False)
        per_mol = []
        for mol in mols:
            labels = ff.label_molecules(mol.to_topology())[0]
            entry = {}
            for h in HANDLERS:
                if h not in labels:
                    continue
                entry[h] = sorted([list(map(int, k)), p.id] for k, p in labels[h].items())
            per_mol.append(entry)
        out["forcefields"][f] = per_mol
        print(f, len(per_mol))
    (FF_DIR / "smirnoff_labels.json").write_text(json.dumps(out, sort_keys=True))


if __name__ == "__main__":
    main()
