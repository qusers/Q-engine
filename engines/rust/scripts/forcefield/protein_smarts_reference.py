"""SMARTS matching on a whole protein (criterion F1b, docs/forcefield-import.md).

Builds the first chain of CDK2 (4825 atoms; ff14SB-prepared fixture
`ff_openmm/cdk2.pdb`) as an
OpenFF molecule with bond orders (`Topology.from_pdb`), writes it as SDF and
records, for every Sage 2.2.1/2.3.0 SMIRKS, the number of tagged matches and
a SHA-256 of their sorted list as RDKit finds them (prepared exactly as
OpenFF's `find_smarts_matches`), plus RDKit's wall time.

    ~/micromamba/envs/qligfep_new_ref/bin/python -I scripts/forcefield/protein_smarts_reference.py
"""

import hashlib
import json
import time
from pathlib import Path

import openff.toolkit
import rdkit
from openff.toolkit import Topology
from openff.toolkit.utils.toolkits import RDKitToolkitWrapper
from rdkit import Chem

ROOT = Path(__file__).resolve().parents[2]
FF = ROOT / "reference/system/ff"
PDB = ROOT / "reference/system/ff_openmm/cdk2.pdb"


def smirks_list():
    import xml.etree.ElementTree as ET

    out = []
    for f in ["openff-2.2.1.offxml", "openff-2.3.0.offxml"]:
        for el in ET.parse(FF / f).getroot().iter():
            s = el.attrib.get("smirks")
            if s and s not in out:
                out.append(s)
    return out


def main():
    top = Topology.from_pdb(str(PDB))
    mol = top.molecule(0)
    mol.to_file(str(FF / "protein_cdk2.sdf"), "SDF")
    rd = RDKitToolkitWrapper()
    rdmol = rd._connection_table_to_rdkit(mol, aromaticity_model="OEAroModel_MDL")
    out = {"openff_toolkit": openff.toolkit.__version__, "rdkit": rdkit.__version__,
           "atoms": mol.n_atoms, "smirks": {}}
    t0 = time.perf_counter()
    for s in smirks_list():
        q = Chem.MolFromSmarts(s)
        idx = {a.GetAtomMapNum(): a.GetIdx() for a in q.GetAtoms() if a.GetAtomMapNum()}
        order = [idx[k] for k in sorted(idx)]
        tuples = set()
        for m in rdmol.GetSubstructMatches(q, uniquify=False, maxMatches=4294967295, useChirality=True):
            tuples.add(tuple(m[i] for i in order))
        text = "\n".join(" ".join(map(str, t)) for t in sorted(tuples))
        out["smirks"][s] = [len(tuples), hashlib.sha256(text.encode()).hexdigest()]
    out["rdkit_seconds"] = time.perf_counter() - t0
    (FF / "protein_smarts_reference.json").write_text(json.dumps(out, sort_keys=True))
    print(mol.n_atoms, "atoms,", len(out["smirks"]), "SMIRKS, RDKit", round(out["rdkit_seconds"], 1), "s")


if __name__ == "__main__":
    main()
