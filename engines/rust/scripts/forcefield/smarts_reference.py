"""Reference fixtures for criterion F1 (docs/forcefield-import.md).

Usage:
    ~/micromamba/envs/qligfep_new_ref/bin/python -I \
        scripts/forcefield/smarts_reference.py [Q-firefix checkout]

Writes reference/system/ff/ (git-ignored):

- corpus.sdf: every corpus molecule (Kekulé, explicit H, OpenFF bond orders,
  formal charges, Gasteiger partial charges as `atom.dprop.PartialCharge`);
- smarts_reference.json: per molecule the RDKit AROMATICITY_MDL aromatic
  atoms and bonds, and for every distinct `smirks` of the Sage files the
  sorted tagged tuples of RDKit `GetSubstructMatches(uniquify=False)` on the
  molecule prepared exactly as `RDKitToolkitWrapper.find_smarts_matches`
  prepares it (`_connection_table_to_rdkit` + `_find_smarts_matches`);
- the Sage .offxml files the SMIRKS come from;
- provenance.json: tool versions, inputs and SHA-256 of every file written.
"""
import hashlib
import json
import os
import re
import shutil
import sys
import warnings
from pathlib import Path

import numpy as np
import openforcefields
import openff.toolkit
import rdkit
from openff.toolkit import Molecule
from openff.toolkit.utils import RDKitToolkitWrapper
from rdkit import Chem, RDLogger

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "reference/system/ff"
OFFXML = [
    "openff-2.2.1.offxml",
    "openff_unconstrained-2.2.1.offxml",
    "openff-2.3.0.offxml",
    "openff_unconstrained-2.3.0.offxml",
]

# Hand-picked edge cases (name, SMILES).
EDGE_CASES = [
    ("benzene", "c1ccccc1"),
    ("pyridine", "c1ccncc1"),
    ("pyridinium", "c1cc[nH+]cc1"),
    ("pyridine_n_oxide", "[O-][n+]1ccccc1"),
    ("pyrrole", "c1cc[nH]c1"),
    ("furan", "c1ccoc1"),
    ("thiophene", "c1ccsc1"),
    ("imidazole", "c1c[nH]cn1"),
    ("imidazolium", "c1c[nH+]c[nH]1"),
    ("indole", "c1ccc2[nH]ccc2c1"),
    ("naphthalene", "c1ccc2ccccc2c1"),
    ("azulene", "c1ccc2cccc2cc1"),
    ("quinoline", "c1ccc2ncccc2c1"),
    ("purine", "c1ncc2[nH]cnc2n1"),
    ("adenine", "Nc1ncnc2[nH]cnc12"),
    ("biphenyl", "c1ccc(cc1)-c1ccccc1"),
    ("anthracene", "c1ccc2cc3ccccc3cc2c1"),
    ("phenanthrene", "c1ccc2c(c1)ccc1ccccc12"),
    ("pyrene", "c1cc2ccc3cccc4ccc(c1)c2c34"),
    ("pyridone", "O=c1cccc[nH]1"),
    ("uracil", "O=c1cc[nH]c(=O)[nH]1"),
    ("cyclopropane", "C1CC1"),
    ("cyclobutane", "C1CCC1"),
    ("cyclopentane", "C1CCCC1"),
    ("cyclohexane", "C1CCCCC1"),
    ("cycloheptane", "C1CCCCCC1"),
    ("cyclooctane", "C1CCCCCCC1"),
    ("cyclooctatetraene", "C1=CC=CC=CC=C1"),
    ("cyclobutadiene", "C1=CC=C1"),
    ("norbornane", "C1CC2CCC1C2"),
    ("bicyclo222octane", "C1CC2CCC1CC2"),
    ("bicyclo310hexane", "C1CC2CC2C1"),
    ("cubane", "C12C3C4C1C5C2C3C45"),
    ("adamantane", "C1C2CC3CC1CC(C2)C3"),
    ("spiro44nonane", "C1CCC2(C1)CCCC2"),
    ("decalin", "C1CCC2CCCCC2C1"),
    ("tetralin", "c1ccc2c(c1)CCCC2"),
    ("indane", "c1ccc2c(c1)CCC2"),
    ("acetamide", "CC(=O)N"),
    ("nmethylacetamide", "CC(=O)NC"),
    ("methanesulfonamide", "CS(=O)(=O)N"),
    ("dimethylsulfone", "CS(=O)(=O)C"),
    ("dimethylsulfoxide", "CS(=O)C"),
    ("methylphosphate", "COP(=O)([O-])[O-]"),
    ("phosphoric_acid", "OP(=O)(O)O"),
    ("nitrobenzene", "c1ccccc1[N+](=O)[O-]"),
    ("trimethylamine_oxide", "C[N+](C)(C)[O-]"),
    ("acetonitrile", "CC#N"),
    ("benzonitrile", "N#Cc1ccccc1"),
    ("methyl_azide", "CN=[N+]=[N-]"),
    ("acetate", "CC(=O)[O-]"),
    ("acetic_acid", "CC(=O)O"),
    ("methylammonium", "C[NH3+]"),
    ("tetramethylammonium", "C[N+](C)(C)C"),
    ("guanidinium", "NC(=[NH2+])N"),
    ("fluorobenzene", "Fc1ccccc1"),
    ("chlorobenzene", "Clc1ccccc1"),
    ("bromobenzene", "Brc1ccccc1"),
    ("iodobenzene", "Ic1ccccc1"),
    ("trifluoromethane", "FC(F)F"),
    ("sodium", "[Na+]"),
    ("chloride", "[Cl-]"),
    ("potassium", "[K+]"),
    ("lithium", "[Li+]"),
    ("bromide", "[Br-]"),
    ("iodide", "[I-]"),
    ("water", "O"),
    ("methane", "C"),
    ("tropylium", "C1=CC=C[CH+]C=C1"),
    ("cyclopentadienyl_anion", "C1=CC=C[CH-]1"),
    ("cyclopropenyl_cation", "C1=C[CH+]1"),
    ("cyclododecane", "C1CCCCCCCCCCC1"),
    ("macrocycle_lactam", "O=C1CCCCCCCCCCCCN1"),
    ("ethene", "C=C"),
    ("ethyne", "C#C"),
    ("allene", "C=C=C"),
    ("ketene", "C=C=O"),
    ("acetone", "CC(C)=O"),
    ("thioacetamide", "CC(=S)N"),
    ("methanethiol", "CS"),
    ("dimethyl_disulfide", "CSSC"),
    ("thiazole", "c1cscn1"),
    ("oxazole", "c1cocn1"),
    ("tetrazole", "c1nnn[nH]1"),
    ("triazine", "c1ncncn1"),
    ("pyrimidine", "c1cncnc1"),
    ("benzimidazole", "c1ccc2[nH]cnc2c1"),
    ("benzofuran", "c1ccc2occc2c1"),
    ("carbazole", "c1ccc2c(c1)[nH]c1ccccc12"),
    ("isoquinolinone", "O=c1[nH]ccc2ccccc12"),
    ("caffeine", "Cn1cnc2c1c(=O)n(C)c(=O)n2C"),
    ("xenon", "[Xe]"),
    ("cesium", "[Cs+]"),
    ("rubidium", "[Rb+]"),
    ("magnesium", "[Mg+2]"),
    ("bridged_tricycle", "C1CC2CC3CC1CC(C2)C3"),
    ("fused_bicyclic_5_7", "C1CCC2CCCC2CC1"),
    ("quinuclidine", "C1CN2CCC1CC2"),
    ("benzoquinone", "O=C1C=CC(=O)C=C1"),
    ("fulvene", "C=C1C=CC=C1"),
    ("trimethylphosphine", "CP(C)C"),
    ("methylsulfonate", "CS(=O)(=O)[O-]"),
]


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_smirks(offxml_dir):
    smirks = set()
    for name in OFFXML:
        text = (offxml_dir / name).read_text()
        smirks |= set(re.findall(r'smirks="([^"]*)"', text))
    return sorted(smirks)


def molblock(mol, name, charges):
    """V2000 record from the OpenFF molecule's own Kekulé bond orders."""
    lines = [name, "  rustFEP smarts_reference.py", ""]
    lines.append(f"{mol.n_atoms:3d}{mol.n_bonds:3d}  0  0  0  0  0  0  0  0999 V2000")
    conf = mol.conformers[0].m_as("angstrom") if mol.conformers else np.zeros((mol.n_atoms, 3))
    for atom, xyz in zip(mol.atoms, conf):
        lines.append(f"{xyz[0]:10.4f}{xyz[1]:10.4f}{xyz[2]:10.4f} {atom.symbol:<3} 0  0  0  0  0  0  0  0  0  0  0  0")
    for bond in mol.bonds:
        lines.append(f"{bond.atom1_index + 1:3d}{bond.atom2_index + 1:3d}{bond.bond_order:3d}  0")
    charged = [(i + 1, a.formal_charge.m_as("elementary_charge")) for i, a in enumerate(mol.atoms)]
    charged = [(i, int(q)) for i, q in charged if q != 0]
    for start in range(0, len(charged), 8):
        chunk = charged[start:start + 8]
        lines.append(f"M  CHG{len(chunk):3d}" + "".join(f"{i:4d}{q:4d}" for i, q in chunk))
    lines.append("M  END")
    lines.append("> <atom.dprop.PartialCharge>")
    lines.append(" ".join(repr(float(q)) for q in charges))
    lines.append("")
    lines.append("$$$$")
    return "\n".join(lines) + "\n"


def corpus(q_firefix):
    mols = []
    for path in sorted((q_firefix / "test/qligfep/resources").glob("*_ligands.sdf")):
        loaded = Molecule.from_file(str(path), allow_undefined_stereo=True)
        if not isinstance(loaded, list):
            loaded = [loaded]
        for k, mol in enumerate(loaded):
            mols.append((f"{path.stem}:{k}:{mol.name}", mol, path.name))
    for name, smi in EDGE_CASES:
        mol = Molecule.from_smiles(smi, allow_undefined_stereo=True)
        mol.generate_conformers(n_conformers=1)
        mols.append((f"edge:{name}", mol, None))
    return mols


def main():
    RDLogger.DisableLog("rdApp.*")
    warnings.filterwarnings("ignore")
    q_firefix = Path(sys.argv[1] if len(sys.argv) > 1 else "/Users/davidararipe/projects/Q-firefix")
    offxml_dir = Path(openforcefields.__file__).parent / "offxml"
    OUT.mkdir(parents=True, exist_ok=True)
    for name in OFFXML:
        shutil.copyfile(offxml_dir / name, OUT / name)
    smirks = load_smirks(offxml_dir)
    queries = []
    for s in smirks:
        q = Chem.MolFromSmarts(s)
        assert q is not None, s
        idx = {a.GetAtomMapNum() - 1: a.GetIdx() for a in q.GetAtoms() if a.GetAtomMapNum()}
        queries.append((q, [idx[k] for k in sorted(idx)]))

    tk = RDKitToolkitWrapper()
    max_matches = int(np.iinfo(np.uintc).max)
    records, sdf = [], []
    for name, mol, source in corpus(q_firefix):
        try:
            mol.assign_partial_charges("gasteiger", toolkit_registry=tk)
            charges = [float(q) for q in mol.partial_charges.m_as("elementary_charge")]
        except Exception:  # noqa: BLE001 - Gasteiger fails for some ions
            charges = [float(a.formal_charge.m_as("elementary_charge")) for a in mol.atoms]
        sdf.append(molblock(mol, name, charges))
        # Exactly RDKitToolkitWrapper.find_smarts_matches.
        rdmol = tk._connection_table_to_rdkit(mol, aromaticity_model="OEAroModel_MDL")
        matches = {}
        for k, (q, map_list) in enumerate(queries):
            full = rdmol.GetSubstructMatches(q, uniquify=False, maxMatches=max_matches, useChirality=True)
            tagged = sorted({tuple(m[x] for x in map_list) for m in full})
            if tagged:
                matches[str(k)] = [list(t) for t in tagged]
        records.append({
            "name": name,
            "source": source,
            "n_atoms": rdmol.GetNumAtoms(),
            "aromatic_atoms": [a.GetIdx() for a in rdmol.GetAtoms() if a.GetIsAromatic()],
            "aromatic_bonds": sorted([sorted([b.GetBeginAtomIdx(), b.GetEndAtomIdx()])
                                      for b in rdmol.GetBonds() if b.GetIsAromatic()]),
            "aromatic_type_bonds": sorted([sorted([b.GetBeginAtomIdx(), b.GetEndAtomIdx()])
                                           for b in rdmol.GetBonds()
                                           if b.GetBondType() == Chem.BondType.AROMATIC]),
            "matches": matches,
        })
    (OUT / "corpus.sdf").write_text("".join(sdf))
    reference = {
        "description": "RDKit AROMATICITY_MDL aromaticity and Sage SMIRKS tagged matches "
                       "(OpenFF find_smarts_matches preparation, uniquify=False)",
        "smirks": smirks,
        "molecules": records,
    }
    (OUT / "smarts_reference.json").write_text(json.dumps(reference, indent=0) + "\n")
    written = sorted(p for p in OUT.iterdir() if p.name != "provenance.json")
    provenance = {
        "script": "scripts/forcefield/smarts_reference.py",
        "rdkit": rdkit.__version__,
        "openff_toolkit": openff.toolkit.__version__,
        "openforcefields_dir": str(offxml_dir),
        "python": sys.version.split()[0],
        "q_firefix_ligands": str(q_firefix / "test/qligfep/resources"),
        "q_firefix_revision": os.popen(f"git -C {q_firefix} rev-parse HEAD").read().strip(),
        "n_molecules": len(records),
        "n_benchmark_ligands": sum(1 for r in records if r["source"]),
        "n_edge_cases": sum(1 for r in records if not r["source"]),
        "n_smirks": len(smirks),
        "sha256": {p.name: sha256(p) for p in written},
    }
    (OUT / "provenance.json").write_text(json.dumps(provenance, indent=1) + "\n")
    print(json.dumps({k: v for k, v in provenance.items() if k != "sha256"}, indent=1))


if __name__ == "__main__":
    main()
