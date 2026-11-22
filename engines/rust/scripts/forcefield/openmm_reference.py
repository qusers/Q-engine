"""Reference systems and energies from OpenMM for force-field import tests.

Criteria F3-F5 in docs/forcefield-import.md. Run with the reference
environment (OpenMM 8.4, OpenFF Toolkit 0.19.0, PDBFixer 1.12):

    ~/micromamba/envs/qligfep_new_ref/bin/python -I \
        scripts/forcefield/openmm_reference.py reference/system/ff_openmm_openmm

For every case it writes, into the output directory:
  <case>.pdb          coordinates with OpenMM's (force-field) names
  <case>_system.xml   the serialized OpenMM System (NoCutoff, no constraints)
  <case>.json         per-force energies (kcal/mol), forces (kcal/mol/A),
                      bonds, residue templates, provenance
Protein inputs come from Q's test resources (QligFEP benchmark proteins).
"""

import json
import os
import random
import shutil
import sys

import numpy as np
import openmm
from openmm import app, unit as u

Q_RES = "/Users/davidararipe/projects/Q-firefix/test/qligfep/resources"
KCAL = u.kilocalorie_per_mole
FF_FILES = ["amber14/protein.ff14SB.xml", "amber14/tip3p.xml"]


def openmm_data(name):
    return os.path.join(os.path.dirname(app.__file__), "data", name)


def coulomb_constant():
    """OpenMM's ONE_4PI_EPS0 in kcal A / (mol e^2), measured: two unit
    charges 1 nm apart."""
    s = openmm.System()
    nb = openmm.NonbondedForce()
    for _ in range(2):
        s.addParticle(1.0)
        nb.addParticle(1.0, 1.0, 0.0)
    s.addForce(nb)
    ctx = openmm.Context(s, openmm.VerletIntegrator(0.001), openmm.Platform.getPlatformByName("Reference"))
    ctx.setPositions([openmm.Vec3(0, 0, 0), openmm.Vec3(1, 0, 0)])
    e = ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
    return e * 10.0 / 4.184


def energies(system, positions):
    for g, f in enumerate(system.getForces()):
        f.setForceGroup(g)
    ctx = openmm.Context(
        system,
        openmm.VerletIntegrator(0.001),
        openmm.Platform.getPlatformByName("Reference"),
    )
    ctx.setPositions(positions)
    out = []
    for g, f in enumerate(system.getForces()):
        st = ctx.getState(getEnergy=True, getForces=True, groups={g})
        out.append(
            {
                "force": type(f).__name__,
                "energy": st.getPotentialEnergy().value_in_unit(KCAL),
                "forces": st.getForces(asNumpy=True)
                .value_in_unit(KCAL / u.angstrom)
                .tolist(),
            }
        )
    return out


def split_nonbonded(system, positions):
    """Coulomb and LJ parts of the NonbondedForce, computed separately."""
    import copy

    parts = {}
    for part in ("coulomb", "lj"):
        s = openmm.XmlSerializer.deserialize(openmm.XmlSerializer.serialize(system))
        for f in s.getForces():
            if isinstance(f, openmm.NonbondedForce):
                for i in range(f.getNumParticles()):
                    q, sig, eps = f.getParticleParameters(i)
                    if part == "coulomb":
                        f.setParticleParameters(i, q, sig, 0.0)
                    else:
                        f.setParticleParameters(i, 0.0, sig, eps)
                for k in range(f.getNumExceptions()):
                    i, j, qq, sig, eps = f.getExceptionParameters(k)
                    if part == "coulomb":
                        f.setExceptionParameters(k, i, j, qq, sig, 0.0)
                    else:
                        f.setExceptionParameters(k, i, j, 0.0, sig, eps)
        e = [x for x in energies(s, positions) if x["force"] == "NonbondedForce"][0]
        parts[part] = e
    return parts


def write_case(out, name, topology, positions, system, extra=None):
    with open(os.path.join(out, f"{name}.pdb"), "w") as fh:
        app.PDBFile.writeFile(topology, positions, fh, keepIds=True)
    with open(os.path.join(out, f"{name}_system.xml"), "w") as fh:
        fh.write(openmm.XmlSerializer.serialize(system))
    pos = np.array(positions.value_in_unit(u.angstrom))
    data = {
        "case": name,
        "openmm": openmm.__version__,
        "coulomb_constant": coulomb_constant(),
        "natoms": topology.getNumAtoms(),
        "positions": pos.tolist(),
        "bonds": sorted(
            sorted([b[0].index, b[1].index]) for b in topology.bonds()
        ),
        "residues": [
            {"name": r.name, "atoms": [a.name for a in r.atoms()]}
            for r in topology.residues()
        ],
        "forces": energies(system, positions),
        "nonbonded_split": split_nonbonded(system, positions),
    }
    data.update(extra or {})
    with open(os.path.join(out, f"{name}.json"), "w") as fh:
        json.dump(data, fh)
    print(name, topology.getNumAtoms(), "atoms")


def split_at_gaps(topology, positions, max_cn=2.0, min_len=3):
    """Start a new chain wherever consecutive residues are not peptide
    bonded (C-N > max_cn A), so gaps become termini instead of long bonds.
    Segments shorter than min_len residues are dropped (ff14SB has no
    template for a residue that is both N- and C-terminal)."""
    pos = positions.value_in_unit(u.angstrom)
    segments = []
    for chain in topology.chains():
        prev = None
        for res in chain.residues():
            atoms = {a.name: a for a in res.atoms()}
            gap = prev is None or not ("C" in prev and "N" in atoms)
            if not gap:
                d = np.linalg.norm(np.array(pos[prev["C"].index]) - np.array(pos[atoms["N"].index]))
                gap = d > max_cn
            if gap:
                segments.append((chain.id, []))
            segments[-1][1].append(res)
            prev = atoms
    new = app.Topology()
    newpos = []
    for cid, residues in segments:
        if len(residues) < min_len:
            continue
        nc = new.addChain(cid)
        for res in residues:
            nr = new.addResidue(res.name, nc, res.id, res.insertionCode)
            for a in res.atoms():
                new.addAtom(a.name, a.element, nr)
                newpos.append(pos[a.index])
    newpos = u.Quantity(newpos, u.angstrom)
    new.createStandardBonds()
    new.createDisulfideBonds(newpos)
    return new, newpos


def place_oxt(topology, positions):
    """PDBFixer puts OXT almost on top of O for these gap-split chains
    (O-OXT ~1.0 A). Rebuild OXT trigonal-planar at C: opposite the
    bisector of C->O and C->CA, 1.25 A from C."""
    pos = np.array(positions.value_in_unit(u.angstrom))
    for res in topology.residues():
        at = {a.name: a.index for a in res.atoms()}
        if {"C", "O", "CA", "OXT"} <= at.keys():
            c = pos[at["C"]]
            e1 = (pos[at["O"]] - c) / np.linalg.norm(pos[at["O"]] - c)
            e2 = (pos[at["CA"]] - c) / np.linalg.norm(pos[at["CA"]] - c)
            d = -(e1 + e2)
            pos[at["OXT"]] = c + 1.25 * d / np.linalg.norm(d)
    return u.Quantity([openmm.Vec3(*p) for p in pos], u.angstrom)


def protein_case(out, name, pdb_path, fixer=False, keep=None):
    ff = app.ForceField(*FF_FILES)
    if fixer:
        from pdbfixer import PDBFixer

        f = PDBFixer(filename=pdb_path)
        f.removeHeterogens(keepWater=False)
        f.topology, f.positions = split_at_gaps(f.topology, f.positions)
        f.findMissingResidues()
        f.missingResidues = {}
        f.findNonstandardResidues()
        f.replaceNonstandardResidues()
        f.findMissingAtoms()
        f.addMissingAtoms()
        top, pos = f.topology, place_oxt(f.topology, f.positions)
        m = app.Modeller(top, pos)
        m.delete([a for a in m.topology.atoms() if a.element.symbol == "H"])
        m.addHydrogens(ff, pH=7.0, platform=openmm.Platform.getPlatformByName("Reference"))
    else:
        p = app.PDBFile(pdb_path)
        m = app.Modeller(p.topology, p.positions)
    if keep is not None:
        m.delete([r for r in m.topology.residues() if r.index not in keep])
    system = ff.createSystem(
        m.topology,
        nonbondedMethod=app.NoCutoff,
        constraints=None,
        rigidWater=False,
        removeCMMotion=False,
    )
    templates = ff.getMatchingTemplates(m.topology)
    write_case(
        out,
        name,
        m.topology,
        m.positions,
        system,
        {
            "forcefield": FF_FILES,
            "source_pdb": pdb_path,
            "templates": [t.name for t in templates],
        },
    )


def water_ions_case(out):
    ff = app.ForceField(*FF_FILES)
    p = app.PDBFile(openmm_data("tip3p.pdb"))
    m = app.Modeller(p.topology, p.positions)
    waters = list(m.topology.residues())[6:]
    m.delete(waters)
    # Two ions placed near the waters.
    top = m.topology
    chain = top.addChain()
    pos = list(m.positions.value_in_unit(u.nanometer))
    for rname, el, xyz in (("NA", "Na", (0.9, 0.9, 0.9)), ("CL", "Cl", (0.3, 1.2, 0.6))):
        r = top.addResidue(rname, chain)
        top.addAtom(rname, app.Element.getBySymbol(el), r)
        pos.append(openmm.Vec3(*xyz))
    pos = u.Quantity(pos, u.nanometer)
    system = ff.createSystem(
        top, nonbondedMethod=app.NoCutoff, constraints=None, rigidWater=False,
        removeCMMotion=False,
    )
    write_case(out, "water_ions", top, pos, system, {"forcefield": FF_FILES})


def sage_cases(out, sage, sdf_files, limit):
    """Ligands parameterised by OpenFF Interchange with supplied charges."""
    from openff.interchange import Interchange
    from openff.toolkit import ForceField, Molecule

    ff = ForceField(sage)
    mols = []
    for path in sdf_files:
        got = Molecule.from_file(path, allow_undefined_stereo=True)
        mols.extend(got if isinstance(got, list) else [got])
    random.Random(0).shuffle(mols)
    tag = os.path.basename(sage).replace(".offxml", "")
    done = 0
    for k, mol in enumerate(mols):
        if done >= limit:
            break
        mol.assign_partial_charges("gasteiger")
        name = f"sage_{tag}_{done:02d}"
        ic = Interchange.from_smirnoff(ff, [mol], charge_from_molecules=[mol])
        system = ic.to_openmm_system(combine_nonbonded_forces=True)
        top = ic.to_openmm_topology()
        pos = ic.positions.to_openmm()
        mol.to_file(os.path.join(out, f"{name}.sdf"), "SDF")
        labels = ff.label_molecules(mol.to_topology())[0]
        lab = {
            h: [[list(map(int, key)), p.id] for key, p in labels[h].items()]
            for h in labels
        }
        write_case(
            out, name, top, pos, system,
            {"forcefield": [os.path.basename(sage)], "labels": lab,
             "charges": [float(c) for c in mol.partial_charges.m]},
        )
        done += 1


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    water_ions_case(out)
    cdk2 = f"{Q_RES}/proteins/cdk2_protein.pdb"
    protein_case(out, "cdk2", cdk2)
    protein_case(out, "a2a_fixed", f"{Q_RES}/proteins/4eiy-AA2AR_protein.pdb", fixer=True)
    import openforcefields

    offdir = os.path.join(os.path.dirname(openforcefields.__file__), "offxml")
    for f in ("openff-2.2.1.offxml", "openff-2.3.0.offxml"):
        shutil.copy(os.path.join(offdir, f), out)
    sdfs = [os.path.join(Q_RES, f) for f in sorted(os.listdir(Q_RES)) if f.endswith("_ligands.sdf")]
    sage_cases(out, os.path.join(offdir, "openff-2.2.1.offxml"), sdfs, 20)
    sage_cases(out, os.path.join(offdir, "openff-2.3.0.offxml"), sdfs, 20)
    for f in FF_FILES:
        shutil.copy(openmm_data(f), os.path.join(out, os.path.basename(f)))


if __name__ == "__main__":
    main()
