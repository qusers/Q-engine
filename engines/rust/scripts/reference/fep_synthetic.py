"""Synthetic FEP files for the reader oracle (not Q fixtures).

Q's tracked FEP files use only [FEP], [atoms], [change_charges],
[atom_types], [change_atoms], [softcore], [bond_types] and [change_bonds],
always in the new format. These variants cover the remaining sections, the
legacy format, the switch atom for periodic topologies, offsets, residue
selection, Q's keyword-file quirks and rejections. Each is paired with a
base topology from the corpus; Q's own loader decides acceptance.
"""

BENZENE = "test/data/topology/benzene-vacuum.top"
DUALTOP = "test/data/topology/dualtop_vacuum.top"
THROMBIN = "test/data/topology/thrombin.top"
PBC = "synthetic:pbc"

ATOMS = "[atoms]\n" + "".join(f"{k} {k}\n" for k in range(1, 13))
CHARGES = "[change_charges]\n" + "".join(
    f"{k} {-0.115 if k <= 6 else 0.115:.4f} {0.0 if k % 2 else 0.05:.4f}\n" for k in range(1, 13))
TYPES_GEOMETRIC = """[atom_types]
C   1059.13 23.67 0.0 0.0 748.92 16.74 12.011
H   69.58 4.91 0.0 0.0 49.20 3.47 1.008
HX  40.00 3.00 0.0 0.0 28.28 2.12 1.008
DUM 0.0 0.0 0.0 0.0 0.0 0.0 1.008
"""
CHANGE_ATOMS = "[change_atoms]\n" + "".join(
    f"{k} {'C' if k <= 6 else 'H'} {'C' if k <= 6 else ('HX' if k < 12 else 'DUM')}\n" for k in range(1, 13))

FULL = f"""! Every new-format section (rustFEP synthetic reader case)
[FEP]
states 2
qq_use_library_charges off
softcore_use_max_potential off

{ATOMS}
{CHARGES}
{TYPES_GEOMETRIC}
{CHANGE_ATOMS}
[soft_pairs]
1 7
2 8

[el_scale]
1 2 0.5 0.25
3 9 1.0 0.0

[excluded_pairs]
1 4 1 0
2 5 0 0

[bond_types]
1 85.0 2.0 1.40
2 340.0 1.08
3 70.0 1.8 1.09

[change_bonds]
1 2 1 1
1 7 3 0
2 3 2 2

[angle_types]
1 63.0 120.0
2 35.0 109.5 20.0 2.1

[change_angles]
1 2 3 1 2
2 1 7 2 0

[torsion_types]
1 3.625 2.0 180.0
2 0.15 3.0 0.0

[change_torsions]
1 2 3 4 1 1
7 1 2 8 2 0

[improper_types]
1 10.5 180.0
2 2.2 0.0

[change_impropers]
1 2 3 7 1 2

[angle_couplings]
2 2

[torsion_couplings]
2 2

[improper_couplings]
1 2 3
1 2

[shake_constraints]
1 2 1.40 1.39
2 3 1.40 1.41

[off_diagonals]
1 2 1 7 12.5 0.75

[softcore]
{''.join(f"{k} {0.0 if k <= 6 else 5.0} {0.0 if k <= 6 else 10.0}" + chr(10) for k in range(1, 13))}
[monitor_groups]
1 2 3
7 8

[monitor_group_pairs]
1 2
"""

MAXPOT = f"""[FEP]
states 2
softcore_use_max_potential on

{ATOMS}
{CHARGES}
{TYPES_GEOMETRIC}
{CHANGE_ATOMS}
[softcore]
{''.join(f"{k} {0.0 if k <= 6 else 20.0} {0.0 if k % 3 else 15.0}" + chr(10) for k in range(1, 13))}"""

# Arithmetic rule (thrombin topology): atom types are R* and epsilon.
ARITHMETIC = """[FEP]
states 2
softcore_use_max_potential on
offset 100

[atoms]
1 1
2 2
3 3

[change_charges]
1 0.1 0.0
2 -0.1 0.0
3 0.0 0.0

[atom_types]
CA 1.9924 0.07 0.0 0.0 1.9924 0.035 12.011
HA 1.3582 0.03 0.0 0.0 1.3582 0.015 1.008
DU 0.0 0.0 0.0 0.0 0.0 0.0 1.008

[change_atoms]
1 CA CA
2 HA DU
3 HA DU

[softcore]
1 0 0
2 0 20
3 10 20
"""

LEGACY = """2 12
1 2 3 4 5 6 7 8 9 10 11 12
12
""" + "".join(f"{k} {-0.115 if k <= 6 else 0.115} 0.0\n" for k in range(1, 13)) + """1
""" + "".join(f"{k} {1 if k <= 6 else 2} {1 if k <= 6 else 3}\n" for k in range(1, 13)) + """3
! lib: name avdw bvdw (x3) mass
1 C 1059.13 23.67 0.0 0.0 748.92 16.74 12.011
2 H 69.58 4.91 0.0 0.0 49.20 3.47 1.008
3 HX 40.00 3.00 0.0 0.0 28.28 2.12 1.008
1
1 7
1
1 2
1 1
1 1
1
85.0 2.0 1.40
1
1 2 3
1 0
1 1
1
63.0 120.0
1
1 2 3 4
1 1
1 1
1
3.625 2.0 180.0
1
1 2 3 7
1 1
1 1
1
10.5 180.0
1
1 1
1
1 1
1
1 1
1
1 2 1.40 1.39
1
1 2 1 7 12.5 0.75
1
1 4
1 0
"""

LEGACY_NO_TAIL = LEGACY[:LEGACY.rindex("1\n1 4\n1 0\n")]

QUIRKS = """! Keyword-file quirks: comments, case, tabs, truncation
[fep]
States 3
states\t2 ! case-sensitive keys: only this line counts

[ATOMS]
1 1   ! comment
2 2 2!glued comment drops the word before it
3 3 # hash comment
4\t4
5 5 * star comment
6 6

[change_charges]
1 -0.5 0.5
2 0.25 -0.25 trailing words are ignored
"""

PBC_SWITCH = f"""[FEP]
states 2

[PBC]
switching_atom 3

{ATOMS}
{CHARGES}"""

OFFSETS = {
    "offset_number": "[FEP]\nstates 2\noffset 45\n\n[atoms]\n1 1\n2 2\n3 3\n\n[change_charges]\n2 0.5 0.0\n",
    "offset_name": "[FEP]\nstates 2\noffset_name LID\n\n[atoms]\n1 1\n2 2\n\n[change_charges]\n1 0.5 0.0\n",
    "offset_residue": "[FEP]\nstates 2\noffset_residue 2\n\n[atoms]\n1 1\n2 2\n\n[change_charges]\n1 0.5 0.0\n",
    "atoms_by_residue": "[FEP]\nstates 2\n\n[atoms]\nres 2\n\n[change_charges]\n1 0.5 0.0\n",
    "atoms_by_name": "[FEP]\nstates 2\n\n[atoms]\nall lig\n\n[change_charges]\n1 0.5 0.0\n",
    "no_fep_section": "[atoms]\n1 1\n2 2\n\n[change_charges]\n1 0.5\n",
}

REJECT = {
    "reject_change_atoms_count": FULL.replace("12 H DUM\n", ""),
    "reject_unknown_type": FULL.replace("12 H DUM", "12 H NOPE"),
    "reject_duplicate_type": FULL.replace("DUM 0.0", "HX 0.0"),
    "reject_missing_bond_type": FULL.replace("2 3 2 2", "2 3 2 4"),
    "reject_harmonic_coupling": FULL.replace("[angle_couplings]\n2 2", "[angle_couplings]\n2 3"),
    "reject_zero_states": FULL.replace("states 2", "states 0"),
    "reject_atom_out_of_topology": FULL.replace("12 12\n", "12 13\n"),
    "reject_offdiag_state": FULL.replace("1 2 1 7 12.5", "1 1 1 7 12.5"),
    "reject_softcore_lines": FULL.replace("12 5.0 10.0\n", ""),
    "reject_bad_charge": FULL.replace("1 -0.1150 0.0000", "1 -0.1150 x"),
    "reject_excluded_flag": FULL.replace("1 4 1 0", "1 4 1 2"),
}


def cases():
    """(name, base topology, FEP text)."""
    out = [("full", BENZENE, FULL), ("maxpot_geometric", BENZENE, MAXPOT),
           ("maxpot_arithmetic", THROMBIN, ARITHMETIC), ("legacy", BENZENE, LEGACY),
           ("legacy_no_excluded", BENZENE, LEGACY_NO_TAIL), ("quirks", BENZENE, QUIRKS),
           ("reject_glued_comment", BENZENE, QUIRKS.replace("2 2 2!glued", "2 2!glued")),
           ("pbc_switch", PBC, PBC_SWITCH), ("reject_pbc_without_switch", PBC, FULL),
           ("crlf", BENZENE, FULL.replace("\n", "\r\n"))]
    out += [(name, DUALTOP, text) for name, text in OFFSETS.items()]
    out += [(name, BENZENE, text) for name, text in REJECT.items()]
    return out
