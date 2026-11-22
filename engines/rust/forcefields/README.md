# Bundled force fields

Force-field files that `rustfep prep` finds by name (see
`docs/forcefield-import.md`). They are unmodified copies.

| File | Source | Licence |
|---|---|---|
| `openff/openff-2.2.1.offxml`, `openff/openff_unconstrained-2.2.1.offxml` | Open Force Field Initiative, Sage 2.2.1; `openff-forcefields` 2026.11.0 | CC BY 4.0 (`openff/LICENSE`) |
| `openff/openff-2.3.0.offxml`, `openff/openff_unconstrained-2.3.0.offxml` | Sage 2.3.0, same package | CC BY 4.0 |
| `openmm/amber14/protein.ff14SB.xml` | OpenMM 8.4.0 `app/data`; converted from AmberTools 17.6 `leaprc.protein.ff14SB` (Maier et al., J. Chem. Theory Comput. 11, 3696, 2015) | OpenMM application layer: MIT (`openmm/LICENSE`); Amber parameters: public domain |
| `openmm/amber14/tip3p.xml` | OpenMM 8.4.0 `app/data` (TIP3P water, Joung–Cheatham and Li–Merz ions) | MIT |

Attribution for the OpenFF files: "Open Force Field Initiative, openff-2.x.y
(Sage), https://openforcefield.org". Sage 2.3.0 assigns NAGL charges and
2.2.1 AM1-BCC charges; rustFEP computes neither, so ligands need partial
charges in their SDF.

SHA-256:

```
124f46daf213453d33d773497c35b34f29e752a42b658223355072663ba05a47  openff/openff_unconstrained-2.2.1.offxml
65b926cf38ae4bc2f6f9cac907c3cadba154cc84988dd10ab2c3895aaf2dd995  openff/openff_unconstrained-2.3.0.offxml
1b24deb47970bae2d179a5b4e023d4a57c9c78614fe431f1670e3f75e0012c3a  openff/openff-2.2.1.offxml
7a0d7195a4b717e29fe14aa2cf1bc3203e87ce4aef9cc2ef10fb5145b7edcf63  openff/openff-2.3.0.offxml
d9f9779c09d67cd5f8bc657692f174ffab14c469dfd06d560ac1899fa7e976b8  openmm/amber14/protein.ff14SB.xml
3f4b188dbcb6c02863230eaca231e927fb6bf3307ce947d8a50d0f46f6dd83d9  openmm/amber14/tip3p.xml
```
