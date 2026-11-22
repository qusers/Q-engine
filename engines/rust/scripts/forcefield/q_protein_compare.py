"""Compare `rustfep prep` with Q's qprep on real QligFEP benchmark proteins.

Criterion F7 (docs/forcefield-import.md). For every <dir>/protein.pdb:

1. `rustfep prep` on the PDB as given (hydrogens it lacks are built).
2. Q's qprep (Q main ebb00769, built from git archive) with QligFEP's
   AMBER14sb.lib/.prm, the disulfides rustFEP found as `addbond`, and a
   999 A sphere; qprep builds the same missing hydrogens.
3. `rustfep prep` on qprep's own output PDB (Q's hydrogens), then
   `compare_topologies q.top ours_q.top --harmonise --round-charges`:
   per-atom parameters and per-component energies at identical coordinates
   with rustFEP's Q kernels (force-field equivalence).
4. Hydrogen placement: Q's topology evaluated at Q's hydrogen positions and
   at rustFEP's (atoms matched by residue and name); counts, charges and
   net charge of the two preparations are compared.

    python3 -I scripts/forcefield/q_protein_compare.py <perturbations dir> <qprep> <out dir> [lib prm]

Residues without parameters in Q's library (pfkfb3's cofactors CFA/CFB/CFC)
are removed from the PDB first and reported.
"""

import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUSTFEP = ROOT / "target/release/rustfep"
COMPARE = ROOT / "target/release/examples/compare_topologies"
SKIP_RESIDUES = {"CFA", "CFB", "CFC"}


def run(cmd, cwd, inp=None):
    return subprocess.run(cmd, cwd=cwd, input=inp, text=True, capture_output=True)


def pdb_atoms(path):
    out = []
    for line in Path(path).read_text().splitlines():
        if line.startswith(("ATOM", "HETATM")):
            out.append((line[17:21].strip(), line[22:27], line[12:16].strip(),
                        [float(line[30 + 8 * i:38 + 8 * i]) for i in range(3)]))
    return out


def residues(atoms):
    """Residue index per atom (by consecutive residue-number field)."""
    idx, last, r = [], None, -1
    for a in atoms:
        if a[1] != last:
            r += 1
            last = a[1]
        idx.append(r)
    return idx


def top_coord_block(text):
    lines = text.splitlines(keepends=True)
    k = next(i for i, l in enumerate(lines) if "Total no. of atoms" in l)
    n = int(lines[k].split()[0])
    vals, j = [], k + 1
    while len(vals) < 3 * n:
        vals.extend(lines[j].split())
        j += 1
    return lines, k, j, n


def replace_coords(text, coords):
    lines, k, j, n = top_coord_block(text)
    body = []
    flat = [c for xyz in coords for c in xyz]
    for i in range(0, len(flat), 6):
        body.append(" ".join(f"{v:.3f}" for v in flat[i:i + 6]) + "\n")
    return "".join(lines[:k + 1] + body + lines[j:])


def parse_compare(out):
    res = {}
    for line in out.splitlines():
        m = re.match(r"(\w+)\s+(-?[\d.]+)\s+(-?[\d.]+)\s+diff\s+(-?[\d.]+)", line)
        if m:
            res[m.group(1)] = [float(m.group(2)), float(m.group(3)), float(m.group(4))]
        elif line.startswith("atoms"):
            res["atoms_line"] = line
    return res


def main():
    pert, qprep, out = Path(sys.argv[1]), Path(sys.argv[2]).resolve(), Path(sys.argv[3])
    lib = Path(sys.argv[4]) if len(sys.argv) > 4 else ROOT / "forcefields/q/AMBER14sb.lib"
    prm = Path(sys.argv[5]) if len(sys.argv) > 5 else None
    if prm is None:
        raise SystemExit("give the Q parameter file (AMBER14sb.prm) as the 5th argument")
    out.mkdir(parents=True, exist_ok=True)
    summary = {}
    for pdb in sorted(pert.glob("*/protein.pdb")):
        name = pdb.parent.name
        d = out / name
        d.mkdir(exist_ok=True)
        text = pdb.read_text().splitlines(keepends=True)
        kept = [l for l in text if not (l.startswith(("ATOM", "HETATM")) and l[17:21].strip() in SKIP_RESIDUES)]
        skipped = len(text) - len(kept)
        # Drop TER records left without atoms after them (qprep reads a
        # trailing TER as an empty molecule and fails).
        while True:
            tail = [i for i, l in enumerate(kept) if l.startswith(("ATOM", "HETATM"))]
            last = tail[-1] if tail else -1
            extra = [i for i, l in enumerate(kept) if l.startswith("TER") and i > last]
            dup = [i for i in range(1, len(kept)) if kept[i].startswith("TER") and kept[i - 1].startswith("TER")]
            drop = set(extra) | set(dup)
            if not drop:
                break
            kept = [l for i, l in enumerate(kept) if i not in drop]
        (d / "protein.pdb").write_text("".join(kept))
        (d / "AMBER14sb.lib").write_text(lib.read_text())
        (d / "AMBER14sb.prm").write_text(prm.read_text())
        entry = {"removed_atoms": skipped}
        r = run([str(RUSTFEP), "prep", "--pdb", "protein.pdb", "--sphere", "999", "--q-ions", "-o", "ours.top"], d)
        entry["ours_report"] = r.stdout + r.stderr
        if r.returncode:
            entry["error"] = "rustfep prep failed"
            summary[name] = entry
            print(name, "rustfep prep failed:", r.stderr.strip()[:200])
            continue
        # Disulfides found by rustFEP -> qprep addbond (Q residue numbers).
        ours = pdb_atoms(d / "ours.pdb")
        ridx = residues(ours)
        sg = [(ridx[i], a[3]) for i, a in enumerate(ours) if a[0] == "CYX" and a[2] == "SG"]
        bonds = [(a[0] + 1, b[0] + 1) for i, a in enumerate(sg) for b in sg[i + 1:] if math.dist(a[1], b[1]) < 2.5]
        inp = ["rl AMBER14sb.lib", "rprm AMBER14sb.prm", "rp protein.pdb", "boundary 1 0 0 0 999"]
        inp += [f"addbond {a}:SG {b}:SG y" for a, b in bonds]
        inp += ["maketop q", "writetop q.top", "wp q.pdb y", "q"]
        (d / "qprep.inp").write_text("\n".join(inp) + "\n")
        q = run([str(qprep), "qprep.inp"], d)
        (d / "qprep.out").write_text(q.stdout + q.stderr)
        made = re.search(r"Made\s+(\d+) solute hydrogens", q.stdout)
        entry["q_built_h"] = int(made.group(1)) if made else None
        entry["disulfides"] = len(bonds)
        if not (d / "q.top").exists():
            entry["error"] = "qprep failed"
            summary[name] = entry
            print(name, "qprep failed")
            continue
        r = run([str(RUSTFEP), "prep", "--pdb", "q.pdb", "--sphere", "999", "--q-ions", "-o", "ours_q.top", "--out-pdb", "ours_q.pdb"], d)
        if r.returncode:
            entry["error"] = "rustfep prep on q.pdb failed: " + r.stderr.strip()[:300]
            summary[name] = entry
            print(name, entry["error"])
            continue
        c = run([str(COMPARE), "q.top", "ours_q.top", "--harmonise", "--round-charges"], d)
        entry["ff_compare"] = parse_compare(c.stdout)
        # Hydrogen placement: Q topology at rustFEP's hydrogen positions.
        qa = pdb_atoms(d / "q.pdb")
        qr = residues(qa)
        ours_map = {(ridx[i], a[2]): a[3] for i, a in enumerate(ours)}
        inp_atoms = pdb_atoms(d / "protein.pdb")
        inr = residues(inp_atoms)
        given = {(inr[i], a[2]) for i, a in enumerate(inp_atoms)}
        coords, moved, unmatched, sq = [], 0, [], 0.0
        for i, a in enumerate(qa):
            key = (qr[i], a[2])
            if key not in given and key in ours_map:
                coords.append(ours_map[key])
                moved += 1
                sq += math.dist(ours_map[key], a[3]) ** 2
            else:
                if key not in given:
                    unmatched.append(f"{a[0]}{qr[i] + 1}:{a[2]}")
                coords.append(a[3])
        (d / "q_ourH.top").write_text(replace_coords((d / "q.top").read_text(), coords))
        h = run([str(COMPARE), "q.top", "q_ourH.top", "--own-coords"], d)
        entry["h_compare"] = parse_compare(h.stdout)
        entry["h_moved"] = moved
        entry["h_rmsd"] = math.sqrt(sq / moved) if moved else 0.0
        entry["h_unmatched"] = unmatched[:10]
        ours_q = [l for l in r.stdout.splitlines() if l.startswith("topology")]
        entry["ours_q_topology"] = ours_q[0] if ours_q else ""
        summary[name] = entry
        f = entry["ff_compare"]
        print(f"{name:10} {f.get('atoms_line', '')}")
        if "total" not in f or "total" not in entry["h_compare"]:
            print(f"{'':10} comparison incomplete; see {d}")
            continue
        print(f"{'':10} total Q {f['total'][0]:.3f} ours {f['total'][1]:.3f} diff {f['total'][2]:+.4f}; "
              f"improper diff {f['improper'][2]:+.4f}; built H {moved} (Q {entry['q_built_h']}), "
              f"RMSD to Q {entry['h_rmsd']:.2f} A, Q energy with our H minus Q's H {entry['h_compare']['total'][2]:+.2f}")
    (out / "summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
