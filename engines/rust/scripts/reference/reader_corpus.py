"""Build the reader-oracle corpus from Q's own readers (specifications/readers.md).

Exports the unmodified Q sources and every tracked topology from the pinned
revision with `git archive` (the Q checkout is never modified), compiles
scripts/reference/reader_dump.f90 against Q's topo module, and writes, per
unique file (named by git blob id):

  reference/system/readers/top/<blob>.top    the input, verbatim
  reference/system/readers/top/<blob>.dump   Q's canonical dump
  reference/system/readers/fep/<blob>.fep    FEP inputs, verbatim
  reference/system/readers/fep/<fep>__<top>.dump   Q's dump for a pairing
  reference/system/readers/index.json        source paths, blobs, status

Each tracked FEP file is paired with every topology in its directory, or
with test/data/topology/thrombin.top when there is none (QligFEP templates).
Synthetic FEP cases come from fep_synthetic.py.

Usage: python3 scripts/reference/reader_corpus.py /absolute/path/to/Q
"""
import io
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tarfile

ROOT = Path(__file__).resolve().parents[2]
from q_revision import DATA_REVISION, REVISION  # noqa: E402
BUILD = ROOT / "build/readers"
OUT = ROOT / "reference/system/readers"
SOURCES = ["sizes", "misc", "nrgy", "prmfile", "index", "topo", "qatom"]
FLAGS = ["-O2", "-fno-fast-math", "-ffp-contract=off", "-std=legacy", "-fallow-argument-mismatch",
         "-ffree-line-length-none", "-cpp"]


def git(q, *args, text=True):
    return subprocess.run(["git", "-C", str(q), *args], check=True, capture_output=True, text=text).stdout


def build(q):
    BUILD.mkdir(parents=True, exist_ok=True)
    archive = git(q, "archive", REVISION, "src/q6", text=False)
    with tarfile.open(fileobj=io.BytesIO(archive)) as bundle:
        bundle.extractall(BUILD, filter="data")
    src = BUILD / "src/q6"
    shutil.copyfile(ROOT / "scripts/reference/reader_dump.f90", src / "reader_dump.f90")
    compiler = shutil.which(os.environ.get("FC", "gfortran"))
    for name in SOURCES + ["reader_dump"]:
        subprocess.run([compiler, *FLAGS, "-c", f"{name}.f90"], cwd=src, check=True, capture_output=True)
    link = []
    if platform.system() == "Darwin":
        sdk = subprocess.check_output(["xcrun", "--show-sdk-path"], text=True).strip()
        link = ["-isysroot", sdk, "-L" + str(Path(sdk) / "usr/lib")]
    subprocess.run([compiler, *FLAGS, *[f"{n}.o" for n in SOURCES + ["reader_dump"]], *link, "-o", "reader_dump"],
                   cwd=src, check=True, capture_output=True)
    return src / "reader_dump", subprocess.check_output([compiler, "--version"], text=True).splitlines()[0]


def tracked(q, suffix):
    """(path, blob) for every tracked file with the suffix at REVISION or
    DATA_REVISION (the test data Q main lacks), one row per distinct pair."""
    rows = set()
    for rev in (REVISION, DATA_REVISION):
        for line in git(q, "ls-tree", "-r", rev).splitlines():
            meta, path = line.split("\t", 1)
            if path.endswith(suffix):
                rows.add((path, meta.split()[2]))
    return sorted(rows)


BASE_TOPOLOGY = "test/data/topology/benzene-vacuum.top"


def synthetic_topologies(text):
    """Variants of a small Q topology covering reader paths the tracked corpus
    lacks (not Q fixtures). Each must be accepted or rejected exactly as Q does."""
    lines = text.split("\n")
    sphere = next(k for k, line in enumerate(lines) if "Exclusion, solvent radii" in line)
    pbc = lines[:sphere] + ["     PBC = kind of boundary", "  30.000  31.000  32.500 = Size of box, x y z",
                            "   1.000  -2.000   0.250 = Center coordinate of box", ""]
    variants = {
        "pbc": "\n".join(pbc),
        "version_450_shell_radius": text.replace("VERSION     5.06", "VERSION     4.50").replace(
            "  20.000   0.000 = Exclusion", "  20.000  15.000  18.000 = Exclusion"),
        "solvent_3atom": text.replace("       0 = solvent type", "       1 = solvent type"),
        "crlf": text.replace("\n", "\r\n"),
        "tabs_commas_exponents": text.replace("    0.164    -1.373", "\t1.64D-1,\t-1.373E+00")
                                      .replace(" 0.50000 332.0000 =", " 5.0d-1, 332.0000 ="),
        "repeat_counts": text.replace("   0.000   0.000   0.000 = Solute centre", " 3*0.5 = Solute centre"),
        "no_optional_counts": text.replace("      12      12 = Total no. of atoms", "      12 = Total no. of atoms")
                                  .replace(" 0.50000 332.0000 =", " 0.50000 =")
                                  .replace("       1       1       1 = No. of charge groups", "       1 = No. of charge groups"),
        "reject_old_version": text.replace("VERSION     5.06", "VERSION     4.00"),
        "reject_no_header": "\n".join(lines[9:]),
        "reject_truncated_coordinates": "\n".join(lines[:12]) + "\n",
        "skipped_count_line": text.replace("      12 = No. of integer atom codes", "      x2 = No. of integer atom codes"),
        "reject_bad_integer": text.replace("      21 = No. of 1-4 neighbours", "     2.1 = No. of 1-4 neighbours"),
    }
    return variants


def main():
    q = Path(sys.argv[1]).resolve()
    executable, compiler = build(q)
    top_dir = OUT / "top"
    top_dir.mkdir(parents=True, exist_ok=True)
    entries, status = [], {}
    for path, blob in tracked(q, ".top"):
        if blob not in status:
            data = git(q, "cat-file", "blob", blob, text=False)
            (top_dir / f"{blob}.top").write_bytes(data)
            dump = top_dir / f"{blob}.dump"
            run = subprocess.run([str(executable), "top", str(top_dir / f"{blob}.top"), str(dump)],
                                 capture_output=True, timeout=600)
            if run.returncode != 0 or not dump.exists():
                # Q aborted (runtime error) rather than returning failure;
                # recorded as such and treated as a rejection.
                dump.write_text("status abort\n")
            status[blob] = dump.read_text().split("\n", 1)[0].split()[1]
        entries.append({"path": path, "blob": blob, "status": status[blob]})
    base = git(q, "show", f"{DATA_REVISION}:{BASE_TOPOLOGY}")
    for name, text in synthetic_topologies(base).items():
        top = top_dir / f"synthetic_{name}.top"
        top.write_bytes(text.encode())
        dump = top_dir / f"synthetic_{name}.dump"
        run = subprocess.run([str(executable), "top", str(top), str(dump)], capture_output=True, timeout=600)
        if run.returncode != 0 or not dump.exists():
            dump.write_text("status abort\n")
        state = dump.read_text().split("\n", 1)[0].split()[1]
        status[f"synthetic_{name}"] = state
        entries.append({"path": f"synthetic:{name} (from {BASE_TOPOLOGY})", "blob": f"synthetic_{name}",
                        "status": state})
    sys.path.insert(0, str(ROOT / "scripts/reference"))
    import fep_synthetic
    blob_of = {path: blob for path, blob in tracked(q, ".top")}
    blob_of[fep_synthetic.PBC] = "synthetic_pbc"
    fep_dir = OUT / "fep"
    fep_dir.mkdir(parents=True, exist_ok=True)
    pairs = []
    for path, blob in tracked(q, ".fep"):
        directory = path.rsplit("/", 1)[0] if "/" in path else ""
        tops = [p for p in blob_of if p.rsplit("/", 1)[0] == directory and not p.startswith("synthetic")]
        for top in tops or [fep_synthetic.THROMBIN]:
            pairs.append((path, blob, top, git(q, "cat-file", "blob", blob, text=False)))
    for name, top, text in fep_synthetic.cases():
        pairs.append((f"synthetic:{name}", f"synthetic_{name}", top, text.encode()))
    fep_entries, fep_status = [], {}
    for path, blob, top, data in pairs:
        key = (blob, blob_of[top])
        if key not in fep_status:
            (fep_dir / f"{blob}.fep").write_bytes(data)
            dump = fep_dir / f"{blob}__{blob_of[top]}.dump"
            run = subprocess.run([str(executable), "fep", str(top_dir / f"{blob_of[top]}.top"),
                                  str(fep_dir / f"{blob}.fep"), str(dump)], capture_output=True, timeout=600)
            if run.returncode != 0 or not dump.exists() or not dump.read_text():
                dump.write_text("status abort\n")
            fep_status[key] = dump.read_text().split("\n", 1)[0].split()[1]
        fep_entries.append({"path": path, "fep": blob, "topology": top, "top": blob_of[top],
                            "status": fep_status[key]})
    index = {"q_revision": REVISION, "compiler": compiler, "flags": FLAGS,
             "driver": "scripts/reference/reader_dump.f90", "topologies": entries, "feps": fep_entries}
    (OUT / "index.json").write_text(json.dumps(index, indent=1) + "\n")
    counts = {s: sum(1 for v in status.values() if v == s) for s in sorted(set(status.values()))}
    print(f"{len(entries)} topology paths, {len(status)} unique: {counts}")
    counts = {s: sum(1 for v in fep_status.values() if v == s) for s in sorted(set(fep_status.values()))}
    print(f"{len(fep_entries)} FEP pairings, {len(fep_status)} unique: {counts}")


if __name__ == "__main__":
    main()
