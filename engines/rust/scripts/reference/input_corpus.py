"""Build the qdyn-input oracle corpus.

Builds the reference qdyn from `git archive` of the pinned Q revision with
bendFEP's reference/q6/qdyn.patch (unchanged) and then
reference/q6/rustfep-input.patch (neither patch is in this repository; see
reference/PROVENANCE.md), into build/qdyn-input. With
RUSTFEP_INPUT_DUMP set, that qdyn runs Q's own `initialize`, writes the
resulting settings and stops (see the patch). For every tracked `*.inp` file
and every synthetic case it writes:

  reference/system/inputs/<blob>.inp     the input, verbatim
  reference/system/inputs/<blob>.dump    Q's dump, or "status fail" (Q
                                         called die) / "status abort"
  reference/system/inputs/index.json     source paths, blobs, status

Usage: python3 scripts/reference/input_corpus.py /absolute/path/to/Q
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
import tempfile

ROOT = Path(__file__).resolve().parents[2]
from q_revision import DATA_REVISION, REVISION  # noqa: E402
BUILD = ROOT / "build/qdyn-input"
OUT = ROOT / "reference/system/inputs"
PATCHES = [ROOT / "reference/q6/qdyn.patch", ROOT / "reference/q6/rustfep-input.patch"]
SOURCES = ["sizes", "misc", "nrgy", "mpiglob", "prmfile", "index", "topo", "mask", "trj", "qatom", "md", "qdyn"]
FLAGS = ["-O2", "-fno-fast-math", "-ffp-contract=off", "-std=legacy", "-fallow-argument-mismatch",
         "-ffree-line-length-none", "-cpp"]


def git(q, *args, text=True):
    return subprocess.run(["git", "-C", str(q), *args], check=True, capture_output=True, text=text).stdout


def build(q):
    BUILD.mkdir(parents=True, exist_ok=True)
    archive = git(q, "archive", REVISION, "src/q6", text=False)
    with tarfile.open(fileobj=io.BytesIO(archive)) as bundle:
        bundle.extractall(BUILD, filter="data")
    for patch in PATCHES:
        subprocess.run(["patch", "-p1", "-s", "-i", str(patch)], cwd=BUILD, check=True)
    compiler = shutil.which(os.environ.get("FC", "gfortran"))
    src = BUILD / "src/q6"
    for name in SOURCES:
        subprocess.run([compiler, *FLAGS, "-c", f"{name}.f90"], cwd=src, check=True, capture_output=True)
    link = []
    if platform.system() == "Darwin":
        sdk = subprocess.check_output(["xcrun", "--show-sdk-path"], text=True).strip()
        link = ["-isysroot", sdk, "-L" + str(Path(sdk) / "usr/lib")]
    subprocess.run([compiler, *FLAGS, *[f"{n}.o" for n in SOURCES], *link, "-o", "qdyn"],
                   cwd=src, check=True, capture_output=True)
    return src / "qdyn"


def run(executable, inp, dump):
    """Run Q's initialize on one input file; returns the status word."""
    with tempfile.TemporaryDirectory(dir=BUILD) as work:
        shutil.copyfile(inp, Path(work) / "input.inp")
        env = dict(os.environ, RUSTFEP_INPUT_DUMP=str(dump))
        if dump.exists():
            dump.write_text("")
        result = subprocess.run([str(executable), "input.inp"], cwd=work, env=env, capture_output=True,
                                text=True, errors="replace", timeout=120)
    if dump.exists() and dump.read_text().startswith("status ok"):
        return "ok"
    status = "fail" if "ABNORMAL TERMINATION" in result.stdout else "abort"
    dump.write_text(f"status {status}\n")
    return status


def main():
    q = Path(sys.argv[1]).resolve()
    executable = build(q)
    OUT.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(ROOT / "scripts/reference"))
    import input_synthetic
    cases = set()
    # Tracked inputs at the reference revision and at DATA_REVISION (test data).
    for rev in (REVISION, DATA_REVISION):
        for line in git(q, "ls-tree", "-r", rev).splitlines():
            meta, path = line.split("\t", 1)
            if path.endswith(".inp"):
                cases.add((path, meta.split()[2], None))
    cases = sorted(cases)
    # Instantiated copies of placeholder templates (T_VAR, FEP_VAR, SEED_VAR).
    for path, blob, _ in list(cases):
        text = git(q, "cat-file", "blob", blob, text=False).decode("utf-8", "replace")
        if "_VAR" in text:
            cases.append((f"instantiated:{path}", f"inst_{blob}", input_synthetic.instantiate(text).encode()))
    for name, text in input_synthetic.cases():
        cases.append((f"synthetic:{name}", f"synthetic_{name}", text.encode()))
    entries, status = [], {}
    for path, blob, data in sorted(cases):
        if blob not in status:
            inp = OUT / f"{blob}.inp"
            inp.write_bytes(data if data is not None else git(q, "cat-file", "blob", blob, text=False))
            status[blob] = run(executable, inp, OUT / f"{blob}.dump")
        entries.append({"path": path, "blob": blob, "status": status[blob]})
    index = {"q_revision": REVISION, "flags": FLAGS, "patches": [str(p.relative_to(ROOT)) for p in PATCHES],
             "inputs": entries}
    (OUT / "index.json").write_text(json.dumps(index, indent=1) + "\n")
    counts = {s: sum(1 for v in status.values() if v == s) for s in sorted(set(status.values()))}
    print(f"{len(entries)} input paths, {len(status)} unique: {counts}")


if __name__ == "__main__":
    main()
