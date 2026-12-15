"""Build the restart-file corpus (docs/overnight-plan.md, T1.3).

Requires the bendFEP-patched reference qdyn from qdyn_reference.py
(build/qdyn/src/q6/qdyn) and the reader corpus (synthetic_pbc topology).

  reference/system/restarts/<sha256>.re   every unique final.re written by Q
                                          in build/qdyn/runs, plus a periodic
                                          (PBC) benzene run
  reference/system/restarts/pbc_restart_step0.f64
                                          Q's step-0 x then v (binary64, little
                                          endian) when restarting from the PBC
                                          file, i.e. Q's own reading of it
  reference/system/restarts/index.json

Usage: python3 scripts/reference/restart_corpus.py
"""
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/reference"))
import qdyn_reference  # noqa: E402

QDYN = ROOT / "build/qdyn/src/q6/qdyn"
OUT = ROOT / "reference/system/restarts"
WORK = ROOT / "build/restarts"

PBC_INPUT = """[PBC]
rigid_box_center          off
constant_pressure         off
put_solute_back_in_box    on
put_solvent_back_in_box   on

[MD]
steps                     {steps}
stepsize                  1.0
temperature               300.0
bath_coupling             100.0
{start}
shake_solvent             off

[cut-offs]
solute_solute             10.0
solute_solvent            10.0
solvent_solvent           10.0
q_atom                    10.0

[intervals]
output                    1
non_bond                  5

[files]
topology                  system.top
final                     final.re
{restart}
"""


def run(directory, text):
    directory.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(ROOT / "reference/system/readers/top/synthetic_pbc.top", directory / "system.top")
    (directory / "run.inp").write_text(text)
    env = dict(os.environ, BENDFEP_DUMP="dump.txt")
    log = subprocess.run([str(QDYN), "run.inp"], cwd=directory, env=env, text=True, capture_output=True,
                         timeout=600)
    (directory / "qdyn.log").write_text(log.stdout)
    if "terminated normally" not in log.stdout:
        raise RuntimeError(f"qdyn failed in {directory}:\n{log.stdout[-2000:]}")
    return qdyn_reference.parse_dump((directory / "dump.txt").read_text())


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    first = WORK / "pbc_first"
    run(first, PBC_INPUT.format(steps=10, start="random_seed 112\ninitial_temperature 300.0", restart=""))
    second = WORK / "pbc_second"
    second.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(first / "final.re", second / "restart.re")
    dump = run(second, PBC_INPUT.format(steps=2, start="", restart="restart                   restart.re"))
    frame = dump["frames"][0]
    values = [c for atom in frame["x"] for c in atom] + [c for atom in frame["v"] for c in atom]
    (OUT / "pbc_restart_step0.f64").write_bytes(struct.pack(f"<{len(values)}d", *values))

    files = {}
    sources = sorted((ROOT / "build/qdyn/runs").glob("*/final.re")) + [first / "final.re"]
    for path in sources:
        data = path.read_bytes()
        sha = hashlib.sha256(data).hexdigest()
        if sha not in files:
            (OUT / f"{sha}.re").write_bytes(data)
            files[sha] = {"source": str(path.relative_to(ROOT)), "bytes": len(data),
                          "periodic": path == first / "final.re"}
    pbc_sha = hashlib.sha256((first / "final.re").read_bytes()).hexdigest()
    index = {"q_revision": qdyn_reference.REVISION, "executable": "build/qdyn/src/q6/qdyn (qdyn.patch)",
             "pbc_restart": pbc_sha, "pbc_step0": "pbc_restart_step0.f64", "natom_pbc": len(frame["x"]),
             "files": [dict(sha256=k, **v) for k, v in sorted(files.items())]}
    (OUT / "index.json").write_text(json.dumps(index, indent=1) + "\n")
    print(f"{len(files)} unique restart files (from {len(sources)}), PBC restart {pbc_sha[:12]}")


if __name__ == "__main__":
    main()
