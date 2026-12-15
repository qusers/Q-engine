"""QGPU run logs as the oracle for rustFEP's log format (T7.8).

Builds QGPU's CPU path (CpuHandler) from `git archive` of the newest QGPU
revision's `src/core` (REVISION below) without CUDA: scripts/reference/qgpu_cpu/ supplies a stand-in
<cuda_runtime.h> (host memory for the device buffers QGPU allocates even on
its CPU path), a CPU-only main (main.cu without the CUDA handler) and an
aborting stub for the one GPU entry point the shared code references. No
QGPU source is modified. Compiled with clang++ -std=c++20 -O2
-ffp-contract=off (QGPU's Makefile uses nvcc -O3 -std=c++17; designated
initialisers need C++20 outside nvcc).

Cases (inputs from reference/system/qdyn/, step counts shortened, energy
blocks every step):

  vacuum_restart_log    20 steps from Q's vacuum_seed final.re
  thrombin_relaxed_log  10 steps from the relaxed thrombin restart
                        (reference/system/solvated/thrombin_relaxed.re; no hot
                        atoms, so Q's hot-atom zeroing, which QGPU lacks,
                        does not apply)
  vacuum_seed_log       20 steps from the seed (QGPU rounds its start
                        velocities, so only the log layout is comparable)
  thrombin_seed_log     5 steps from the seed (layout only)

Writes reference/system/qgpu/<case>.inp and <case>.log (QGPU's stdout) and
cases.json with the build provenance.

Usage: python3 scripts/reference/qgpu_cases.py /absolute/path/to/Q
"""
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import io

ROOT = Path(__file__).resolve().parents[2]
# Newest QGPU (feature/qgpu_support_python_api, fetched 2026-11-18).
REVISION = "7ba77fd56fb7a98eaab6178b19b25bf68a18cff0"
BUILD = ROOT / "build/qgpu"
SHIM = ROOT / "scripts/reference/qgpu_cpu"
OUT = ROOT / "reference/system/qgpu"
REF = ROOT / "reference/system"
FLAGS = ["-std=c++20", "-O2", "-ffp-contract=off"]

CASES = {
    "vacuum_restart_log": ("vacuum", "vacuum_restart", "vacuum_seed", 20),
    "thrombin_relaxed_log": ("thrombin", "thrombin_restart", "relaxed", 10),
    "vacuum_seed_log": ("vacuum", "vacuum_seed", None, 20),
    "thrombin_seed_log": ("thrombin", "thrombin_seed", None, 5),
}
SYSTEMS = {
    "vacuum": ("benzene_arithmetic_synthetic.top", "fep/benzene_fep_arithmetic_synthetic.fep"),
    "thrombin": ("solvated/thrombin.top", "solvated/thrombin_mid.fep"),
}


def build(q):
    archive = subprocess.run(["git", "-C", str(q), "archive", REVISION, "src/core"], check=True,
                             capture_output=True).stdout
    BUILD.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        tar.extractall(BUILD, filter="data")
    core = BUILD / "src/core"
    obj = core / "obj"
    obj.mkdir(exist_ok=True)
    sources = sorted((core / "common/src").glob("*.cpp")) + sorted((core / "cpu/src").glob("*.cpp"))
    sources += [SHIM / "main_cpu.cpp", SHIM / "cuda_stubs.cpp"]
    compiler = shutil.which("clang++")
    includes = [f"-I{SHIM}", f"-I{core / 'common/include'}", f"-I{core / 'cpu/include'}", f"-I{core}"]
    objects = []
    for src in sources:
        o = obj / (src.stem + ".o")
        subprocess.run([compiler, *FLAGS, *includes, "-c", str(src), "-o", str(o)], check=True)
        objects.append(str(o))
    exe = core / "qgpu-cpu"
    subprocess.run([compiler, *objects, "-o", str(exe)], check=True)
    version = subprocess.check_output([compiler, "--version"], text=True).splitlines()[0]
    return exe, version


def main():
    q = Path(sys.argv[1]).resolve()
    exe, version = build(q)
    OUT.mkdir(parents=True, exist_ok=True)
    for name, (system, base, restart_from, steps) in CASES.items():
        run = BUILD / "runs" / name
        run.mkdir(parents=True, exist_ok=True)
        top, fep = SYSTEMS[system]
        shutil.copyfile(REF / top, run / "system.top")
        shutil.copyfile(REF / fep, run / "system.fep")
        if restart_from == "relaxed":
            shutil.copyfile(REF / "solvated/thrombin_relaxed.re", run / "restart.re")
        elif restart_from:
            shutil.copyfile(REF / "qdyn" / restart_from / "final.re", run / "restart.re")
        text = (REF / "qdyn" / base / "run.inp").read_text()
        text = re.sub(r"(?m)^steps .*$", f"steps                     {steps}", text)
        text = re.sub(r"(?m)^output .*$", "output                    1", text)
        if restart_from == "relaxed":
            # QGPU (this revision) has neither Q main's excluded-atom bath nor
            # its hot-atom zeroing; it ignores the key and behaves as legacy.
            text = text.replace("[MD]\n", "[MD]\nexcluded_thermostat       legacy\n", 1)
        (run / "run.inp").write_text(text)
        log = subprocess.run([str(exe), "run.inp"], cwd=run, check=True, capture_output=True,
                             text=True, timeout=3600).stdout
        (OUT / f"{name}.inp").write_text(text)
        (OUT / f"{name}.log").write_text(log)
        print(f"{name}: {len(log.splitlines())} lines")
    shim = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(SHIM.iterdir())}
    (OUT / "cases.json").write_text(json.dumps(
        {"q_revision": REVISION, "source": "src/core (QGPU CPU path)", "compiler": version,
         "flags": FLAGS, "shim_sha256": shim,
         "cases": {k: {"system": v[0], "input": v[1], "restart": v[2], "steps": v[3]}
                   for k, v in CASES.items()}}, indent=1) + "\n")


if __name__ == "__main__":
    main()
