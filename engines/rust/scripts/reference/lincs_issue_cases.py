"""Evidence for issue #10: Q dev's
LINCS fails on `constraints/default_h_hh` (both FEP constraints appended).

Runs the frozen inputs of `reference/system/constraints/default_h_hh` (and,
as a control, `default_h_l0`: the same input with only the C1-C2 FEP
constraint) with:

  q_dev          build/qdyn-dev (Q dev pin, 1ba96fe8 reverted; as the
                 constraint fixtures)
  q_dev_order32  the same plus reference/q6/lincs-expansion-order-32.patch
                 (init_lincs: expansion order 8 -> 32; nothing else)
  qgpu_cpu       QGPU `feature/qgpu` QGPU_CONSTRAINTS_REVISION, CPU path
                 (CpuLincs for every constraint, expansion order 12, 1..8
                 corrections, tolerance 1e-6) built without CUDA with the
                 stand-ins of scripts/reference/qgpu_cpu (cuda_runtime.h and
                 main_cpu.cpp; QGPU source unchanged)

and records the return code, Q's termination reason or QGPU's LINCS
message, the LINCS echo, and the last energy summary step. Writes
reference/system/constraints-issues/lincs_hh.json.

Usage: python3 scripts/reference/lincs_issue_cases.py /absolute/path/to/Q

The provenance of the Q patches under reference/q6/ is recorded in
reference/PROVENANCE.md.
"""
import hashlib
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
sys.path.insert(0, str(ROOT / "scripts/reference"))
import constraint_cases as cc  # noqa: E402
import q_revision  # noqa: E402
import qdyn_reference as qr  # noqa: E402
import qgpu_cases  # noqa: E402

OUT = ROOT / "reference/system/constraints-issues/lincs_hh.json"
RUNS = ROOT / "build/issues-runs/lincs"
ORDER_PATCH = ROOT / "reference/q6/lincs-expansion-order-32.patch"
CASES = ["default_h_hh", "default_h_l0"]


def build_order32(q):
    directory = ROOT / "build/qdyn-dev-order32"
    if directory.exists():
        shutil.rmtree(directory)
    directory.mkdir(parents=True)
    archive = subprocess.run(["git", "-C", str(q), "archive", q_revision.DEV_REVISION, "src/q6"],
                             check=True, capture_output=True).stdout
    subprocess.run(["tar", "-x", "-C", str(directory)], input=archive, check=True)
    revert = subprocess.run(["git", "-C", str(q), "diff", f"{q_revision.DEV_REVERTED}^",
                             q_revision.DEV_REVERTED, "--", "src/q6/md.f90"],
                            check=True, capture_output=True).stdout
    subprocess.run(["patch", "-R", "-p1"], input=revert, cwd=directory, check=True,
                   capture_output=True)
    subprocess.run(["patch", "-p1", "-i", str(ORDER_PATCH)], cwd=directory, check=True,
                   capture_output=True)
    compiler = shutil.which(os.environ.get("FC", "gfortran"))
    src = directory / "src/q6"
    for name in cc.SOURCES:
        subprocess.run([compiler, *qr.FLAGS, "-c", f"{name}.f90"], cwd=src, check=True,
                       capture_output=True)
    link = []
    if platform.system() == "Darwin":
        sdk = subprocess.check_output(["xcrun", "--show-sdk-path"], text=True).strip()
        link = ["-isysroot", sdk, "-L" + str(Path(sdk) / "usr/lib")]
    subprocess.run([compiler, *qr.FLAGS, *[f"{n}.o" for n in cc.SOURCES], *link, "-o", "qdyn"],
                   cwd=src, check=True, capture_output=True)
    return src / "qdyn", {
        "revision": q_revision.DEV_REVISION, "reverted": q_revision.DEV_REVERTED,
        "revert_sha256": hashlib.sha256(revert).hexdigest(),
        "patch": ORDER_PATCH.name, "patch_sha256": hashlib.sha256(ORDER_PATCH.read_bytes()).hexdigest(),
        "compiler": subprocess.check_output([compiler, "--version"], text=True).splitlines()[0],
        "flags": qr.FLAGS}


def build_qgpu(q):
    build = ROOT / "build/qgpu-constraints"
    if build.exists():
        shutil.rmtree(build)
    archive = subprocess.run(["git", "-C", str(q), "archive", q_revision.QGPU_CONSTRAINTS_REVISION,
                              "src/core"], check=True, capture_output=True).stdout
    build.mkdir(parents=True)
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        tar.extractall(build, filter="data")
    core = build / "src/core"
    obj = core / "obj"
    obj.mkdir()
    shim = qgpu_cases.SHIM
    sources = sorted((core / "common/src").glob("*.cpp")) + sorted((core / "cpu/src").glob("*.cpp"))
    # At this revision the shared code references no device entry point, so
    # the shim's cuda_stubs.cpp (written for a later QGPU) is not needed.
    sources += [shim / "main_cpu.cpp"]
    compiler = shutil.which("clang++")
    includes = [f"-I{shim}", f"-I{core / 'common/include'}", f"-I{core / 'cpu/include'}", f"-I{core}"]
    objects = []
    for src in sources:
        o = obj / (src.stem + ".o")
        subprocess.run([compiler, *qgpu_cases.FLAGS, *includes, "-c", str(src), "-o", str(o)],
                       check=True)
        objects.append(str(o))
    exe = core / "qgpu-cpu"
    subprocess.run([compiler, *objects, "-o", str(exe)], check=True)
    return exe, {
        "revision": q_revision.QGPU_CONSTRAINTS_REVISION, "branch": q_revision.QGPU_CONSTRAINTS_BRANCH,
        "compiler": subprocess.check_output([compiler, "--version"], text=True).splitlines()[0],
        "flags": qgpu_cases.FLAGS,
        "shim_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                        for p in sorted(shim.iterdir())}}


def run(exe, case, program):
    directory = RUNS / f"{program}_{case}"
    if directory.exists():
        shutil.rmtree(directory)
    directory.mkdir(parents=True)
    for f in ["run.inp", "system.top", "system.fep"]:
        shutil.copyfile(ROOT / "reference/system/constraints" / case / f, directory / f)
    log = subprocess.run([str(exe), "run.inp"], cwd=directory, capture_output=True, text=True,
                         timeout=3600)
    (directory / "log").write_text(log.stdout + log.stderr)
    lines = (log.stdout + log.stderr).splitlines()
    keep = [line.rstrip() for line in lines
            if line.startswith(("Terminating due to", "LINCS constraints", "Initial LINCS",
                                "Constraints by solver", ">>> Lincs failed"))
            or "terminated normally" in line]
    steps = [line.strip("= ").strip() for line in lines if "Energy summary at step" in line]
    return {"returncode": log.returncode, "lines": keep, "last_energy_summary":
            steps[-1] if steps else None, "log_lines": len(lines)}


def main():
    q = Path(sys.argv[1]).resolve()
    dev, dev_info = cc.build(q, ROOT / "build/qdyn-dev", revert=True)
    order32, order32_info = build_order32(q)
    qgpu, qgpu_info = build_qgpu(q)
    record = {"q_dev": dev_info, "q_dev_order32": order32_info, "qgpu_cpu": qgpu_info, "runs": {}}
    for case in CASES:
        for program, exe in (("q_dev", dev), ("q_dev_order32", order32), ("qgpu_cpu", qgpu)):
            result = run(exe, case, program)
            record["runs"][f"{program}/{case}"] = result
            print(program, case, json.dumps(result))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(record, indent=1) + "\n")


if __name__ == "__main__":
    main()
