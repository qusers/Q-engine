"""Refactoring gate (docs/refactor-simplify.md, criterion S1): a candidate
build must write byte-identical outputs to a control build.

Runs every `*_driver.inp` fixture (pbc, qatom, restraints, solvent,
sphere: both combination rules, SPC and three-atom solvent, Q atoms,
boxes, NEQ, minimisation) and the thrombin benchmark input (arithmetic
rule, LRF, Q atoms; STEPS steps), each in the exact mode on 1 and 4
threads and in the fast mode on 1 and 4 threads. Compares every output
file and the log without its timing lines. Each invocation writes to a
new directory under build/refactor_identity/ (nothing is deleted).

  python3 scripts/bench/refactor_identity.py CONTROL CANDIDATE [--steps 100]
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
SYSTEM = ROOT / "reference/system"
CONFIGS = [("1", "0"), ("4", "0"), ("1", "1"), ("4", "1")]


def fixture_cases():
    for d in ("pbc", "qatom", "restraints", "solvent", "sphere"):
        for inp in sorted((SYSTEM / d).glob("*_driver.inp")):
            yield f"{d}/{inp.name[: -len('_driver.inp')]}"
    yield "solvated/thrombin"


def setup_fixture(w, name):
    d, case = name.split("/")
    src = SYSTEM / d
    shutil.copyfile(src / f"{case}.top", w / "system.top")
    fep = src / f"{case}.fep"
    shutil.copyfile(fep if fep.exists() else src / "na_water.fep", w / "system.fep")
    meta = json.loads((src / f"{case}.json").read_text())
    meta = meta.get("meta", meta)
    run = meta.get("run") if isinstance(meta.get("run"), dict) else {}
    if run.get("restart"):
        shutil.copyfile(src / run["restart"], w / "restart.re")
    for name in meta.get("files") or []:
        shutil.copyfile(src / f"{case}.{name}", w / name)
    (w / "run.inp").write_text((src / f"{case}_driver.inp").read_text())


def setup_thrombin(w, steps):
    s = SYSTEM / "solvated"
    text = json.loads((s / "thrombin_relaxed.json").read_text())["input"]
    text = text.replace("steps                     5001", f"steps                     {steps}")
    text = text.replace("energy                    0", "energy                    5")
    text = text.replace("final                     final.re",
                        "final                     final.re\nenergy                    run.en")
    assert "run.en" in text and f"steps                     {steps}" in text
    (w / "run.inp").write_text(text)
    shutil.copyfile(s / "thrombin.top", w / "system.top")
    shutil.copyfile(s / "thrombin_mid.fep", w / "system.fep")
    shutil.copyfile(s / "thrombin_relaxed.re", w / "restart.re")


def volatile(line):
    low = line.lower()
    return " ms" in line or "thread" in low or "time" in low or "date" in low


def run(exe, w, name, steps, threads, fast):
    w.mkdir(parents=True)
    if name == "solvated/thrombin":
        setup_thrombin(w, steps)
    else:
        setup_fixture(w, name)
    env = dict(os.environ, RUSTFEP_THREADS=threads, RUSTFEP_FAST=fast)
    with open(w / "run.log", "w") as log:
        code = subprocess.run([str(exe), "qdyn", "run.inp"], cwd=w, stdout=log,
                              stderr=subprocess.STDOUT, env=env).returncode
    out = {"exit": str(code).encode()}
    for f in sorted(w.iterdir()):
        if f.name == "run.log":
            text = f.read_text(errors="replace").splitlines()
            out[f.name] = "\n".join(l for l in text if not volatile(l)).encode()
        else:
            out[f.name] = f.read_bytes()
    return out


def main():
    a = argparse.ArgumentParser()
    a.add_argument("control")
    a.add_argument("candidate")
    a.add_argument("--steps", type=int, default=100)
    args = a.parse_args()
    base = ROOT / "build/refactor_identity" / time.strftime("%Y%m%d-%H%M%S")
    exes = {"control": Path(args.control).resolve(), "candidate": Path(args.candidate).resolve()}
    ok, n = True, 0
    for name in fixture_cases():
        for threads, fast in CONFIGS:
            tag = f"{name.replace('/', '_')}/t{threads}_f{fast}"
            c, k = (run(exes[s], base / s / tag, name, args.steps, threads, fast)
                    for s in ("control", "candidate"))
            n += 1
            bad = sorted(f for f in set(c) | set(k) if c.get(f) != k.get(f))
            if c["exit"] != b"0":
                print(f"note: {name} threads={threads} fast={fast} exits {c['exit'].decode()} (control)")
            if bad:
                ok = False
                print(f"DIFFERS {name} threads={threads} fast={fast}: {', '.join(bad)}")
    print(f"{n} runs compared in {base}")
    print("S1 (byte-identical outputs):", "met" if ok else "NOT met")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
