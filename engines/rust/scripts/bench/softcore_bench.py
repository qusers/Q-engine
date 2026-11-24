"""Soft-core speed benchmark (S0 and G4 of docs/perf-softcore.md).

Each case is a directory holding one window's Q input (`md.inp`), its
topology and FEP file and an equilibrated start (the input's `restart`
file). Per-step time = (T(LONG) - T(SHORT)) / (LONG - SHORT) from two
wall-clock runs of the input with `steps` changed; every other setting
(energy interval, foreign lambdas, trajectory) stays the campaign's. Every
round runs each configuration once in a rotated order; medians and ranges
are reported.

  python3 softcore_bench.py --case t15=DIR --case t14=DIR \
      --rustfep BIN [--rustfep-alt label=BIN] --q-serial t15=QDYN --q-mpi t15=QDYNP \
      --configs t15:f1,t15:f4,t15:qs,t15:p4,... --rounds 7 --out result.json
  python3 softcore_bench.py ... --profile t15:f1,t15:f8   # RUSTFEP_PROFILE

Engines: fN rustFEP fast mode on N threads (fN@label: the --rustfep-alt
binary), tN exact mode, qs Q serial, pN Q MPI on N ranks.
Each run uses a fresh directory (WORK/<config>/<steps>_<round>).
"""
import argparse
import json
import os
from pathlib import Path
import platform
import re
import shutil
import statistics
import subprocess
import time


def pairs(values):
    return dict(v.split("=", 1) for v in values or [])


def prepare(case_dir, d, steps):
    d.mkdir(parents=True, exist_ok=False)
    for f in case_dir.iterdir():
        if f.is_file():
            shutil.copyfile(f, d / f.name)
    text = (case_dir / "md.inp").read_text()
    text, n = re.subn(r"(?m)^(\s*steps\s+)\d+", lambda m: f"{m.group(1)}{steps}", text)
    assert n == 1, "md.inp needs exactly one steps line"
    (d / "md.inp").write_text(text)


def command(config, args):
    case, engine = config.split(":")
    if engine[0] in "ft":
        threads, _, label = engine[1:].partition("@")
        exe = args.alt[label] if label else args.rustfep
        env = {"RUSTFEP_THREADS": threads, "RUSTFEP_FAST": "1" if engine[0] == "f" else "0",
               "RUSTFEP_METAL": "0"}
        return case, [exe, "qdyn", "md.inp"], env
    if engine == "qs":
        return case, [args.q_serial[case], "md.inp"], {}
    if engine[0] == "p":
        return case, ["mpirun", "-np", engine[1:], args.q_mpi[case], "md.inp"], {}
    raise SystemExit(f"unknown engine in {config}")


def run(config, steps, tag, args, extra_env=None):
    case, cmd, env = command(config, args)
    d = args.work / config.replace(":", "_").replace("@", "_") / f"{steps}_{tag}"
    prepare(Path(args.case[case]), d, steps)
    env = dict(os.environ, **env, **(extra_env or {}))
    start = time.perf_counter()
    with open(d / "stdout.log", "w") as out, open(d / "stderr.log", "w") as err:
        r = subprocess.run(cmd, cwd=d, stdout=out, stderr=err, env=env)
    elapsed = time.perf_counter() - start
    if r.returncode:
        raise RuntimeError(f"{config} ({steps} steps) failed; see {d}")
    return elapsed, d


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--case", action="append", required=True)
    a.add_argument("--rustfep", required=True)
    a.add_argument("--rustfep-alt", action="append")
    a.add_argument("--q-serial", action="append")
    a.add_argument("--q-mpi", action="append")
    a.add_argument("--configs", default="")
    a.add_argument("--profile", default="")
    a.add_argument("--rounds", type=int, default=7)
    a.add_argument("--short", type=int, default=100)
    a.add_argument("--long", type=int, default=600)
    a.add_argument("--work", default="work")
    a.add_argument("--out", required=True)
    args = a.parse_args()
    args.case, args.alt = pairs(args.case), pairs(args.rustfep_alt)
    args.q_serial, args.q_mpi = pairs(args.q_serial), pairs(args.q_mpi)
    args.work = Path(args.work).resolve()
    record = {"platform": platform.platform(), "node": platform.node(), "short_steps": args.short,
              "long_steps": args.long, "rounds": args.rounds, "cases": args.case,
              "binaries": {"rustfep": args.rustfep, **args.alt}, "q_serial": args.q_serial,
              "q_mpi": args.q_mpi, "results": {}, "profiles": {}}
    out = Path(args.out)
    configs = [c for c in args.configs.split(",") if c]
    per_step = {c: [] for c in configs}
    for r in range(args.rounds if configs else 0):
        order = configs[r % len(configs):] + configs[:r % len(configs)]
        for c in order:
            t_short, _ = run(c, args.short, r, args)
            t_long, _ = run(c, args.long, r, args)
            ms = 1000 * (t_long - t_short) / (args.long - args.short)
            per_step[c].append(ms)
            print(f"round {r + 1} {c}: {ms:.2f} ms/step", flush=True)
        record["results"] = {c: {"median_ms": statistics.median(v), "min_ms": min(v),
                                 "max_ms": max(v), "runs_ms": v} for c, v in per_step.items() if v}
        out.write_text(json.dumps(record, indent=1) + "\n")
    for c in [c for c in args.profile.split(",") if c]:
        _, d = run(c, args.long, "profile", args, {"RUSTFEP_PROFILE": "1"})
        report = (d / "stderr.log").read_text()
        record["profiles"][c] = report
        print(f"profile {c}:\n{report}", flush=True)
        out.write_text(json.dumps(record, indent=1) + "\n")
    for c, s in record["results"].items():
        print(f"{c:14s} median {s['median_ms']:7.2f} ms/step  (range {s['min_ms']:.2f}-{s['max_ms']:.2f})")


if __name__ == "__main__":
    main()
