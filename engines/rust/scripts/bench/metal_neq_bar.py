"""Criterion C3, NEQ part (docs/metal-12x.md): "20 forward and 20 backward
switches give a BAR estimate within 3 SE of fast mode's". C3 leaves the
protocol open; it is fixed here, before any switch is run.

  metal_neq_bar.py run --engine fast|metal [--system gapsys_neq|linear_neq]
  metal_neq_bar.py report [--system ...]

Protocol, per system, engine and direction (forward: lambda 1,0 -> 0,1;
backward: the reverse), for k = 1..20:
  1. equilibration at the switch's starting lambda: EQ_STEPS steps from
     reference/system/solvated/thrombin_relaxed.re, Maxwell velocities at
     298 K with random seed 5000 + k (forward) or 6000 + k (backward);
  2. the switch: SWITCH_STEPS steps from that run's final.re with the
     sigmoidal schedule of the benchmark system (metal_systems.py), the
     work read from the last "work accumulated" line of the log.
Each engine makes its own starting states, so the comparison covers the
whole path. BAR on the 20 + 20 works (scripts/neq/neq.py's equation,
298 K). SE: bootstrap over the switches of each direction, 2,000 draws,
random.Random(7). Rule: |dG_metal - dG_fast| <= 3 * hypot(SE_metal,
SE_fast). Reported, not gated: mean forward and backward work, and the
power of the test (the size of 3 SE).

The switches are short (4 ps at 2 fs, 2 ps at 1 fs for linear) and far
from reversible; the test compares two engines on one protocol and says
nothing about the free energy itself.
"""
import argparse
import concurrent.futures as cf
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import statistics as st
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import metal_systems as ms  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
EXE = Path(os.environ.get("P6_EXE", ROOT / "target/release/rustfep"))
SOURCE = os.environ.get("P6_SOURCE", "")
EQ_STEPS, SWITCH_STEPS, N = 2000, 2000, 20
KT = 0.0019872041 * 298.0
SCALING = "\n[lambda_scaling]\nscaling_parameter         sigmoidal\nL_sigmoid                 8.0\n"
WORK = re.compile(r"work accumulated was\s+(\S+)")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def one(root, system, engine, direction, k):
    d = root / f"{engine}_{direction}_{k:02d}"
    done = d / "done.json"
    producer = {"executable_sha256": sha256(EXE), "source": SOURCE}
    if done.exists():
        info = json.loads(done.read_text())
        if info["producer"] != producer:
            raise SystemExit(f"{d}: made by another executable; move it aside")
        return info["work"]
    seed = (5000 if direction == "fwd" else 6000) + k
    switch = ms.input_text(system, SWITCH_STEPS, direction=direction)
    eq = ms.input_text(system, EQ_STEPS, direction=direction, seed=seed)
    assert eq.count(SCALING) == 1 and switch.count(SCALING) == 1
    eq = eq.replace(SCALING, "")
    # The equilibration writes no energies: an equilibrium Gapsys run with
    # energy output needs [foreign_lambdas], and nothing reads them here.
    for old, new in ((f"energy                    {ms.ENERGY_INTERVAL}", "energy                    0"),
                     ("\nenergy                    run.en", "")):
        assert eq.count(old) == 1, old
        eq = eq.replace(old, new)
    env = dict(os.environ, RUSTFEP_FAST="1", RUSTFEP_THREADS="4", RUSTFEP_METAL="1" if engine == "metal" else "0")
    logs = {}
    for stage, text in (("eq", eq), ("switch", switch)):
        s = d / stage
        s.mkdir(parents=True, exist_ok=True)
        (s / "run.inp").write_text(text)
        (s / "system.fep").write_text(ms.fep_text(system))
        for name, src in (("system.top", ms.SOLVATED / "thrombin.top"),
                          ("restart.re", ms.SOLVATED / "thrombin_relaxed.re" if stage == "eq" else d / "eq" / "final.re")):
            if not (s / name).is_symlink():
                (s / name).symlink_to(Path(src).resolve())
        with open(s / "run.log", "w") as log:
            r = subprocess.run([sys.executable, str(ROOT / "scripts/bench/locked.py"), str(EXE), "qdyn", "run.inp"],
                               cwd=s, stdout=log, stderr=subprocess.STDOUT, env=env)
        logs[stage] = (s / "run.log").read_text()
        if r.returncode:
            raise SystemExit(f"{s}: failed")
        if ("Metal mode:" in logs[stage]) != (engine == "metal"):
            raise SystemExit(f"{s}: wrong engine")
    assert not WORK.search(logs["eq"]), "the equilibration must not switch"
    work = float(WORK.findall(logs["switch"])[-1])
    assert re.search(rf"At step\s+{SWITCH_STEPS}, work accumulated", logs["switch"]), "no work at the last step"
    done.write_text(json.dumps({"work": work, "seed": seed, "producer": producer}, indent=1) + "\n")
    print(f"{system} {engine} {direction} {k:2d}: work {work:9.3f} kcal/mol", flush=True)
    return work


def bar(wf, wr, beta):
    """scripts/neq/neq.py `bar` (analyze_neq.bar_delta_f, equal weights)."""
    def f(x):
        a = sum(1.0 / (1.0 + math.exp(min(700.0, beta * (w - x)))) for w in wf)
        b = sum(1.0 / (1.0 + math.exp(min(700.0, beta * (w + x)))) for w in wr)
        return a - b
    x0 = (sum(wf) / len(wf) - sum(wr) / len(wr)) / 2.0
    lo, hi, step = x0 - 1.0, x0 + 1.0, 1.0
    while f(lo) > 0:
        step *= 2
        lo -= step
    while f(hi) < 0:
        step *= 2
        hi += step
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if f(mid) < 0 else (lo, mid)
    return 0.5 * (lo + hi)


def estimate(wf, wr):
    rng = random.Random(7)
    draws = [bar(rng.choices(wf, k=len(wf)), rng.choices(wr, k=len(wr)), 1 / KT) for _ in range(2000)]
    return bar(wf, wr, 1 / KT), st.stdev(draws)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("command", choices=["run", "report"])
    a.add_argument("--engine", choices=["fast", "metal"])
    a.add_argument("--system", default="gapsys_neq", choices=["gapsys_neq", "linear_neq"])
    a.add_argument("--jobs", type=int, default=1)
    args = a.parse_args()
    root = ROOT / "build/neq_bar" / args.system
    if args.command == "run":
        tasks = [(direction, k) for direction in ("fwd", "rev") for k in range(1, N + 1)]
        if args.jobs > 1:
            os.environ["RUSTFEP_HEAVY_LOCK_HELD"] = "1"
            with cf.ThreadPoolExecutor(max_workers=args.jobs) as pool:
                futs = [pool.submit(one, root, args.system, args.engine, d, k) for d, k in tasks]
                for f in futs:
                    f.result()
        else:
            for direction, k in tasks:
                one(root, args.system, args.engine, direction, k)
        return
    out, producers = {}, {}
    for engine in ("fast", "metal"):
        w = {}
        for direction in ("fwd", "rev"):
            infos = [json.loads((root / f"{engine}_{direction}_{k:02d}" / "done.json").read_text()) for k in range(1, N + 1)]
            w[direction] = [i["work"] for i in infos]
            producers[engine] = sorted({(i["producer"]["source"], i["producer"]["executable_sha256"][:12]) for i in infos})
        dg, se = estimate(w["fwd"], w["rev"])
        out[engine] = {"dg": dg, "se": se, "work_fwd": w["fwd"], "work_rev": w["rev"],
                       "mean_fwd": st.mean(w["fwd"]), "mean_rev": st.mean(w["rev"]),
                       "sd_fwd": st.stdev(w["fwd"]), "sd_rev": st.stdev(w["rev"])}
        print(f"{engine:5s}: dG {dg:8.3f} ± {se:.3f}; <W_fwd> {out[engine]['mean_fwd']:8.3f} (SD {out[engine]['sd_fwd']:.3f}), "
              f"<W_rev> {out[engine]['mean_rev']:8.3f} (SD {out[engine]['sd_rev']:.3f})")
    diff, bound = out["metal"]["dg"] - out["fast"]["dg"], 3 * math.hypot(out["metal"]["se"], out["fast"]["se"])
    met = abs(diff) <= bound
    print(f"{args.system}: dG(metal) - dG(fast) = {diff:.3f}, bound 3 SE = {bound:.3f}: {'met' if met else 'NOT met'}")
    (ROOT / f"docs/results/metal_neq_bar_{args.system}.json").write_text(json.dumps(
        {"criterion": "C3 NEQ BAR (docs/metal-12x.md; protocol in scripts/bench/metal_neq_bar.py)", "system": args.system,
         "eq_steps": EQ_STEPS, "switch_steps": SWITCH_STEPS, "n": N, "producers": producers, **out,
         "difference": diff, "bound": bound, "met": met}, indent=1) + "\n")
    sys.exit(0 if met else 1)


if __name__ == "__main__":
    main()
