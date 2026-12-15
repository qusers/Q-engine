"""Part 1 of docs/fire-minimiser.md: Q dev's FIRE against Q main's steepest
descent on the T11 thrombin 1a->1c eq1 inputs (criteria A2-A4).

  python3 scripts/reference/fire_analysis.py run [--only CASE] [--steps N]
  python3 scripts/reference/fire_analysis.py report   # docs/results/fire-analysis.md

Needs the binaries of scripts/reference/fire_q_build.py in build/fire and a
rustFEP release binary of `main` copied to build/fire/rustfep_main. Each
run goes through scripts/bench/locked.py (shared machine). Runs live in
build/fire/analysis/<case>/<variant>/ (outside git).
"""
import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/reference"))
import q_restart  # noqa: E402
import q_topology  # noqa: E402

SETUP = Path(os.environ.get("FIRE_ANALYSIS_SETUP", ROOT / "build/audit/sample/setup"))
LEGS = {"water": SETUP / "1.water/FEP_1a_1c/inputfiles", "protein": SETUP / "2.protein/FEP_1a_1c/inputfiles"}
OUT = Path(os.environ.get("FIRE_ANALYSIS_OUT", ROOT / "build/fire/analysis"))
BIN = ROOT / "build/fire"
QDEV = BIN / "qdev_trace/src/q6/qdyn"
QMAIN = BIN / "qmain_trace/src/q6/qdyn"
RUST = BIN / "rustfep_main"
# docs/fire-fix.md C5: the corrected FIRE, run by this branch's binary
# (copied to build/fire-fix/rustfep_fix so that rebuilding cannot change it).
RUST_FIX = Path(os.environ.get("FIRE_FIX_RUST", ROOT / "build/fire-fix/rustfep_fix"))
# docs/fire-fix.md R5: Q dev FIRE_REVISION + FIRE_FIX_PATCH (no other change).
QFIX = ROOT / "build/fire-fix/qfix/src/q6/qdyn"
REPORT = Path(os.environ.get("FIRE_ANALYSIS_REPORT", ROOT / "docs/results/fire-analysis.md"))

# case -> (leg, seed, stress)
CASES = {
    "water_s2924": ("water", 2924, None),
    "water_s2925": ("water", 2925, None),
    "protein_s2924": ("protein", 2924, None),
    "protein_s2925": ("protein", 2925, None),
    "protein_noise": ("protein", 2924, "noise"),
    "protein_clash": ("protein", 2924, "clash"),
    "protein_shake_h": ("protein", 2924, "shake_h"),
}
# variant -> (engine, extra [MD] lines, minimize on)
VARIANTS = {
    "none": ("qdev", [], False),
    "sd_main": ("qmain", [], True),
    "sd_main_reset": ("rust", ["minimize_reset_polarisation on"], True),
    "sd_dev": ("qdev", ["minimize_method SD"], True),
    "fire": ("qdev", [], True),
    "fire_freeze": ("qdev", ["minimize_freeze_qatoms on"], True),
    # docs/fire-fix.md: rustFEP's corrected FIRE (exact mode, 1 thread). The C5
    # runs (commit 2f372ab) still selected it with `fire_corrected on`; FIRE is
    # now always corrected and that key is rejected.
    "fire_fix": ("rust_fix", ["minimize_method FIRE"], True),
    "fire_fix_freeze": ("rust_fix", ["minimize_method FIRE", "minimize_freeze_qatoms on"], True),
    # docs/fire-fix.md R5: patched Q dev, its default minimiser (FIRE).
    "fire_qfix": ("qfix", [], True),
}


def qatoms(leg):
    text = (LEGS[leg] / "FEP1.fep").read_text()
    block = text.split("[atoms]", 1)[1].split("[", 1)[0]
    return [int(line.split()[1]) - 1 for line in block.splitlines() if line.split() and line.split()[0].isdigit()]


def start_restart(leg, stress, path):
    top = q_topology.read(LEGS[leg] / "dualtop.top")
    x = np.array(top.coordinates, dtype=float)
    mass = np.array([top.masses[t - 1] for t in top.iac])
    info = {}
    if stress == "noise":
        rng = np.random.default_rng(7)
        x[:top.nat_solute] += rng.normal(0.0, 0.25, size=(top.nat_solute, 3))
        info["noise_sigma"] = 0.25
    elif stress == "clash":
        heavy_q = [a for a in qatoms(leg) if mass[a] > 2.0]
        oxygens = [a for a in range(top.nat_solute, top.natom, 3)]
        assert all(mass[o] > 15 for o in oxygens), "solvent not O,H,H"
        d = np.linalg.norm(x[oxygens][:, None, :] - x[heavy_q][None, :, :], axis=2)
        io, iq = np.unravel_index(np.argmin(d), d.shape)
        o, q = oxygens[io], heavy_q[iq]
        u = (x[o] - x[q]) / np.linalg.norm(x[o] - x[q])
        shift = x[q] + 1.0 * u - x[o]
        x[o:o + 3] += shift
        info.update(water_oxygen=o + 1, qatom=q + 1, original_distance=float(d[io, iq]), moved_to=1.0)
    q_restart.write(path, x, np.zeros_like(x))
    return info


def prepare(case, variant, steps):
    leg, seed, stress = CASES[case]
    engine, extra, minimize = VARIANTS[variant]
    d = OUT / case / variant
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    src = LEGS[leg]
    for f in ("dualtop.top", "FEP1.fep"):
        shutil.copyfile(src / f, d / f)
    text = (src / "eq1.inp").read_text().replace("SEED_VAR", str(seed)).replace("FEP_VAR", "FEP1.fep")
    text = re.sub(r"(?m)^steps\s+\d+", f"steps                     {steps}", text)
    if not minimize:
        text = re.sub(r"(?m)^minimize\s+on", "minimize                  off", text)
    if stress == "shake_h":
        text = re.sub(r"(?m)^shake_hydrogens\s+off", "shake_hydrogens           on", text)
    if extra:
        text = text.replace("[cut-offs]", "\n".join(extra) + "\n\n[cut-offs]", 1)
    info = {}
    if stress in ("noise", "clash"):
        info = start_restart(leg, stress, d / "start.re")
        text = text.replace("final                     eq1.re", "final                     eq1.re\nrestart                   start.re")
    (d / "eq1.inp").write_text(text)
    return d, engine, info


def execute(d, engine, lock=True):
    env = dict(os.environ)
    if engine in ("rust", "rust_fix"):
        cmd = [str(RUST if engine == "rust" else RUST_FIX), "qdyn", "eq1.inp"]
        env.update(RUSTFEP_FAST="0", RUSTFEP_THREADS="1")
    else:
        cmd = [str({"qdev": QDEV, "qfix": QFIX}.get(engine, QMAIN)), "eq1.inp"]
        env["Q_TRACE"] = "trace.txt"
    with open(d / "eq1.log", "w") as log:
        prefix = [sys.executable, str(ROOT / "scripts/bench/locked.py")] if lock else []
        p = subprocess.run([*prefix, *cmd], cwd=d, env=env,
                           stdout=log, stderr=subprocess.STDOUT, timeout=7200)
    return p.returncode


def run(args):
    todo = []
    for case in CASES:
        if args.only and case not in args.only:
            continue
        for variant in VARIANTS:
            if args.variant and variant not in args.variant:
                continue
            meta = OUT / case / variant / "meta.json"
            if args.skip_done and meta.exists() and json.loads(meta.read_text()).get("steps") == args.steps:
                continue
            todo.append((case, variant))

    def one(item):
        case, variant = item
        d, engine, info = prepare(case, variant, args.steps)
        rc = execute(d, engine, lock=not args.no_lock)
        (d / "meta.json").write_text(json.dumps({"rc": rc, "engine": engine, "stress": info,
                                                 "steps": args.steps}))
        print(f"{case:18s} {variant:14s} exit {rc}", flush=True)

    # --no-lock --jobs N: the caller holds the machine lock for the whole batch
    # (python3 scripts/bench/locked.py python3 ... run --no-lock --jobs 4); each
    # run is single-threaded, so N runs share the machine only while it is ours.
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        list(pool.map(one, todo))


# ---------------------------------------------------------------- parsing

def parse_q(text):
    out = {"kin": {}, "pol": {}, "pot": {}, "restr": {}}
    for m in re.finditer(r"Energy summary at step\s+(\d+).*?\n(.*?)(?===)", text, re.S):
        step, body = int(m.group(1)), m.group(2)
        # Fixed width (a10, f16.2, 5f10.2): large values run into each other.
        line = re.search(r"\n(restraints.*)", body)
        r = None
        if line:
            l = line.group(1)
            fields = [l[10:26]] + [l[26 + 10 * k:36 + 10 * k] for k in range(5)]
            r = type("R", (), {"group": lambda self, i, f=fields: f[i - 1]})()
        s = re.search(r"\nSUM\s+(\S+)\s+(\S+)\s+(\S+)", body)
        if r:
            out["pol"][step] = float(r.group(4))
            out["restr"][step] = dict(total=float(r.group(1)), fix=float(r.group(2)), rad=float(r.group(3)),
                                      pol=float(r.group(4)), shell=float(r.group(5)), solute=float(r.group(6)))
        if s:
            out["pot"][step] = float(s.group(2))
            out["kin"][step] = float(s.group(3))
    out["temp"] = {int(a): float(b) for a, b in
                   re.findall(r"Temperature at step\s+(\d+):\s+T_tot=\s+(\S+)", text)}
    return out


def parse_rust(text):
    out = {"kin": {}, "pol": {}, "pot": {}, "restr": {}, "temp": {}}
    for m in re.finditer(r"== (?:STEP (\d+)|INITIAL ENERGIES)\n(.*?)(?=== STEP|\Z)", text, re.S):
        step, body = int(m.group(1) or 0), m.group(2)
        g = lambda k: float(re.search(rf"\n{k}\t(\S+)", body).group(1))  # noqa: E731
        out["kin"][step], out["pot"][step], out["pol"][step] = g("Ukin"), g("Upot"), g("Upolx")
        out["temp"][step] = g("Temp")
        out["restr"][step] = dict(total=g("Total"), fix=g("Ufix"), rad=g("Uradx"), pol=g("Upolx"),
                                  shell=g("Ushell"), solute=g("Upres"))
    return out


def minimiser_phases(text, variant, maxsteps=1000):
    """Number of pot_energy calls in phase 1 and phase 2."""
    if variant.startswith("fire"):
        n = []
        for block in text.split("--- Phase")[1:3]:
            m = re.search(r"FIRE converged after\s+(\d+)", block)
            n.append(int(m.group(1)) if m else maxsteps)
        return n
    n = []
    for ph in (1, 2):
        m = re.search(rf"Phase {ph} converged at step\s+(\d+)", text)
        n.append(int(m.group(1)) if m else maxsteps)
    return n


def ligand_rmsd(d, leg):
    """Heavy-atom displacement RMS of each ligand copy (FEP states share the
    atom list here: all Q-atoms), start -> eq1.re."""
    top = q_topology.read(LEGS[leg] / "dualtop.top")
    mass = np.array([top.masses[t - 1] for t in top.iac])
    x0 = q_restart.read(d / "start.re")[0] if (d / "start.re").exists() else np.array(top.coordinates)
    if not (d / "eq1.re").exists():
        return None
    x1 = q_restart.read(d / "eq1.re")[0]
    q = [a for a in qatoms(leg) if mass[a] > 2.0]
    return float(np.sqrt(np.mean(np.sum((x1[q] - x0[q]) ** 2, axis=1))))


def summarise(case, variant):
    d = OUT / case / variant
    meta = json.loads((d / "meta.json").read_text())
    text = (d / "eq1.log").read_text(errors="replace")
    leg = CASES[case][0]
    rust = meta["engine"].startswith("rust")
    parsed = parse_rust(text) if rust else parse_q(text)
    s = {"rc": meta["rc"], "normal": ("terminated normally" in text) or (rust and meta["rc"] == 0)}
    s["shake_fail"] = bool(re.search(r"(?i)shake fail", text))
    s["nan"] = bool(re.search(r"(?i)\bnan\b", text))
    steps = sorted(parsed["kin"])
    s["last_step"] = steps[-1] if steps else None
    s["kin_max"] = max(parsed["kin"].values()) if parsed["kin"] else None
    s["kin_max500"] = max((v for k, v in parsed["kin"].items() if k <= 500), default=None)
    s["pot0"] = parsed["pot"].get(0)
    s["pol95"], s["pol100"] = parsed["pol"].get(95), parsed["pol"].get(100)
    s["restr0"] = parsed["restr"].get(0)
    if rust:
        t = parsed["temp"]
        s["t_over_kin"] = [t[k] / parsed["kin"][k] for k in t if parsed["kin"][k] > 0][:1]
        s["temp_max"] = max(t.values()) if t else None
        s["temp_max500"] = max((v for k, v in t.items() if k <= 500), default=None)
    if VARIANTS[variant][2] and (d / "trace.txt").exists():
        tr = np.loadtxt(d / "trace.txt", ndmin=2)
        n1, n2 = minimiser_phases(text, variant)
        s["calls"] = [n1, n2]
        e2 = tr[n1:n1 + n2, 1]
        s["e_start_phase2"] = float(e2[0]) if len(e2) else None
        s["curve"] = {k: float(e2[k - 1]) for k in (1, 50, 100, 250, 500, 1000) if k <= len(e2)}
        s["e_min_md0"] = float(tr[n1 + n2, 1]) if len(tr) > n1 + n2 else None
        s["nonfinite_trace"] = bool(not np.all(np.isfinite(tr[:n1 + n2, 1:])))
    elif VARIANTS[variant][2]:
        n1, n2 = minimiser_phases(text, variant)
        s["calls"] = [n1, n2]
        if variant.startswith("fire") and "--- Phase 2" in text:
            # No trace from rustFEP: the phase-2 FIRE table rows (calls 1,
            # 51, 101, ..., last), reported in the @50/@100/... columns.
            block = text.split("--- Phase 2", 1)[1]
            rows = {int(a): float(b) for a, b in re.findall(r"(?m)^\s+(\d+)\s+(\S+E[+-]\d+)", block)}
            s["e_start_phase2"] = rows.get(1)
            s["curve"] = {k: rows[k + 1] for k in (50, 100, 250, 500) if k + 1 in rows}
            if rows and max(rows) >= 1000:
                s["curve"][1000] = rows[max(rows)]
    if variant.startswith("fire"):
        m = re.findall(r"projected RMS force =\s+(\S+)", text)
        s["fire_final_frms"] = [float(v) for v in m]
        s["pair_rebuilds"] = [int(v) for v in re.findall(r"Pair list rebuilds\s+=\s+(\d+)", text)]
        s["constrained_h"] = re.findall(r"Constraining\s+(\d+) bonds to hydrogen", text)
    s["lig_rmsd"] = ligand_rmsd(d, leg)
    s["stress"] = meta["stress"]
    return s


def fmt(v, spec="{:.2f}"):
    return "–" if v is None else spec.format(v)


def report(_args):
    rows = {}
    for case in CASES:
        for variant in VARIANTS:
            if (OUT / case / variant / "meta.json").exists():
                rows[(case, variant)] = summarise(case, variant)
    (OUT / "summary.json").write_text(json.dumps({f"{c}/{v}": s for (c, v), s in rows.items()}, indent=1))
    # K per kcal/mol of kinetic energy, from rustFEP's printed Temp (same
    # system and constraint set within a case; Q prints T with 1 decimal).
    lines = ["# FIRE analysis results (generated)", "",
             "`python3 scripts/reference/fire_analysis.py report`; criteria in "
             "[../fire-minimiser.md](../fire-minimiser.md). Energies kcal/mol; temperatures K "
             "(from the kinetic energy printed every 5 steps, converted with the case's rustFEP "
             "Temp/Ukin ratio).", ""]
    lines += ["## Minimisation (A2, A3)", "",
              "| Case | Variant | calls ph1+ph2 | E start ph2 | E @50 | @100 | @250 | @500 | @1000 | "
              "E minimised (step 0) | FIRE proj. RMS F ph1/ph2 | ligand RMSD after eq1 (Å) |",
              "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |"]
    for (c, v), s in rows.items():
        if not VARIANTS[v][2]:
            lines.append(f"| {c} | {v} | 0 | | | | | | | {fmt(s['pot0'])} | | {fmt(s['lig_rmsd'], '{:.3f}')} |")
            continue
        cv = s.get("curve", {})
        calls = s.get("calls", [None, None])
        lines.append(
            f"| {c} | {v} | {calls[0]}+{calls[1]} | {fmt(s.get('e_start_phase2'))} | "
            + " | ".join(fmt(cv.get(k)) for k in (50, 100, 250, 500, 1000))
            + f" | {fmt(s['pot0'])} | {'/'.join(str(x) for x in s.get('fire_final_frms', []))} | "
            f"{fmt(s['lig_rmsd'], '{:.3f}')} |")
    lines += ["", "## Equilibration (A3, A4)", "",
              "| Case | Variant | completed | last step | SHAKE failure | T max (≤500) | T max (eq1) | "
              "Upol step 95 | Upol step 100 | restraints step 0 (total/shell/solute) |",
              "| --- | --- | --- | ---: | --- | ---: | ---: | ---: | ---: | --- |"]
    for (c, v), s in rows.items():
        # Temp/Ukin from sd_main_reset, else from any rustFEP run of the case
        # (same system and constraint set); rustFEP runs use their own Temp.
        ratios = [r.get("t_over_kin") for (c2, v2), r in sorted(rows.items(), key=lambda kv: kv[0][1] != "sd_main_reset")
                  if c2 == c and r.get("t_over_kin")]
        ratio = ratios[0][0] if ratios else None
        t = (lambda k: None if (k is None or ratio is None) else k * ratio)
        if s.get("temp_max") is not None:
            t = (lambda k, s=s: None if k is None else (s["temp_max500"] if k == s["kin_max500"] else s["temp_max"]))
        r0 = s["restr0"] or {}
        lines.append(
            f"| {c} | {v} | {'yes' if s['normal'] else 'NO (exit ' + str(s['rc']) + ')'} | {s['last_step']} | "
            f"{'yes' if s['shake_fail'] else 'no'} | {fmt(t(s['kin_max500']))} | {fmt(t(s['kin_max']))} | "
            f"{fmt(s['pol95'])} | {fmt(s['pol100'])} | "
            f"{fmt(r0.get('total'))}/{fmt(r0.get('shell'))}/{fmt(r0.get('solute'))} |")
    stress = {c: s["stress"] for (c, v), s in rows.items() if s["stress"]}
    if stress:
        lines += ["", "Stresses: " + "; ".join(f"{c}: {json.dumps(v)}" for c, v in stress.items())]
    path = REPORT
    path.write_text("\n".join(lines) + "\n")
    print(path)


def main():
    a = argparse.ArgumentParser()
    sub = a.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--only", nargs="*")
    r.add_argument("--variant", nargs="*")
    r.add_argument("--skip-done", action="store_true", help="skip runs with a meta.json of the same --steps")
    r.add_argument("--no-lock", action="store_true", help="caller holds scripts/bench/locked.py for the batch")
    r.add_argument("--jobs", type=int, default=1)
    r.add_argument("--steps", type=int, default=5000)
    sub.add_parser("report")
    args = a.parse_args()
    {"run": run, "report": report}[args.cmd](args)


if __name__ == "__main__":
    main()
