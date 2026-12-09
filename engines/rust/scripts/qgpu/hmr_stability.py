"""Criterion H3 of docs/qgpu-features.md: HMR stability at 4 fs vs 2 fs control.

Supports a QligFEP T14 edge directory (e.g. $QGPU_T14_CASES/2.protein/FEP_1d_1c
containing eq1..eq5.inp, md_0500_0500.inp, dualtop.top, FEP1.fep), a T14 root
directory ($QGPU_T14_CASES, auto-selecting a protein-leg edge with a linear
group if detectable from the FEP file), or a standalone .inp file.

In edge-directory mode:
  1. Replaces literal SEED_VAR in the .inp files with an integer seed (--seed).
  2. Runs eq1..eq5 in memory with rustfep.Engine (chaining state between stages,
     all output files off) starting from the topology.
  3. Branches from the equilibrated eq5 state and runs md_0500_0500 for 100 ps
     at 4 fs with hmr=on vs 100 ps at 2 fs with hmr=off, keeping the input's
     existing constraint keys (e.g. constrain_solvent/constrain_hydrogens and
     constraint_algorithm LINCS SETTLE; does not force SHAKE).

Exits non-zero if any stage crashes, produces non-finite temperatures, exceeds
the hot-atom warning threshold, or if Tfree leaves [target - 30 K, target + 30 K]
after the first 5 ps of the production run.

Usage (on Habrok via scripts/hpc/qgpu_check_job.sh):
    sbatch scripts/hpc/qgpu_check_job.sh <commit> py \\
        scripts/qgpu/hmr_stability.py "$QGPU_T14_CASES/2.protein/FEP_1d_1c"
    # or with QGPU_T14_CASES exported and no positional argument:
    sbatch scripts/hpc/qgpu_check_job.sh <commit> py scripts/qgpu/hmr_stability.py
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import re
import sys
import time

import numpy as np

import rustfep
from rustfep import _inp

_TSCALE_RE = re.compile(
    r"Tscale\s*=\s*([-+0-9.eEnaif]+),\s*"
    r"tau_T\s*=\s*([-+0-9.eEnaif]+),\s*"
    r"Temp\s*=\s*([-+0-9.eEnaif]+),\s*"
    r"Tfree\s*=\s*([-+0-9.eEnaif]+)"
)
_EQ_RE = re.compile(r"^eq(\d+)\.inp$", re.IGNORECASE)


def _strip_comment(line: str) -> str:
    for ch in ("!", "#"):
        if ch in line:
            line = line.split(ch, 1)[0]
    return line.strip()


def _fep_linear_score(edge_dir: Path) -> tuple[int, int, str]:
    """Scores an edge directory for having a linear group (e.g. C#N / alkyne)
    and asymmetric [softcore] flags, from its .fep file."""
    fep_files = sorted(edge_dir.glob("*.fep"))
    if not fep_files:
        return (0, 0, "no .fep file")
    text = fep_files[0].read_text(errors="replace")
    section = ""
    linear_angles = 0
    asym_softcore = 0
    for raw in text.splitlines():
        line = _strip_comment(raw)
        if not line:
            continue
        if line.startswith("[") and line.endswith("]"):
            section = line[1:-1].strip().lower()
            continue
        fields = line.split()
        if section == "angle_types" and len(fields) >= 3:
            try:
                ang = float(fields[2])
            except ValueError:
                continue
            if 175.0 <= ang <= 185.0:
                linear_angles += 1
        elif section == "softcore" and len(fields) >= 3:
            try:
                a1, a2 = abs(float(fields[1])), abs(float(fields[2]))
            except ValueError:
                continue
            if (a1 > 1e-6) != (a2 > 1e-6):
                asym_softcore += 1
    reason = f"linear_angles={linear_angles}, asym_softcore={asym_softcore}"
    return (1 if linear_angles > 0 else 0, asym_softcore, reason)


def _resolve_target(raw_path: Path | None) -> tuple[str, Path]:
    """Returns ('file', inp_path) or ('edge', edge_dir)."""
    if raw_path is None:
        env = os.environ.get("QGPU_T14_CASES", "").strip()
        if not env:
            raise FileNotFoundError(
                "No input path given and QGPU_T14_CASES is not set."
            )
        raw_path = Path(env)
    path = raw_path.expanduser().resolve()
    if path.is_file():
        return ("file", path)
    if not path.is_dir():
        raise FileNotFoundError(f"Path does not exist: {path}")

    # Already an edge directory?
    if (path / "md_0500_0500.inp").is_file() or (path / "eq1.inp").is_file():
        return ("edge", path)

    # Otherwise search protein leg first, then directly under path.
    search_root = path / "2.protein" if (path / "2.protein").is_dir() else path
    candidates = sorted(
        d
        for d in search_root.iterdir()
        if d.is_dir() and d.name.startswith("FEP_") and (d / "md_0500_0500.inp").is_file()
    )
    if not candidates:
        raise FileNotFoundError(
            f"No FEP_* edge directory with md_0500_0500.inp found under {search_root}"
        )
    scored = []
    for cand in candidates:
        has_lin, asym, reason = _fep_linear_score(cand)
        scored.append((has_lin, asym, cand.name, cand, reason))
    # Highest linear score, then highest asymmetric softcore count, then lexicographic name.
    scored.sort(key=lambda t: (-t[0], -t[1], t[2]))
    best = scored[0]
    print(f"Auto-selected edge {best[3]} ({best[4]}) from {len(candidates)} candidates")
    return ("edge", best[3])


def _read_inp(path: Path, seed: int) -> str:
    return path.read_text().replace("SEED_VAR", str(seed))


def _eq_stages(edge_dir: Path) -> list[Path]:
    found: list[tuple[int, Path]] = []
    for p in edge_dir.iterdir():
        if p.is_file():
            m = _EQ_RE.match(p.name)
            if m:
                found.append((int(m.group(1)), p))
    found.sort(key=lambda t: t[0])
    return [p for _, p in found]


def _has_any_constraint_key(engine: rustfep.Engine) -> bool:
    return any(
        engine.get_setting("MD", key) is not None
        for key in (
            "constrain_solvent",
            "constrain_solute",
            "constrain_hydrogens",
            "shake_solvent",
            "shake_solute",
            "shake_hydrogens",
        )
    )


def _switch_stage(engine: rustfep.Engine, stage_text: str, workdir: Path) -> rustfep.Engine:
    """Switches an Engine to a new stage's input text while carrying its state in memory."""
    try:
        engine.set_input(stage_text)
        return engine
    except ValueError:
        # Fallback if a stage changes fep/restraint files: carry state into a fresh Engine
        # without touching a non-existent on-disk restart file during __init__.
        state = engine.get_state()
        init_text = _inp.set_key(stage_text, "files", "restart", None)
        init_text = _inp.set_key(init_text, "MD", "initial_temperature", "298.0")
        init_text = _inp.set_key(init_text, "MD", "random_seed", "1")
        new_eng = rustfep.Engine(init_text, workdir=workdir)
        new_eng.set_state(state)
        new_eng.set_input(stage_text)
        return new_eng


def _configure_md_run(
    engine: rustfep.Engine,
    *,
    hmr: bool,
    hmr_target_mass: float,
    stepsize_fs: float,
    n_steps: int,
    sample_steps: int,
    output_steps: int,
) -> None:
    """Applies H3 production settings in memory, keeping existing constraint keys."""
    if not _has_any_constraint_key(engine):
        engine.update_config(shake_solvent=True, shake_hydrogens=True)

    extra: dict[str, object] = {}
    # Keep tau_t >= stepsize.
    bc_raw = engine.get_setting("MD", "bath_coupling")
    if bc_raw is not None:
        try:
            if float(bc_raw) < stepsize_fs:
                extra["bath_coupling"] = stepsize_fs
        except ValueError:
            pass

    # Keep the pair-list rebuild interval constant in physical time when stepsize changes.
    orig_dt_raw = engine.get_setting("MD", "stepsize")
    orig_nb_raw = engine.get_setting("intervals", "non_bond")
    if orig_dt_raw is not None and orig_nb_raw is not None:
        try:
            orig_dt = float(orig_dt_raw)
            orig_nb = int(orig_nb_raw)
            if orig_dt > 0 and orig_nb > 0 and abs(stepsize_fs - orig_dt) > 1e-9:
                extra["non_bond"] = max(1, int(round(orig_nb * orig_dt / stepsize_fs)))
        except ValueError:
            pass

    common = dict(
        hmr=hmr,
        hmr_target_mass=hmr_target_mass,
        stepsize=stepsize_fs,
        steps=n_steps,
        output=output_steps,
        trajectory=0,
        energy_file="",
        trajectory_file="",
        final_file="",
        **extra,
    )
    try:
        engine.update_config(energy=sample_steps, **common)
    except ValueError as exc:
        if "foreign_lambdas" in str(exc):
            engine.update_config(energy=0, **common)
        else:
            raise


def _parse_log(log: str, stepsize_fs: float, equil_ps: float) -> dict[str, object]:
    """Extracts HMR lines, hot-atom warning counts and per-step temperatures from log."""
    hmr_lines: list[str] = []
    hot_total = 0
    hot_after_equil = 0
    # step_idx = 0 before the MD loop, then 1..=n_steps after each step.
    step_idx = 0
    step_times: list[float] = []
    log_temp: list[float] = []
    log_tfree: list[float] = []

    for line in log.splitlines():
        if line.startswith("HMR"):
            hmr_lines.append(line)
        elif line.startswith(">>> WARNING: hot atom"):
            hot_total += 1
            t_ps = step_idx * stepsize_fs / 1000.0
            if step_idx > 0 and t_ps >= equil_ps:
                hot_after_equil += 1
        elif line.startswith("Tscale ="):
            m = _TSCALE_RE.search(line)
            if m and step_idx > 0:
                step_times.append(step_idx * stepsize_fs / 1000.0)
                log_temp.append(float(m.group(3)))
                log_tfree.append(float(m.group(4)))
            step_idx += 1

    return {
        "hmr_lines": hmr_lines,
        "hot_total": hot_total,
        "hot_after_equil": hot_after_equil,
        "step_times": np.asarray(step_times, dtype=np.float64),
        "log_temp": np.asarray(log_temp, dtype=np.float64),
        "log_tfree": np.asarray(log_tfree, dtype=np.float64),
    }


def _run_equilibration(
    edge_dir: Path, seed: int
) -> tuple[rustfep.Engine, dict[str, object]]:
    """Runs eq1..eqN in memory with all output files off; returns (engine, state)."""
    stages = _eq_stages(edge_dir)
    if not stages:
        raise FileNotFoundError(f"No eq*.inp files found in {edge_dir}")

    print(f"\n=== Equilibration ({len(stages)} stages in {edge_dir}, seed={seed}) ===")
    engine: rustfep.Engine | None = None
    total_wall = 0.0
    for idx, stage_path in enumerate(stages):
        text = _read_inp(stage_path, seed)
        t0 = time.perf_counter()
        if idx == 0:
            engine = rustfep.Engine(text, workdir=edge_dir)
        else:
            assert engine is not None
            engine = _switch_stage(engine, text, edge_dir)
        engine.update_config(
            trajectory=0,
            energy_file="",
            trajectory_file="",
            final_file="",
        )
        res = engine.run()
        elapsed = time.perf_counter() - t0
        total_wall += elapsed
        parsed = _parse_log(res.log, engine.stepsize, 0.0)
        print(
            f"  {stage_path.name}: steps={res.n_steps}, dt={engine.stepsize:g} fs, "
            f"final_Tfree={res.final_tfree:.2f} K, hot={parsed['hot_total']}, "
            f"wall={elapsed:.2f} s",
            flush=True,
        )
        if not np.isfinite(res.final_tfree) or not np.isfinite(res.final_upot):
            raise RuntimeError(f"Non-finite state after {stage_path.name}")

    assert engine is not None
    print(f"Equilibration complete in {total_wall:.2f} s", flush=True)
    return engine, engine.get_state()


def _run_production(
    label: str,
    engine: rustfep.Engine,
    base_state: dict[str, object] | None,
    md_text: str,
    workdir: Path,
    *,
    hmr: bool,
    hmr_target_mass: float,
    stepsize_fs: float,
    duration_ps: float,
    equil_ps: float,
    sample_ps: float,
    target_temp: float | None,
    temp_tol: float,
    max_hot_warnings: int,
) -> tuple[bool, dict[str, object]]:
    n_steps = max(1, int(round(duration_ps * 1000.0 / stepsize_fs)))
    sample_steps = max(1, int(round(sample_ps * 1000.0 / stepsize_fs)))
    output_steps = max(1, int(round(1.0 * 1000.0 / stepsize_fs)))

    print(f"\n=== {label} ===")
    print(
        f"hmr={'on' if hmr else 'off'} target_mass={hmr_target_mass:.3f} amu "
        f"stepsize={stepsize_fs} fs steps={n_steps} ({n_steps * stepsize_fs / 1000.0:.2f} ps)"
    )

    t0 = time.perf_counter()
    try:
        if base_state is not None:
            engine.set_state(base_state)
        engine = _switch_stage(engine, md_text, workdir)
        if target_temp is None:
            t_raw = engine.get_setting("MD", "temperature")
            if t_raw is None:
                raise ValueError("[MD] temperature not found in input")
            target_k = float(t_raw)
        else:
            target_k = float(target_temp)

        _configure_md_run(
            engine,
            hmr=hmr,
            hmr_target_mass=hmr_target_mass,
            stepsize_fs=stepsize_fs,
            n_steps=n_steps,
            sample_steps=sample_steps,
            output_steps=output_steps,
        )
        print(
            f"  constraints: algorithm={engine.get_setting('MD', 'constraint_algorithm')!r}, "
            f"constrain_hydrogens={engine.get_setting('MD', 'constrain_hydrogens')!r}, "
            f"shake_hydrogens={engine.get_setting('MD', 'shake_hydrogens')!r}, "
            f"non_bond={engine.get_setting('intervals', 'non_bond')!r}",
            flush=True,
        )
        res = engine.run()
    except Exception as exc:
        elapsed = time.perf_counter() - t0
        print(f"FAIL [{label}]: crashed after {elapsed:.2f} s: {exc}", flush=True)
        return False, {"label": label, "crashed": True, "error": str(exc)}

    elapsed = time.perf_counter() - t0
    ns_per_day = (n_steps * stepsize_fs * 1e-6) / (elapsed / 86400.0) if elapsed > 0 else 0.0
    parsed = _parse_log(res.log, stepsize_fs, equil_ps)

    for hline in parsed["hmr_lines"]:
        print(f"  log: {hline}")

    if res.n_frames > 0:
        times = res.time_ps
        tfree = res.tfree
        temp = res.temperature
        tfree_sol = res.tfree_solute
        tfree_slv = res.tfree_solvent
    else:
        times = parsed["step_times"]
        tfree = parsed["log_tfree"]
        temp = parsed["log_temp"]
        tfree_sol = None
        tfree_slv = None

    mask = times >= equil_ps
    if not np.any(mask):
        mask = np.ones_like(times, dtype=bool)
        print(f"  note: run shorter than equil_ps={equil_ps}; checking all {len(times)} samples")

    tfree_eq = tfree[mask]
    temp_eq = temp[mask]
    lo, hi = target_k - temp_tol, target_k + temp_tol

    failures: list[str] = []
    if hmr and not any(line.startswith("HMR enabled!") for line in parsed["hmr_lines"]):
        failures.append("expected 'HMR enabled!' line in log")
    if not hmr and parsed["hmr_lines"]:
        failures.append(f"unexpected HMR log lines with hmr=off: {parsed['hmr_lines']}")
    if len(tfree_eq) == 0:
        failures.append("no temperature samples recorded")
    elif not (np.all(np.isfinite(tfree_eq)) and np.all(np.isfinite(temp_eq))):
        failures.append("non-finite temperature encountered")
    else:
        tmin, tmax = float(np.min(tfree_eq)), float(np.max(tfree_eq))
        if tmin < lo or tmax > hi:
            failures.append(
                f"Tfree after {equil_ps:.1f} ps left [{lo:.1f}, {hi:.1f}] K: "
                f"min={tmin:.2f} K, max={tmax:.2f} K"
            )
    if parsed["hot_after_equil"] > max_hot_warnings:
        failures.append(
            f"hot-atom warnings after {equil_ps:.1f} ps = {parsed['hot_after_equil']} "
            f"> limit {max_hot_warnings}"
        )

    print(f"  wall={elapsed:.2f} s ({ns_per_day:.2f} ns/day), threads={rustfep.threads()}")
    if len(tfree_eq) > 0 and np.all(np.isfinite(tfree_eq)):
        print(
            f"  Tfree (>={equil_ps:.1f} ps, n={len(tfree_eq)}): "
            f"mean={np.mean(tfree_eq):.2f} K, std={np.std(tfree_eq):.2f} K, "
            f"min={np.min(tfree_eq):.2f} K, max={np.max(tfree_eq):.2f} K "
            f"(target {target_k:.1f} +/- {temp_tol:.1f} K)"
        )
        print(
            f"  Temp  (>={equil_ps:.1f} ps): "
            f"mean={np.mean(temp_eq):.2f} K, std={np.std(temp_eq):.2f} K, "
            f"min={np.min(temp_eq):.2f} K, max={np.max(temp_eq):.2f} K"
        )
        if tfree_sol is not None and tfree_slv is not None:
            print(
                f"  Tfree_solute={np.mean(tfree_sol[mask]):.2f} +/- {np.std(tfree_sol[mask]):.2f} K, "
                f"Tfree_solvent={np.mean(tfree_slv[mask]):.2f} +/- {np.std(tfree_slv[mask]):.2f} K"
            )
    print(
        f"  hot-atom warnings: total={parsed['hot_total']}, "
        f"after {equil_ps:.1f} ps={parsed['hot_after_equil']} (limit {max_hot_warnings})"
    )

    ok = not failures
    if ok:
        print(f"PASS [{label}]", flush=True)
    else:
        for msg in failures:
            print(f"FAIL [{label}]: {msg}", flush=True)
    return ok, {
        "label": label,
        "crashed": False,
        "wall_s": elapsed,
        "ns_per_day": ns_per_day,
        "hot_total": parsed["hot_total"],
        "hot_after_equil": parsed["hot_after_equil"],
        "tfree_mean": float(np.mean(tfree_eq)) if len(tfree_eq) else float("nan"),
        "tfree_min": float(np.min(tfree_eq)) if len(tfree_eq) else float("nan"),
        "tfree_max": float(np.max(tfree_eq)) if len(tfree_eq) else float("nan"),
        "ok": ok,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "target",
        type=Path,
        nargs="?",
        default=None,
        help="Edge dir (e.g. $QGPU_T14_CASES/2.protein/FEP_1d_1c), T14 root dir, or .inp file "
        "(default: $QGPU_T14_CASES)",
    )
    parser.add_argument("--seed", type=int, default=2924, help="Integer replacing SEED_VAR (default 2924)")
    parser.add_argument("--md-inp", type=str, default="md_0500_0500.inp", help="Production .inp name in edge dir")
    parser.add_argument("--duration-ps", type=float, default=100.0, help="Production length in ps (default 100)")
    parser.add_argument("--equil-ps", type=float, default=5.0, help="Discard initial ps for T bound (default 5)")
    parser.add_argument("--hmr-stepsize", type=float, default=4.0, help="HMR stepsize in fs (default 4.0)")
    parser.add_argument("--ctrl-stepsize", type=float, default=2.0, help="Control stepsize in fs (default 2.0)")
    parser.add_argument("--hmr-target-mass", type=float, default=3.024, help="HMR target H mass in amu (default 3.024)")
    parser.add_argument("--sample-ps", type=float, default=0.2, help="Energy sampling interval in ps (default 0.2)")
    parser.add_argument("--target-temp", type=float, default=None, help="Target T in K (default: from [MD])")
    parser.add_argument("--temp-tol", type=float, default=30.0, help="Allowed |T - target| in K (default 30)")
    parser.add_argument(
        "--max-hot-warnings",
        type=int,
        default=20,
        help="Max hot-atom warnings allowed after --equil-ps (default 20)",
    )
    args = parser.parse_args(argv)

    try:
        kind, path = _resolve_target(args.target)
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    t_start = time.perf_counter()
    if kind == "edge":
        md_path = path / args.md_inp
        if not md_path.is_file():
            print(f"error: production input not found: {md_path}", file=sys.stderr)
            return 2
        try:
            engine, eq_state = _run_equilibration(path, args.seed)
        except Exception as exc:
            print(f"FAIL [equilibration]: {exc}", flush=True)
            return 1
        md_text = _read_inp(md_path, args.seed)
        workdir = path
    else:
        md_text = _read_inp(path, args.seed)
        workdir = path.parent
        engine = rustfep.Engine(md_text, workdir=workdir)
        eq_state = engine.get_state()

    hmr_ok, hmr_info = _run_production(
        f"HMR {args.hmr_stepsize:g} fs",
        engine,
        eq_state,
        md_text,
        workdir,
        hmr=True,
        hmr_target_mass=args.hmr_target_mass,
        stepsize_fs=args.hmr_stepsize,
        duration_ps=args.duration_ps,
        equil_ps=args.equil_ps,
        sample_ps=args.sample_ps,
        target_temp=args.target_temp,
        temp_tol=args.temp_tol,
        max_hot_warnings=args.max_hot_warnings,
    )
    ctrl_ok, ctrl_info = _run_production(
        f"Control {args.ctrl_stepsize:g} fs (no HMR)",
        engine,
        eq_state,
        md_text,
        workdir,
        hmr=False,
        hmr_target_mass=args.hmr_target_mass,
        stepsize_fs=args.ctrl_stepsize,
        duration_ps=args.duration_ps,
        equil_ps=args.equil_ps,
        sample_ps=args.sample_ps,
        target_temp=args.target_temp,
        temp_tol=args.temp_tol,
        max_hot_warnings=args.max_hot_warnings,
    )

    total_s = time.perf_counter() - t_start
    print(f"\n=== Summary (total wall {total_s:.2f} s) ===")
    for info in (hmr_info, ctrl_info):
        if info.get("crashed"):
            print(f"  {info['label']}: CRASHED ({info['error']})")
        else:
            status = "PASS" if info["ok"] else "FAIL"
            print(
                f"  {info['label']}: {status} | "
                f"Tfree={info['tfree_mean']:.2f} K [{info['tfree_min']:.2f}, {info['tfree_max']:.2f}] | "
                f"hot_after_equil={info['hot_after_equil']} (total {info['hot_total']}) | "
                f"{info['ns_per_day']:.2f} ns/day"
            )

    return 0 if (hmr_ok and ctrl_ok) else 1


if __name__ == "__main__":
    raise SystemExit(main())
