"""Criterion H3 of docs/qgpu-features.md: HMR stability at 4 fs vs 2 fs control.

Runs a QligFEP-prepared input (.inp/.top/.fep, plus restart if named in [files])
twice with the in-memory `rustfep.Engine` (all output files disabled):
  1. HMR run:     hmr=on,  stepsize=4.0 fs, SHAKE/constraints on hydrogen bonds.
  2. Control run: hmr=off, stepsize=2.0 fs, SHAKE/constraints on hydrogen bonds.

Records temperature statistics (Tfree, Temp, solute/solvent Tfree), HMR log
echo lines and hot-atom warning counts (total and after equilibration). Exits
non-zero if either run crashes, produces non-finite temperatures, exceeds the
hot-atom warning threshold, or leaves [target - 30 K, target + 30 K] after the
first 5 ps.

Usage (on Habrok via scripts/hpc/qgpu_check_job.sh):
    sbatch scripts/hpc/qgpu_check_job.sh <commit> py \\
        scripts/qgpu/hmr_stability.py /abs/path/to/run.inp [--duration-ps 100]
"""

from __future__ import annotations

import argparse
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


def _uses_dev_constrain_keys(engine: rustfep.Engine) -> bool:
    return any(
        engine.get_setting("MD", key) is not None
        for key in ("constrain_solvent", "constrain_solute", "constrain_hydrogens")
    )


def _configure_run(
    engine: rustfep.Engine,
    *,
    hmr: bool,
    hmr_target_mass: float,
    stepsize_fs: float,
    n_steps: int,
    sample_steps: int,
    output_steps: int,
) -> None:
    """Applies H3 settings in memory and turns all output files off."""
    # Ensure hydrogen and solvent constraints are on without mixing Q main's
    # shake_* keys and Q dev's constrain_* keys (which input::parse rejects).
    if _uses_dev_constrain_keys(engine):
        text = engine.input_text
        text = _inp.set_key(text, "MD", "constrain_solvent", "on")
        text = _inp.set_key(text, "MD", "constrain_hydrogens", "on")
        engine.set_input(text)
    else:
        engine.update_config(shake_solvent=True, shake_hydrogens=True)

    # tau_t must be >= stepsize.
    bc_raw = engine.get_setting("MD", "bath_coupling")
    extra: dict[str, object] = {}
    if bc_raw is not None:
        try:
            if float(bc_raw) < stepsize_fs:
                extra["bath_coupling"] = stepsize_fs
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
        # Nonlinear soft-core inputs without [foreign_lambdas] reject energy > 0;
        # fall back to energy=0 and read per-step temperatures from result.log.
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


def _run_one(
    label: str,
    inp_path: Path,
    workdir: Path | None,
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
        f"input={inp_path} hmr={'on' if hmr else 'off'} "
        f"target_mass={hmr_target_mass:.3f} amu stepsize={stepsize_fs} fs "
        f"steps={n_steps} ({n_steps * stepsize_fs / 1000.0:.2f} ps)"
    )

    t0 = time.perf_counter()
    try:
        engine = rustfep.Engine(inp_path, workdir=workdir)
        if target_temp is None:
            t_raw = engine.get_setting("MD", "temperature")
            if t_raw is None:
                raise ValueError("[MD] temperature not found in input")
            target_k = float(t_raw)
        else:
            target_k = float(target_temp)

        _configure_run(
            engine,
            hmr=hmr,
            hmr_target_mass=hmr_target_mass,
            stepsize_fs=stepsize_fs,
            n_steps=n_steps,
            sample_steps=sample_steps,
            output_steps=output_steps,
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
    parser.add_argument("input_file", type=Path, help="Absolute path to a Q/QligFEP .inp file")
    parser.add_argument("--workdir", type=Path, default=None, help="Override Engine workdir")
    parser.add_argument("--duration-ps", type=float, default=100.0, help="Run length in ps (default 100)")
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

    inp_path = args.input_file.expanduser().resolve()
    if not inp_path.is_file():
        print(f"error: input file not found: {inp_path}", file=sys.stderr)
        return 2

    hmr_ok, hmr_info = _run_one(
        f"HMR {args.hmr_stepsize:g} fs",
        inp_path,
        args.workdir,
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
    ctrl_ok, ctrl_info = _run_one(
        f"Control {args.ctrl_stepsize:g} fs (no HMR)",
        inp_path,
        args.workdir,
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

    print("\n=== Summary ===")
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
