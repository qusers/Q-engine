"""I3 of docs/qgpu-features.md: run QGPU's unmodified `fep.run_hrex` on T15 water leg using rustFEP.

Usage:
    python scripts/qgpu/run_qgpu_hrex_t15.py [edge_or_t15_root] [options]

Accepts either:
- a rendered T15 water-leg edge directory (containing `md_0500_0500.inp`,
  `dualtop.top`, `FEP1.fep` with `softcore_method gapsys`), e.g.
  `$QGPU_T15_CASES/1.water/FEP_6e_1b`, or
- the top-level `$QGPU_T15_CASES` directory (picks `1.water/<--edge>`, default `FEP_6e_1b`).

Activates rustFEP's one-line QGPU compatibility switch:
    import rustfep.qgpu_compat; rustfep.qgpu_compat.install()

Then runs QGPU's unmodified `fep.run_hrex` (vendored verbatim at commit
`cd32f09f44a5c4b46cf3ad323c1325e2adc4f685` under `scripts/qgpu/qgpu_fep/fep/`)
with QGPU's REST2 end-branch layout (`--windows 16 --rest 0.8 0.64` -> 20 windows
total, `--settle-cycles 20 --cycles 100 --block 500`). Use a fresh `--out`
folder to retain the archive for independent analysis.

Parses `rep_<replicate>/production.npz` and applies criterion I3:
- swap acceptance > 0.1 for every neighbouring pair, and
- BAR dG within 3 combined SE of the T15 equilibrium water-leg reference
  (13.48 +/- 0.24 kcal/mol for `6e_1b`, hard-coded in `scripts/qgpu/hrex_t15.py`).
"""

import argparse
import math
import os
from pathlib import Path
import sys
import tempfile
import time

import numpy as np

_HERE = Path(__file__).resolve().parent
_VENDORED_FEP_ROOT = _HERE / "qgpu_fep"
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))


def _stage_inputs(edge_dir: Path, stage_dir: Path) -> Path:
    """Stage `dualtop.top`, `FEP1.fep` and `md_0500_0500.inp` as `fep.parser.read_inputs` expects."""
    stage_dir.mkdir(parents=True)
    for name in ("dualtop.top", "FEP1.fep"):
        src = edge_dir / name
        if not src.is_file():
            raise FileNotFoundError(f"missing {name} in {edge_dir}")
        dst = stage_dir / name
        dst.symlink_to(src.resolve())
    tpl_src = edge_dir / "md_0500_0500.inp"
    if not tpl_src.is_file():
        raise FileNotFoundError(f"missing md_0500_0500.inp in {edge_dir}")
    # Replace any unrendered SEED_VAR placeholder; fep.run_hrex overrides seed per replicate anyway.
    tpl_text = tpl_src.read_text().replace("SEED_VAR", "2924")
    (stage_dir / "md_0500_0500.inp").write_text(tpl_text)
    return stage_dir


def _run_unmodified_fep(argv: list[str]) -> None:
    """Invoke unmodified `fep.run_hrex.main(argv)` while preserving our process stdout fd."""
    import rustfep.qgpu_compat

    rustfep.qgpu_compat.install()
    if str(_VENDORED_FEP_ROOT) not in sys.path:
        sys.path.insert(0, str(_VENDORED_FEP_ROOT))
    import fep.run_hrex

    # fep.run_hrex.run_one_replicate redirects fd 1 to engine.log; save/restore it.
    sys.stdout.flush()
    saved_stdout_fd = os.dup(1)
    try:
        fep.run_hrex.main(argv)
    finally:
        sys.stdout.flush()
        os.dup2(saved_stdout_fd, 1)
        os.close(saved_stdout_fd)


def _verify_result(result, windows, rest, cycles, block, chain_with_rest):
    """Reject partial checkpoints and invalid acceptance data before scoring."""
    n = windows + 2 * len(rest)
    physical = result.windows[len(rest):len(rest) + windows]
    lambdas = [w.lam for w in physical]
    if (len(result.windows) != n or len(physical) != windows
            or lambdas[0] != 0.0 or lambdas[-1] != 1.0 or not np.all(np.diff(lambdas) > 0)):
        raise ValueError("invalid physical lambda schedule")
    chain, _ = chain_with_rest(lambdas, [None] * windows, rest)
    if result.windows != chain:
        raise ValueError("the saved REST2 branches differ from chain_with_rest")
    # fep.run_hrex uses replica_exchange's default energy interval of 10.
    for work in (result.work_up, result.work_down):
        if work.shape != (n - 1, cycles * (block // 10)) or not np.isfinite(work).all():
            raise ValueError("incomplete or nonfinite production work")
    replicas = result.replica
    if (replicas.shape != (cycles + 1, n)
            or not np.all(np.sort(replicas, axis=1) == np.arange(n))):
        raise ValueError("invalid production replica history")
    # Every even cycle attempts even-indexed pairs; odd cycles attempt odd pairs.
    pair = np.arange(n - 1)
    attempts = (cycles + 1 - pair % 2) // 2
    if not np.array_equal(result.tried, attempts):
        raise ValueError("incomplete swap attempts")
    accepted = np.zeros(n - 1, dtype=int)
    for parity in (0, 1):
        left = pair[parity::2]
        before = replicas[:-1][parity::2]
        after = replicas[1:][parity::2]
        swapped = before[:, left + 1] == after[:, left]
        expected = before.copy()
        rows, which = np.nonzero(swapped)
        cols = left[which]
        expected[rows, cols] = before[rows, cols + 1]
        expected[rows, cols + 1] = before[rows, cols]
        if not np.array_equal(after, expected):
            raise ValueError("invalid production replica transitions")
        accepted[left] = swapped.sum(axis=0)
    if not np.array_equal(result.accepted, accepted) or not np.isfinite(result.acceptance).all():
        raise ValueError("invalid production acceptance counts")


def _block_se(result, temperature: float, n_blocks: int = 5) -> tuple[float, list[float]]:
    from fep.replicate_exchange import free_energy

    dgs = [
        free_energy(result, temperature, b / n_blocks, (b + 1) / n_blocks)
        for b in range(n_blocks)
    ]
    se = float(np.std(dgs, ddof=1) / math.sqrt(len(dgs)))
    return se, dgs


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="I3 (G7): run QGPU's unmodified fep.run_hrex on T15 water leg via rustfep.qgpu_compat."
    )
    ap.add_argument(
        "input_dir",
        nargs="?",
        default=os.environ.get("QGPU_T15_CASES"),
        help="T15 edge directory (e.g. $QGPU_T15_CASES/1.water/FEP_6e_1b) or $QGPU_T15_CASES root",
    )
    ap.add_argument("--edge", default="FEP_6e_1b", help="Edge name when given $QGPU_T15_CASES root")
    ap.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output folder for fep.run_hrex (default: temporary directory cleaned on exit)",
    )
    ap.add_argument("--windows", type=int, default=16, help="Number of lambda windows (default: 16)")
    ap.add_argument(
        "--rest",
        type=float,
        nargs="+",
        default=[0.8, 0.64],
        help="REST2 end-branch scales (default: 0.8 0.64)",
    )
    ap.add_argument("--no-rest", action="store_true", help="Disable REST2 end branches")
    ap.add_argument("--settle-cycles", type=int, default=20, help="Settling cycles (default: 20)")
    ap.add_argument("--cycles", type=int, default=100, help="Production cycles (default: 100)")
    ap.add_argument("--block", type=int, default=500, help="MD steps per cycle (default: 500)")
    ap.add_argument("--replicate", type=int, default=1, help="Replicate number 1..10 (default: 1)")
    ap.add_argument("--device", type=int, default=0, help="Passed to fep.run_hrex (ignored on CPU)")
    ap.add_argument(
        "--precision",
        default="spfp",
        choices=("spfp", "double"),
        help="Passed to fep.run_hrex (default: spfp, ignored by qgpu_compat; rustFEP runs f64)",
    )
    ap.add_argument("--threads", type=int, default=None, help="CPU threads (sets RUSTFEP_THREADS)")
    ap.add_argument("--fast", action="store_true", help="Force fast mode on (RUSTFEP_FAST=1)")
    ap.add_argument("--exact", action="store_true", help="Force exact mode (RUSTFEP_FAST=0)")
    args = ap.parse_args(argv)

    if not args.input_dir:
        ap.error("input_dir is required (or set $QGPU_T15_CASES)")
    if args.cycles < 5 or args.settle_cycles < 1 or args.block < 10 or args.block % 10:
        ap.error("need >=5 cycles, >=1 settling cycle and a positive block divisible by 10")
    if args.threads is not None and args.threads < 1:
        ap.error("--threads must be positive")
    if args.fast and args.exact:
        ap.error("--fast and --exact are mutually exclusive")
    if args.threads is not None:
        os.environ["RUSTFEP_THREADS"] = str(args.threads)
    if args.exact:
        os.environ["RUSTFEP_FAST"] = "0"
    elif args.fast:
        os.environ["RUSTFEP_FAST"] = "1"

    # The native module can initialize thread and mode settings at import.
    import hrex_t14
    from hrex_t15 import T15_WATER_REFERENCE

    edge_dir = hrex_t14.resolve_edge_dir(Path(args.input_dir), args.edge)
    edge = hrex_t14.edge_key(edge_dir)
    if edge not in T15_WATER_REFERENCE:
        raise SystemExit(
            f"no T15 equilibrium reference for edge {edge!r}; known: {sorted(T15_WATER_REFERENCE)}"
        )
    ref_dg, ref_se = T15_WATER_REFERENCE[edge]
    rest_scales = () if args.no_rest else tuple(args.rest)
    standard = (args.windows, rest_scales, args.settle_cycles, args.cycles, args.block,
                args.replicate) == (16, (0.8, 0.64), 20, 100, 500, 1)
    label = "I3" if standard else "DIAGNOSTIC"

    print(
        f"I3 QGPU fep.run_hrex on rustFEP: edge={edge} input={edge_dir} "
        f"windows={args.windows} rest={rest_scales} settle={args.settle_cycles} "
        f"cycles={args.cycles} block={args.block} replicate={args.replicate} "
        f"precision={args.precision} threads={os.environ.get('RUSTFEP_THREADS', 'default')}",
        flush=True,
    )

    tmp_ctx = tempfile.TemporaryDirectory(prefix="qgpu_hrex_t15_") if args.out is None else None
    try:
        work_root = Path(tmp_ctx.name) if tmp_ctx is not None else args.out.expanduser().resolve()
        stage_dir = _stage_inputs(edge_dir, work_root / "input")
        out_dir = work_root / "out"
        out_dir.mkdir(parents=True)

        fep_argv = [
            str(stage_dir),
            "--windows", str(args.windows),
            "--replicate", str(args.replicate),
            "--out", str(out_dir),
            "--settle-cycles", str(args.settle_cycles),
            "--cycles", str(args.cycles),
            "--block", str(args.block),
            "--device", str(args.device),
            "--precision", args.precision,
            "--keep-states", "never",
        ]
        if rest_scales:
            fep_argv.extend(["--rest", ",".join(str(s) for s in rest_scales)])

        t0 = time.monotonic()
        _run_unmodified_fep(fep_argv)
        elapsed_s = time.monotonic() - t0

        rep_dir = out_dir / f"rep_{args.replicate}"
        result_txt = (rep_dir / "result.txt").read_text()
        print("\n=== fep.run_hrex result.txt ===", flush=True)
        print(result_txt, end="", flush=True)

        from fep.replicate_exchange import free_energy, load_result
        import fep.run_hrex

        template_cfg = fep.run_hrex.read_config(
            stage_dir / "md_0500_0500.inp", seed=fep.run_hrex.SEEDS[args.replicate - 1]
        )
        temp = float(template_cfg.temperature)
        res = load_result(rep_dir / "production.npz")
        _verify_result(res, args.windows, rest_scales, args.cycles, args.block,
                       fep.run_hrex.chain_with_rest)
        dg = free_energy(res, temp)
        se, block_dgs = _block_se(res, temp, n_blocks=5)
        combined_se = math.hypot(se, ref_se)
        z = (dg - ref_dg) / combined_se if combined_se > 0.0 else float("inf")
        min_acc = float(res.acceptance.min())
        mean_acc = float(res.acceptance.mean())
        total_rt = int(res.round_trips.sum())

        print("\n=== I3 verification summary ===", flush=True)
        print(f"elapsed            {elapsed_s / 60:.1f} min ({elapsed_s:.0f} s)", flush=True)
        print(f"total windows      {len(res.windows)} (lambda={args.windows}, rest={rest_scales})", flush=True)
        print(f"round trips        {total_rt}", flush=True)
        print(f"acceptance         mean={mean_acc:.3f}, min={min_acc:.3f} (gate: > 0.100)", flush=True)
        print(
            f"5-block dGs        {' '.join(f'{x:.3f}' for x in block_dgs)} kcal/mol",
            flush=True,
        )
        print(f"BAR dG +/- SE      {dg:.4f} +/- {se:.4f} kcal/mol", flush=True)
        print(f"T15 reference      {ref_dg:.4f} +/- {ref_se:.4f} kcal/mol (6e_1b water, n=5)", flush=True)
        print(f"combined SE / z    {combined_se:.4f} kcal/mol, z = {z:+.2f} (gate: |z| <= 3.0)", flush=True)

        if not np.isfinite([dg, se, *block_dgs, combined_se, z]).all():
            raise ValueError("nonfinite free energy or uncertainty")
        ok_acc = min_acc > 0.1
        ok_dg = abs(z) <= 3.0
        if ok_acc and ok_dg:
            print(f"{label} RESULT: PASS", flush=True)
            return 0
        reasons = []
        if not ok_acc:
            reasons.append(f"min acceptance {min_acc:.3f} <= 0.1")
        if not ok_dg:
            reasons.append(f"|z| = {abs(z):.2f} > 3.0")
        print(f"{label} RESULT: FAIL ({'; '.join(reasons)})", flush=True)
        return 1
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


if __name__ == "__main__":
    sys.exit(main())
