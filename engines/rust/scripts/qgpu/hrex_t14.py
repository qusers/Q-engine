"""R4 of docs/qgpu-features.md: 12-window HREX+REST2 on a T14 water leg.

Usage:
    python scripts/qgpu/hrex_t14.py <inputfiles_or_t14_root> <out.tsv> [options]

Accepts either:
- a rendered T14 water-leg edge directory (containing eq1.inp..eq5.inp,
  md_0500_0500.inp, dualtop.top, FEP1.fep), e.g. $QGPU_T14_CASES/1.water/FEP_6a_6e, or
- the top-level $QGPU_T14_CASES directory (picks 1.water/<--edge>, default FEP_6a_6e).

Equilibrates in memory through eq1.inp..eq5.inp (replacing literal SEED_VAR with an
integer seed), runs prepare() and 12-window HREX with REST2 scaling built from
md_0500_0500.inp by changing lambdas (by default subsampled from the equilibrium
campaign schedule in manifest.json; see --schedule), writes ONE summary TSV to
<out.tsv>, prints chosen windows, acceptance per pair, and BAR dG +/- SE, and exits
non-zero if any pair acceptance <= 0.1 or |z| > 3 against the fep_two_pr rustFEP
equilibrium water-leg reference.
"""

import argparse
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np

import rustfep
from rustfep import _inp, hrex

# rustFEP equilibrium water-leg reference values (PR B, docs/fep-two-pr.md):
# edge -> (mean_kcal, se_kcal), n = 5 replicates.
FEP_TWO_PR_WATER = {
    "6a_6e": (-1.11, 0.26),
    "6a_6b": (0.58, 0.23),
    "3a_5": (10.96, 0.28),
    "3a_3b": (13.68, 0.26),
    "1d_1b": (9.27, 0.13),
    "1d_1c": (3.47, 0.20),
    "6e_1b": (13.28, 0.21),
    "6e_7a": (6.14, 0.30),
    "6b_1b": (11.18, 0.19),
    "6b_7a": (3.78, 0.29),
    "1b_1a": (-6.85, 0.16),
    "1a_1c": (1.49, 0.14),
    "1a_3b": (9.88, 0.06),
    "1a_5": (6.14, 0.09),
}


def resolve_edge_dir(input_path: Path, edge_name: str) -> Path:
    if (input_path / "md_0500_0500.inp").is_file():
        return input_path
    water = input_path / "1.water"
    if water.is_dir():
        cand = water / (edge_name if edge_name.startswith("FEP_") else f"FEP_{edge_name}")
        if (cand / "md_0500_0500.inp").is_file():
            return cand
        edges = sorted(p for p in water.iterdir() if (p / "md_0500_0500.inp").is_file())
        if edges:
            return edges[0]
    raise FileNotFoundError(
        f"cannot locate T14 edge directory with md_0500_0500.inp under {input_path}"
    )


def edge_key(edge_dir: Path) -> str:
    name = edge_dir.name
    return name[4:] if name.startswith("FEP_") else name


def find_manifest(input_path: Path, edge_dir: Path) -> Path:
    """Locate manifest.json relative to the given input path, edge dir, or $QGPU_T14_CASES."""
    candidates = [
        input_path / "manifest.json",
        edge_dir / "manifest.json",
        edge_dir.parent / "manifest.json",
        edge_dir.parent.parent / "manifest.json",
    ]
    env_cases = os.environ.get("QGPU_T14_CASES")
    if env_cases:
        candidates.append(Path(env_cases) / "manifest.json")
    seen = set()
    searched = []
    for cand in candidates:
        resolved = cand.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        searched.append(str(cand))
        if cand.is_file():
            return cand
    raise FileNotFoundError(f"cannot locate manifest.json; searched: {', '.join(searched)}")


def campaign_windows(manifest_path: Path, n: int) -> list[tuple[float, float]]:
    """Build `n` windows by subsampling the equilibrium campaign `order` in manifest.json."""
    data = json.loads(manifest_path.read_text())
    order = data.get("order")
    if not isinstance(order, list) or not order:
        raise ValueError(f"manifest {manifest_path} missing non-empty 'order' list")
    md_names = [name for name in order if isinstance(name, str) and name.startswith("md_")]
    names = md_names if md_names else order
    pairs = hrex.window_pairs(names)
    return hrex.select_windows(pairs, n)


def _load_inp(path: Path, seed_int: int) -> str:
    return path.read_text().replace("SEED_VAR", str(seed_int))


def _apply_inp_in_memory(eng, text: str, workdir: Path):
    """Switch `eng` to `text` without touching disk, preserving its in-memory state."""
    if eng is None:
        cleaned = _inp.set_key(text, "files", "restart", None)
        eng = rustfep.Engine(cleaned, workdir=workdir)
        eng.update_config(energy_file="", trajectory_file="", final_file="")
        return eng
    try:
        eng.set_input(text)
    except ValueError:
        prev = eng.get_state()
        cleaned = _inp.set_key(text, "files", "restart", None)
        eng = rustfep.Engine(cleaned, workdir=workdir)
        eng.set_state(prev)
    eng.update_config(energy_file="", trajectory_file="", final_file="")
    return eng


def equilibrate(edge_dir: Path, seed_int: int):
    """Run eq1.inp..eq5.inp in memory, then load md_0500_0500.inp on the final state."""
    eng = None
    for idx in range(1, 6):
        eq_path = edge_dir / f"eq{idx}.inp"
        if not eq_path.is_file():
            raise FileNotFoundError(f"missing equilibration input {eq_path}")
        text = _load_inp(eq_path, seed_int)
        eng = _apply_inp_in_memory(eng, text, edge_dir)
        t0 = time.monotonic()
        res = eng.run()
        dt = time.monotonic() - t0
        print(
            f"eq{idx}: {res.n_steps} steps in {dt:.1f}s "
            f"(Tfree={res.final_tfree:.1f} K, Upot={res.final_upot:.1f} kcal/mol)",
            flush=True,
        )
    md_text = _load_inp(edge_dir / "md_0500_0500.inp", seed_int)
    eng = _apply_inp_in_memory(eng, md_text, edge_dir)
    eng.update_config(seed=None, initial_temperature=None)
    return eng


def main(argv=None):
    ap = argparse.ArgumentParser(description="R4: 12-window HREX+REST2 on a T14 water leg.")
    ap.add_argument(
        "input_dir",
        nargs="?",
        default=os.environ.get("QGPU_T14_CASES"),
        help="T14 edge directory or $QGPU_T14_CASES root",
    )
    ap.add_argument(
        "out_tsv",
        nargs="?",
        default="hrex_t14.tsv",
        help="Output summary TSV path (default: hrex_t14.tsv)",
    )
    ap.add_argument("--edge", default="FEP_6a_6e", help="Edge name when given $QGPU_T14_CASES root")
    ap.add_argument(
        "--schedule",
        choices=("campaign", "even"),
        default="campaign",
        help="Lambda schedule: subsample manifest.json campaign order or even spacing (default: campaign)",
    )
    ap.add_argument("--windows", type=int, default=12, help="Number of lambda windows (default: 12)")
    ap.add_argument("--prepare-steps", type=int, default=2000, help="Steps per window in prepare()")
    ap.add_argument("--cycles", type=int, default=80, help="HREX cycles (default: 80)")
    ap.add_argument("--block", type=int, default=500, help="MD steps per cycle per window (default: 500)")
    ap.add_argument("--energy", type=int, default=10, help="Energy/work sampling interval (default: 10)")
    ap.add_argument("--rest-min", type=float, default=0.6, help="Midpoint REST2 scale (default: 0.6)")
    ap.add_argument("--skip-cycles", type=int, default=16, help="Initial cycles discarded for BAR (default: 16)")
    ap.add_argument("--seed", type=int, default=12345, help="Integer seed for equilibration and swaps")
    ap.add_argument("--threads", type=int, default=None, help="CPU threads (default: env RUSTFEP_THREADS)")
    ap.add_argument("--fast", action="store_true", help="Force fast mode on")
    args = ap.parse_args(argv)

    if not args.input_dir:
        ap.error("input_dir is required (or set $QGPU_T14_CASES)")
    if args.threads is not None:
        rustfep.set_threads(args.threads)
    if args.fast:
        rustfep.set_fast(True)

    input_path = Path(args.input_dir)
    edge_dir = resolve_edge_dir(input_path, args.edge)
    key = edge_key(edge_dir)
    if args.schedule == "campaign":
        manifest_path = find_manifest(input_path, edge_dir)
        wins = campaign_windows(manifest_path, args.windows)
    else:
        manifest_path = None
        wins = hrex.even_windows(args.windows)
    scales = hrex.rest_ladder(args.windows, args.rest_min)

    print(
        f"R4 T14 water HREX: edge={key} dir={edge_dir} "
        f"threads={rustfep.threads()} fast={rustfep.fast()}",
        flush=True,
    )
    print(
        f"schedule: mode={args.schedule} windows={args.windows} prepare={args.prepare_steps} "
        f"cycles={args.cycles} block={args.block} energy={args.energy} "
        f"rest_min={args.rest_min} skip_cycles={args.skip_cycles} seed={args.seed}",
        flush=True,
    )
    if manifest_path is not None:
        print(f"Campaign manifest: {manifest_path}", flush=True)
    print(
        "Windows (lambda1, lambda2): "
        + " ".join(f"({l1:.4f},{l2:.4f})" for l1, l2 in wins),
        flush=True,
    )
    print(f"REST2 ladder: {scales}", flush=True)

    t_all = time.monotonic()
    eng = equilibrate(edge_dir, args.seed)
    temp = eng.temperature

    t0 = time.monotonic()
    starts = hrex.prepare(eng, wins, steps=args.prepare_steps, scales=scales)
    print(f"prepare(): {args.windows} x {args.prepare_steps} steps in {time.monotonic() - t0:.1f}s", flush=True)

    t0 = time.monotonic()
    res = hrex.hrex(
        eng,
        starts,
        cycles=args.cycles,
        block=args.block,
        energy=args.energy,
        exchange=True,
        temperature=temp,
        seed=args.seed,
    )
    print(
        f"hrex(): {args.cycles} cycles x {args.windows} x {args.block} steps "
        f"in {time.monotonic() - t0:.1f}s (total {time.monotonic() - t_all:.1f}s)",
        flush=True,
    )

    dg, se, pair_dg = hrex.write_summary_tsv(
        args.out_tsv, res, temperature=temp, skip_cycles=args.skip_cycles, n_blocks=5
    )
    acc = res.acceptance
    trips = res.round_trips()
    print("Acceptance per pair:", " ".join(f"{a:.3f}" for a in acc))
    print(f"Min acceptance: {acc.min():.3f}, round trips: {int(trips.sum())} ({trips.tolist()})")
    print(f"Per-pair BAR dG: {' '.join(f'{v:+.3f}' for v in pair_dg)}")
    print(f"Total BAR dG = {dg:.3f} +/- {se:.3f} kcal/mol (T={temp:.2f} K)")
    print(f"Summary TSV: {args.out_tsv}")

    failed = False
    if float(acc.min()) <= 0.1:
        print(f"FAIL: minimum pair acceptance {acc.min():.3f} <= 0.1", file=sys.stderr)
        failed = True

    if key in FEP_TWO_PR_WATER:
        ref_dg, ref_se = FEP_TWO_PR_WATER[key]
        comb_se = math.hypot(se if math.isfinite(se) else 0.0, ref_se)
        z = (dg - ref_dg) / comb_se if comb_se > 0.0 else float("inf")
        print(
            f"Reference (fep_two_pr water/{key}): {ref_dg:.2f} +/- {ref_se:.2f} kcal/mol; "
            f"diff={dg - ref_dg:+.3f}, combined_SE={comb_se:.3f}, z={z:+.2f}"
        )
        if abs(z) > 3.0:
            print(f"FAIL: |z| = {abs(z):.2f} > 3.0 vs fep_two_pr reference", file=sys.stderr)
            failed = True
    else:
        print(f"Note: edge {key} not in fep_two_pr water reference table; skipping z check.")

    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
