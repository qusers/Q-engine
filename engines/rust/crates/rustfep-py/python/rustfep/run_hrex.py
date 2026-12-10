"""CLI entry point for in-memory HREX/REST2: `python -m rustfep.run_hrex`."""

import argparse
from pathlib import Path

from . import Engine, hrex, set_fast, set_threads


def main(argv=None):
    ap = argparse.ArgumentParser(description="Run in-memory HREX (with optional REST2) in rustFEP.")
    ap.add_argument("input", help="Base qdyn .inp file (topology, FEP, MD settings)")
    ap.add_argument("--out", default="hrex.tsv", help="Output summary TSV path (default: hrex.tsv)")
    ap.add_argument("--windows", type=int, default=12, help="Number of evenly spaced lambda windows")
    ap.add_argument("--prepare-steps", type=int, default=2000, help="Steps per window in prepare()")
    ap.add_argument("--cycles", type=int, default=80, help="Number of HREX cycles")
    ap.add_argument("--block", type=int, default=500, help="MD steps per cycle per window")
    ap.add_argument("--energy", type=int, default=10, help="Energy/work sampling interval")
    ap.add_argument("--rest-min", type=float, default=1.0, help="Minimum REST2 scale at ladder midpoint (1.0 = off)")
    ap.add_argument("--no-exchange", action="store_true", help="Disable swaps (independent windows control)")
    ap.add_argument("--skip-cycles", type=int, default=10, help="Initial cycles discarded for BAR")
    ap.add_argument("--seed", type=int, default=0, help="Swap RNG seed")
    ap.add_argument("--threads", type=int, default=None, help="CPU threads")
    ap.add_argument("--fast", action="store_true", help="Enable rustFEP fast mode")
    args = ap.parse_args(argv)

    if args.threads is not None:
        set_threads(args.threads)
    if args.fast:
        set_fast(True)

    eng = Engine(Path(args.input))
    wins = hrex.even_windows(args.windows)
    scales = hrex.rest_ladder(args.windows, args.rest_min)
    starts = hrex.prepare(eng, wins, steps=args.prepare_steps, scales=scales)
    res = hrex.hrex(
        eng,
        starts,
        cycles=args.cycles,
        block=args.block,
        energy=args.energy,
        exchange=not args.no_exchange,
        seed=args.seed,
    )
    dg, se, pair_dg = hrex.write_summary_tsv(
        args.out, res, temperature=eng.temperature, skip_cycles=args.skip_cycles
    )
    acc = res.acceptance
    print(f"HREX complete: {res.n_windows} windows, {res.cycles} cycles x {args.block} steps")
    print(f"Acceptance per pair: {' '.join(f'{a:.3f}' for a in acc)} (min={acc.min():.3f})")
    trips = res.round_trips()
    print(f"Round trips: {int(trips.sum())} (per replica: {trips.tolist()})")
    print(f"BAR dG = {dg:.3f} +/- {se:.3f} kcal/mol (skip_cycles={args.skip_cycles})")
    print(f"Per-pair dG: {' '.join(f'{v:+.3f}' for v in pair_dg)}")
    print(f"Summary written to {args.out}")


if __name__ == "__main__":
    main()
