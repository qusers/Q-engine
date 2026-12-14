"""R4 of docs/qgpu-features.md (G5 Amendment 3): 20-window HREX(+REST2) on a T15 Gapsys soft-core water leg.

Usage:
    python scripts/qgpu/hrex_t15.py [edge_or_t15_root] [out.tsv] [options]

Accepts either:
- a rendered T15 water-leg edge directory (containing eq1.inp..eq5.inp,
  md_0500_0500.inp, dualtop.top, FEP1.fep with `softcore_method gapsys`), e.g.
  `$QGPU_T15_CASES/1.water/FEP_6e_1b`, or
- the top-level `$QGPU_T15_CASES` directory (picks `1.water/<--edge>`, default `FEP_6e_1b`).

Defaults to `--schedule even`, 20 windows, 80 cycles x 500 steps, and supports
`--rest-min 1.0` (REST2 off) or `--rest-min 0.6` (REST2 on). Uses nonlinear foreign
work (`foreign_work` / `final_foreign_work`) for Metropolis swaps and BAR, writes ONE
summary TSV to <out.tsv>, and exits non-zero if any pair acceptance <= 0.1 or |z| > 3
against the T15 rustFEP equilibrium water-leg reference.
"""

import argparse
import os
from pathlib import Path
import sys

import numpy as np

_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import hrex_t14  # noqa: E402

# rustFEP T15 Gapsys soft-core equilibrium water-leg replicates (kcal/mol).
# Source: campaign_t15_result.json on Habrok (n = 5 replicates).
T15_WATER_REPLICATES = {
    "6e_1b": (
        13.289092215185859,
        12.882858874921197,
        14.270835041014605,
        13.70832809749321,
        13.23522679122779,
    ),
}

T15_WATER_REFERENCE = {
    edge: (
        float(np.mean(reps)),
        float(np.std(reps, ddof=1) / np.sqrt(len(reps))),
    )
    for edge, reps in T15_WATER_REPLICATES.items()
}


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="R4 (G5 Amendment 3): 20-window HREX(+REST2) on a T15 Gapsys soft-core water leg."
    )
    ap.add_argument(
        "input_dir",
        nargs="?",
        default=os.environ.get("QGPU_T15_CASES"),
        help="T15 edge directory (e.g. $QGPU_T15_CASES/1.water/FEP_6e_1b) or $QGPU_T15_CASES root (default: $QGPU_T15_CASES)",
    )
    ap.add_argument(
        "out_tsv",
        nargs="?",
        default="hrex_t15.tsv",
        help="Output summary TSV path (default: hrex_t15.tsv)",
    )
    ap.add_argument("--edge", default="FEP_6e_1b", help="Edge name when given $QGPU_T15_CASES root")
    ap.add_argument(
        "--schedule",
        choices=("even", "campaign"),
        default="even",
        help="Lambda schedule: even spacing (default) or manifest.json campaign order",
    )
    ap.add_argument("--windows", type=int, default=20, help="Number of lambda windows (default: 20)")
    ap.add_argument("--prepare-steps", type=int, default=2000, help="Steps per window in prepare()")
    ap.add_argument("--cycles", type=int, default=80, help="HREX cycles (default: 80)")
    ap.add_argument("--block", type=int, default=500, help="MD steps per cycle per window (default: 500)")
    ap.add_argument("--energy", type=int, default=10, help="Energy/work sampling interval (default: 10)")
    ap.add_argument(
        "--rest-min",
        type=float,
        default=0.6,
        help="Midpoint REST2 scale (1.0 = off, 0.6 = default REST2 on)",
    )
    ap.add_argument("--skip-cycles", type=int, default=16, help="Initial cycles discarded for BAR (default: 16)")
    ap.add_argument("--seed", type=int, default=12345, help="Integer seed for equilibration and swaps")
    ap.add_argument("--threads", type=int, default=None, help="CPU threads (default: env RUSTFEP_THREADS)")
    ap.add_argument("--fast", action="store_true", help="Force fast mode on")
    args = ap.parse_args(argv)

    if not args.input_dir:
        ap.error("input_dir is required (or set $QGPU_T15_CASES)")

    rc = hrex_t14.run_leg(
        label="T15",
        input_dir=args.input_dir,
        out_tsv=args.out_tsv,
        edge=args.edge,
        schedule=args.schedule,
        windows=args.windows,
        prepare_steps=args.prepare_steps,
        cycles=args.cycles,
        block=args.block,
        energy=args.energy,
        rest_min=args.rest_min,
        skip_cycles=args.skip_cycles,
        seed=args.seed,
        threads=args.threads,
        fast=args.fast,
        reference_table=T15_WATER_REFERENCE,
        reference_label="t15_campaign",
        manifest_env_var="QGPU_T15_CASES",
    )
    sys.exit(rc)


if __name__ == "__main__":
    main()
