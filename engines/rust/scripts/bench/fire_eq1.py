"""Replay the original D6 protein starts through FIRE and eq1 (docs/fire-phase2.md).

Build the fire_eq1 example with --release --features metal. Run under locked.py:
  python3 scripts/bench/fire_eq1.py SETUP_SC2 > metal.csv
Use --cpu-check for the historical CPU stalls and one non-stalled control.
"""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys

import t16_metal_campaign as t16


def cases(setup, metal):
    """Verify the complete input matrix before running the first case."""
    def rows(name):
        with (t16.ROOT / f"docs/results/thrombin_{name}.csv").open() as stream:
            return [r for r in csv.DictReader(stream) if r["leg"] == "2.protein"]

    def key(r):
        return r["edge"], int(r["replicate"]), int(r["seed"])

    engine = "metal" if metal else "cpu_fast"
    d6 = [r for r in rows("t16b_d6_eq1") if r["engine"] == engine]
    t16_rows = rows("t16_metal")
    hashes = {key(r): r["inputs_sha256"] for r in t16_rows}
    if not (len(d6) == len(t16_rows) == len(hashes) == 70 and set(map(key, d6)) == hashes.keys()):
        raise ValueError("expected 70 unique matching D6 and T16 protein starts")

    selected = []
    checked = {}
    for r in d6:
        edge, rep, seed = key(r)
        folder = setup / "2.protein" / edge / "inputfiles"
        if edge not in checked:
            checked[edge] = t16.inputs_digest(folder), t16.stages(folder)[1]
        digest, seeds = checked[edge]
        if digest != hashes[key(r)] or not (1 <= rep <= len(seeds) and seeds[rep - 1] == seed):
            raise ValueError(f"T16 input or seed mismatch: {key(r)}")
        matched = edge == "FEP_1d_1c" and seed in (2924, 14188)
        if metal or matched or int(r["hot_atom_lines"]):
            selected.append((edge, rep, seed, folder, matched))
    if len(selected) != (70 if metal else 5) or sum(c[-1] for c in selected) != 2:
        raise ValueError("unexpected D6 selection")
    return selected


def replay(folder, seed, metal, fire_only=False):
    cmd = [t16.ROOT / "target/release/examples/fire_eq1", folder]
    if fire_only:
        cmd.append("--fire-only")
    env = dict(os.environ, RUSTFEP_METAL=str(int(metal)), RUSTFEP_FAST="1", RUSTFEP_THREADS="4")
    result = subprocess.run(cmd, env=env, input=t16.text_of(folder, "eq1", seed),
                            text=True, stdout=subprocess.PIPE)
    if result.returncode:
        sys.exit(f"{folder} seed {seed}: fire_eq1 failed: {result.stdout}")
    row = json.loads(result.stdout)
    if (row["seed"], row["threads"], row["metal"], row["md_steps"]) != (seed, 4, metal, 0 if fire_only else 5000):
        raise ValueError(f"wrong run: {row}")
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("setup", type=Path)
    parser.add_argument("--cpu-check", action="store_true")
    args = parser.parse_args()
    metal = not args.cpu_check
    writer = None
    for edge, rep, seed, folder, matched in cases(args.setup, metal):
        print(edge, rep, seed, file=sys.stderr, flush=True)
        row = replay(folder, seed, metal)
        if metal and matched:
            # Get the returned angle from a separate zero-MD run, not the MD endpoint.
            probe = replay(folder, seed, metal, fire_only=True)
            if any(probe[k] != row[k] for k in row if k.startswith("p2_")):
                raise ValueError(f"FIRE outcomes differ: {probe} vs {row}")
            row["trp_angle_deg"] = probe["trp_angle_deg"]
        row = {"edge": edge, "replicate": rep, **row}
        if writer is None:
            writer = csv.DictWriter(sys.stdout, fieldnames=row, lineterminator="\n")
            writer.writeheader()
        writer.writerow(row)
        sys.stdout.flush()


if __name__ == "__main__":
    main()
