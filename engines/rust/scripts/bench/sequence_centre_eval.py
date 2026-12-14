"""Water-leg diagnostic for #48 (docs/sequence-centre.md).

python3 scripts/bench/sequence_centre_eval.py control.csv centre_water.csv
The control is the original T16 CSV at 2ae13a6. No partial comparisons.
"""
import argparse
import csv
import hashlib
import math
from pathlib import Path
import re
import statistics

EDGES = ("FEP_1a_1c", "FEP_6a_6e")
REPS = range(1, 6)
CONTROL_SHA = "97dbd18cbfdc20ba5da40563917d6a2d50d0390c113f8aa336daf17c248d04a2"


def checked(rows, source, control=None):
    """Check all records before computing either leg's shift."""
    selected = {}
    modules = set()
    errors = []
    for row in rows:
        edge = row["edge"]
        if row["leg"] != "1.water" or edge not in EDGES:
            if control is not None:
                errors.append(f"unexpected corrected row: {row['leg']} {edge}")
            continue
        key = edge, int(row["replicate"])
        if key in selected:
            errors.append(f"{key}: duplicate replicate")
        selected[key] = row
        modules.add(row["module_sha256"])
        if row["source"] != source or not re.fullmatch("[0-9a-f]{64}", row["module_sha256"]):
            errors.append(f"{key}: unexpected build")
        if not math.isfinite(float(row["dg_kcal"])):
            errors.append(f"{key}: nonfinite free energy")
        if (row["windows"] != "101" or row["production_steps"] != "505000"
                or row["production_gpu_steps"] != "505000" or row["windows_not_resident"]):
            errors.append(f"{key}: incomplete GPU production {row['windows_not_resident']}")
        for count in ("poor_windows", "eq_rollbacks", "production_rollbacks"):
            if int(row[count]) < 0:
                errors.append(f"{key}: negative {count}")
        if control is not None and key in control:
            old = control[key]
            if old["module_sha256"] == row["module_sha256"]:
                errors.append(f"{key}: same module as control")
            for field in ("seed", "inputs_sha256", "eq_steps"):
                if old[field] != row[field]:
                    errors.append(f"{key}: {field} differs from control")
    expected = {(edge, rep) for edge in EDGES for rep in REPS}
    keys = selected.keys()
    if keys != expected:
        errors.append(f"missing: {sorted(expected - keys)}; extra: {sorted(keys - expected)}")
    if len(modules) != 1:
        errors.append(f"expected one module, got {len(modules)}")
    if errors:
        raise ValueError("\n".join(errors))
    return selected


def shift(old, new):
    diff = statistics.mean(new) - statistics.mean(old)
    se = math.sqrt((statistics.variance(old) + statistics.variance(new)) / len(REPS))
    return diff, se, abs(diff) > 3 * se


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control", type=Path)
    parser.add_argument("corrected", type=Path)
    args = parser.parse_args()
    data = args.control.read_bytes()
    if hashlib.sha256(data).hexdigest() != CONTROL_SHA:
        raise SystemExit("use the unmodified T16 CSV at 2ae13a6")
    try:
        old = checked(csv.DictReader(data.decode().splitlines()), "e358e1cc1f61")
        with args.corrected.open(newline="") as f:
            new = checked(csv.DictReader(f), "7103da1d7c12", old)
    except (ValueError, KeyError, TypeError) as error:
        raise SystemExit(f"cannot compare: {error}") from error

    print("Water ΔG in kcal/mol; rollbacks are equilibration/production.")
    print("All production steps accounted for by batches. A rollback includes CPU replay.")
    for edge in EDGES:
        values = []
        print(edge)
        for label, table in (("T16", old), ("corrected", new)):
            rows = [table[edge, rep] for rep in REPS]
            dg = [float(r["dg_kcal"]) for r in rows]
            values.append(dg)
            print(f"  {label} {rows[0]['module_sha256']}")
            for row in rows:
                print(f"    seed {row['seed']}: {row['dg_kcal']}  poor {row['poor_windows']}  "
                      f"rollbacks {row['eq_rollbacks']}/{row['production_rollbacks']}")
            print(f"    mean {statistics.mean(dg):.6f} ± {statistics.stdev(dg) / math.sqrt(len(dg)):.6f} SE")
        diff, se, flag = shift(*values)
        verdict = "above 3 SE" if flag else "inconclusive"
        print(f"  corrected − T16: {diff:+.6f} ± {se:.6f} SE ({verdict}); binding shift {-diff:+.6f}")


if __name__ == "__main__":
    main()
