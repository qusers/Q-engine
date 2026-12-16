"""Compare a rustFEP energy table with the Q soft-core branch's run.en and
run.en.fhe (specifications/foreign-work-table.md, F2 and F3), for scripts that run Q
and rustFEP side by side.

The table's per-state columns are packed into Q's energy-file records
(put_ene: per state a record of the state index and 15 float64, then an
empty off-diagonal record) and must equal Q's bytes. The .fhe data rows
(I10 and ES24.16: 17 significant digits, which identify a float64 uniquely)
must parse to the table's frame index, source lambdas and works exactly,
the target line to its foreign_lambda columns, and the method lines to its
softcore_method and softcore_param columns.
"""
import csv
from pathlib import Path
import struct

# The energy-file field order (rustfep::energy_file::QStateEnergies::values)
# in table column names, after lambda.
EN_FIELDS = ("SUM", "Ubond", "Uangle", "Utor", "Uimp", "Ucoul", "Uvdw", "qq_Ucoul", "qq_Uvdw",
             "qp_Ucoul", "qp_Uvdw", "qw_Ucoul", "qw_Uvdw", "Urestr")


def _record(body):
    n = struct.pack("<i", len(body))
    return n + body + n


def compare(table, q_en, q_fhe, run=None):
    """Differences (empty list: identical) between the table (rows of `run`,
    or all rows) and Q's files."""
    with open(table, newline="") as fh:
        rows = [r for r in csv.DictReader(fh) if run is None or r["run"] == run]
    bad = []
    if not rows:
        return ["no table rows"]
    ns = sum(1 for k in rows[0] if k.startswith("lambda_"))
    en = b""
    for r in rows:
        for s in range(1, ns + 1):
            vals = [float(r[f"lambda_{s}"])] + [float(r[f"{f}_{s}"]) for f in EN_FIELDS]
            en += _record(struct.pack("<i15d", s, *vals))
        en += _record(b"")
    if en != Path(q_en).read_bytes():
        bad.append("per-state columns differ from Q's energy file")
    lines = Path(q_fhe).read_text().splitlines()
    targets = [float(v) for v in next(l for l in lines if l.startswith("# target_state2_weights")).split()[2:]]
    nt = sum(1 for k in rows[0] if k.startswith("foreign_lambda_"))
    meta = {l.split()[1]: l.split()[2:] for l in lines if l.startswith(("# method", "# softcore_parameters"))}
    if [rows[0]["softcore_method"]] != meta.get("method"):
        bad.append("softcore method differs")
    params = [float(rows[0][f"softcore_param_{k}"]) for k in (1, 2, 3) if rows[0][f"softcore_param_{k}"]]
    if params != [float(v) for v in meta.get("softcore_parameters", [])]:
        bad.append("softcore parameters differ")
    if [float(rows[0][f"foreign_lambda_{k}"]) for k in range(1, nt + 1)] != targets:
        bad.append("target weights differ")
    data = [l.split() for l in lines if l.strip() and not l.startswith("#")]
    if len(data) != len(rows):
        bad.append(f"{len(rows)} table rows, {len(data)} .fhe rows")
    for i, (r, d) in enumerate(zip(rows, data), start=1):
        want = [float(v) for v in d]
        got = [float(i), float(r["lambda_1"]), float(r["lambda_2"])]
        got += [float(r[f"W_{k}"]) for k in range(1, nt + 1)]
        if want != got:
            bad.append(f"foreign-work row {i} differs")
            break
    return bad
