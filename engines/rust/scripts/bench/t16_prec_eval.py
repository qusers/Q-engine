"""Evaluate criterion T16-P (docs/metal-precision.md): post-rebase Metal
precision thrombin network (14 edges x 2 legs x 5 replicates), with strict
zero-rollback GPU residence and same-source rebased CPU fast comparison.

  python3 scripts/bench/t16_prec_eval.py [--metal-table CSV] [--cpu-table CSV]
      [--json OUT] [--partial]

Gated:
  (a) Completion & provenance: 140/140 Metal replicates with finite dG,
      101 production windows, single module_sha256; if --cpu-table is given,
      all expected replicates of its edge set (4-edge subset or all 14 edges)
      with finite dG, 101 production windows, matching source revision and
      inputs_sha256 per (leg, edge).
  (e) GPU residence & zero production rollbacks: every production window of
      every Metal replicate integrates 5,000 of 5,000 steps on GPU AND
      production_rollbacks == 0 across all 140 Metal replicates.
  (f) Metal vs rebased Rust CPU fast mode (when --cpu-table is supplied):
      (f1) every leg within 3 combined SE;
      (f2) every edge ddG within 3 combined SE;
      (f3) mean ddG shift within 3 combined SE.

Reported (not gated): Metal vs stored T15 Fortran, Metal vs stored T15 CPU,
Metal vs old T16 Metal, all arms against experiment (RMSE, MUE, Kendall tau),
equilibration rollbacks, poor-overlap windows, wall times.
"""
import argparse
import csv
import json
import math
from pathlib import Path
import statistics as st
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import t16_eval as base  # noqa: E402

ROOT = base.ROOT
METAL_TABLE = ROOT / "docs/results/thrombin_t16_prec_metal.csv"
OLD_METAL_TABLE = ROOT / "docs/results/thrombin_t16_metal.csv"
REFERENCE = base.REFERENCE
LEGS = base.LEGS
WINDOW_STEPS, WINDOWS, REPLICATES = base.WINDOW_STEPS, base.WINDOWS, base.REPLICATES
SUBSET_4 = ("FEP_1a_3b", "FEP_6a_6e", "FEP_6b_1b", "FEP_6e_7a")


def load_table(path):
    rows = list(csv.DictReader(open(path)))
    data, seen, inputs = {}, set(), {}
    for r in rows:
        k = (r["leg"], r["edge"], int(r["replicate"]))
        assert k not in seen, f"duplicate row {k} in {path}"
        seen.add(k)
        data.setdefault((r["leg"], r["edge"]), []).append(float(r["dg_kcal"]))
        inputs.setdefault((r["leg"], r["edge"]), set()).add(r["inputs_sha256"])
    builds = sorted({(r["source"], r["module_sha256"][:12]) for r in rows})
    sources = sorted({r["source"] for r in rows})
    return rows, data, inputs, builds, sources


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--metal-table", default=str(METAL_TABLE))
    a.add_argument("--cpu-table", help="optional rebased CPU fast CSV (4-edge subset or 14 edges)")
    a.add_argument("--json")
    a.add_argument("--partial", action="store_true")
    args = a.parse_args()

    ref = json.loads(REFERENCE.read_text())
    names = sorted({l["edge"] for l in ref["legs"]})
    rq = {(l["leg"], l["edge"]): l["q"] for l in ref["legs"]}
    rc = {(l["leg"], l["edge"]): l["rustfep"] for l in ref["legs"]}
    exp = {e["edge"]: e["exp"] for e in ref["edges"]}
    _, old_metal, _, old_builds, _ = load_table(OLD_METAL_TABLE)

    m_rows, metal, m_inputs, m_builds, m_sources = load_table(args.metal_table)
    expected_m = len(names) * len(LEGS) * REPLICATES
    finite_m = sum(math.isfinite(v) for vs in metal.values() for v in vs)
    single_m_build = len(m_builds) == 1
    crit_a_metal = (
        finite_m == expected_m
        and single_m_build
        and all(len(metal.get((leg, n), [])) == REPLICATES for leg in LEGS for n in names)
    )
    print(f"(a) Metal completion: {finite_m} of {expected_m} replicates with finite dG; builds {m_builds}")

    want = WINDOWS * WINDOW_STEPS
    bad_res = [
        r for r in m_rows
        if int(r["production_steps"]) != want
        or int(r["production_gpu_steps"]) != want
        or r["windows_not_resident"]
        or int(r["windows"]) != WINDOWS
    ]
    bad_rb = [r for r in m_rows if int(r["production_rollbacks"]) != 0]
    prod_rollbacks = sum(int(r["production_rollbacks"]) for r in m_rows)
    eq_rollbacks = sum(int(r["eq_rollbacks"]) for r in m_rows)
    eq_cpu = sum(int(r["eq_steps"]) - int(r["eq_gpu_steps"]) for r in m_rows)
    crit_e = (not bad_res) and (prod_rollbacks == 0) and (len(m_rows) == expected_m)
    print(
        f"(e) GPU residence & zero rollbacks: {len(m_rows) - len(bad_res)} of {len(m_rows)} replicates "
        f"all {WINDOWS}x{WINDOW_STEPS} resident; production rollbacks {prod_rollbacks}; "
        f"eq steps outside GPU {eq_cpu} (eq rollbacks {eq_rollbacks})"
    )
    for r in bad_res:
        print(f"    not resident: {r['leg']} {r['edge']} rep {r['replicate']}: "
              f"{r['production_gpu_steps']}/{r['production_steps']} {r['windows_not_resident']}")
    for r in bad_rb:
        print(f"    production rollback: {r['leg']} {r['edge']} rep {r['replicate']}: {r['production_rollbacks']}")

    if not crit_a_metal:
        if not args.partial:
            print("incomplete Metal table: no comparison is made (use --partial for counts only)")
            sys.exit(1)
        print("partial Metal table: counts only")
        sys.exit(1)

    cpu_comp = None
    cpu_edges = None
    crit_a_cpu = None
    crit_f = None
    c_builds = None
    if args.cpu_table:
        c_rows, cpu_new, c_inputs, c_builds, c_sources = load_table(args.cpu_table)
        cpu_edges = sorted({r["edge"] for r in c_rows})
        expected_c = len(cpu_edges) * len(LEGS) * REPLICATES
        finite_c = sum(math.isfinite(v) for vs in cpu_new.values() for v in vs)
        same_inputs = all(
            c_inputs.get((leg, e)) == m_inputs.get((leg, e))
            for leg in LEGS for e in cpu_edges
        )
        same_source = len(c_sources) == 1 and c_sources == m_sources
        crit_a_cpu = (
            len(cpu_edges) in (4, 14)
            and finite_c == expected_c
            and len(c_builds) == 1
            and same_inputs
            and same_source
            and all(len(cpu_new.get((leg, e), [])) == REPLICATES for leg in LEGS for e in cpu_edges)
            and all(int(r["windows"]) == WINDOWS for r in c_rows)
        )
        print(
            f"(a) CPU fast completion ({len(cpu_edges)} edges): {finite_c} of {expected_c}; "
            f"builds {c_builds}; same_source={same_source}; same_inputs={same_inputs}"
        )
        if not crit_a_cpu:
            print("incomplete or mismatched CPU fast table")
            sys.exit(1)
        cpu_comp = base.compare(metal, cpu_new, "cpu_rebased", cpu_edges)
        base.show(f"Metal against rebased Rust CPU fast ({len(cpu_edges)} edges, GATED)", cpu_comp, "cpu_rebased")
        crit_f = {
            "f1_legs": cpu_comp["legs_beyond_3"] == 0,
            "f2_edges": cpu_comp["edges_beyond_3"] == 0,
            "f3_shift": abs(cpu_comp["shift"]["z"]) <= 3,
        }

    # Reference comparisons (reported, not gated)
    vs_q = base.compare(metal, rq, "q_t15", names)
    vs_cpu_t15 = base.compare(metal, rc, "cpu_t15", names)
    vs_old_metal = base.compare(metal, old_metal, "metal_t16_s4", names)
    base.show("Metal (precision) against stored T15 Fortran (reported only)", vs_q, "q_t15")
    base.show("Metal (precision) against stored T15 CPU (reported only)", vs_cpu_t15, "cpu_t15")
    base.show("Metal (precision) against old T16 Metal s4 (reported only)", vs_old_metal, "metal_t16_s4")

    ex = [exp[n] for n in names]
    dd = lambda data, edge_list: [st.mean(data[LEGS[1], n]) - st.mean(data[LEGS[0], n]) for n in edge_list]
    experiment = {
        "metal_prec": base.against_experiment(dd(metal, names), ex),
        "metal_t16_s4": base.against_experiment(dd(old_metal, names), ex),
        "q_t15": base.against_experiment(dd(rq, names), ex),
        "cpu_t15": base.against_experiment(dd(rc, names), ex),
    }
    print("\nAgainst experiment (reported, 14 edges), ddG kcal/mol")
    for k, v in experiment.items():
        print(f"  {k:13s} RMSE {v['rmse']:.2f}  MUE {v['mue']:.2f}  Kendall tau {v['tau']:.2f}  (n {v['n']})")

    secs = {leg: [float(r["seconds"]) for r in m_rows if r["leg"] == leg] for leg in LEGS}
    poor = [int(r["poor_windows"]) for r in m_rows]
    print(f"\npoor-overlap windows per replicate: median {st.median(poor)}, range {min(poor)}-{max(poor)}")
    for leg in LEGS:
        print(
            f"wall time per replicate, {leg[2:]}: median {st.median(secs[leg]) / 60:.1f} min "
            f"(range {min(secs[leg]) / 60:.1f}-{max(secs[leg]) / 60:.1f})"
        )

    met = {"a_metal": crit_a_metal, "e_residence_zero_rb": crit_e}
    if crit_f is not None:
        met["a_cpu"] = crit_a_cpu
        met.update(crit_f)
    else:
        met["f_vs_rebased_cpu"] = "pending_hpc_cpu"

    print("\nT16-P: " + ", ".join(f"({k}) {v if isinstance(v, str) else ('met' if v else 'NOT met')}" for k, v in met.items()))

    if args.json:
        Path(args.json).write_text(
            json.dumps(
                {
                    "criterion": "T16-P (docs/metal-precision.md)",
                    "met": met,
                    "metal_builds": m_builds,
                    "cpu_builds": c_builds,
                    "old_metal_builds": old_builds,
                    "against_rebased_cpu": cpu_comp,
                    "against_q_t15": vs_q,
                    "against_cpu_t15": vs_cpu_t15,
                    "against_old_metal_s4": vs_old_metal,
                    "experiment": experiment,
                    "production_rollbacks": prod_rollbacks,
                    "eq_rollbacks": eq_rollbacks,
                    "eq_steps_outside_gpu": eq_cpu,
                    "poor_windows": poor,
                    "seconds": secs,
                },
                indent=1,
            )
            + "\n"
        )
    ok = all(v is True or v == "pending_hpc_cpu" for v in met.values())
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
