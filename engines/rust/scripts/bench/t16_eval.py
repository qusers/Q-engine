"""Evaluate criterion T16 (docs/fe-new-features.md): the T15 thrombin
network on the Metal path against the Fortran values of T15.

  python3 scripts/bench/t16_eval.py [--table T] [--json OUT] [--partial]

Reads the campaign table (one row per replicate) and
docs/results/thrombin_t15_softcore.json. Gated, Metal against `legs[].q`:
(a) completion, (b) per leg, (c) per edge, (d) mean shift, with the
arithmetic of scripts/hpc/thrombin_qligfep_eval.py, and (e) GPU residence
of every production window. Reported: Metal against `legs[].rustfep`
(CPU), each engine against experiment, poor-overlap windows, wall time.
Without --partial an incomplete table is refused, so that no comparison is
looked at before the campaign has ended.
"""
import argparse
import csv
import json
import math
from pathlib import Path
import statistics as st
import sys

ROOT = Path(__file__).resolve().parents[2]
TABLE = ROOT / "docs/results/thrombin_t16_metal.csv"
REFERENCE = ROOT / "docs/results/thrombin_t15_softcore.json"
LEGS = ("1.water", "2.protein")
WINDOW_STEPS, WINDOWS, REPLICATES = 5000, 101, 5


def mean_se(v):
    return st.mean(v), st.stdev(v) / math.sqrt(len(v))


def kendall_tau(x, y):
    """Tau-b."""
    c = d = tx = ty = 0
    for i in range(len(x)):
        for j in range(i + 1, len(x)):
            a, b = x[i] - x[j], y[i] - y[j]
            if a == 0 and b == 0:
                continue
            if a == 0:
                tx += 1
            elif b == 0:
                ty += 1
            elif a * b > 0:
                c += 1
            else:
                d += 1
    return (c - d) / math.sqrt((c + d + tx) * (c + d + ty))


def compare(metal, ref, key, names):
    """(b), (c), (d) of Metal against ref[leg, edge] (lists of 5)."""
    legs, nb2, nb3 = [], 0, 0
    for leg in LEGS:
        for name in names:
            (mq, sq), (mm, sm) = mean_se(ref[leg, name]), mean_se(metal[leg, name])
            z = (mm - mq) / math.hypot(sq, sm)
            nb2 += abs(z) > 2
            nb3 += abs(z) > 3
            legs.append({"leg": leg, "edge": name, key: [mq, sq], "metal": [mm, sm], "diff": mm - mq, "z": z})
    edges, diffs, ses, fail = [], [], [], 0
    for name in names:
        dd = {}
        for eng, data in ((key, ref), ("metal", metal)):
            (w, sw), (p, sp) = mean_se(data[LEGS[0], name]), mean_se(data[LEGS[1], name])
            dd[eng] = (p - w, math.hypot(sw, sp))
        d, se = dd["metal"][0] - dd[key][0], math.hypot(dd[key][1], dd["metal"][1])
        diffs.append(d)
        ses.append(se)
        fail += abs(d / se) > 3
        edges.append({"edge": name, key: dd[key], "metal": dd["metal"], "diff": d, "z": d / se})
    m = st.mean(diffs)
    se = math.sqrt(sum(s * s for s in ses)) / len(ses)
    shift = {"mean": m, "se": se, "z": m / se, "rms": math.sqrt(st.mean(d * d for d in diffs)), "n": len(diffs),
             "positive": sum(d > 0 for d in diffs)}
    return {"legs": legs, "legs_beyond_2": nb2, "legs_beyond_3": nb3, "edges": edges, "edges_beyond_3": fail,
            "shift": shift}


def against_experiment(ddg, exp):
    err = [a - b for a, b in zip(ddg, exp)]
    return {"rmse": math.sqrt(st.mean(e * e for e in err)), "mue": st.mean(abs(e) for e in err),
            "tau": kendall_tau(ddg, exp), "n": len(exp)}


def show(title, c, key):
    print(f"\n{title}\n(b) per leg, kcal/mol, mean ± SE")
    for l in c["legs"]:
        print(f"  {l['leg'][2:] + '/' + l['edge'][4:]:18s} {l[key][0]:8.2f} ± {l[key][1]:4.2f}  {l['metal'][0]:8.2f} ± {l['metal'][1]:4.2f}"
              f"  {l['diff']:6.2f} {l['z']:6.2f}{'  <-- beyond 3 SE' if abs(l['z']) > 3 else ''}")
    print(f"  legs beyond 2 SE: {c['legs_beyond_2']}; beyond 3 SE: {c['legs_beyond_3']} of {len(c['legs'])}")
    print("(c) per edge, ddG = dG(protein) - dG(water)")
    for e in c["edges"]:
        print(f"  {e['edge'][4:]:10s} {e[key][0]:6.2f} ± {e[key][1]:4.2f}  {e['metal'][0]:6.2f} ± {e['metal'][1]:4.2f}  {e['diff']:6.2f} {e['z']:6.2f}"
              f"{'  <-- beyond 3 SE' if abs(e['z']) > 3 else ''}")
    s = c["shift"]
    print(f"  edges beyond 3 SE: {c['edges_beyond_3']} of {len(c['edges'])}")
    print(f"(d) mean ddG(Metal) - ddG({key}): {s['mean']:.3f} ± {s['se']:.3f} (z {s['z']:.2f}); RMS {s['rms']:.3f}; "
          f"{s['positive']} of {s['n']} positive")


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--table", default=str(TABLE))
    a.add_argument("--json")
    a.add_argument("--partial", action="store_true")
    args = a.parse_args()
    ref = json.loads(REFERENCE.read_text())
    names = sorted({l["edge"] for l in ref["legs"]})
    rq = {(l["leg"], l["edge"]): l["q"] for l in ref["legs"]}
    rc = {(l["leg"], l["edge"]): l["rustfep"] for l in ref["legs"]}
    exp = {e["edge"]: e["exp"] for e in ref["edges"]}
    rows = list(csv.DictReader(open(args.table)))
    metal, seen = {}, set()
    for r in rows:
        k = (r["leg"], r["edge"], int(r["replicate"]))
        assert k not in seen, k
        seen.add(k)
        metal.setdefault((r["leg"], r["edge"]), []).append(float(r["dg_kcal"]))
    expected = len(names) * len(LEGS) * REPLICATES
    finite = sum(math.isfinite(v) for vs in metal.values() for v in vs)
    builds = sorted({(r["source"], r["module_sha256"][:12]) for r in rows})
    print(f"(a) completion: {finite} of {expected} replicates with a finite dG; builds {builds}")
    crit_a = finite == expected and all(len(metal.get((leg, n), [])) == REPLICATES for leg in LEGS for n in names)
    # (e) every production window integrates all its steps in GPU-resident batches.
    want = WINDOWS * WINDOW_STEPS
    bad = [r for r in rows if int(r["production_steps"]) != want or int(r["production_gpu_steps"]) != want
           or r["windows_not_resident"] or int(r["windows"]) != WINDOWS]
    rollbacks = sum(int(r["production_rollbacks"]) for r in rows)
    eq_cpu = sum(int(r["eq_steps"]) - int(r["eq_gpu_steps"]) for r in rows)
    print(f"(e) GPU residence: {len(rows) - len(bad)} of {len(rows)} replicates with all {WINDOWS} windows x {WINDOW_STEPS} steps "
          f"resident; production rollbacks {rollbacks}; equilibration MD steps outside GPU batches {eq_cpu} "
          f"(equilibration rollbacks {sum(int(r['eq_rollbacks']) for r in rows)})")
    for r in bad:
        print(f"    not resident: {r['leg']} {r['edge']} rep {r['replicate']}: {r['production_gpu_steps']}/{r['production_steps']} "
              f"{r['windows_not_resident']}")
    secs = {leg: [float(r["seconds"]) for r in rows if r["leg"] == leg] for leg in LEGS}
    poor = [int(r["poor_windows"]) for r in rows]
    if not crit_a:
        if not args.partial:
            print("incomplete: no comparison is made (use --partial for progress only)")
            sys.exit(1)
        print("partial table: counts only")
        sys.exit(1)
    q = compare(metal, rq, "q", names)
    cpu = compare(metal, rc, "rustfep", names)
    show("Metal against Fortran (gated)", q, "q")
    show("Metal against rustFEP CPU of T15 (reported)", cpu, "rustfep")
    ex = [exp[n] for n in names]
    dd = lambda data: [st.mean(data[LEGS[1], n]) - st.mean(data[LEGS[0], n]) for n in names]
    experiment = {"metal": against_experiment(dd(metal), ex), "q": against_experiment(dd(rq), ex),
                  "rustfep": against_experiment(dd(rc), ex)}
    print("\nAgainst experiment (reported), ddG kcal/mol")
    for k, v in experiment.items():
        print(f"  {k:8s} RMSE {v['rmse']:.2f}  MUE {v['mue']:.2f}  Kendall tau {v['tau']:.2f}  (n {v['n']})")
    print(f"\npoor-overlap windows per replicate: median {st.median(poor)}, range {min(poor)}-{max(poor)}")
    for leg in LEGS:
        print(f"wall time per replicate, {leg[2:]}: median {st.median(secs[leg]) / 60:.1f} min "
              f"(range {min(secs[leg]) / 60:.1f}-{max(secs[leg]) / 60:.1f})")
    met = {"a": crit_a, "b": q["legs_beyond_3"] == 0, "c": q["edges_beyond_3"] == 0, "d": abs(q["shift"]["z"]) <= 3,
           "e": not bad}
    print("\nT16: " + ", ".join(f"({k}) {'met' if v else 'NOT met'}" for k, v in met.items()))
    if args.json:
        Path(args.json).write_text(json.dumps({"met": met, "builds": builds, "against_q": q, "against_rustfep_cpu": cpu,
                                               "experiment": experiment, "production_rollbacks": rollbacks,
                                               "eq_steps_outside_gpu": eq_cpu, "poor_windows": poor,
                                               "seconds": secs}, indent=1) + "\n")
    sys.exit(0 if all(met.values()) else 1)


if __name__ == "__main__":
    main()
