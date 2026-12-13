"""Per-stage report of the Metal precision campaign (docs/metal-precision.md).

  python3 scripts/bench/metal_precision_report.py

Reads the timing records docs/results/bench_prec_{g,bl}_record.json and
the evaluator's per-term diagnostic logs of each stage under build/, and
prints, per system: ms/step (median and range of 7 rounds) of each stage
with its difference from the stage before, and the relative RMS and worst
component of the main force classes. Also says whether each timing
session is valid (control gapsys:m10@inc9 median <= 0.568 ms/step).
"""
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
STAGES = [("s4", "binary of record", "build/p0_baseline_evaluator.log"),
          ("pqpl", "+ PQ + PL", "build/pl_p0_eval.log"),
          ("p1a", "+ P1a", "build/p1a_p0_eval.log")]
SYSTEMS = [("gapsys", "G"), ("beutler", "B"), ("linear", "L")]
CLASSES = ["pp (solute-solute)", "pw (solute-water)", "ww (water-water)", "Q pairs (all)", "bonds", "angles",
           "torsions", "impropers", "LRF (GPU-built)", "restraints+boundary", "TOTAL (dense oracle)"]
HEAD = re.compile(r"^=== P0 per-term force error: (\S+) ")
ROW = re.compile(r"^(\s*)([^|]+?)\s*\|\s*([0-9.e+-]+)\s*\|\s*([0-9.e+-]+)\s*\|\s*([0-9.e+-]+)\s*\|")
LIMIT = 0.568


def p0(path):
    out, system = {}, None
    for line in open(ROOT / path, errors="replace"):
        m = HEAD.match(line)
        if m:
            system = m.group(1)
            continue
        m = ROW.match(line)
        if m and system:
            cls = m.group(2).strip()
            if not m.group(1) or cls == "LRF (GPU-built)":
                out[system, cls] = (float(m.group(3)), float(m.group(5)))
    return out


def main():
    timing = {}
    for name in ("bench_prec_g_record", "bench_prec_bl_record"):
        f = ROOT / "docs/results" / f"{name}.json"
        if not f.exists():
            print(f"{name}: missing")
            continue
        d = json.loads(f.read_text())
        r = d["results"]
        c = r["gapsys:m10@inc9"]["median_ms"]
        print(f"{name}: control {c:.3f} ms/step ({'valid' if c <= LIMIT else 'NOT valid'}, limit {LIMIT}); "
              f"sleep events {d.get('sleep_events')}; rounds {d.get('rounds')}")
        for k, v in r.items():
            timing.setdefault(k, []).append((v["median_ms"], v["min_ms"], v["max_ms"], name))
    errors = {tag: p0(path) for tag, _, path in STAGES}
    for system, short in SYSTEMS + [("gapsys_neq", None)]:
        print(f"\n{system}")
        prev_by_src = {}
        for tag, label, _ in STAGES:
            for med, lo, hi, src in timing.get(f"{system}:m10@{tag}", []):
                prev = prev_by_src.get(src)
                step = "" if prev is None else f"  {100 * (med / prev - 1):+5.1f} % on the stage before"
                print(f"  {label:18s} {med:.3f} ms/step ({lo:.3f}-{hi:.3f}){step}   [{src}]")
                prev_by_src[src] = med
        if short is None:
            continue
        print(f"  {'class':22s} " + "  ".join(f"{label:>24s}" for _, label, _ in STAGES) + "   (relative RMS / worst component)")
        for cls in CLASSES:
            cells = []
            for tag, _, _ in STAGES:
                v = errors[tag].get((short, cls))
                cells.append(f"{v[0]:.2e} / {v[1]:.2e}" if v else "-")
            print(f"  {cls:22s} " + "  ".join(f"{c:>24s}" for c in cells))
    sys.exit(0)


if __name__ == "__main__":
    main()
