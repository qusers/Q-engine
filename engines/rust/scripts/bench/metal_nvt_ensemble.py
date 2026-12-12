"""Tier B, NVT ensemble on G and B (docs/metal-12x.md).

  python3 scripts/bench/metal_nvt_ensemble.py [--system gapsys|beutler]

The two NVT ensemble tests of the tree (`metal_relaxed_replicas`,
`relaxed_gate`) run the linear system only. This applies the rule of
`metal_relaxed_replicas` S1 to G and B on replicas that already exist:
the equilibrium runs of the 12-seed BAR gate (`metal_p6_dg.py`; 5 windows
x 5,000 steps at 2 fs, thermostat on, energies every 10 steps), Metal
against CPU fast mode on the same seeds. G has 40 seeds per engine
(4001-4040), B has 12 (4001-4012).

Written and committed before any of these columns was read (only the
foreign works of these tables had been used, for BAR).

Rule. For each observable: the run mean is the mean over all rows with
step > 1,000 of every window (the BAR gate's skip of 100 rows), one
number per replica. Gated: |mean_metal - mean_fast| <= 3 * sqrt(s_f^2/n +
s_m^2/n) for every observable below. Reported, not gated: the same
comparison window by window (5 x 8 tests per system, where one excursion
in a few hundred is expected by chance), and the SD ratios.

Observables: Temp, Tfree, Tfree_solute, Tfree_solvent, Upot, LRF, Upolx
(water polarisation), Ushell.
"""
import argparse
import csv
import json
import math
from pathlib import Path
import statistics as st
import sys

ROOT = Path(__file__).resolve().parents[2]
OBS = ["Temp", "Tfree", "Tfree_solute", "Tfree_solvent", "Upot", "LRF", "Upolx", "Ushell"]
WINDOWS = [f"w{k}" for k in range(5)]


def replica(path):
    sums = {w: [0.0] * len(OBS) for w in WINDOWS}
    counts = dict.fromkeys(WINDOWS, 0)
    with open(path) as f:
        for r in csv.DictReader(f):
            if int(r["step"]) > 1000:
                counts[r["run"]] += 1
                for i, o in enumerate(OBS):
                    sums[r["run"]][i] += float(r[o])
    assert len(set(counts.values())) == 1 and counts["w0"] > 0, counts
    per_window = {w: [s / counts[w] for s in sums[w]] for w in WINDOWS}
    overall = [st.mean(per_window[w][i] for w in WINDOWS) for i in range(len(OBS))]
    return overall, per_window, counts["w0"]


def compare(m, f):
    n = len(m)
    (mm, sm), (mf, sf) = (st.mean(m), st.stdev(m)), (st.mean(f), st.stdev(f))
    se = math.sqrt(sm * sm / n + sf * sf / len(f))
    return {"metal": mm, "metal_sd": sm, "fast": mf, "fast_sd": sf, "diff": mm - mf, "bound": 3 * se,
            "z": (mm - mf) / se, "ok": abs(mm - mf) <= 3 * se}


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--system", default="gapsys", choices=["gapsys", "beutler"])
    args = a.parse_args()
    root = ROOT / ("build/p6" if args.system == "gapsys" else "build/p6_beutler")
    seeds = [s for s in range(4001, 4041) if all((root / f"{e}_{s}" / "done.json").exists() for e in ("metal", "fast"))]
    data, producers, rows = {}, {}, set()
    for e in ("metal", "fast"):
        data[e] = [replica(root / f"{e}_{s}" / "energy_table.csv") for s in seeds]
        rows |= {d[2] for d in data[e]}
        producers[e] = sorted({json.loads((root / f"{e}_{s}" / "done.json").read_text())["producer"]["source"] for s in seeds})
    print(f"{args.system}: {len(seeds)} seeds per engine ({seeds[0]}-{seeds[-1]}), {sorted(rows)} rows per window after the skip; "
          f"producers {producers}")
    out, met = {}, True
    for i, o in enumerate(OBS):
        c = compare([d[0][i] for d in data["metal"]], [d[0][i] for d in data["fast"]])
        met &= c["ok"]
        out[o] = c
        print(f"  {o:14s} metal {c['metal']:12.4f} ± {c['metal_sd']:8.4f}  fast {c['fast']:12.4f} ± {c['fast_sd']:8.4f}  "
              f"diff {c['diff']:9.4f}  bound {c['bound']:8.4f}  z {c['z']:+.2f}{'' if c['ok'] else '  <-- beyond 3 SE'}")
    beyond, windows = [], {}
    for w in WINDOWS:
        for i, o in enumerate(OBS):
            c = compare([d[1][w][i] for d in data["metal"]], [d[1][w][i] for d in data["fast"]])
            windows[f"{w}:{o}"] = c["z"]
            if not c["ok"]:
                beyond.append(f"{w}:{o} z {c['z']:+.2f}")
    zs = list(windows.values())
    print(f"  per window (reported): {len(beyond)} of {len(zs)} beyond 3 SE {beyond}; largest |z| {max(abs(z) for z in zs):.2f}; "
          f"beyond 2 SE: {sum(abs(z) > 2 for z in zs)}")
    print(f"NVT ensemble on {args.system} met: {met}")
    (ROOT / f"docs/results/metal_nvt_ensemble_{args.system}.json").write_text(json.dumps(
        {"criterion": "Tier B NVT ensemble on G/B (scripts/bench/metal_nvt_ensemble.py)", "system": args.system,
         "seeds": seeds, "producers": producers, "observables": out, "per_window_z": windows, "met": met}, indent=1) + "\n")
    sys.exit(0 if met else 1)


if __name__ == "__main__":
    main()
