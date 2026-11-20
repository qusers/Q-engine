"""Metal path assessment figure: docs/results/metal_assessment.png from
metal_assessment_data.json (collect.py). Needs matplotlib and scipy.

  python3 scripts/reference/metal_figure/plot.py
"""
import json, math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "docs/results"
D = json.loads((OUT / "metal_assessment_data.json").read_text())
SURF, TEXT, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e2e2df"
METAL, FAST, EXACT, Q = "#2a78d6", "#1baf7a", "#eda100", "#4a3aa7"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TEXT, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.facecolor": SURF, "figure.facecolor": SURF,
                     "axes.spines.top": False, "axes.spines.right": False, "font.family": "Helvetica Neue"})
color = lambda name: METAL if name.startswith("Metal") else Q if name.startswith("Q") else EXACT if "exact" in name else FAST
marker = lambda name: "D" if name.startswith("Metal") else "s" if name.startswith("Q") else "o"

fig = plt.figure(figsize=(13, 10.5))
gs = fig.add_gridspec(2, 2, hspace=0.42, wspace=0.42, left=0.2, right=0.97, top=0.86, bottom=0.1)
fig.suptitle("Metal GPU path: free energies agree with Q and the CPU code; both shortfalls are borderline",
             x=0.02, ha="left", fontsize=14, fontweight="bold", color=TEXT)
fig.text(0.02, 0.905, "Solvated thrombin, T7.6 protocol (5 λ windows × 5,000 steps), BAR from Q's qfep. "
         "Each dot is one independent replica. Metal: Apple M4, rebased code 510e886 (Q reference ebb00769).",
         ha="left", fontsize=10, color=MUTED)

names = list(D["dg"])
order = names[::-1]

# A: per-replica ΔG with mean and 95% CI
ax = fig.add_subplot(gs[0, 0])
rng = np.random.default_rng(1)
for y, n in enumerate(order):
    v = np.array(D["dg"][n]["bar"])
    ax.scatter(v, y + rng.uniform(-0.18, 0.18, len(v)), s=14, color=color(n), alpha=0.45, lw=0, marker=marker(n))
    m, se = v.mean(), v.std(ddof=1) / math.sqrt(len(v))
    h = stats.t.ppf(0.975, len(v) - 1) * se
    ax.errorbar(m, y + 0.36, xerr=h, fmt=marker(n), color=color(n), ms=7, capsize=3, lw=2, mec="white", mew=0.8)
ax.axvline(np.mean(D["dg"]["Q (10)"]["bar"]), color=Q, lw=1, ls=":", zorder=0)
ax.set_yticks(range(len(order)), order)
ax.set_xlabel("ΔG, BAR (kcal/mol)")
ax.grid(axis="x", color=GRID, lw=0.8); ax.set_axisbelow(True)
ax.set_title("A  Free energy per replica: means agree\n(dots: replicas; marker and bar: mean, 95% CI; dotted: Q mean)",
             loc="left", fontsize=11, color=TEXT)

# B: spread (SD) with 95% CI, and the gate
ax = fig.add_subplot(gs[0, 1])
for y, n in enumerate(order):
    v = np.array(D["dg"][n]["bar"]); k = len(v) - 1; sd = v.std(ddof=1)
    lo, hi = sd * math.sqrt(k / stats.chi2.ppf(0.975, k)), sd * math.sqrt(k / stats.chi2.ppf(0.025, k))
    ax.errorbar(sd, y, xerr=[[sd - lo], [hi - sd]], fmt=marker(n), color=color(n), ms=7, capsize=3, lw=2,
                mec="white", mew=0.8)
    ax.text(hi + 0.04, y, f"{sd:.2f}", va="center", fontsize=9, color=MUTED)
ref = np.std(D["dg"]["CPU exact, Habrok (40)"]["bar"], ddof=1)
floor = 0.63 * ref
ax.axvspan(0, floor, color="#e34948", alpha=0.07, lw=0)
ax.axvline(floor, color="#a92525", lw=1.2, ls="--")
ax.annotate(f"gate: Metal (40) SD ≥ 0.63 × CPU exact SD = {floor:.3f}\nMetal (40): {np.std(D['dg']['Metal, laptop (40)']['bar'], ddof=1):.3f}: ratio 0.62\nmisses by 0.01 (against CPU fast: ratio 0.71, passes)",
            xy=(floor, 0), xytext=(0.75, -1.1), fontsize=9, color=TEXT,
            arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
ax.set_yticks(range(len(order)), order)
ax.set_xlim(0, 2.6); ax.set_ylim(-1.6, len(order) - 0.5)
ax.set_xlabel("Spread across replicas: SD of ΔG (kcal/mol)")
ax.grid(axis="x", color=GRID, lw=0.8); ax.set_axisbelow(True)
ax.set_title("B  Spread: Metal is slightly narrower, not wider\n(SD with 95% CI; shaded: below the gate's lower limit)",
             loc="left", fontsize=11, color=TEXT)

# C: (e) block 9 solute temperature
ax = fig.add_subplot(gs[1, 0])
b = D["block9"]; qlo, qhi = min(b["q"]), max(b["q"])
ax.axhspan(qlo - b["margin"], qhi + b["margin"], color=GRID, alpha=0.6, lw=0)
ax.axhspan(qlo, qhi, color=Q, alpha=0.12, lw=0)
rows = [("Q's 17 reference runs", b["q"], Q, "s"), ("CPU fast, 8 runs (S2)", b["s2_fast"], FAST, "o"),
        ("Metal, 8 runs (S2)", b["s2_metal"], METAL, "D"), ("Metal, the gate's run", [b["metal_prescribed"]], METAL, "D")]
for x, (lab, v, c, mk) in enumerate(rows):
    ax.scatter(x + rng.uniform(-0.12, 0.12, len(v)) * (len(v) > 1), v, s=40 if len(v) == 1 else 24, color=c,
               marker=mk, alpha=0.85, lw=0)
ax.scatter([3], [b["metal_prescribed"]], s=140, facecolor="none", edgecolor="#a92525", lw=1.5)
ax.text(3.15, b["metal_prescribed"], "298.439 K\n0.047 K above\nthe limit", va="center", fontsize=9, color=TEXT)
ax.text(-0.45, qhi + b["margin"] + 0.01, f"allowed upper limit {qhi + b['margin']:.3f}", fontsize=8.5, color=MUTED, va="bottom")
ax.text(2.55, (qlo + qhi) / 2, "Q's range\n(narrowest of\nall late blocks)", fontsize=8.5, color=Q, va="center")
ax.set_xticks(range(len(rows)), [r[0].replace(", ", ",\n") for r in rows], fontsize=9)
ax.set_xlim(-0.5, 3.9); ax.set_ylim(297.68, 298.5)
ax.set_ylabel("Solute temperature, mean of block 9 (K)")
ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
ax.set_title("C  Gate (e): the one miss of 210 checks\n(grey: allowed band = Q's range ± margin; CPU runs also leave Q's range)",
             loc="left", fontsize=11, color=TEXT)

# D: S3 paired Metal - CPU differences relative to the 3-SE bound
ax = fig.add_subplot(gs[1, 1])
s3 = D["s3"][::-1]
ax.axvspan(-1, 1, color=GRID, alpha=0.6, lw=0)
ax.axvline(0, color=MUTED, lw=0.8)
for y, (name, d, bound) in enumerate(s3):
    ax.plot([0, d / bound], [y, y], color=METAL, lw=1.5, alpha=0.5)
    ax.plot(d / bound, y, "D", color=METAL, ms=7, mec="white", mew=0.8)
ax.set_yticks(range(len(s3)), [n.replace("tfree", "T").replace("_", " ") for n, _, _ in s3], fontsize=9)
ax.set_xlim(-1.6, 1.6)
ax.set_xlabel("Metal − CPU fast, run-mean difference ÷ allowed bound (3 SE)\n|value| < 1 passes")
ax.grid(axis="x", color=GRID, lw=0.8); ax.set_axisbelow(True)
ax.set_title("D  Same 16 starts as Q, Metal vs CPU: no shift\n(S3: 10 observables plus the failing block)",
             loc="left", fontsize=11, color=TEXT)

fig.text(0.02, 0.012, "Sources: docs/results/thrombin_dg*.json (branch metal; thrombin_dg_hpc2.json on main), "
         "reference/system/solvated/thrombin_relaxed.json, metal_gate S1/S2 and S3 output. "
         "CIs: t for means, χ² for SDs.", fontsize=8, color=MUTED)
for ext in ("png",):
    fig.savefig(OUT / f"metal_assessment.{ext}", dpi=150)
print(OUT / "metal_assessment.png")
