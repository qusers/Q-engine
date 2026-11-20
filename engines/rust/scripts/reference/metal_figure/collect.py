"""Collect the data behind docs/results/metal_assessment.png into
docs/results/metal_assessment_data.json (needs the re-evaluation logs
build/reeval_s12.log and build/reeval_s3.log; see docs/metal.md).

  python3 -I scripts/reference/metal_figure/collect.py
"""
import json, re
from pathlib import Path
R = Path(__file__).resolve().parents[3]
M = R
res = R / "docs/results"
def reps(path, engine=None):
    d = json.loads(Path(path).read_text())["replicas"]
    return [r for r in d if engine is None or r["engine"] == engine]
out = {"dg": {}}
pick = lambda rs: {"bar": [r["bar"] for r in rs], "zwanzig": [r["zwanzig"] for r in rs]}
out["dg"]["Q (10)"] = pick(reps(res / "thrombin_dg.json", "q"))
out["dg"]["CPU exact, Habrok (40)"] = pick(reps(res / "thrombin_dg_hpc.json", "rustfep"))
out["dg"]["CPU fast, Habrok (40)"] = pick(reps(res / "thrombin_dg_hpc.json", "rustfep_fast"))
out["dg"]["CPU fast, Habrok later code (40)"] = pick(reps(M / "docs/results/thrombin_dg_hpc2.json", "rustfep_fast"))
out["dg"]["CPU fast, laptop (12)"] = pick(reps(res / "thrombin_dg_fast_12.json"))
out["dg"]["Metal, laptop (12)"] = pick(reps(res / "thrombin_dg_metal.json"))
out["dg"]["Metal, laptop (40)"] = pick(reps(res / "thrombin_dg_metal_hpc.json"))
# (e): block 9 solute temperature
meta = json.loads((R / "reference/system/solvated/thrombin_relaxed.json").read_text())
o = meta["observables"].index("tfree_solute")
out["block9"] = {"q": [run[9][o] for run in meta["block_means"]], "metal_prescribed": 298.4386710657543,
                 "margin": 0.23451051829125108}
s2 = (R / "build/reeval_s12.log").read_text()
for name in ("fast", "metal"):
    line = re.search(rf"S2 block 9 tfree_solute, {name}\s+seeds 1-8: (.*)", s2).group(1)
    out["block9"][f"s2_{name}"] = [float(v) for v in line.split()]
# S3 paired differences (metal - fast), as a fraction of the 3-SE bound
s3 = (R / "build/reeval_s3.log").read_text()
out["s3"] = [(m.group(1), float(m.group(2)), float(m.group(3)))
             for m in re.finditer(r"S3 (\w+)\s+run means, metal - fast: ([-+\d.]+) \(SD [\d.]+\); \|d\| <= ([\d.]+)", s3)]
m = re.search(r"S3 block  9 tfree_solute: .* d ([-+\d.]+) \(SD [\d.]+\) vs ([\d.]+)", s3)
out["s3"].append(("tfree_solute, block 9", float(m.group(1)), float(m.group(2))))
(R / "docs/results/metal_assessment_data.json").write_text(json.dumps(out, indent=1))
print({k: len(v["bar"]) for k, v in out["dg"].items()}, len(out["s3"]))
