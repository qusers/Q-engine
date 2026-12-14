"""Dashboard of Metal campaign 2 and the T16 thrombin campaign.

  python3 scripts/bench/metal_dashboard.py            # writes docs/results/metal_dashboard.html

Reads only committed result files (docs/results/) and writes one
self-contained HTML file: data inline, charts drawn as SVG by the page's
own script, no network access. The numbers are recomputed here from the
per-replicate values; the criteria table repeats the verdicts recorded in
docs/metal-12x.md and docs/fe-new-features.md.
"""
import csv
import json
import math
from pathlib import Path
import statistics as st

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / "docs/results"
OUT = R / "metal_dashboard.html"
LEGS = ("1.water", "2.protein")


def ms(v):
    return [st.mean(v), st.stdev(v) / math.sqrt(len(v))]


def kendall(x, y):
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


def data():
    ref = json.loads((R / "thrombin_t15_softcore.json").read_text())
    t14 = json.loads((R / "thrombin_t14_fire.json").read_text())
    rep = {"q": {}, "cpu": {}, "metal": {}}
    for l in ref["legs"]:
        rep["q"][l["leg"], l["edge"]] = l["q"]
        rep["cpu"][l["leg"], l["edge"]] = l["rustfep"]
    for r in csv.DictReader(open(R / "thrombin_t16_metal.csv")):
        rep["metal"].setdefault((r["leg"], r["edge"]), []).append(float(r["dg_kcal"]))
    exp = {e["edge"]: e["exp"] for e in ref["edges"]}
    names = sorted(exp)
    edges, legs = [], []
    for n in names:
        row = {"edge": n[4:].replace("_", "→"), "exp": exp[n]}
        for a in rep:
            (w, sw), (p, sp) = ms(rep[a]["1.water", n]), ms(rep[a]["2.protein", n])
            row[a] = [p - w, math.hypot(sw, sp)]
        edges.append(row)
        for leg in LEGS:
            row = {"edge": n[4:].replace("_", "→"), "leg": leg[2:]}
            for a in rep:
                row[a] = ms(rep[a][leg, n])
                row[a + "_reps"] = rep[a][leg, n]
            legs.append(row)
    stats = {}
    for a in rep:
        y, x = [e[a][0] for e in edges], [e["exp"] for e in edges]
        err = [p - q for p, q in zip(y, x)]
        stats[a] = {"rmse": math.sqrt(st.mean(v * v for v in err)), "mue": st.mean(abs(v) for v in err),
                    "tau": kendall(y, x), "mse": st.mean(err)}

    def shift(a, b, leg):
        d = [st.mean(rep[a][leg, n]) - st.mean(rep[b][leg, n]) for n in names]
        se = math.sqrt(sum(st.variance(rep[a][leg, n]) / 5 + st.variance(rep[b][leg, n]) / 5 for n in names)) / len(names)
        return [st.mean(d), se, sum(v > 0 for v in d)]

    def ddg_shift(a, b):
        d = [x[a][0] - x[b][0] for x in edges]
        se = math.sqrt(sum(x[a][1] ** 2 + x[b][1] ** 2 for x in edges)) / len(edges)
        return [st.mean(d), se, sum(v > 0 for v in d)]

    shifts = {"metal_q": {"water": shift("metal", "q", "1.water"), "protein": shift("metal", "q", "2.protein"),
                          "ddg": ddg_shift("metal", "q")},
              "cpu_q": {"water": shift("cpu", "q", "1.water"), "protein": shift("cpu", "q", "2.protein"),
                        "ddg": ddg_shift("cpu", "q")},
              "metal_cpu": {"water": shift("metal", "cpu", "1.water"), "protein": shift("metal", "cpu", "2.protein"),
                            "ddg": ddg_shift("metal", "cpu")}}
    # T14 -> T15/T16 movement of each arm (standard soft-core -> Gapsys), per leg type.
    q14 = {(l["leg"], l["edge"]): l["q"] for l in t14["legs"]}
    c14 = {(l["leg"], l["edge"]): l["rustfep"] for l in t14["legs"]}

    def move(new, old, leg):
        d = [st.mean(new[leg, n]) - st.mean(old[leg, n]) for n in names]
        se = math.sqrt(sum(st.variance(new[leg, n]) / 5 + st.variance(old[leg, n]) / 5 for n in names)) / len(names)
        return [st.mean(d), se]

    history = [{"arm": "Fortran: T15 − T14", "key": "q", "water": move(rep["q"], q14, "1.water"),
                "protein": move(rep["q"], q14, "2.protein")},
               {"arm": "rustFEP CPU: T15 − T14", "key": "cpu", "water": move(rep["cpu"], c14, "1.water"),
                "protein": move(rep["cpu"], c14, "2.protein")},
               {"arm": "Metal T16 − rustFEP CPU T14", "key": "metal", "water": move(rep["metal"], c14, "1.water"),
                "protein": move(rep["metal"], c14, "2.protein")}]
    d4 = [float(r["dg_kcal"]) for r in csv.DictReader(open(R / "thrombin_t16b_d4_metal.csv"))]
    leg67 = ("2.protein", "FEP_6e_7a")
    strip = [{"arm": "Metal, 15 new seeds (D4)", "key": "metal", "v": d4},
             {"arm": "Metal, T16's five", "key": "metal", "v": rep["metal"][leg67]},
             {"arm": "Fortran, T15", "key": "q", "v": rep["q"][leg67]},
             {"arm": "rustFEP CPU, T15", "key": "cpu", "v": rep["cpu"][leg67]}]
    d6 = list(csv.DictReader(open(R / "thrombin_t16b_d6_eq1.csv")))
    stalled = {(r["edge"], r["replicate"], r["engine"]): int(r["hot_atom_lines"]) > 0 for r in d6}
    pairs = sorted({(e, k) for e, k, _ in stalled})
    fire = {"both": sum(stalled[e, k, "metal"] and stalled[e, k, "cpu_fast"] for e, k in pairs),
            "metal_only": sum(stalled[e, k, "metal"] and not stalled[e, k, "cpu_fast"] for e, k in pairs),
            "cpu_only": sum(stalled[e, k, "cpu_fast"] and not stalled[e, k, "metal"] for e, k in pairs), "n": len(pairs)}
    b1 = json.loads((R / "bench_s4_bl_record.json").read_text())["results"]
    b2 = json.loads((R / "bench_s4_c2_neq_record.json").read_text())["results"]
    b0 = json.loads((R / "bench_s3_record.json").read_text())["results"]
    g = lambda d, k: [d[k]["median_ms"], d[k]["min_ms"], d[k]["max_ms"]]
    speed = [{"system": "Gapsys", "metal": g(b1, "gapsys:m10@s4"), "cpu": g(b0, "gapsys:f10@s3"), "note": "CPU from the session of record"},
             {"system": "Beutler", "metal": g(b1, "beutler:m10@s4"), "cpu": g(b1, "beutler:f10@s4")},
             {"system": "Linear", "metal": g(b1, "linear:m10@s4"), "cpu": g(b1, "linear:f10@s4")},
             {"system": "Gapsys NEQ", "metal": g(b2, "gapsys_neq:m10@s4"), "cpu": g(b2, "gapsys_neq:f10@s4")},
             {"system": "Linear NEQ", "metal": g(b2, "linear_neq:m10@s4"), "cpu": g(b2, "linear_neq:f10@s4")},
             {"system": "Previous kept Metal binary (Gapsys)", "metal": g(b1, "gapsys:m10@inc9"), "cpu": None}]
    t16 = json.loads((R / "thrombin_t16_metal.json").read_text())
    worst = max(t16["against_q"]["legs"], key=lambda l: abs(l["z"]))
    return {"edges": edges, "legs": legs, "stats": stats, "shifts": shifts, "history": history, "strip": strip,
            "fire": fire, "speed": speed, "legs_beyond_3": t16["against_q"]["legs_beyond_3"],
            "worst_leg": {"leg": worst["leg"][2:], "edge": worst["edge"][4:].replace("_", "→"), "z": worst["z"]},
            "replicates": sum(len(v) for v in rep["metal"].values())}


CRITERIA = [
    ("Speed: Gapsys at most 0.270 ms/step (2× the previous binary)", "met", "0.256–0.257 ms/step in two valid sessions"),
    ("Beutler and linear at a comparable multiple of their CPU mode", "met", "8.4× and 7.0×, against 8.1× for Gapsys"),
    ("CPU modes not slower, outputs unchanged", "met", "byte-identical to the previous increments"),
    ("Forces within bounds of the f64 CPU code, every step (G, B, L)", "met", "relative RMS 2e-6 (bound 1e-5)"),
    ("Deterministic: runs, threads, batch sizes, output intervals", "met", "byte-identical; one regression found and repaired (F2)"),
    ("Sampling gates on the final binary: drift, 12-seed BAR, NVT ensemble (G, B, L)", "met", "the Beutler BAR gate is weak (bound 4.4 kcal/mol)"),
    ("NEQ switching: BAR within 3 SE of CPU fast mode", "met", "coarse test (bounds 1.2 and 1.6 kcal/mol)"),
    ("T16 (a) all 140 replicates complete", "met", "140 of 140"),
    ("T16 (b) every leg within 3 SE of Fortran", "not met", "protein 6e→7a at z +3.60; 15 new replicates give z +1.07"),
    ("T16 (c) every edge ΔΔG within 3 SE of Fortran", "met", "largest z +2.25"),
    ("T16 (d) mean ΔΔG shift within 3 SE", "met", "+0.59 ± 0.26 kcal/mol, z 2.30"),
    ("T16 (e) every production window on the GPU path", "met", "no rollback in any production window"),
    ("Restart continuity (Metal within 10× CPU fast mode)", "not met", "6e-6 Å against 4e-7 Å; a reproducibility bound, physically negligible"),
    ("1 ns run: memory and speed stable within 5 %", "not met", "first run on a loaded machine (+6 %); idle repeat inside both bounds"),
    ("SHAKE long-run constraint criterion", "not met", "my criterion was mis-specified twice; one-step parity is gated"),
    ("Periodic boundaries on the GPU path", "not built", "written assessment only"),
    ("Sampling gates on the Q-bonded systems", "met", "drift on all three; BAR and NVT ensemble on Gapsys and Beutler (BAR gates weak)"),
    ("Multi-replica runs at 1.25× the better control", "not met", "0.91–0.93× five concurrent processes; not merged"),
]

PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>rustFEP Metal path: campaign 2 and the T16 thrombin campaign</title>
<style>
:root{--surface:#fcfcfb;--panel:#ffffff;--text:#0b0b0b;--muted:#52514e;--grid:#e2e2df;--metal:#2a78d6;--q:#eb6834;--cpu:#128a5f;--band:#f1f1ee;--bad:#a92525;--ok:#1b6b3a}
@media (prefers-color-scheme: dark){:root{--surface:#1a1a19;--panel:#222221;--text:#ffffff;--muted:#c3c2b7;--grid:#3a3a37;--metal:#3987e5;--q:#d95926;--cpu:#199e70;--band:#262624;--bad:#f3aaa9;--ok:#7fd3a0}}
*{box-sizing:border-box}body{margin:0;background:var(--surface);color:var(--text);font:15px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",Helvetica,Arial,sans-serif}
main{max-width:1180px;margin:0 auto;padding:28px 20px 60px}
h1{font-size:26px;line-height:1.25;margin:0 0 6px}h2{font-size:19px;margin:44px 0 4px}h3{font-size:15px;margin:0 0 2px}
p{margin:6px 0}.sub{color:var(--muted);max-width:860px}.note{color:var(--muted);font-size:13px}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:12px;margin:20px 0 4px}
.tile{background:var(--panel);border:1px solid var(--grid);border-radius:8px;padding:12px 14px}
.tile b{display:block;font-size:24px;line-height:1.2}.tile span{color:var(--muted);font-size:13px}
.grid3{display:grid;grid-template-columns:repeat(auto-fit,minmax(330px,1fr));gap:14px;margin-top:12px}
.grid2{display:grid;grid-template-columns:repeat(auto-fit,minmax(480px,1fr));gap:14px;margin-top:12px}
.card{background:var(--panel);border:1px solid var(--grid);border-radius:8px;padding:14px 14px 8px}
.card p{font-size:13px;color:var(--muted);margin:0 0 6px}
svg{display:block;width:100%;height:auto}svg text{fill:var(--muted);font-size:12px}svg .lab{fill:var(--text);font-size:12px}
.legend{display:flex;flex-wrap:wrap;gap:14px;font-size:13px;color:var(--muted);margin:8px 0 0}.legend i{display:inline-block;width:11px;height:11px;margin-right:5px;vertical-align:-1px}
table{border-collapse:collapse;width:100%;font-size:13.5px;margin-top:10px}th,td{text-align:left;padding:6px 10px;border-bottom:1px solid var(--grid);vertical-align:top}
th{color:var(--muted);font-weight:600}td.n,th.n{text-align:right;font-variant-numeric:tabular-nums}
.s{font-weight:600;white-space:nowrap}.s.met{color:var(--ok)}.s.not{color:var(--bad)}.s.open{color:var(--muted)}
#tip{position:fixed;pointer-events:none;background:var(--text);color:var(--surface);padding:6px 9px;border-radius:5px;font-size:12.5px;line-height:1.4;display:none;max-width:280px;z-index:9}
ol.dec li{margin:10px 0;max-width:900px}details{margin-top:10px}summary{cursor:pointer;color:var(--muted)}
</style></head><body><main>
<h1>Metal runs the thrombin FEP protocol 7–8× faster than the CPU and agrees with the CPU code; against Fortran one leg of 28 is outside the bound</h1>
<p class="sub">rustFEP's Metal GPU path, branch <code>perf/metal-12x</code>. Thrombin sphere, 7,897 atoms, Apple M4. Campaign T16: 14 edges × 2 legs × 5 replicates on Metal, compared with the stored Fortran (Q) and rustFEP CPU values of campaign T15. All energies in kcal/mol; error bars are one standard error of five replicates unless stated.</p>
<div class="tiles" id="tiles"></div>

<h2>Against experiment, the three engines perform alike</h2>
<p class="sub">Calculated ΔΔG (protein leg minus water leg) against experiment for the 14 edges. The grey band is ±1 kcal/mol around perfect agreement. Metal's higher RMSE comes mainly from two edges, 6e→7a and 6b→1b.</p>
<div class="grid3" id="vsexp"></div>

<h2>Against each other: Metal follows the CPU code; both sit slightly above Fortran</h2>
<p class="sub">Edge ΔΔG of one engine against another. Points above the diagonal mean the engine on the vertical axis gives the larger ΔΔG.</p>
<div class="grid3" id="vseach"></div>

<h2>The difference from Fortran sits in the protein legs</h2>
<p class="sub">Per-leg ΔG difference from Fortran, with its combined standard error. Water legs scatter around zero; protein legs lean positive for both rustFEP engines. The two comparisons share the same five Fortran replicates, so they are not independent confirmations of each other.</p>
<div class="legend"><span><i style="background:var(--metal);border-radius:50%"></i>Metal − Fortran</span><span><i style="background:var(--cpu)"></i>rustFEP CPU − Fortran</span></div>
<div class="grid2" id="legs"></div>
<div class="grid2">
<div class="card"><h3>Mean difference over the 14 edges</h3><p>Positive means above the reference. ± is one standard error.</p><table id="shifts"></table></div>
<div class="card"><h3>Which engine moved between campaigns?</h3><p>Mean change of the leg ΔG from T14 (standard soft-core) to T15/T16 (Gapsys soft-core). A leg's free energy should not depend on the soft-core form. Chosen after seeing the data: a lead, not a conclusion.</p><div id="hist"></div></div>
</div>

<h2>The leg that failed the bound was an unlucky draw of five</h2>
<p class="sub">Protein leg 6e→7a, every replicate. T16's five Metal replicates all landed high. Fifteen further Metal replicates with new seeds, same engine and inputs, spread over the same range as Fortran and the CPU code. Short bars mark the means.</p>
<div class="card" id="strip"></div>

<h2>Speed</h2>
<p class="sub">Milliseconds per MD step, median of 7 interleaved rounds on an idle machine; whiskers show the range. CPU is rustFEP's fast mode on 10 threads.</p>
<div class="legend"><span><i style="background:var(--metal)"></i>Metal</span><span><i style="background:var(--grid)"></i>CPU fast mode, 10 threads</span></div>
<div class="card" id="speed"></div>

<h2>Criteria</h2>
<p class="sub">Every criterion was written and committed before its result was looked at. None was changed to pass.</p>
<table id="crit"></table>

<h2>What needs your decision</h2>
<ol class="dec">
<li><b>Decided by the user, 2026-12-13:</b> T16 (b) is accepted as recorded and explained by the fifteen extra replicates; the branch goes to <code>main</code>. The questions below are kept as they were put. <b>Is the T16 result acceptable?</b> You set the rule that every leg must be within 3 SE of Fortran. One leg is not. The fifteen extra replicates show it was a draw of five, but they do not turn the recorded result into a pass, and I cannot waive a gate you set.</li>
<li><b>Does the protein-leg difference from Fortran need resolving before this merges?</b> It is about +0.4 kcal/mol, shared by Metal and the CPU code, so it is a rustFEP-against-Fortran question and not a Metal one. On the one protein leg compared directly, rustFEP's exact mode is bit-identical to serial Fortran. Settling the rest needs more Fortran replicates, or a serial-against-MPI Fortran check, on the cluster.</li>
<li><b>Three follow-up fixes</b> (PRs #53, #54, #52: restart continuity on CPU and Metal, faster NEQ). Each changes the exact numbers of runs this evidence rests on, so each needs its own timing and sampling checks. #53 also moves a CPU default away from Q's behaviour.</li>
<li><b>The minimiser sometimes stalls</b> on protein inputs (issue #55): <span id="firetxt"></span>. Investigate now or later?</li>
</ol>

<details><summary>Data table: ΔΔG per edge (mean ± SE)</summary><table id="etab"></table></details>
<p class="note" style="margin-top:28px">Sources: <code>docs/results/thrombin_t16_metal.csv</code> (Metal, per replicate), <code>thrombin_t15_softcore.json</code> (Fortran and rustFEP CPU replicates, experimental values), <code>thrombin_t14_fire.json</code>, <code>thrombin_t16b_d4_metal.csv</code>, <code>thrombin_t16b_d6_eq1.csv</code>, <code>bench_s3_record.json</code>, <code>bench_s4_bl_record.json</code>, <code>bench_s4_c2_neq_record.json</code>. Generated by <code>scripts/bench/metal_dashboard.py</code>. The T16 inputs were regenerated on this machine by the T15 recipe and could not be compared with the originals. Full record: <code>docs/metal-12x.md</code>, <code>docs/fe-new-features.md</code>.</p>
</main><div id="tip"></div>
<script>
const D=__DATA__, CRIT=__CRIT__;
const NAME={metal:"Metal",q:"Fortran",cpu:"rustFEP CPU"}, COL={metal:"var(--metal)",q:"var(--q)",cpu:"var(--cpu)"};
const NS="http://www.w3.org/2000/svg", tip=document.getElementById("tip");
const f2=v=>(v<0?"−":"")+Math.abs(v).toFixed(2), sg=v=>(v>=0?"+":"−")+Math.abs(v).toFixed(2);
function el(n,a,p,t){const e=document.createElementNS(NS,n);for(const k in a)e.setAttribute(k,a[k]);if(t!==undefined)e.textContent=t;if(p)p.appendChild(e);return e}
function hover(e,html){e.addEventListener("mousemove",ev=>{tip.innerHTML=html;tip.style.display="block";tip.style.left=Math.min(ev.clientX+14,innerWidth-290)+"px";tip.style.top=(ev.clientY+14)+"px"});e.addEventListener("mouseleave",()=>tip.style.display="none")}
function mark(g,shape,x,y,col,r){if(shape==="sq")return el("rect",{x:x-r,y:y-r,width:2*r,height:2*r,fill:col,stroke:"var(--panel)","stroke-width":1},g);if(shape==="tri")return el("path",{d:`M${x},${y-r*1.25}L${x+r*1.15},${y+r*0.9}L${x-r*1.15},${y+r*0.9}Z`,fill:col,stroke:"var(--panel)","stroke-width":1},g);return el("circle",{cx:x,cy:y,r:r,fill:col,stroke:"var(--panel)","stroke-width":1},g)}
const SHAPE={metal:"circ",q:"tri",cpu:"sq"};
function card(parent,title,sub){const c=document.createElement("div");c.className="card";c.innerHTML=`<h3>${title}</h3><p>${sub||""}</p>`;parent.appendChild(c);return c}
function scatter(parent,title,sub,xk,yk,xl,yl,band){
  const c=card(parent,title,sub),W=360,H=340,m={l:46,r:12,t:8,b:40},lo=-3.5,hi=6.5;
  const s=el("svg",{viewBox:`0 0 ${W} ${H}`,role:"img","aria-label":title},c);
  const X=v=>m.l+(v-lo)/(hi-lo)*(W-m.l-m.r),Y=v=>H-m.b-(v-lo)/(hi-lo)*(H-m.t-m.b);
  if(band)el("path",{d:`M${X(lo)},${Y(lo+1)}L${X(hi-1)},${Y(hi)}L${X(hi)},${Y(hi)}L${X(hi)},${Y(hi-1)}L${X(lo+1)},${Y(lo)}L${X(lo)},${Y(lo)}Z`,fill:"var(--band)"},s);
  for(let v=-2;v<=6;v+=2){el("line",{x1:X(v),x2:X(v),y1:Y(lo),y2:Y(hi),stroke:"var(--grid)"},s);el("line",{x1:X(lo),x2:X(hi),y1:Y(v),y2:Y(v),stroke:"var(--grid)"},s);el("text",{x:X(v),y:H-m.b+15,"text-anchor":"middle"},s,f2(v));el("text",{x:m.l-7,y:Y(v)+4,"text-anchor":"end"},s,f2(v))}
  el("line",{x1:X(lo),y1:Y(lo),x2:X(hi),y2:Y(hi),stroke:"var(--muted)","stroke-dasharray":"4 3"},s);
  el("text",{x:(m.l+W-m.r)/2,y:H-6,"text-anchor":"middle"},s,xl);el("text",{x:13,y:(m.t+H-m.b)/2,"text-anchor":"middle",transform:`rotate(-90 13 ${(m.t+H-m.b)/2})`},s,yl);
  const far=D.edges.map(e=>({e,d:Math.abs((yk==="exp"?e.exp:e[yk][0])-(xk==="exp"?e.exp:e[xk][0]))})).sort((a,b)=>b.d-a.d).slice(0,2).map(o=>o.e.edge);
  D.edges.forEach(e=>{const xv=xk==="exp"?e.exp:e[xk][0],xe=xk==="exp"?0:e[xk][1],yv=e[yk][0],ye=e[yk][1],g=el("g",{},s);
    el("line",{x1:X(xv),x2:X(xv),y1:Y(yv-ye),y2:Y(yv+ye),stroke:COL[yk],"stroke-width":1.5,opacity:.55},g);
    if(xe)el("line",{x1:X(xv-xe),x2:X(xv+xe),y1:Y(yv),y2:Y(yv),stroke:COL[yk],"stroke-width":1.5,opacity:.55},g);
    mark(g,SHAPE[yk],X(xv),Y(yv),COL[yk],4.5);el("circle",{cx:X(xv),cy:Y(yv),r:11,fill:"transparent"},g);
    if(far.includes(e.edge))el("text",{x:X(xv)+8,y:Y(yv)-7,class:"lab"},s,e.edge);
    hover(g,`<b>${e.edge}</b><br>${yl}: ${f2(yv)} ± ${ye.toFixed(2)}<br>${xl}: ${f2(xv)}${xe?" ± "+xe.toFixed(2):""}`)});
}
function legPlot(parent,leg){
  const rows=D.legs.filter(l=>l.leg===leg).map(l=>({edge:l.edge,m:[l.metal[0]-l.q[0],Math.hypot(l.metal[1],l.q[1])],c:[l.cpu[0]-l.q[0],Math.hypot(l.cpu[1],l.q[1])]})).sort((a,b)=>b.m[0]-a.m[0]);
  const c=card(parent,leg==="water"?"Water legs":"Protein legs","ΔG minus Fortran's ΔG, sorted by the Metal difference"),W=540,rh=22,m={l:62,r:14,t:6,b:34},H=m.t+m.b+rows.length*rh,lo=-3,hi=4;
  const s=el("svg",{viewBox:`0 0 ${W} ${H}`,role:"img","aria-label":leg+" leg differences from Fortran"},c),X=v=>m.l+(v-lo)/(hi-lo)*(W-m.l-m.r);
  for(let v=-3;v<=4;v++){el("line",{x1:X(v),x2:X(v),y1:m.t,y2:H-m.b,stroke:v===0?"var(--muted)":"var(--grid)"},s);el("text",{x:X(v),y:H-m.b+15,"text-anchor":"middle"},s,sg(v).replace("+0.00","0").replace(".00",""))}
  el("text",{x:(m.l+W-m.r)/2,y:H-4,"text-anchor":"middle"},s,"difference from Fortran, kcal/mol");
  rows.forEach((r,i)=>{const y=m.t+i*rh+rh/2;el("text",{x:m.l-8,y:y+4,"text-anchor":"end",class:"lab"},s,r.edge);
    [["c","cpu",5],["m","metal",-5]].forEach(([k,a,dy])=>{const g=el("g",{},s),v=r[k];el("line",{x1:X(v[0]-v[1]),x2:X(v[0]+v[1]),y1:y+dy,y2:y+dy,stroke:COL[a],"stroke-width":1.5,opacity:.6},g);mark(g,SHAPE[a],X(v[0]),y+dy,COL[a],4);el("rect",{x:X(v[0])-10,y:y+dy-7,width:20,height:14,fill:"transparent"},g);
      hover(g,`<b>${leg} ${r.edge}</b><br>${NAME[a]} − Fortran: ${sg(v[0])} ± ${v[1].toFixed(2)} (z ${sg(v[0]/v[1])})`)})});
}
function histPlot(parent){
  const W=520,rh=30,hd=26,m={l:190,r:14,t:4,b:30},rows=D.history,H=m.t+m.b+2*hd+rows.length*2*rh,lo=-1,hi=0.6;
  const s=el("svg",{viewBox:`0 0 ${W} ${H}`,role:"img","aria-label":"Change of leg free energies between campaigns"},parent),X=v=>m.l+(v-lo)/(hi-lo)*(W-m.l-m.r);
  [-1,-0.5,0,0.5].forEach(v=>{el("line",{x1:X(v),x2:X(v),y1:m.t,y2:H-m.b,stroke:v===0?"var(--muted)":"var(--grid)"},s);el("text",{x:X(v),y:H-m.b+15,"text-anchor":"middle"},s,v===0?"0":sg(v))});
  el("text",{x:(m.l+W-m.r)/2,y:H-2,"text-anchor":"middle"},s,"mean change, kcal/mol");
  let i=0;["protein","water"].forEach((leg,gi)=>{const top=m.t+gi*hd+i*rh;el("text",{x:8,y:top+17,class:"lab","font-weight":600},s,leg==="protein"?"Protein legs":"Water legs");
    rows.forEach(r=>{const y=m.t+(gi+1)*hd+i*rh+rh/2,v=r[leg],g=el("g",{},s);el("text",{x:m.l-8,y:y+4,"text-anchor":"end"},s,r.arm);
      el("line",{x1:X(v[0]-v[1]),x2:X(v[0]+v[1]),y1:y,y2:y,stroke:COL[r.key],"stroke-width":1.5,opacity:.6},g);mark(g,SHAPE[r.key],X(v[0]),y,COL[r.key],4.5);el("rect",{x:X(v[0])-10,y:y-8,width:20,height:16,fill:"transparent"},g);
      el("text",{x:X(v[0]+v[1])+6,y:y+4,class:"lab"},s,sg(v[0]));hover(g,`<b>${r.arm}</b>, ${leg} legs<br>${sg(v[0])} ± ${v[1].toFixed(2)} (z ${sg(v[0]/v[1])})`);i++})});
}
function stripPlot(parent){
  const W=1100,rh=38,m={l:210,r:150,t:8,b:36},rows=D.strip,H=m.t+m.b+rows.length*rh,lo=6,hi=12.5;
  const s=el("svg",{viewBox:`0 0 ${W} ${H}`,role:"img","aria-label":"Replicates of protein leg 6e to 7a"},parent),X=v=>m.l+(v-lo)/(hi-lo)*(W-m.l-m.r);
  for(let v=6;v<=12;v++){el("line",{x1:X(v),x2:X(v),y1:m.t,y2:H-m.b,stroke:"var(--grid)"},s);el("text",{x:X(v),y:H-m.b+15,"text-anchor":"middle"},s,v)}
  el("text",{x:(m.l+W-m.r)/2,y:H-4,"text-anchor":"middle"},s,"ΔG of the protein leg 6e→7a, kcal/mol");
  rows.forEach((r,i)=>{const y=m.t+i*rh+rh/2,n=r.v.length,mean=r.v.reduce((a,b)=>a+b)/n,se=Math.sqrt(r.v.reduce((a,b)=>a+(b-mean)**2,0)/(n-1)/n);
    el("text",{x:m.l-10,y:y+4,"text-anchor":"end",class:"lab"},s,r.arm);
    r.v.forEach(v=>{const g=el("g",{},s);const k=mark(g,SHAPE[r.key],X(v),y,COL[r.key],5);k.setAttribute("opacity",.75);el("circle",{cx:X(v),cy:y,r:10,fill:"transparent"},g);hover(g,`${r.arm}<br>ΔG ${v.toFixed(2)}`)});
    el("line",{x1:X(mean),x2:X(mean),y1:y-13,y2:y+13,stroke:"var(--text)","stroke-width":2.5},s);
    el("text",{x:W-m.r+10,y:y+4,class:"lab"},s,`${mean.toFixed(2)} ± ${se.toFixed(2)}  (n ${n})`)});
}
function speedPlot(parent){
  const W=1100,rh=44,m={l:250,r:120,t:6,b:34},rows=D.speed,H=m.t+m.b+rows.length*rh,hi=2.8;
  const s=el("svg",{viewBox:`0 0 ${W} ${H}`,role:"img","aria-label":"Milliseconds per step, Metal and CPU"},parent),X=v=>m.l+v/hi*(W-m.l-m.r);
  for(let v=0;v<=2.5;v+=0.5){el("line",{x1:X(v),x2:X(v),y1:m.t,y2:H-m.b,stroke:"var(--grid)"},s);el("text",{x:X(v),y:H-m.b+15,"text-anchor":"middle"},s,v.toFixed(1))}
  el("text",{x:(m.l+W-m.r)/2,y:H-4,"text-anchor":"middle"},s,"ms per step (lower is faster)");
  rows.forEach((r,i)=>{const y=m.t+i*rh;el("text",{x:m.l-10,y:y+rh/2+4,"text-anchor":"end",class:"lab"},s,r.system);
    [["cpu","var(--grid)",23],["metal","var(--metal)",7]].forEach(([k,col,dy])=>{const v=r[k];if(!v)return;const g=el("g",{},s);el("rect",{x:X(0),y:y+dy,width:X(v[0])-X(0),height:13,fill:col,rx:2},g);el("line",{x1:X(v[1]),x2:X(v[2]),y1:y+dy+6.5,y2:y+dy+6.5,stroke:"var(--text)","stroke-width":1.5},g);
      el("text",{x:X(v[2])+7,y:y+dy+11,class:"lab"},s,v[0].toFixed(3)+(k==="metal"&&r.cpu?`   ${(r.cpu[0]/v[0]).toFixed(1)}× faster`:""));hover(g,`<b>${r.system}</b>, ${k==="metal"?"Metal":"CPU fast, 10 threads"}<br>median ${v[0].toFixed(3)} ms/step (range ${v[1].toFixed(3)}–${v[2].toFixed(3)})${r.note&&k==="cpu"?"<br>"+r.note:""}`)})});
}
// tiles
const S=D.shifts,sp=D.speed[0],T=[[sp.metal[0].toFixed(3)+" ms",`per step on Gapsys, ${(sp.cpu[0]/sp.metal[0]).toFixed(1)}× the best CPU mode`],[`${D.replicates} of 140`,"T16 replicates completed, every production window on the GPU"],[`${D.legs_beyond_3} of 28`,`legs beyond 3 SE of Fortran (${D.worst_leg.leg} ${D.worst_leg.edge}, z ${sg(D.worst_leg.z)})`],[`${sg(S.metal_q.ddg[0])} ± ${S.metal_q.ddg[1].toFixed(2)}`,"mean ΔΔG, Metal minus Fortran"],[`${sg(S.metal_cpu.ddg[0])} ± ${S.metal_cpu.ddg[1].toFixed(2)}`,"mean ΔΔG, Metal minus rustFEP CPU"]];
document.getElementById("tiles").innerHTML=T.map(t=>`<div class="tile"><b>${t[0]}</b><span>${t[1]}</span></div>`).join("");
const st=k=>`RMSE ${D.stats[k].rmse.toFixed(2)} · MUE ${D.stats[k].mue.toFixed(2)} · Kendall τ ${D.stats[k].tau.toFixed(2)} · mean error ${sg(D.stats[k].mse)}`;
const ve=document.getElementById("vsexp");["metal","q","cpu"].forEach(k=>scatter(ve,NAME[k]+" against experiment",st(k),"exp",k,"experiment ΔΔG",NAME[k]+" ΔΔG",true));
const vq=document.getElementById("vseach"),sh=(a)=>`mean difference ${sg(S[a].ddg[0])} ± ${S[a].ddg[1].toFixed(2)}; ${S[a].ddg[2]} of 14 edges above the diagonal`;
scatter(vq,"Metal against Fortran",sh("metal_q"),"q","metal","Fortran ΔΔG","Metal ΔΔG");scatter(vq,"Metal against rustFEP CPU",sh("metal_cpu"),"cpu","metal","rustFEP CPU ΔΔG","Metal ΔΔG");scatter(vq,"rustFEP CPU against Fortran",sh("cpu_q"),"q","cpu","Fortran ΔΔG","rustFEP CPU ΔΔG");
const lg=document.getElementById("legs");legPlot(lg,"water");legPlot(lg,"protein");
const cell=v=>`<td class="n">${sg(v[0])} ± ${v[1].toFixed(2)}</td>`;
document.getElementById("shifts").innerHTML=`<tr><th>Comparison</th><th class="n">Water legs</th><th class="n">Protein legs</th><th class="n">ΔΔG</th></tr>`+[["Metal − Fortran","metal_q"],["rustFEP CPU − Fortran","cpu_q"],["Metal − rustFEP CPU","metal_cpu"]].map(([n,k])=>`<tr><td>${n}</td>${cell(S[k].water)}${cell(S[k].protein)}${cell(S[k].ddg)}</tr>`).join("");
histPlot(document.getElementById("hist"));stripPlot(document.getElementById("strip"));speedPlot(document.getElementById("speed"));
const cls=s=>s==="met"?"met":s==="open"?"open":"not";
document.getElementById("crit").innerHTML=`<tr><th>Criterion</th><th>Result</th><th>Evidence</th></tr>`+CRIT.map(c=>`<tr><td>${c[0]}</td><td class="s ${cls(c[1])}">${c[1]==="met"?"✓ met":c[1]==="open"?"… open":"✗ "+c[1]}</td><td>${c[2]}</td></tr>`).join("");
const F=D.fire;document.getElementById("firetxt").textContent=`${F.both+F.metal_only} of ${F.n} protein replicates on Metal and ${F.both+F.cpu_only} of ${F.n} on the CPU (both in ${F.both}); no excess on Metal was shown, and none excluded`;
document.getElementById("etab").innerHTML=`<tr><th>Edge</th><th class="n">Experiment</th><th class="n">Metal</th><th class="n">Fortran</th><th class="n">rustFEP CPU</th></tr>`+D.edges.map(e=>`<tr><td>${e.edge}</td><td class="n">${f2(e.exp)}</td>`+["metal","q","cpu"].map(k=>`<td class="n">${f2(e[k][0])} ± ${e[k][1].toFixed(2)}</td>`).join("")+`</tr>`).join("");
</script></body></html>
"""


def main():
    d = data()
    OUT.write_text(PAGE.replace("__DATA__", json.dumps(d)).replace("__CRIT__", json.dumps(CRITERIA)))
    print(f"wrote {OUT} ({OUT.stat().st_size // 1024} kB)")
    for k, v in d["stats"].items():
        print(f"  {k:6s} vs experiment: RMSE {v['rmse']:.2f}, MUE {v['mue']:.2f}, tau {v['tau']:.2f}")
    for k, v in d["shifts"].items():
        print(f"  {k:10s} water {v['water'][0]:+.3f} ± {v['water'][1]:.3f}, protein {v['protein'][0]:+.3f} ± {v['protein'][1]:.3f}, ddG {v['ddg'][0]:+.3f} ± {v['ddg'][1]:.3f}")


if __name__ == "__main__":
    main()
