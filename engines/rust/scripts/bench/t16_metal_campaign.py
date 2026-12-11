"""Criterion T16 (docs/fe-new-features.md): the T15 thrombin network on the
Metal GPU-resident path, in memory, one row per replicate.

  RUSTFEP_METAL=1 RUSTFEP_THREADS=4 build/t15/venv/bin/python \
      scripts/bench/t16_metal_campaign.py run [--table T] [--only LEG EDGE REP]
      [--windows N] [--steps-scale F] [--skip K]

Inputs: build/t15/setup_sc2/{1.water,2.protein}/FEP_*/inputfiles (generated
by scripts/bench/t16_setup.sh). For each leg, edge and replicate: eq1..eq5,
then the windows in the generated run script's order, each starting from
the state its input names as `restart` (held in memory). No MD file is
written. The energy-table rows of the windows are kept in memory and
`rustfep.foreign_bar` (skip 100, stride 1, 298 K) gives the replicate's dG.
A finished replicate appends one row to the table with one write; a rerun
skips the rows already there. `--windows`/`--steps-scale`/`--skip` are for smoke
tests only and require another table.
"""
import argparse
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
SETUP = ROOT / "build/t15/setup_sc2"
TABLE = ROOT / "docs/results/thrombin_t16_metal.csv"
LEGS = ("1.water", "2.protein")
TEMPERATURE = 298
COLUMNS = ["leg", "edge", "replicate", "seed", "dg_kcal", "windows", "poor_windows", "production_steps",
           "production_gpu_steps", "windows_not_resident", "production_rollbacks", "eq_steps", "eq_gpu_steps",
           "eq_rollbacks", "eq_detail", "seconds", "source", "module_sha256", "inputs_sha256"]
RESIDENT = re.compile(r"Metal GPU-resident steps: (\d+) of (\d+); rollbacks: (\d+)")


def stages(inputfiles):
    """eq1..eq5 and the windows in the run script's order, and its seeds."""
    script = (inputfiles / "runHABROK.sh").read_text()
    seeds = [int(s) for s in re.search(r"^seeds=\(([^)]*)\)", script, re.M).group(1).split()]
    names = re.findall(r"\$qdyn (\S+)\.inp > ", script)
    assert names[:5] == [f"eq{k}" for k in range(1, 6)] and len(names) == 106, (len(names), names[:6])
    return names, seeds


def text_of(inputfiles, name, seed):
    t = (inputfiles / f"{name}.inp").read_text()
    return t.replace("SEED_VAR", str(seed)).replace("T_VAR", str(TEMPERATURE)).replace("FEP_VAR", "FEP1.fep")


def key(text, k):
    m = re.search(rf"^{k}\s+(\S+)", text, re.M)
    return m.group(1) if m else None


def inputs_digest(inputfiles):
    h = hashlib.sha256()
    for f in sorted(inputfiles.iterdir()):
        if f.suffix in (".inp", ".top", ".fep"):
            h.update(f.name.encode() + b"\0" + f.read_bytes())
    return h.hexdigest()


def replicate(rustfep, leg, edge, rep, nwin, scale, skip=100):
    inputfiles = SETUP / leg / edge / "inputfiles"
    names, seeds = stages(inputfiles)
    seed = seeds[rep - 1]
    if nwin:
        names = names[:5 + nwin]
    start = time.time()
    states, rows = {}, []
    eq = {"steps": 0, "gpu": 0, "rollbacks": 0, "detail": []}
    prod = {"steps": 0, "gpu": 0, "rollbacks": 0, "bad": []}
    engine = None
    for name in names:
        text = text_of(inputfiles, name, seed)
        if scale != 1.0:
            text = re.sub(r"^(steps\s+)(\d+)", lambda m: m.group(1) + str(max(100, int(int(m.group(2)) * scale))), text, flags=re.M)
        if engine is None:
            engine = rustfep.Engine(text, workdir=inputfiles)
        else:
            engine.set_state(states[key(text, "restart")])
            engine.set_input(text)
        engine.update_config(energy_file="", trajectory_file="", final_file="")
        r = engine.run()
        states[key(text, "final")] = engine.get_state()
        nsteps = int(key(text, "steps"))
        if "Metal mode:" not in r.log:
            raise SystemExit(f"{leg} {edge} {rep} {name}: the Metal path is not in effect")
        m = RESIDENT.search(r.log)
        if not m:
            raise SystemExit(f"{leg} {edge} {rep} {name}: no GPU-residence line in the log")
        gpu, total, rollbacks = (int(g) for g in m.groups())
        assert total == nsteps == r.n_steps, (name, total, nsteps, r.n_steps)
        if name.startswith("eq"):
            eq["steps"] += total; eq["gpu"] += gpu; eq["rollbacks"] += rollbacks
            eq["detail"].append(f"{name}:{gpu}/{total}")
        else:
            prod["steps"] += total; prod["gpu"] += gpu; prod["rollbacks"] += rollbacks
            if gpu != total:
                prod["bad"].append(f"{name}:{gpu}/{total}")
            if r.n_targets == 0:
                raise SystemExit(f"{leg} {edge} {rep} {name}: no foreign work")
            rows.append((",".join(r.table_columns()), r._frames.rows(name, 1)))
    # Windows at the ends carry two targets, the others three: one table per header.
    tables = {}
    for head, body in rows:
        tables.setdefault(head, []).append(body)
    texts = [(f"t{k}", head + "\n" + "".join(bodies)) for k, (head, bodies) in enumerate(tables.items())]
    bar = json.loads(rustfep._native.foreign_bar(texts, float(TEMPERATURE), skip, 1))
    return {"leg": leg, "edge": edge, "replicate": rep, "seed": seed, "dg_kcal": repr(bar["total_delta_g_kcal"]),
            "windows": len(bar["windows"]), "poor_windows": bar["poor_windows"],
            "production_steps": prod["steps"], "production_gpu_steps": prod["gpu"],
            "windows_not_resident": " ".join(prod["bad"]), "production_rollbacks": prod["rollbacks"],
            "eq_steps": eq["steps"], "eq_gpu_steps": eq["gpu"], "eq_rollbacks": eq["rollbacks"],
            "eq_detail": " ".join(eq["detail"]), "seconds": f"{time.time() - start:.1f}",
            "inputs_sha256": inputs_digest(inputfiles)}


def main():
    a = argparse.ArgumentParser()
    a.add_argument("command", choices=["run"])
    a.add_argument("--table", default=str(TABLE))
    a.add_argument("--only", nargs=3, metavar=("LEG", "EDGE", "REP"))
    a.add_argument("--windows", type=int, default=0)
    a.add_argument("--steps-scale", type=float, default=1.0)
    a.add_argument("--skip", type=int, default=100)
    args = a.parse_args()
    table = Path(args.table)
    if (args.windows or args.steps_scale != 1.0 or args.skip != 100) and table == TABLE:
        raise SystemExit("a shortened run needs its own --table")
    if os.environ.get("RUSTFEP_METAL", "0") in ("", "0"):
        raise SystemExit("set RUSTFEP_METAL=1")
    import rustfep
    assert rustfep.METAL_AVAILABLE
    module = hashlib.sha256(Path(rustfep._native.__file__).read_bytes()).hexdigest()
    git = lambda *c: subprocess.run(["git", "-C", str(ROOT), *c], capture_output=True, text=True).stdout.strip()
    source = git("describe", "--always", "--dirty", "--abbrev=12", "--exclude", "*")
    done = set()
    if table.exists():
        for row in csv.DictReader(open(table)):
            if row["module_sha256"] != module and not args.only:
                raise SystemExit(f"{table} holds rows of another build ({row['source']})")
            done.add((row["leg"], row["edge"], int(row["replicate"])))
    else:
        table.write_text(",".join(COLUMNS) + "\n")
    edges = sorted(p.name for p in (SETUP / LEGS[0]).iterdir() if p.name.startswith("FEP_"))
    assert len(edges) == 14, edges
    todo = [(leg, edge, rep) for rep in range(1, 6) for edge in edges for leg in LEGS]
    if args.only:
        todo = [(args.only[0], args.only[1], int(args.only[2]))]
    for leg, edge, rep in todo:
        if (leg, edge, rep) in done:
            continue
        # The machine-wide lock of scripts/bench/locked.py, one replicate at a time.
        with open("/tmp/rustfep_heavy.lock", "w") as lock:
            if os.environ.get("RUSTFEP_HEAVY_LOCK_HELD") != "1":
                fcntl.flock(lock, fcntl.LOCK_EX)
            row = replicate(rustfep, leg, edge, rep, args.windows, args.steps_scale, args.skip)
        row.update(source=source, module_sha256=module)
        line = ",".join(str(row[c]) for c in COLUMNS) + "\n"
        fd = os.open(table, os.O_WRONLY | os.O_APPEND)
        os.write(fd, line.encode())
        os.close(fd)
        print(f"{leg} {edge} rep {rep}: dG {float(row['dg_kcal']):8.3f}, poor {row['poor_windows']}, "
              f"GPU {row['production_gpu_steps']}/{row['production_steps']}, rollbacks {row['production_rollbacks']}, "
              f"{row['seconds']} s", flush=True)


if __name__ == "__main__":
    main()
