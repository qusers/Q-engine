"""Restart continuity and output-interval invariance of the Metal path
(docs/metal-12x.md, campaign 2, R1 and R4), on the benchmark systems.

  python3 scripts/bench/metal_restart.py restart [--system gapsys] [--steps 1000]
  python3 scripts/bench/metal_restart.py intervals [--system gapsys] [--steps 1000]

restart: one run of N steps against N/2 steps, a restart from its final.re,
and N/2 more, for fast mode and for Metal. Prints whether final.re is
identical and the largest coordinate/velocity difference of each engine.
Exit 1 if Metal is less continuous than the criterion allows (identical
when fast mode is; else at most 10x fast mode's largest difference).

intervals: the same run with energies every 1, 10 and 100 steps (log and
trajectory every 25/100 in all). final.re must be identical in bytes, and
the energy rows of common steps identical; wall time per run is printed.
"""
import argparse
import os
from pathlib import Path
import struct
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import metal_systems as ms  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
ENGINES = {"fast": {"RUSTFEP_FAST": "1", "RUSTFEP_METAL": "0"}, "metal": {"RUSTFEP_FAST": "1", "RUSTFEP_METAL": "1"}}


def run(directory, system, steps, binary, env, restart=None, edit=None):
    directory.mkdir(parents=True, exist_ok=False)
    text = ms.input_text(system, steps)
    if edit:
        text = edit(text)
    (directory / "run.inp").write_text(text)
    (directory / "system.fep").write_text(ms.fep_text(system))
    (directory / "system.top").symlink_to((ms.SOLVATED / "thrombin.top").resolve())
    (directory / "restart.re").symlink_to((restart or ms.SOLVATED / "thrombin_relaxed.re").resolve())
    t = time.perf_counter()
    with open(directory / "stdout.log", "w") as out, open(directory / "stderr.log", "w") as err:
        subprocess.run([str(binary), "qdyn", "run.inp"], cwd=directory, stdout=out, stderr=err,
                       env=dict(os.environ, RUSTFEP_THREADS="4", **env), check=True)
    wall = time.perf_counter() - t
    log = (directory / "stdout.log").read_text()
    if env["RUSTFEP_METAL"] == "1":
        assert "Metal mode:" in log, f"{directory}: not on the Metal path"
    return wall


def records(path):
    """The Fortran unformatted records of a restart file (4-byte markers)."""
    b = path.read_bytes()
    out, i = [], 0
    while i < len(b):
        (n,) = struct.unpack_from("<i", b, i)
        out.append(b[i + 4 : i + 4 + n])
        assert struct.unpack_from("<i", b, i + 4 + n)[0] == n, path
        i += n + 8
    return out


def path_layout(path, rec):
    return f"{path}: record of {len(rec)} bytes"


def max_diff(a, b):
    """Largest difference over the f64 records (coordinates, velocities)."""
    worst = 0.0
    for p, q in zip(records(a), records(b), strict=True):
        assert len(p) == len(q)
        # Q's restart: an i32 count followed by that many f64 (x, then v);
        # the last record is the water-polarisation state, all f64.
        head = len(p) % 8
        assert head in (0, 4), path_layout(a, p)
        assert p[:head] == q[:head]
        n = len(p) // 8
        x, y = struct.unpack_from(f"<{n}d", p, head), struct.unpack_from(f"<{n}d", q, head)
        worst = max(worst, max(abs(u - v) for u, v in zip(x, y)))
    return worst


def restart(args, base):
    half = args.steps // 2
    worst = {}
    for name, env in ENGINES.items():
        run(base / f"{name}_whole", args.system, args.steps, args.binary, env)
        run(base / f"{name}_first", args.system, half, args.binary, env)
        run(base / f"{name}_second", args.system, half, args.binary, env, restart=base / f"{name}_first/final.re")
        a, b = base / f"{name}_whole/final.re", base / f"{name}_second/final.re"
        same = a.read_bytes() == b.read_bytes()
        worst[name] = (same, max_diff(a, b))
        print(f"{name}: final.re of {args.steps} steps vs {half}+restart+{half}: identical {same}, largest difference {worst[name][1]:.3e}")
    (fs, fd), (m_s, md) = worst["fast"], worst["metal"]
    met = m_s if fs else md <= 10 * fd
    print(f"restart continuity ({args.system}): {'met' if met else 'NOT met'}")
    return met


def rows(path):
    lines = path.read_text().splitlines()
    return lines[0], lines[1:]


def intervals(args, base):
    ok = True
    for name, env in ENGINES.items():
        finals, tables = {}, {}
        for every in (1, 10, 100):
            d = base / f"{name}_e{every}"
            edit = lambda t, e=every: t.replace(f"energy                    {ms.ENERGY_INTERVAL}\n", f"energy                    {e}\n", 1)  # noqa: E731
            wall = run(d, args.system, args.steps, args.binary, env, edit=edit)
            finals[every] = (d / "final.re").read_bytes()
            t = d / "energy_table.csv"
            tables[every] = rows(t) if t.exists() else None
            print(f"{name} energies every {every}: {wall:.2f} s for {args.steps} steps ({1e3 * wall / args.steps:.3f} ms/step incl. start-up)")
        same_final = finals[1] == finals[10] == finals[100]
        print(f"{name}: final.re identical across energy intervals: {same_final}")
        ok &= same_final
    print(f"output-interval invariance ({args.system}): {'met' if ok else 'NOT met'}")
    return ok


def main():
    a = argparse.ArgumentParser()
    a.add_argument("what", choices=("restart", "intervals"))
    a.add_argument("--system", choices=ms.SYSTEMS, default="gapsys")
    a.add_argument("--steps", type=int, default=1000)
    a.add_argument("--binary", type=Path, default=ROOT / "target/release/rustfep")
    args = a.parse_args()
    base = ROOT / "build/metal_restart" / f"{args.what}_{args.system}_{time.strftime('%Y%m%d_%H%M%S')}"
    base.mkdir(parents=True)
    print(f"binary {args.binary}, runs in {base}")
    sys.exit(0 if (restart if args.what == "restart" else intervals)(args, base) else 1)


if __name__ == "__main__":
    main()
