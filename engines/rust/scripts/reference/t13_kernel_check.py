"""T13 kernel check (docs/t13-kernel-check.md): rustFEP against serial Q dev
on the campaign T13 inputs (not fixtures; nothing is written to reference/).

Builds from `git archive` of Q dev DEV_REVISION into build/t13diag/:
  qdev-rev     1ba96fe8 reverted in md.f90 (as constraint_cases.py's build/qdyn-dev)
  qdev0        the pin unchanged
  qdev0-count  qdev0 plus counters of the 1ba96fe8 branches (first version)
  qdev0-count2 the same with the hit details used in the doc (no arithmetic
               change: its outputs must equal qdev0's byte for byte)
  qdev-rev-dump, qdev0-dump   qdev-rev / qdev0 plus reference/q6/qdyn.patch's
               bendfep_dump (full dump of the first force call, istep 0)
  qdev0-settle qdev0 plus SETTLE margins per call (settle_margin.txt)
  qdev0-wp     qdev0-settle plus watpol force/angle per call (watpol_margin.txt)

Every engine runs each stage from the same input: eq1 from the topology,
eq2 from qdev-rev's eq1 final state, each window from qdev-rev's eq2 final
state. Engines:
  qrev, q0, q0count            the Q builds above
  rx1, rx4                     rustFEP exact mode (RUSTFEP_FAST=0), 1 and 4 threads
  rf8                          rustFEP fast mode, 8 threads (the campaign's mode)
  q0count, q0c2, qrevd, q0d, q0s, q0w    the instrumented Q builds above
Stages: eq1, eq2, windows w0500 (0.5/0.5), w1000 (1/0), w0000 (0/1), and
100-step copies s0500, s1000, s0000 (criterion C trajectories).

Usage:
  python3 scripts/reference/t13_kernel_check.py build  /absolute/path/to/Q
  python3 scripts/reference/t13_kernel_check.py run    [leg ...] [--window-steps N] [--engines a,b] [--stages a,b]
  python3 scripts/reference/t13_kernel_check.py compare
  python3 scripts/reference/t13_kernel_check.py diff LEG STAGE ENGINE_A ENGINE_B
  python3 scripts/reference/t13_kernel_check.py dumpdiff LEG STAGE ENGINE_A ENGINE_B
  python3 scripts/reference/t13_kernel_check.py run LEG --engines q0c2,qrevd,q0d --stages w0500
(--engines/--stages select any engines and stages; one process per leg.)
Run directories under build/t13diag/runs are reused (never removed).
"""
import filecmp
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/reference"))
import q_revision  # noqa: E402
import qdyn_reference as qr  # noqa: E402

BUILD = ROOT / "build/t13diag"
# Criterion F (another edge and seed): T13_EDGE=FEP_6e_1b T13_SEED=14380
# T13_INPUTS=build/t13_fail/q T13_RUNS=build/t13diag/runs-6e1b-s14380.
RUNS = ROOT / os.environ["T13_RUNS"] if "T13_RUNS" in os.environ else BUILD / "runs"
INPUTS = ROOT / os.environ.get("T13_INPUTS", "build/t13/q")
EDGE = os.environ.get("T13_EDGE", "FEP_1a_1c")
LEGS = {"water": "1.water", "protein": "2.protein"}
SEED, TEMP, FEPFILE = os.environ.get("T13_SEED", "2924"), "298", "FEP1.fep"
SOURCES = ["sizes", "misc", "nrgy", "mpiglob", "prmfile", "index", "topo", "mask", "trj", "qatom",
           "lincs", "settle", "md", "qdyn"]
RUST = ROOT / "target/release/rustfep"
WINDOWS = {"w0500": "md_0500_0500", "w1000": "md_1000_0000", "w0000": "md_0000_1000"}
# Short (100-step) copies of the windows for criterion C's trajectory check.
SHORT = {"s0500": "w0500", "s1000": "w1000", "s0000": "w0000"}
STAGES = ["eq1", "eq2", *WINDOWS]
ENGINES = ["qrev", "q0", "q0count", "rx1", "rx4", "rf8", "q0c2"]

# Counters: index 1 angle, 2 improper2, 3 torsion, 4 angle restraint,
# 5 qangle, 6 qtorsion. Plus the largest |cos| seen by the angle terms and
# the smallest |sin phi| seen by the torsion terms.
COUNT_DECL = """  real(8), parameter        :: dihedral_sin_threshold = 1.0e-6_8
  integer(8) :: t13_hits(6) = 0, t13_evals(6) = 0
  real(8) :: t13_maxcos(6) = 0.0_8, t13_minsin(6) = 2.0_8
  ! At the hits: largest |sin(arg)| (zero when the phase is 0 or 180, where
  ! the analytic limit equals -dv/sin(phi)), hits with |sin(arg)| > 1e-6,
  ! largest |dv| and the first and last istep.
  real(8) :: t13_maxsinarg(6) = 0.0_8, t13_maxdv(6) = 0.0_8
  integer(8) :: t13_badhits(6) = 0
  integer :: t13_first(6) = -1, t13_last(6) = -1
"""
COUNT_REPORT = """
subroutine t13_report
  integer :: k
  open(98, file='t13_hits.txt', status='replace', action='write')
  write(98, '(a)') 'term evals hits max_abs_cos min_abs_sin max_abs_sin_arg_at_hits bad_hits max_abs_dv_at_hits first_istep last_istep'
  do k = 1, 6
    write(98, '(i0,1x,i0,1x,i0,3(1x,es25.17e3),1x,i0,1x,es25.17e3,2(1x,i0))') k, t13_evals(k), t13_hits(k), &
      t13_maxcos(k), t13_minsin(k), t13_maxsinarg(k), t13_badhits(k), t13_maxdv(k), t13_first(k), t13_last(k)
  end do
  close(98)
end subroutine t13_report

end module md
"""


def cos_count(k, indent):
    return (f"{indent}t13_evals({k}) = t13_evals({k}) + 1\n"
            f"{indent}t13_maxcos({k}) = max(t13_maxcos({k}), abs(scp))\n"
            f"{indent}if (abs(scp) .gt. angle_cosine_limit) t13_hits({k}) = t13_hits({k}) + 1\n")


def sin_count(k, indent):
    return (f"{indent}t13_evals({k}) = t13_evals({k}) + 1\n"
            f"{indent}t13_minsin({k}) = min(t13_minsin({k}), abs(sin_phi))\n"
            f"{indent}if (abs(sin_phi) .lt. dihedral_sin_threshold) then\n"
            f"{indent}  t13_hits({k}) = t13_hits({k}) + 1\n"
            f"{indent}  t13_maxsinarg({k}) = max(t13_maxsinarg({k}), abs(sin(arg)))\n"
            f"{indent}  if (abs(sin(arg)) .gt. 1.0e-6_8) t13_badhits({k}) = t13_badhits({k}) + 1\n"
            f"{indent}  t13_maxdv({k}) = max(t13_maxdv({k}), abs(dv))\n"
            f"{indent}  if (t13_first({k}) .lt. 0) t13_first({k}) = istep\n"
            f"{indent}  t13_last({k}) = istep\n"
            f"{indent}end if\n")


def instrument(src):
    md = (src / "md.f90").read_text()
    md = md.replace("  real(8), parameter        :: dihedral_sin_threshold = 1.0e-6_8\n", COUNT_DECL, 1)
    # angle (1), angle restraint (4), qangle (5): before the clamp, scp unclamped.
    for k, line in ((1, "    if ( scp .gt. angle_cosine_limit ) then\n"),
                    (4, "    if ( scp .gt. angle_cosine_limit ) scp = angle_cosine_limit\n"),
                    (5, "      if ( scp .gt. angle_cosine_limit ) scp = angle_cosine_limit\n")):
        assert md.count("\n" + line) == 1, line
        indent = line[:len(line) - len(line.lstrip())]
        md = md.replace("\n" + line, "\n" + cos_count(k, indent) + line, 1)
    # improper2 (2), qtorsion (6), torsion (3), in file order.
    parts = re.split(r"(\n *if \( abs\(sin_phi\) \.lt\. dihedral_sin_threshold \) then\n)", md)
    assert len(parts) == 7, len(parts)
    for n, k in zip((1, 3, 5), (2, 6, 3)):
        indent = parts[n][1:len(parts[n]) - len(parts[n].lstrip())]
        parts[n] = "\n" + sin_count(k, indent) + parts[n][1:]
    md = "".join(parts)
    assert md.rstrip().endswith("end module md")
    md = md.rstrip()[:-len("end module md")] + COUNT_REPORT
    (src / "md.f90").write_text(md)
    qd = (src / "qdyn.f90").read_text()
    call = "    ! call md's shutdown\n    call md_shutdown\n"
    assert qd.count(call) == 1
    (src / "qdyn.f90").write_text(qd.replace(call, "    if (nodeid .eq. 0) call t13_report\n" + call, 1))


def add_dump(src):
    """reference/q6/qdyn.patch's bendfep_dump, transplanted onto Q dev (its
    md.f90 hunks do not apply there): the routine and its call at the end of
    pot_energy; the SHAKE iteration counters stay 0 (no SHAKE here)."""
    patch = (ROOT / "reference/q6/qdyn.patch").read_text().splitlines()
    decl = [line[1:] for line in patch[6:11] if line.startswith("+")]
    start = patch.index("+  if (nodeid .eq. 0) call bendfep_dump")
    body = []
    assert patch[start + 1] == " end subroutine pot_energy"
    for line in patch[start + 2:]:
        if not line.startswith("+"):
            break
        body.append(line[1:])
    assert body[-1] == "end subroutine bendfep_dump", body[-1]
    md = (src / "md.f90").read_text()
    anchor = "  integer                           :: shake_constraints, shake_molecules\n"
    assert md.count(anchor) == 1
    md = md.replace(anchor, anchor + "\n".join(decl) + "\n", 1)
    end = "\nend subroutine pot_energy\n"
    assert md.count(end) == 1
    md = md.replace(end, "\n  if (nodeid .eq. 0) call bendfep_dump" + end + "\n".join(body) + "\n", 1)
    (src / "md.f90").write_text(md)


SETTLE_DECL = """  real(8), save :: t13_m(3) = 0.0d0, t13_r(2) = 1.0d300, t13_c = 1.0d300
  integer, save :: t13_calls = 0
contains

subroutine t13_settle_write(ok)
  ! Criterion F4: closest approach to each failure test in this call.
  logical, intent(in) :: ok
  logical, save :: opened = .false.
  if (.not. opened) then
    open(96, file='settle_margin.txt', status='replace', action='write')
    write(96, '(a)') 'call ok max_abs_sin_phi max_abs_sin_psi max_abs_sin_theta min_cos_phi min_rad_hh min_rad_theta'
    opened = .true.
  end if
  t13_calls = t13_calls + 1
  write(96, '(i0,1x,l1,6(1x,es25.17e3))') t13_calls, ok, t13_m, t13_c, t13_r
  flush(96)
end subroutine t13_settle_write
"""


def instrument_settle(src):
    """Criterion F4: margin of every SETTLE call (no arithmetic change)."""
    f = (src / "settle.f90").read_text()
    edits = [
        ("contains\n", SETTLE_DECL),
        ("  if (.not. settle_is_active()) return\n",
         "  if (.not. settle_is_active()) return\n  t13_m = 0.0d0; t13_r = 1.0d300; t13_c = 1.0d300\n"),
        ("    sin_phi = za1 / radius_a\n", "    sin_phi = za1 / radius_a\n    t13_m(1) = max(t13_m(1), abs(sin_phi))\n"),
        ("    cos_phi = sqrt(max(0.0d0, 1.0d0 - sin_phi*sin_phi))\n",
         "    cos_phi = sqrt(max(0.0d0, 1.0d0 - sin_phi*sin_phi))\n    t13_c = min(t13_c, cos_phi)\n"),
        ("    sin_psi = (zb1 - zc1) / (2.0d0*radius_c*cos_phi)\n",
         "    sin_psi = (zb1 - zc1) / (2.0d0*radius_c*cos_phi)\n    t13_m(2) = max(t13_m(2), abs(sin_psi))\n"),
        ("    radicand = 4.0d0*xb2*xb2 - hh2 + distance_hh*distance_hh\n",
         "    radicand = 4.0d0*xb2*xb2 - hh2 + distance_hh*distance_hh\n"
         "    t13_r(1) = min(t13_r(1), radicand/(distance_hh*distance_hh))\n"),
        ("    radicand = alpha2_beta2 - gamma*gamma\n",
         "    radicand = alpha2_beta2 - gamma*gamma\n    t13_r(2) = min(t13_r(2), radicand/alpha2_beta2)\n"),
        ("    sin_theta = (alpha*gamma - beta*sqrt(max(0.0d0, radicand))) / alpha2_beta2\n",
         "    sin_theta = (alpha*gamma - beta*sqrt(max(0.0d0, radicand))) / alpha2_beta2\n"
         "    t13_m(3) = max(t13_m(3), abs(sin_theta))\n"),
        ("  end do\nend function settle_positions\n", "  end do\n  call t13_settle_write(.true.)\nend function settle_positions\n"),
        ("  if (present(failed_oxygen)) failed_oxygen = atom_o\n",
         "  if (present(failed_oxygen)) failed_oxygen = atom_o\n  call t13_settle_write(.false.)\n"),
    ]
    for old, new in edits:
        assert f.count(old) == 1, old
        f = f.replace(old, new, 1)
    (src / "settle.f90").write_text(f)


def instrument_watpol(src):
    """Criterion F: per watpol call, the largest restraint force on a water
    oxygen, the smallest sin(theta) and the number of evaluations where the
    1e-12 clamp acts (no arithmetic change)."""
    md = (src / "md.f90").read_text()
    edits = [
        ("  real(8), parameter        :: dihedral_sin_threshold = 1.0e-6_8\n",
         "  real(8), parameter        :: dihedral_sin_threshold = 1.0e-6_8\n"
         "  real(8) :: t13_wp_fmax = 0.0d0, t13_wp_smin = 2.0d0, t13_wp_scp = 0.0d0, t13_wp_dv = 0.0d0\n"
         "  integer :: t13_wp_clamped = 0, t13_wp_iw = 0, t13_wp_calls = 0\n"),
        ("  wshell(:)%n_insh = 0\n",
         "  wshell(:)%n_insh = 0\n  t13_wp_fmax = 0.0d0; t13_wp_smin = 2.0d0; t13_wp_clamped = 0; t13_wp_iw = 0\n"),
        ("      d(i3+9) = d(i3+9) + f0 * ( f1(9) )\n",
         "      d(i3+9) = d(i3+9) + f0 * ( f1(9) )\n"
         "      if (abs(sin(acos(scp))) .lt. 1.e-12) t13_wp_clamped = t13_wp_clamped + 1\n"
         "      t13_wp_smin = min(t13_wp_smin, abs(sin(acos(scp))))\n"
         "      if (abs(f0)*sqrt((f1(1)+f2(1))**2+(f1(2)+f2(2))**2+(f1(3)+f2(3))**2) .gt. t13_wp_fmax) then\n"
         "        t13_wp_fmax = abs(f0)*sqrt((f1(1)+f2(1))**2+(f1(2)+f2(2))**2+(f1(3)+f2(3))**2)\n"
         "        t13_wp_iw = i; t13_wp_scp = scp; t13_wp_dv = dv\n"
         "      end if\n"),
        ("\nend subroutine watpol\n",
         "\n  t13_wp_calls = t13_wp_calls + 1\n"
         "  if (t13_wp_calls == 1) open(95, file='watpol_margin.txt', status='replace', action='write')\n"
         "  write(95, '(i0,1x,i0,1x,es25.17e3,1x,i0,1x,es25.17e3,1x,i0,2(1x,es25.17e3))') t13_wp_calls, istep, &\n"
         "    t13_wp_fmax, t13_wp_iw, t13_wp_smin, t13_wp_clamped, t13_wp_scp, t13_wp_dv\n"
         "  flush(95)\nend subroutine watpol\n"),
    ]
    for old, new in edits:
        assert md.count(old) == 1, old
        md = md.replace(old, new, 1)
    (src / "md.f90").write_text(md)


def build_one(q, name, revert=False, count=False, dump=False, settle=False, wp=False):
    directory = BUILD / name
    exe = directory / "src/q6/qdyn"
    meta = directory / "build.json"
    if exe.exists() and meta.exists():
        return json.loads(meta.read_text())
    directory.mkdir(parents=True, exist_ok=True)
    archive = subprocess.run(["git", "-C", str(q), "archive", q_revision.DEV_REVISION, "src/q6"],
                             check=True, capture_output=True).stdout
    subprocess.run(["tar", "-x", "-C", str(directory)], input=archive, check=True)
    patch = None
    if revert:
        patch = subprocess.run(["git", "-C", str(q), "diff", f"{q_revision.DEV_REVERTED}^",
                                q_revision.DEV_REVERTED, "--", "src/q6/md.f90"],
                               check=True, capture_output=True).stdout
        subprocess.run(["patch", "-R", "-p1"], input=patch, cwd=directory, check=True,
                       capture_output=True)
    src = directory / "src/q6"
    if count:
        instrument(src)
    if dump:
        add_dump(src)
    if settle:
        instrument_settle(src)
    if wp:
        instrument_watpol(src)
    compiler = shutil.which(os.environ.get("FC", "gfortran"))
    for n in SOURCES:
        subprocess.run([compiler, *qr.FLAGS, "-c", f"{n}.f90"], cwd=src, check=True, capture_output=True)
    link = []
    if platform.system() == "Darwin":
        sdk = subprocess.check_output(["xcrun", "--show-sdk-path"], text=True).strip()
        link = ["-isysroot", sdk, "-L" + str(Path(sdk) / "usr/lib")]
    subprocess.run([compiler, *qr.FLAGS, *[f"{n}.o" for n in SOURCES], *link, "-o", "qdyn"],
                   cwd=src, check=True, capture_output=True)
    record = {"revision": q_revision.DEV_REVISION,
              "reverted": q_revision.DEV_REVERTED if revert else None,
              "revert_sha256": hashlib.sha256(patch).hexdigest() if patch else None,
              "counters": count, "dump": dump, "settle_margins": settle, "watpol_margins": wp,
              "settle_f90_sha256": hashlib.sha256((src / "settle.f90").read_bytes()).hexdigest(),
              "md_f90_sha256": hashlib.sha256((src / "md.f90").read_bytes()).hexdigest(),
              "compiler": subprocess.check_output([compiler, "--version"], text=True).splitlines()[0],
              "flags": qr.FLAGS, "platform": platform.platform()}
    meta.write_text(json.dumps(record, indent=1) + "\n")
    return record


def stage_input(leg, stage, window_steps):
    """The campaign input with the runHABROK.sh substitutions and the
    diagnostic changes of docs/t13-kernel-check.md."""
    src = INPUTS / LEGS[leg] / EDGE / "inputfiles"
    if stage in SHORT:
        stage, window_steps = SHORT[stage], 100
    name = stage if stage.startswith("eq") else WINDOWS[stage]
    text = (src / f"{name}.inp").read_text()
    text = text.replace("SEED_VAR", SEED).replace("T_VAR", TEMP).replace("FEP_VAR", FEPFILE)
    lines = text.splitlines()
    out = []
    for line in lines:
        key = line.split()[0].lower() if line.split() else ""
        if key == "steps" and not stage.startswith("eq") and window_steps:
            line = f"steps                     {window_steps}"
        if key == "restart":
            line = "restart                   start.re"
        if key == "final":
            line = "final                     final.re"
        if key == "energy" and len(line.split()) == 2 and line.split()[1].endswith(".en"):
            line = "energy                    run.en"
        if key == "trajectory" and len(line.split()) == 2 and line.split()[1].endswith(".dcd"):
            line = "trajectory                run.dcd"
        out.append(line)
        if stage.startswith("eq") and line.strip().lower() == "[intervals]":
            out.append("energy                    5")
        if stage.startswith("eq") and line.strip().lower() == "[files]":
            out.append("energy                    run.en")
    return "\n".join(out) + "\n"


def start_for(stage):
    return {"eq1": None, "eq2": "eq1"}.get(stage, "eq2")


def run_engine(engine, directory):
    env = dict(os.environ)
    env.pop("BENDFEP_DUMP", None)
    if engine.endswith("d"):
        # Full dump of the first force call only (istep 0).
        env.update(BENDFEP_DUMP="dump.txt", BENDFEP_DUMP_STRIDE="1000000000")
    if engine.startswith("q"):
        name = {"qrev": "qdev-rev", "q0": "qdev0", "q0count": "qdev0-count", "q0c2": "qdev0-count2",
                "qrevd": "qdev-rev-dump", "q0d": "qdev0-dump",
                "q0s": "qdev0-settle", "q0w": "qdev0-wp"}[engine]
        cmd = [str(BUILD / name / "src/q6/qdyn"), "run.inp"]
    else:
        threads = engine[2:]
        env.update(RUSTFEP_THREADS=threads, RUSTFEP_FAST="1" if engine.startswith("rf") else "0")
        cmd = [str(RUST), "qdyn", "run.inp"]
    t0 = time.time()
    log = subprocess.run(cmd, cwd=directory, env=env, text=True, capture_output=True)
    (directory / "run.log").write_text(log.stdout + log.stderr)
    # rustFEP writes a QGPU-format log (no "terminated normally" line).
    ok = log.returncode == 0 and (not engine.startswith("q") or "terminated normally" in log.stdout)
    return ok, time.time() - t0


def run(legs, window_steps, engines, stages):
    for leg in legs:
        summary_path = BUILD / f"runs-{leg}.json"
        summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
        src = INPUTS / LEGS[leg] / EDGE / "inputfiles"
        for stage in stages:
            for engine in engines:
                d = RUNS / leg / stage / engine
                key = f"{leg}/{stage}/{engine}"
                if key in summary and summary[key]["ok"] and (d / "final.re").exists():
                    continue
                d.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src / "dualtop.top", d / "dualtop.top")
                shutil.copyfile(src / FEPFILE, d / FEPFILE)
                (d / "run.inp").write_text(stage_input(leg, stage, window_steps))
                start = start_for(stage)
                if start:
                    shutil.copyfile(RUNS / leg / start / "qrev" / "final.re", d / "start.re")
                ok, seconds = run_engine(engine, d)
                summary[key] = {"ok": ok, "seconds": round(seconds, 1)}
                summary_path.write_text(json.dumps(summary, indent=1) + "\n")
                print(key, "ok" if ok else "FAILED", f"{seconds:.0f} s", flush=True)
                if not ok and engine == "qrev":
                    raise SystemExit(f"reference run failed: {key}")


def compare():
    rows = []
    for leg in LEGS:
        for stage in [*STAGES, *SHORT]:
            ref = RUNS / leg / stage / "qrev"
            if not (ref / "final.re").exists():
                continue
            for engine in ENGINES[1:]:
                d = RUNS / leg / stage / engine
                if not (d / "final.re").exists():
                    continue
                same = {f: filecmp.cmp(ref / f, d / f, shallow=False)
                        for f in ("run.en", "final.re", "run.dcd") if (ref / f).exists() and (d / f).exists()}
                rows.append((leg, stage, engine, same))
                print(f"{leg:8} {stage:6} {engine:8} " + " ".join(
                    f"{f}={'same' if s else 'DIFF'}" for f, s in same.items()))
    return rows


def read_restart(path):
    import struct
    from fep_estimators import _records
    recs = list(_records(Path(path).read_bytes()))
    n = struct.unpack_from("<i", recs[0])[0]
    return [struct.unpack_from(f"<{n}d", recs[k], 4) for k in (0, 1)]


def diff(a_dir, b_dir, nstates=2):
    """First differing energy frame and the largest differences per field;
    largest |dx|, |dv| of the final state."""
    from fep_estimators import FIELDS, read_energy_file
    a, b = read_energy_file(a_dir / "run.en", nstates), read_energy_file(b_dir / "run.en", nstates)
    first = next((k for k, (fa, fb) in enumerate(zip(a, b)) if fa != fb), None)
    growth = {k: max(abs(sa["total"] - sb["total"]) for sa, sb in zip(a[k], b[k]))
              for k in (0, 1, 2, 5, 10, 20, 50, 100, 200, 500, len(a) - 1) if k < len(a)}
    worst = {}
    for fa, fb in zip(a, b):
        for sa, sb in zip(fa, fb):
            for f in FIELDS:
                worst[f] = max(worst.get(f, 0.0), abs(sa[f] - sb[f]))
    (xa, va), (xb, vb) = read_restart(a_dir / "final.re"), read_restart(b_dir / "final.re")
    return {"frames": len(a), "first_diff_frame": first, "total_diff_by_frame": growth,
            "max_abs_diff": {f: v for f, v in worst.items() if v},
            "final_max_dx": max(abs(p - q) for p, q in zip(xa, xb)),
            "final_max_dv": max(abs(p - q) for p, q in zip(va, vb))}


def read_dump(path):
    """The first STEP block of a bendfep dump: {label: (header values, array)}."""
    blocks, label, head, values, started = {}, None, [], [], False
    for line in Path(path).read_text().splitlines():
        word = line.split()[0] if line.split() else ""
        if word == "STEP":
            if started:
                break
            started = True
            continue
        if not started:
            continue
        if word and word[0].isalpha():
            if label:
                blocks[label] = (head, values)
            parts = line.split()
            label = parts[0] + ("" if len(parts) < 2 or "." in parts[1] or "E" in parts[1] else parts[1])
            head, values = [float(v) for v in parts[1:] if "." in v or "E" in v], []
        else:
            values.extend(float(v) for v in line.split())
    if label:
        blocks[label] = (head, values)
    return blocks


def dumpdiff(a, b):
    """Per block: number of differing values and the largest |difference|."""
    da, db = read_dump(a), read_dump(b)
    out = {}
    for key in da:
        ha, va = da[key]
        hb, vb = db[key]
        dv = [abs(p - q) for p, q in zip(va, vb)]
        dh = [abs(p - q) for p, q in zip(ha, hb)]
        out[key] = {"n": len(va), "differ": sum(1 for x in dv if x), "max": max(dv, default=0.0),
                    "max_abs_value": max((abs(x) for x in va), default=0.0),
                    "header_max_diff": max(dh, default=0.0)}
    return out


def main():
    cmd = sys.argv[1]
    if cmd == "build":
        q = Path(sys.argv[2]).resolve()
        for name, kw in (("qdev-rev", {"revert": True}), ("qdev0", {}), ("qdev0-count2", {"count": True}),
                         ("qdev-rev-dump", {"revert": True, "dump": True}), ("qdev0-dump", {"dump": True}),
                         ("qdev0-settle", {"settle": True}),
                         ("qdev0-wp", {"settle": True, "wp": True})):
            print(name, json.dumps(build_one(q, name, **kw)))
    elif cmd == "run":
        args = sys.argv[2:]
        window_steps = None
        engines = ENGINES
        stages = STAGES
        if "--stages" in args:
            i = args.index("--stages")
            stages = args[i + 1].split(",")
            del args[i:i + 2]
        if "--window-steps" in args:
            i = args.index("--window-steps")
            window_steps = int(args[i + 1])
            del args[i:i + 2]
        if "--engines" in args:
            i = args.index("--engines")
            engines = args[i + 1].split(",")
            del args[i:i + 2]
        run(args or list(LEGS), window_steps, engines, stages)
    elif cmd == "compare":
        compare()
    elif cmd == "dumpdiff":
        leg, stage, a, b = sys.argv[2:6]
        d = RUNS / leg / stage
        for k, v in dumpdiff(d / a / "dump.txt", d / b / "dump.txt").items():
            print(f"{k:12} {json.dumps(v)}")
    elif cmd == "diff":
        leg, stage, a, b = sys.argv[2:6]
        print(json.dumps(diff(RUNS / leg / stage / a, RUNS / leg / stage / b), indent=1))


if __name__ == "__main__":
    main()
