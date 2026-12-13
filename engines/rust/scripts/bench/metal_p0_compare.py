"""Compare two logs of the per-term force diagnostic
(`metal_p0_term_force_diagnostic`, docs/metal-precision.md).

  python3 scripts/bench/metal_p0_compare.py BASE.log NEW.log [--target CLASS:FACTOR ...] [--limit 0.10] [--noisy-limit 0.20]

Per system and class: worst relative RMS and worst component in both
logs and their ratio. `--target bonds:0.5` requires NEW <= FACTOR * BASE
in relative RMS for that class on every system. Under the restated PR-2
side rule (user decision, 2026-12-13), untouched main classes and totals
are gated on relative RMS only: at most `--limit` (default 10 %) worse for
ordinary classes and totals, and at most `--noisy-limit` (default 20 %)
worse for Q pairs and restraints. Worst components are always printed for
visibility, not gated on. Sub-rows (indented in the log) are printed, not
judged. Exit 1 if not met.
"""
import argparse
import re
import sys

HEAD = re.compile(r"^=== P0 per-term force error: (\S+) ")
ROW = re.compile(r"^(\s*)([^|]+?)\s*\|\s*([0-9.e+-]+)\s*\|\s*([0-9.e+-]+)\s*\|\s*([0-9.e+-]+)\s*\|")
NOISY_PREFIXES = ("Q pairs", "restraints")


def read(path):
    out, system = {}, None
    for line in open(path, errors="replace"):
        m = HEAD.match(line)
        if m:
            system = m.group(1)
            continue
        m = ROW.match(line)
        if m and system:
            out[system, m.group(2).strip()] = (float(m.group(3)), float(m.group(5)), bool(m.group(1)))
    return out


def main():
    a = argparse.ArgumentParser()
    a.add_argument("base")
    a.add_argument("new")
    a.add_argument("--target", action="append", default=[])
    a.add_argument("--limit", type=float, default=0.10)
    a.add_argument("--noisy-limit", type=float, default=0.20)
    args = a.parse_args()
    targets = {t.split(":")[0]: float(t.split(":")[1]) for t in args.target}
    base, new = read(args.base), read(args.new)
    assert base and set(base) == set(new), "the two logs do not hold the same rows"
    ok = True
    for (system, name), (rb, cb, sub) in base.items():
        rn, cn, _ = new[system, name]
        key = next((t for t in targets if name.startswith(t)), None)
        verdict = ""
        if not sub:
            if key:
                good = rn <= targets[key] * rb
                verdict = f"target x{targets[key]}: {'met' if good else 'NOT met'}"
            else:
                lim = args.noisy_limit if name.startswith(NOISY_PREFIXES) else args.limit
                good = rn <= (1 + lim) * rb
                verdict = "" if good else f"WORSE rel RMS by more than {lim:.0%}"
            ok &= good
        print(f"{system} {'  ' if sub else ''}{name:24s} rel {rb:.3e} -> {rn:.3e} (x{rn / rb:6.3f})  "
              f"comp {cb:.3e} -> {cn:.3e} (x{cn / cb:6.3f})  {verdict}")
    print("PR-2:", "met" if ok else "NOT met")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
