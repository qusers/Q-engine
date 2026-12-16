"""Run the test suite without Q reference fixtures and check nothing passes
vacuously (docs/test-infra.md, I4b).

Most tests compare against fixtures in reference/system (git-ignored, built
from a patched Q). Without them they must fail loudly. This script runs

  cargo test --workspace --no-fail-fast -- --include-ignored

in a tree without reference/system, with RUSTFEP_REFERENCE and
Q_FIXTURES_DIR removed from its environment (rustfep::reference looks for
fixtures there first), and exits 0 only if

  - the tests that pass are exactly those in fixture_free_tests.txt (a test
    outside the list that passes would be a vacuous pass; one inside that
    fails is a real failure), and
  - every failing test failed with the missing-fixture panic of
    rustfep::reference::fixture.

A roster line `[x86_64] name` lists a test that exists on that machine
architecture only (tests of `cfg(target_arch)` modules); CI runs on arm64,
and the list was also checked on an x86-64 Linux cluster.

Usage:
  python3 scripts/ci/fixture_free.py            # check (CI)
  python3 scripts/ci/fixture_free.py --write    # rewrite the list after
                                                # inspecting every new entry
"""
import os
import platform
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LIST = Path(__file__).with_name("fixture_free_tests.txt")
FIXTURE_PANIC = "missing Q reference fixture"


def parse(log):
    """Map `target::test` to (status, failure text)."""
    results, target, current = {}, None, None
    failures = {}
    log = re.sub(r"\x1b\[[0-9;]*m", "", log)
    for line in log.splitlines():
        m = re.match(r"\s*Running (.+?) \(([^)]*)\)", line)
        if m:
            # tests/foo.rs or unittests src/lib.rs (target/.../rustfep-hash)
            target = re.sub(r"-[0-9a-f]{16}$", "", Path(m.group(2)).name)
            continue
        m = re.match(r"\s*Doc-tests (\S+)", line)
        if m:
            target = f"doc-{m.group(1)}"
            continue
        m = re.match(r"test (.+?) \.\.\. (ok|FAILED|ignored)$", line)
        if m and target:
            results[f"{target}::{m.group(1)}"] = m.group(2)
            continue
        m = re.match(r"---- (.+?) stdout ----$", line)
        if m and target:
            current = f"{target}::{m.group(1)}"
            failures[current] = ""
            continue
        if current is not None:
            if line.startswith("failures:") or line.startswith("test result"):
                current = None
            else:
                failures[current] += line + "\n"
    return results, failures


def main():
    write = "--write" in sys.argv[1:]
    system = ROOT / "reference/system"
    if system.exists():
        sys.exit(f"{system} exists: run this in a tree without fixtures (CI, or a "
                 "`git archive HEAD` export); with fixtures every test should pass")
    env = {k: v for k, v in os.environ.items()
           if k not in ("RUSTFEP_REFERENCE", "Q_FIXTURES_DIR")}
    # CI toolchain actions set CARGO_TERM_COLOR=always; the parser needs plain text.
    env["CARGO_TERM_COLOR"] = "never"
    run = subprocess.run(["cargo", "test", "--workspace", "--no-fail-fast", "--",
                          "--include-ignored"], cwd=ROOT, env=env, text=True,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    print(run.stdout[-4000:])
    results, failures = parse(run.stdout)
    if not results:
        sys.exit("no test results parsed")
    passed = sorted(k for k, v in results.items() if v == "ok")
    failed = sorted(k for k, v in results.items() if v == "FAILED")
    ignored = sorted(k for k, v in results.items() if v == "ignored")
    print(f"fixture-free run: {len(passed)} passed, {len(failed)} failed, "
          f"{len(ignored)} ignored")
    problems = []
    for name in failed:
        if FIXTURE_PANIC not in failures.get(name, ""):
            problems.append(f"failed without the missing-fixture panic: {name}")
    problems += [f"ignored despite --include-ignored: {n}" for n in ignored]
    arch = platform.machine().replace("aarch64", "arm64")
    tagged = re.compile(r"\[(\w+)\] (\S+)$")
    lines = [n for n in LIST.read_text().splitlines() if n and not n.startswith("#")]
    other = [n for n in lines if (m := tagged.match(n)) and m.group(1) != arch]
    here = {m.group(2): n for n in lines if (m := tagged.match(n)) and m.group(1) == arch}
    if write:
        # Entries of other architectures cannot be checked here: keep them.
        entries = sorted(other + [here.get(n, n) for n in passed],
                         key=lambda n: n.split("] ")[-1])
        LIST.write_text("# Tests that pass without reference/system (scripts/ci/fixture_free.py).\n"
                        "# Each entry was inspected: it builds its inputs in memory.\n"
                        "# `[arch] name`: the test exists on that architecture only.\n"
                        + "".join(f"{n}\n" for n in entries))
        print(f"wrote {LIST} ({len(passed)} tests here, {len(other)} of other architectures kept)")
    else:
        want = {n for n in lines if not tagged.match(n)} | set(here)
        problems += [f"passes without fixtures but is not listed (vacuous?): {n}"
                     for n in passed if n not in want]
        problems += [f"listed but did not pass: {n}" for n in sorted(want - set(passed))]
    if run.returncode == 0 and failed:
        problems.append("cargo test exited 0 despite failures")
    for p in problems:
        print(p)
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
