"""Repairs Q's built-in `-DPROFILING` timers in md.f90 (Q ebb00769) so that
an MPI build runs: as shipped it writes `profile(12)` in an array of 11 and
zeroes `all_node_times` on nodes where it is not allocated (segfault).
Timing code only; used for the Q MPI phase profile (docs/4-thread-gap.md).

  python3 scripts/bench/q_profiling_patch.py path/to/src/q6/md.f90
"""
import sys
from pathlib import Path

p = Path(sys.argv[1])
t = p.read_text()
for old, new in [
    ("num_profiling_times = 11", "num_profiling_times = 12"),
    ("  profile(11)%name = 'Update vel. & coords.'\n",
     "  profile(11)%name = 'Update vel. & coords.'\n  profile(12)%name = 'Temperature'\n"),
    ("  all_node_times(:) = 0.0\n", "  if (nodeid .eq. 0) all_node_times(:) = 0.0\n"),
    ("  if (nodeid .eq. 0) then\n    allocate(all_node_times(num_profiling_times*numnodes), stat=alloc_status)",
     "  if (nodeid .ne. 0) allocate(all_node_times(1))\n  if (nodeid .eq. 0) then\n"
     "    allocate(all_node_times(num_profiling_times*numnodes), stat=alloc_status)"),
]:
    assert t.count(old) == 1, old
    t = t.replace(old, new)
p.write_text(t)
print("patched", p)
