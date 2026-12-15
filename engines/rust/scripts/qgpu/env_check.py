"""Smoke check of the qgpu_check_job.sh py mode (docs/qgpu-features.md).

Prints the rustfep build, its mode and thread count, and, when the job
rendered the T14 inputs (QGPU_RENDER_T14=1), the rendered tree.
"""
import os
from pathlib import Path
import sys

import rustfep

print('rustfep', getattr(rustfep, '__version__', '?'), 'fast', rustfep.fast(), 'threads', rustfep.threads())
cases = os.environ.get('QGPU_T14_CASES')
if cases:
    root = Path(cases)
    legs = sorted(p.name for p in root.iterdir() if p.is_dir())
    print('cases', root, 'legs', legs)
    for leg in legs:
        edges = sorted(p.name for p in (root / leg).iterdir())
        print(' ', leg, len(edges), 'edges:', ' '.join(edges))
    edge = sorted((root / '2.protein').iterdir())[0]
    print('example', edge, sorted(p.name for p in edge.iterdir()))
    print((edge / 'md_0500_0500.inp').read_text())
sys.exit(0)
