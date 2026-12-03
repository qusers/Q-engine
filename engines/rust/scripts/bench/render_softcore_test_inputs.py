"""Recreate just the six oracle driver inputs and both topologies. No MD."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts/reference'))
import softcore_cases as sc


def main(geo, dest):
    dest.mkdir(parents=True, exist_ok=False)
    pins = {name: h for line in (ROOT/'reference/fixtures.sha256').read_text().splitlines()
            for h, name in [line.split(maxsplit=1)] if name.startswith('softcore/')}

    def write(name, text):
        data = text.encode()
        actual = sc.sha(data)
        if actual != pins['softcore/' + name]:
            raise ValueError(f'{name}: {actual}, expected {pins["softcore/" + name]}')
        (dest/name).write_bytes(data)
        print(f'softcore input {name} {actual}', flush=True)

    write('na_benzene_water_geometric.top', geo)
    write('na_benzene_water_arithmetic.top', sc.arithmetic_topology(geo))
    for name, c in sc.DRIVERS.items():
        write(name + '.fep', sc.fep_text(c['method'], c['rule'], c.get('charge', False)))
        write(name + '.inp', sc.md_input(c['lam'], sc.DRIVER_STEPS, solvent=sc.BORN_SOLVENT if c.get('charge') else None,
                                        energy=sc.ENERGY, foreign=sc.FOREIGN, mode=c['mode']))


if __name__ == '__main__':
    main(Path(sys.argv[1]).read_text(), Path(sys.argv[2]))
