"""One network family per process. Release CUDA allocations between workers."""

import json
import runpy
import sys
import time
from pathlib import Path

STAGES = {
    'mid': 'Paikannetaan huulten, sierainten ja kasvojen rajat',
    'eyes': 'Mitataan luomet, iirikset ja katsesuunta',
    'david': 'Arvioidaan syvyys ja pinnan suunnat',
    'fusion': 'Yhdistetään kuvakulmat 3D-pinnaksi',
    'mid.delight': 'Arvioidaan iholle osuvan valon vaikutus',
}


def run():
    name = sys.argv.pop()
    d = Path(sys.argv[1])
    start = time.monotonic()

    def mark(reserved):
        (d / 'stage.tmp').write_text(json.dumps({'stage': STAGES[name], 'reserved': reserved}))
        (d / 'stage.tmp').replace(d / 'progress.json')

    mark(0)
    runpy.run_module(f'tools.experts.{name}', run_name='__main__', alter_sys=True)
    torch = sys.modules.get('torch')
    reserved = round(torch.cuda.max_memory_reserved() / 2**20) if torch else 0
    if name == 'fusion':
        stages = json.loads((Path(sys.argv[2]) / 'fusion.json').read_text())['stages']
        reserved = max([reserved] + [stage['peak_reserved_MiB'] for stage in stages.values()])
    mark(reserved)
    print(f'{name} {time.monotonic() - start:.2f} s, {reserved} MiB CUDA', flush=True)


if __name__ == '__main__':
    run()
