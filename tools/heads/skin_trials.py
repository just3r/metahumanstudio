"""Re-bake frozen test geometry without modifying the source or its binding."""

import json
import shutil
import sys
import time
from pathlib import Path
from studio.geometry import sha
from .bake import main

if __name__ == '__main__':
    if not Path('state/.trial').exists() or Path('state/.trial').read_text().strip() != str(
        Path.cwd()
    ):
        raise SystemExit('Käytä testikopiota')
    if not sys.argv[1].isalnum():
        raise ValueError('Tarkista työn tunniste.')
    src = Path('state/jobs') / sys.argv[1]
    for name in sys.argv[2:]:
        assert name.isalnum()
        d = src.parent / ('trial' + name)
        out = Path('state/textures') / d.name
        if (out / 'result.json').exists():
            continue
        out.mkdir(exist_ok=True)
        (d / '0').mkdir(exist_ok=True, parents=True)
        (d / 'compare').mkdir(exist_ok=True)
        for pattern in (
            'image*.png',
            'mask*.png',
            'neck*',
            'input.png',
            'prior.png',
            'measured.json',
            'ear-alignment.json',
            'lighting.npy',
            'solution.npz',
            'skin-guide.png',
            '0/head.obj',
            'compare/summary.json',
            'experts/*.npz',
        ):
            for path in src.glob(pattern):
                dest = d / path.relative_to(src)
                dest.parent.mkdir(exist_ok=True)
                shutil.copyfile(path, dest)
        cfg = json.loads((src / 'capture.json').read_text())
        cfg.update(
            texture_id=d.name,
            overlap_tone=name in ('Overlap', 'HJoint', 'HOnly'),
            skin_detail='guide' if name == 'Guide' else 'photo' if name == 'Photo' else 'classic',
        )
        if name in ('NoTone', 'HOnly'):
            cfg['match_tone'] = False
        if name.startswith('Fill'):
            job = Path('state/bench') / name[4:]
            assert sha(job / 'input.png') == sha(d / 'input.png')
            shutil.copyfile(job / 'raw.png', d / 'prior.png')
            cfg['prior_sha'] = sha(d / 'prior.png')
        (d / 'capture.json').write_text(json.dumps(cfg))
        start = time.monotonic()
        main(d)
        print(
            name, sha(d / '0/head.obj'), sha(d / 'prior.png'), time.monotonic() - start, flush=True
        )
