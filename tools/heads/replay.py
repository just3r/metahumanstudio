"""Replay a complete saved Ultra pool in a scratch state copy, without GPU inference."""

import json
import shutil
import sys
import time
from pathlib import Path
from tools.heads.solve import run
from tools.heads.bake import main as bake

if (
    __name__ != '__main__'
    or not Path('state/.trial').is_file()
    or Path('state/.trial').read_text().strip() != str(Path.cwd())
    or not sys.argv[1].isalnum()
):
    raise SystemExit('Käytä testikopiota')
parent = Path('state/jobs') / sys.argv[1]
for name, quality, compact, locked in [
    ('T16', 'high', False, None),
    ('Ear16', 'high', False, None),
    ('EarU', 'ultra', True, None),
    ('U16', 'ultra', True, None),
    ('U128', 'ultra', False, None),
    ('LockT', 'high', False, 'pool0/2/head.obj'),
    ('LockU', 'ultra', True, 'pool0/2/head.obj'),
]:
    target = parent.parent / name
    if (target / 'times.json').exists():
        continue
    target.mkdir(exist_ok=True)
    for pattern in (
        'image*.png',
        'mask*.png',
        'neck*',
        'input.png',
        'prior.png',
        'measured.json',
        'view*.png',
    ):
        for src in parent.glob(pattern):
            shutil.copyfile(src, target / src.name)
    for path in ('experts', 'pool0', 'pool1', 'pool2'):
        shutil.copytree(parent / path, target / path, dirs_exist_ok=True)
    cfg = json.loads((parent / 'capture.json').read_text())
    for key in ('rebuilt_from', 'pool_source', 'width_only'):
        cfg.pop(key, None)
    cfg.update(quality=quality, compact_search=compact, texture_id=name, color_4k=True)
    if name in ('Ear16', 'EarU'):
        cfg['conservative_ears'] = True
    (target / 'capture.json').write_text(json.dumps(cfg))
    Path('state/textures', name).mkdir(exist_ok=True)
    start = time.monotonic()
    run(target, locked=locked)
    stop = time.monotonic()
    bake(target)
    result = dict(solve=stop - start, bake=time.monotonic() - stop)
    print(name, result, flush=True)
    (target / 'times.json').write_text(json.dumps(result))
