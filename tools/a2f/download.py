"""Fetch the pinned NVIDIA files to the mounted model store, never into the repo."""

import hashlib
import json
import os
import subprocess
import tempfile
from pathlib import Path

root = Path('/mnt/data/ai-models/audio/metahuman-studio')
model = json.loads(Path(__file__).with_name('model.lock.json').read_text())
dest = root / 'Audio2Face-3D-v3.0'


def digest(path, expected):
    if len(expected) == 40:
        h = hashlib.sha1(f'blob {path.stat().st_size}\0'.encode())
    else:
        h = hashlib.sha256()
    with path.open('rb') as f:
        for buf in iter(lambda: f.read(1 << 20), b''):
            h.update(buf)
    return h.hexdigest()


def install():
    subprocess.run(['bash', '-ec', 'source env.sh; guard'], check=True)
    if (
        root.resolve() != root
        or os.stat('/mnt/data').st_dev != root.parent.stat().st_dev
    ):
        raise SystemExit('Tarkista ADATA-liitos.')
    dest.mkdir(exist_ok=True, parents=True)
    if dest.resolve() != dest or dest.stat().st_dev != os.stat('/mnt/data').st_dev:
        raise SystemExit('Väärä kohdelevy.')
    for name, value in model['files'].items():
        target = dest / name
        if target.is_file() and digest(target, value) == value:
            continue
        url = (
            f'https://huggingface.co/{model["repo"]}/resolve/{model["revision"]}/{name}'
        )
        with tempfile.NamedTemporaryFile(dir=dest) as tmp:
            subprocess.run(
                [
                    'curl',
                    '-fsSL',
                    '--proto',
                    '=https',
                    '--retry',
                    '4',
                    '--max-time',
                    '1200',
                    url,
                    '-o',
                    tmp.name,
                ],
                check=True,
            )
            if digest(Path(tmp.name), value) != value:
                raise RuntimeError(f'Tarkistussumma ei täsmää {name}')
            os.link(tmp.name, tmp.name + '.ok')
            os.replace(tmp.name + '.ok', target)
        print(target.resolve(), target.stat().st_size, flush=True)


if __name__ == '__main__':
    install()
