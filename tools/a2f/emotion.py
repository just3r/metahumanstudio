"""Use Hugging Face's own authenticated downloader after the account grant."""

import json
import os
import subprocess
from pathlib import Path

from download import digest, root

model = json.loads(Path(__file__).with_name('emotion.lock.json').read_text())
dest = root / 'Audio2Emotion-v2.2'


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
    cache = Path('/mnt/data/ai-models/shared/cache/metahuman-studio/hf')
    os.environ.update(
        HF_HUB_CACHE=str(cache / 'hub'),
        HF_XET_CACHE=str(cache / 'xet'),
        HF_HUB_DISABLE_XET='1',
        HF_HUB_DOWNLOAD_TIMEOUT='120',
    )
    from huggingface_hub import hf_hub_download

    for name, value in model['files'].items():
        target = dest / name
        if not target.is_file() or digest(target, value) != value:
            hf_hub_download(
                model['repo'], name, revision=model['revision'], local_dir=dest
            )
        if digest(target, value) != value:
            raise RuntimeError(f'Tarkistussumma ei täsmää {name}')
        print(target.resolve(), target.stat().st_size, flush=True)


if __name__ == '__main__':
    install()
