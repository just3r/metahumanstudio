"""Verify the download independently of the server, including FBX contents via Blender."""

import json
import hashlib
import subprocess
import tempfile
import zipfile
from pathlib import Path


def sha(b):
    return hashlib.sha256(b).hexdigest()


def check():
    j = json.loads(Path('reports/selected.json').read_text())
    seed = j['selected']
    version = j['versions'][seed]
    root = Path('state/jobs') / j['id'] / str(seed)
    with (
        zipfile.ZipFile('reports/MetaHuman.zip') as archive,
        tempfile.TemporaryDirectory(dir='reports') as tmp,
    ):
        m = json.loads(archive.read('manifest.json'))
        assert m['seed'] == seed and m['job'] == j['id'] and m['export_id'] == version['export']
        assert m['geometry_sha256'] == sha(archive.read('head.obj')) == version['sha']
        assert set(archive.namelist()) == set(m['sha256']) | {'manifest.json'}
        assert {
            'head.obj',
            'head.fbx',
            'fit.fbx',
            'OHJE.md',
            '04_verify.py',
            '03_sequencer.py',
            '01_import.py',
            '02_epic_cloud.py',
        } <= set(m['sha256'])
        for f, digest in m['sha256'].items():
            data = archive.read(f)
            assert (
                sha(data) == digest
                and Path(f).name == f
                and f not in ('input.png', 'source.png', 'original')
            )
            assert (
                b'/opt/' not in data
                and b'/home/' not in data
                and b'/mnt/data' not in data
            )
            if f.endswith('.py'):
                compile(data, f, 'exec')
            if f.endswith(('.obj', '.fbx', '.png')):
                assert data == (root / f).read_bytes()
        archive.extractall(tmp)
        for f in ('fit.fbx', 'head.fbx'):
            assert json.loads(archive.read('roundtrip.json'))[f]['passed']
        path = Path(tmp).resolve()
        subprocess.run(
            [
                'vendor/blender/blender',
                '-b',
                '--factory-startup',
                '--disable-autoexec',
                '--python-exit-code',
                '1',
                '--python',
                'tools/fbx.py',
                '--',
                str(path),
                '--verify-only',
            ],
            check=True,
        )
    print(
        'PASS', j['id'], seed, m['geometry_sha256'], sha(Path('reports/MetaHuman.zip').read_bytes())
    )


if __name__ == '__main__':
    check()
