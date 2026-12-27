"""Install data only from the pinned ICT release after env.sh guard."""

import concurrent.futures, hashlib, subprocess, json
from pathlib import Path
import numpy as np

model = Path('/mnt/data/ai-models/images/metahuman-studio/phase3/ict')
rev = 'da5f95a607f5e6b37755b38d3385d7f2853732e5'


def raw(url):
    return subprocess.check_output(['curl', '-fsSL', '--retry', '3', '--max-time', '90', url])


def install():
    subprocess.run(['bash', '-ec', 'source env.sh; guard'], check=True)
    assert model.resolve() == model and Path('/mnt/data').is_mount()
    model.mkdir(exist_ok=True, parents=True)
    tree = json.loads(
        raw('https://api.github.com/repos/ICT-VGL/ICT-FaceKit/git/trees/' + rev + '?recursive=1')
    )
    assert tree['sha'] == rev
    files = {i['path']: i['sha'] for i in tree['tree']}

    def get(name):
        p = model / Path(name).name
        data = (
            p.read_bytes()
            if p.exists()
            else raw('https://raw.githubusercontent.com/ICT-VGL/ICT-FaceKit/' + rev + '/' + name)
        )
        assert hashlib.sha1(f'blob {len(data)}\0'.encode() + data).hexdigest() == files[name]
        if not p.exists():
            p.write_bytes(data)
        if p.suffix == '.obj':
            return np.array(
                [s.split()[1:4] for s in data.splitlines() if s.startswith(b'v ')], dtype=np.float32
            )

    get('LICENSE')
    get('FaceXModel/vertex_indices.json')
    v = get('FaceXModel/generic_neutral_mesh.obj')
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        modes = (
            np.stack(list(pool.map(get, [f'FaceXModel/identity{i:03d}.obj' for i in range(100)])))
            - v
        )
        names = json.loads((model / 'vertex_indices.json').read_text())['expressions']
        motions = np.stack(list(pool.map(get, [f'FaceXModel/{n}.obj' for n in names]))) - v
    np.savez_compressed(model / 'expressions.npz', names=names, motions=motions)
    np.savez(model / 'basis.npz', mean=v, modes=modes)
    print(model.resolve(), v.shape, modes.shape)


if __name__ == '__main__':
    install()
