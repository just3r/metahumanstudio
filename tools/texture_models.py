"""Install exact official files onto the checked ADATA filesystem only."""

import concurrent.futures, fcntl, hashlib, json, os, shutil, subprocess, zipfile
from pathlib import Path

root = Path(__file__).resolve().parents[1]
base = Path('/mnt/data/ai-models')
dest = base / 'images/metahuman-studio/texture'
cache = base / 'shared/cache/metahuman-studio/texture'
info = json.loads((root / 'texture.lock.json').read_text())


def guard():
    subprocess.run(['bash', '-ec', 'source ./env.sh; guard'], cwd=root, check=True)
    for path in (dest, cache):
        if path.resolve() != path:
            raise RuntimeError('Symlink')
        path.mkdir(parents=True, exist_ok=True)
        if path.stat().st_dev != Path('/mnt/data').stat().st_dev:
            raise RuntimeError('ADATA mount mismatch')


guard()
lock = (cache / 'models.lock').open('w')
fcntl.flock(lock, fcntl.LOCK_EX)


def check(path, size, h):
    if not path.is_file() or path.is_symlink() or path.stat().st_size != size:
        return False
    with path.open('rb') as f:
        if h and len(h) == 40:
            if hashlib.sha1(f'blob {size}\0'.encode() + f.read()).hexdigest() != h:
                return False
            f.seek(0)
        digest = hashlib.file_digest(f, 'sha256').hexdigest()
    if h and len(h) == 64 and h != digest:
        return False
    return digest


def fetch(item):
    name, spec = item
    size, h = spec['size'], spec['hash']
    if name == 'TOPOS-Texture.zip':
        url = (
            'https://drive.usercontent.google.com/download?id='
            + info['lora']
            + '&export=download&confirm=t'
        )
        path = cache / name
    else:
        url = 'https://huggingface.co/' + info['repo'] + '/resolve/' + info['revision'] + '/' + name
        path = dest / 'Qwen-Image-Edit-2511' / name
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache / (name.replace('/', '_') + '.part')
    for p in (tmp, path):
        if p.is_symlink() or p.resolve() != p or p.parent.stat().st_dev != dest.stat().st_dev:
            raise RuntimeError(p)
    digest = check(path, size, h)
    if not digest:
        guard()
        if tmp.exists() and tmp.stat().st_size >= size and not check(tmp, size, h):
            tmp.unlink()
        if not tmp.exists() or tmp.stat().st_size != size:
            print('GET', name, size, flush=True)
            args = [
                'curl',
                '-fsSL',
                '--retry',
                '6',
                '--retry-all-errors',
                '--speed-time',
                '90',
                '--speed-limit',
                '10000',
                '--max-filesize',
                str(size),
                '-o',
                str(tmp),
                url,
            ]
            p = subprocess.run(args[:2] + ['-C', '-'] + args[2:])
            if p.returncode == 33:
                subprocess.run(args, check=True)
            else:
                p.check_returncode()
        digest = check(tmp, size, h)
        if not digest:
            raise ValueError('Hash or size mismatch ' + name)
        tmp.replace(path)
    print('OK', name, digest, flush=True)
    return name, digest


files = {
    'TOPOS-Texture.zip': {'size': info['lora_size'], 'hash': info.get('lora_sha256')},
    **info['files'],
}
if not (dest / 'installed.json').exists() and shutil.disk_usage(dest).free < 70 * 10**9:
    raise SystemExit('Tilaa tarvitaan 70 Gt')
with concurrent.futures.ThreadPoolExecutor(6) as pool:
    results = dict(pool.map(fetch, files.items()))
with zipfile.ZipFile(cache / 'TOPOS-Texture.zip') as archive:
    for member in archive.infolist():
        name = Path(member.filename).name
        if name not in ('adapter_config.json', 'adapter_model.safetensors', 'README.md'):
            continue
        if member.file_size > 3 * 10**9:
            raise ValueError(name)
        path = dest / 'TOPOS-Texture' / name
        path.parent.mkdir(exist_ok=True)
        if path.resolve() != path:
            raise ValueError(path)
        key = 'TOPOS-Texture/' + name
        digest = check(path, member.file_size, info.get('hashes', {}).get(key))
        if not digest or 'hashes' not in info:
            tmp = cache / (name + '.extract')
            with archive.open(member) as f, tmp.open('wb') as out:
                shutil.copyfileobj(f, out)
            digest = check(tmp, member.file_size, info.get('hashes', {}).get(key))
            if not digest:
                raise ValueError(name)
            tmp.replace(path)
        results[key] = digest
assert 'TOPOS-Texture/adapter_model.safetensors' in results
if 'hashes' in info and results != info['hashes']:
    raise ValueError('Invalid model checksums')
(dest / 'installed.json').write_text(json.dumps(results, indent=2))
