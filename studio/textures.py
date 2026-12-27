"""Additive texture records. A binding is a reversible, per-geometry choice."""

import json
import shutil
import threading
import time
import uuid
from . import jobs, pictures, skin, artifacts
from .geometry import ROOT, sha, validate

PYTHON = ROOT / '.texture-venv/bin/python'
MODELS = ROOT / 'models/texture'
cache_lock = threading.Lock()


def install(db):
    (jobs.STATE / 'textures').mkdir(exist_ok=True)
    db.execute("""CREATE TABLE IF NOT EXISTS textures (
        id TEXT PRIMARY KEY, created REAL, job TEXT, mesh INTEGER, seed INTEGER, steps INTEGER,
        status TEXT, duration REAL DEFAULT 0, ram INTEGER DEFAULT 0, vram INTEGER DEFAULT 0,
        error TEXT DEFAULT '', resumed INTEGER DEFAULT 0)""")
    db.execute("UPDATE textures SET status='queued',resumed=resumed+1 WHERE status='running'")
    db.execute("UPDATE textures SET status='cancelled' WHERE status='stopping'")
    db.execute("""CREATE TABLE IF NOT EXISTS bindings (
        job TEXT, mesh INTEGER, texture TEXT, variant TEXT, PRIMARY KEY(job,mesh))""")
    db.execute("""CREATE TABLE IF NOT EXISTS skin_exports (
        id TEXT PRIMARY KEY, texture TEXT, variant TEXT, sha TEXT)""")


def ready():
    try:
        lock = jobs.load_json(ROOT / 'texture.lock.json')
        return bool(
            lock
            and lock.get('hashes')
            and PYTHON.is_file()
            and jobs.load_json(MODELS / 'installed.json') == lock['hashes']
            and (MODELS / 'TOPOS-Texture/adapter_model.safetensors').stat().st_size == 943918240
            and all(
                (MODELS / 'Qwen-Image-Edit-2511' / name).stat().st_size == spec['size']
                for name, spec in lock['files'].items()
            )
            and sha(ROOT / 'vendor/TOPOS/TOPOS-Texture.py') == lock['script_sha256']
        )
    except (OSError, ValueError, KeyError):
        return False


def folder(tid):
    return jobs.STATE / 'textures' / tid


def row(tid):
    with jobs.db() as db:
        item = db.execute('SELECT * FROM textures WHERE id=?', (tid,)).fetchone()
        if not item:
            raise KeyError(tid)
        return dict(item)


def history(job):
    with jobs.db() as db:
        records = [
            dict(x)
            for x in db.execute('SELECT * FROM textures WHERE job=? ORDER BY created DESC', (job,))
        ]
        bindings = {
            x['mesh']: dict(x) for x in db.execute('SELECT * FROM bindings WHERE job=?', (job,))
        }
    for x in records:
        if x['status'] == 'done':
            detail = jobs.load_json(folder(x['id']) / 'face.json', {})
            x['face_sha256'] = detail.get('face_sha256')
            x['detail'] = bool(detail.get('maps'))
            x['localHead'] = 'contributions' in detail
            x['enhancedFrom'] = detail.get('source_texture')
            x['sizes'] = artifacts.variants(folder(x['id']))
            x['resolution'] = x['sizes'].get('face', x['sizes'].get('base', [0]))[0]
            x['legacySize'] = [
                k
                for k, size in x['sizes'].items()
                if 'variants' not in detail and detail.get('resolution', size) != size
            ]
        x['progress'] = (
            jobs.load_json(folder(x['id']) / 'progress.json', {})
            if x['status'] == 'running'
            else {}
        )
    return records, bindings


def geometry(job, mesh):
    if mesh not in range(4):
        raise ValueError('Virheellinen versio.')
    d = jobs.STATE / 'jobs' / job / str(mesh)
    obj = d / 'head.obj'
    done = jobs.load_json(d / 'done.json')
    if not done or not obj.is_file() or sha(obj) != done['sha']:
        raise ValueError('Pää puuttuu tai sen tarkistussumma on muuttunut.')
    _, _, uv, idx, *_ = validate(obj)
    if skin.uv_hash(uv, idx) != skin.topology():
        raise ValueError('UV-asettelu poikkeaa TOPOS-mallista.')
    return obj, done['sha']


def enqueue(job, mesh, seed, steps, image=None, crop=None):
    if steps not in (20, 50) or seed not in range(2**32):
        raise ValueError('Tarkista siemen ja askeleet.')
    r = jobs.row(job)
    _, digest = geometry(job, mesh)
    image_id = image or r['image']
    if not image_id:
        raise ValueError('Valitse uusi etukuva ja rajaa se.')
    src = jobs.STATE / 'images' / image_id
    front = crop if image else (json.loads(r['crops'] or '{}') or {}).get('front')
    if not front or not (src / 'source.png').is_file():
        raise ValueError('Alkuperäinen kuva tai rajaus puuttuu. Valitse uusi etukuva ja rajaa se.')
    if shutil.disk_usage(jobs.STATE).free < 256 * 2**20:
        raise ValueError('Levytila loppui.')
    tid = uuid.uuid4().hex
    d = folder(tid)
    d.mkdir()
    try:
        pictures.render_crops(src, {'front': front}, d)
        digest_crop = sha(d / 'input.png')
        previous = jobs.STATE / 'jobs' / job / 'input.png'
        if not image and previous.is_file() and sha(previous) != digest_crop:
            raise ValueError('Eturajaus on muuttunut. Valitse kuva ja rajaa se uudelleen.')
        orig = src / 'original'
        lock = jobs.load_json(ROOT / 'texture.lock.json')
        spec = dict(
            id=tid,
            job=job,
            mesh=mesh,
            geometry_sha256=digest,
            uv_sha256=skin.topology(),
            image=image_id,
            input_sha256=sha(orig if orig.is_file() else src / 'source.png'),
            crop=front,
            crop_sha256=digest_crop,
            seed=seed,
            steps=steps,
            cfg=1.2,
            model=lock['repo'],
            revision=lock['revision'],
            topos='581ad9e218cc7559072960ea44464014c808cef3',
            lora_sha256=lock.get('lora_sha256'),
            model_lock_sha256=sha(ROOT / 'texture.lock.json'),
        )
        (d / 'spec.json').write_text(json.dumps(spec, indent=2))
        with jobs.db() as db:
            db.execute(
                "INSERT INTO textures(id,created,job,mesh,seed,steps,status) VALUES(?,?,?,?,?,?,'queued')",
                (tid, time.time(), job, mesh, seed, steps),
            )
    except Exception:
        shutil.rmtree(d)
        raise
    return tid


def retry(tid):
    r = row(tid)
    if r['status'] not in ('failed', 'cancelled'):
        raise ValueError('Työ ei ole keskeytynyt.')
    spec = jobs.load_json(folder(tid) / 'spec.json')
    if spec.get('source_texture'):
        return enhance(r['job'], r['mesh'], spec['source_texture'])
    return enqueue(r['job'], r['mesh'], r['seed'], r['steps'], spec['image'], spec['crop'])


def complete(r):
    d = folder(r['id'])
    spec = jobs.load_json(d / 'spec.json')
    obj, digest = geometry(r['job'], r['mesh'])
    metrics = jobs.load_json(d / 'metrics.json')
    if (
        digest != spec['geometry_sha256']
        or spec['crop_sha256'] != sha(d / 'input.png')
        or metrics['seed'] != r['seed']
        or metrics['steps'] != r['steps']
        or metrics['adapter_delta']['mean'] <= 1e-6
    ):
        raise ValueError('Generointituloksen tarkistus epäonnistui.')
    summary = skin.finish(d)
    skin.finish(d, 'face')
    dest = d / str(r['mesh']) / 'face'
    skin.make_glb(obj, d / 'face.png', dest, digest)
    (d / 'result.json').write_text(
        json.dumps(
            dict(
                **spec,
                colors=summary,
                metrics_sha256=sha(d / 'metrics.json'),
                preview_sha256=sha(dest / 'preview.glb'),
            ),
            indent=2,
        )
    )


def color(tid, variant):
    d = folder(tid)
    spec = jobs.load_json(d / 'result.json')
    png = d / f'{variant}.png'
    meta = spec['colors']
    if variant == 'face':
        with cache_lock:
            if not (d / 'face.json').exists():
                if sha(d / 'raw.png') != meta['raw_sha256']:
                    raise ValueError('Ennuste on muuttunut.')
                skin.finish(d, 'face')
            meta = jobs.load_json(d / 'face.json')
            if (
                meta['raw_sha256'] != spec['colors']['raw_sha256']
                or meta['uv_sha256'] != spec['uv_sha256']
            ):
                raise ValueError('Värikartta ei vastaa alkuperäistä ennustetta.')
    if sha(png) != meta[variant + '_sha256']:
        raise ValueError('Värikartta on muuttunut.')
    return png, spec


def paths(tid, job, mesh, variant, verify=False):
    r = row(tid)
    if (
        r['status'] != 'done'
        or job != r['job']
        or variant not in ('base', 'raw', 'face')
        or mesh not in range(4)
    ):
        raise ValueError('Valittu tekstuuri ei kuulu työhön tai ei ole valmis.')
    d = folder(tid)
    dest = d / str(mesh) / variant
    png, spec = color(tid, variant)
    with cache_lock:
        if verify or not (dest / 'preview.glb').is_file():
            obj, digest = geometry(job, mesh)
            if spec['uv_sha256'] != skin.topology():
                raise ValueError('UV ei ole yhteensopiva.')
            skin.make_glb(obj, png, dest, digest)
    return png, dest, spec


def bind(job, mesh, tid, variant):
    if tid:
        paths(tid, job, mesh, variant, True)
    else:
        geometry(job, mesh)
    with jobs.db() as db:
        if tid:
            db.execute('INSERT OR REPLACE INTO bindings VALUES(?,?,?,?)', (job, mesh, tid, variant))
        else:
            db.execute('DELETE FROM bindings WHERE job=? AND mesh=?', (job, mesh))


def run(worker, r):
    tid = r['id']
    d = folder(tid)
    if jobs.load_json(d / 'spec.json', {}).get('source_texture'):
        import sys

        return worker.execute(
            r,
            d,
            [sys.executable, '-m', 'studio.enhance', str(d)],
            [d / 'result.json', d / 'face.json'],
            'textures',
        )
    if not ready():
        return (
            'failed',
            'Tekstuurimalli puuttuu. Suorita ./studio.sh texture-models ja käynnistä palvelu uudelleen.',
        )
    if sha(d / 'input.png') != jobs.load_json(d / 'spec.json')['crop_sha256']:
        return 'failed', 'Rajauksen tarkistussumma ei täsmää.'
    (d / 'metrics.json').unlink(missing_ok=True)
    args = [str(PYTHON), '-m', 'studio.texture_infer', str(d), str(r['seed']), str(r['steps'])]
    result = worker.execute(r, d, args, [d / 'metrics.json', d / 'raw.png'], 'textures')
    if result[0] != 'done':
        return result
    t = time.monotonic()
    complete(r)
    metrics = jobs.load_json(d / 'metrics.json')['timeline'][-1]
    with jobs.db() as db:
        db.execute(
            'UPDATE textures SET duration=duration+?,ram=max(ram,?),vram=max(vram,?) WHERE id=?',
            (round(time.monotonic() - t, 2), metrics['rss'], metrics['reserved'], tid),
        )
    return 'done', ''


def enhance(job, mesh, source):
    parent = row(source)
    if parent['job'] != job or parent['status'] != 'done':
        raise ValueError('Valitse työhön kuuluva valmis tekstuuri.')
    png, original = color(source, 'face')
    detail = jobs.load_json(folder(source) / 'face.json')
    if detail.get('source_texture') or original.get('model', '').endswith(' raw'):
        raise ValueError('Valitse alkuperäinen PBR-kartta.')
    obj, digest = geometry(job, mesh)
    if shutil.disk_usage(jobs.STATE).free < 3 * 2**30:
        raise ValueError('8K-tarkennus tarvitsee 3 Gt vapaata levytilaa.')
    tid = uuid.uuid4().hex
    d = folder(tid)
    d.mkdir()
    try:
        spec = upscale_spec(tid, job, mesh, digest, source, png, detail, parent['seed'])
        (d / 'spec.json').write_text(json.dumps(spec))
        with jobs.db() as db:
            db.execute(
                "INSERT INTO textures(id,created,job,mesh,seed,steps,status) VALUES (?,?,?,?,?,0,'queued')",
                (tid, time.time(), job, mesh, parent['seed']),
            )
    except Exception:
        shutil.rmtree(d)
        raise
    return tid


def upscale_spec(tid, job, mesh, digest, source, png, detail, seed):
    return dict(
        id=tid,
        job=job,
        mesh=mesh,
        geometry_sha256=digest,
        source_texture=source,
        source_sha256=sha(png),
        views=detail.get('views', 1),
        uv_sha256=skin.topology(),
        model='Real-ESRGAN x2',
        revision='c830d067',
        seed=seed,
        steps=0,
        cfg=0,
        lora_sha256=None,
    )
