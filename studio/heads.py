"""Local multi-photo jobs. Reuse Studio's queue, GPU lock and immutable versions."""

import json
import hashlib
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Literal

from PIL import Image
from pydantic import BaseModel, ConfigDict, Field

from . import jobs, pictures, textures
from .geometry import ROOT, sha
from .search import plan, candidate_profile
from . import provenance


class Crop(BaseModel):
    model_config = ConfigDict(strict=True, extra='forbid')
    x: int
    y: int
    size: int


class Photo(BaseModel):
    model_config = ConfigDict(strict=True, extra='forbid')
    image: str = Field(pattern='^[0-9a-f]{32}$')
    crop: Crop | None = None


class Capture(BaseModel):
    model_config = ConfigDict(strict=True, extra='forbid', allow_inf_nan=False)
    photos: list[Photo] = Field(min_length=1, max_length=15)
    parent: str | None = Field(default=None, pattern='^[0-9a-f]{32}$')
    seed: int = Field(default=0, ge=0, le=3)
    mode: Literal['default', 'scan'] = 'default'
    engine: Literal['faceanything', 'topos'] = 'faceanything'
    quality: Literal['high', 'quick', 'ultra', 'max'] = 'high'
    skin_detail: Literal['classic', 'photo', 'guide'] = 'classic'
    compact_search: bool = False
    color_4k: bool = False
    fill_steps: Literal[32, 40, 50] = 50
    overlap_tone: bool = False
    conservative_ears: bool = False
    refine_lids: bool = True
    refine_ears: bool = True
    fixed_primary: bool = False
    match_tone: bool = True
    crown_mm: int = Field(default=0, ge=0, le=10)
    temple_width: int = Field(default=0, ge=-10, le=6)
    texture: Literal['pbr', 'raw'] = 'pbr'
    cleanup: bool | None = None
    focal_length: Literal['auto', 'auto_common'] | float | list[float] = 'auto'


def exif(path):
    try:
        with Image.open(path) as im:
            info = im.getexif()
            value = float(info.get_ifd(34665).get(41989, info.get(41989, 0)))
            if 1 <= value <= 2000:
                return value
    except (OSError, ValueError, TypeError, KeyError, AttributeError, OverflowError):
        pass


def rebuild(
    jid,
    quality=None,
    temple_width=None,
    crown_mm=None,
    skin_detail=None,
    refine_ears=None,
    refine_lids=None,
    match_tone=None,
    *,
    refresh_lids=False,
    experiments=None,
):
    previous = jobs.STATE / 'jobs' / jid
    if jobs.row(jid)['status'] != 'done' or not (previous / 'request.json').is_file():
        raise ValueError('Valitse valmis Tarkka 3D-pää -työ.')
    request = json.loads((previous / 'request.json').read_text())
    request.update({k: v for k, v in (experiments or {}).items() if v is not None})
    if quality is not None:
        request['quality'] = quality
    if temple_width is not None:
        request['temple_width'] = temple_width
    if refine_lids is not None:
        request['refine_lids'] = refine_lids
    else:
        request.setdefault('refine_lids', False)
    if refine_ears is not None:
        request['refine_ears'] = refine_ears
    else:
        request.setdefault('refine_ears', False)
    if match_tone is not None:
        request['match_tone'] = match_tone
    else:
        request.setdefault('match_tone', False)
    if crown_mm is not None:
        request['crown_mm'] = crown_mm
    if skin_detail is not None:
        request['skin_detail'] = skin_detail
    if refresh_lids:
        if (
            request['quality'] == 'quick'
            or request['quality'] != jobs.load_json(previous / 'capture.json')['quality']
            or not (previous / 'experts/eyes.npz').is_file()
            or not (previous / 'solution.npz').is_file()
        ):
            raise ValueError('Luomien päivitys vaatii työn alkuperäisen laadun ja silmämittaukset.')
        request['refine_lids'] = True
    return queue(Capture.model_validate(request), previous, refresh_lids=refresh_lids)


def validated(spec, *, existing=False):
    cfg = spec.model_dump()
    if spec.mode == 'scan' and len(spec.photos) < 2:
        raise ValueError('Skannaus vaatii 2–15 valokuvaa.')
    if spec.mode == 'default' and (spec.texture != 'pbr' or spec.cleanup is False):
        raise ValueError('Valitse skannaus, jos haluat säilyttää kuvan valaistuksen tai aukot.')
    if spec.texture == 'raw' and spec.cleanup is not None:
        raise ValueError('Raakatekstuuria ei siistitä.')
    fl = spec.focal_length
    if isinstance(fl, list) and len(fl) != len(spec.photos):
        raise ValueError('Anna yksi polttoväli kuvaa kohti.')
    if not isinstance(fl, str) and not all(
        1 <= n <= 2000 for n in (fl if isinstance(fl, list) else [fl])
    ):
        raise ValueError('Polttovälin tulee olla 1–2000 mm.')
    cfg['cleanup'] = spec.texture == 'pbr' and spec.cleanup is not False
    seen = set()
    sizes = set()
    mirror_pairs = set()
    for entry in cfg['photos']:
        folder = jobs.STATE / 'images' / entry['image']
        if not (folder / 'source.png').is_file():
            raise ValueError('Lähdekuva puuttuu.')
        with Image.open(folder / 'source.png') as im:
            w, h = im.size
        crop = entry['crop']
        if crop:
            x, y, n = [crop[k] for k in ('x', 'y', 'size')]
            pad = int(n * 0.15) if h > w else 0
            if n < 64 or n > min(w, h) or x < -pad or x + n > w + pad or y < 0 or y + n > h:
                raise ValueError('Rajaus ei mahdu kuvaan.')
            sizes.add((n, n))
        else:
            sizes.add((w, h))
        key = (sha(folder / 'source.png'), json.dumps(crop))
        if key in seen:
            raise ValueError('Sama kuva ja rajaus on valittu kahdesti.')
        seen.add(key)
        if not existing and len(cfg['photos']) > 1:
            with Image.open(folder / 'source.png') as im:
                area = im.crop((x, y, x + n, y + n)) if crop else im
                area = area.convert('RGB')

                def pixels(photo):
                    return (photo.size, hashlib.sha256(photo.tobytes()).digest())

                signature = pixels(area)
                mirrored = pixels(area.transpose(Image.Transpose.FLIP_LEFT_RIGHT))
                if signature != mirrored and signature in mirror_pairs:
                    raise ValueError('Sama rajaus tai sen peilikuva ei ole uusi havainto.')
                mirror_pairs.update([signature, mirrored])
        origin = jobs.load_json(folder / 'hqhead.json', {})
        if origin:
            if not origin.get('approved') or origin['front'] not in [p.model_dump() for p in spec.photos]:
                raise ValueError('Säilytä hyväksytyn HQ-Head-kuvan alkuperäinen etukuva ja rajaus.')
            entry['hqhead'] = origin
        entry['exif'] = exif(folder / 'original')
    if cfg['photos'][0].get('hqhead') and spec.fixed_primary:
        raise ValueError('Valitse alkuperäinen valokuva pääkuvaksi.')
    if fl == 'auto_common' and len(sizes) > 1:
        raise ValueError('Yhteinen polttoväli vaatii samankokoiset kuvat.')
    return cfg


check_lock = threading.Lock()


def check_views(spec):
    cfg = validated(spec)
    if not check_lock.acquire(blocking=False):
        raise ValueError('Kuvakulmien tarkistus on jo käynnissä.')
    try:
        with tempfile.TemporaryDirectory(dir=jobs.STATE, prefix='angles-') as name:
            folder = Path(name)
            (folder / 'capture.json').write_text(json.dumps(cfg))
            try:
                worker = subprocess.run(
                    [
                        ROOT / '.phase3-venv/bin/python',
                        '-B',
                        '-m',
                        'tools.heads.angles',
                        str(folder),
                    ],
                    cwd=ROOT,
                    timeout=140,
                    capture_output=True,
                    check=False,
                )
            except subprocess.TimeoutExpired:
                raise ValueError('Kuvakulmien tarkistus ylitti aikarajan.') from None
            report = jobs.load_json(folder / 'angles.json', {})
            if worker.returncode or 'angles' not in report:
                raise ValueError(
                    report.get('error', 'Tarkista kuvien rajaus ja kasvojen näkyvyys.')
                )
            return report
    finally:
        check_lock.release()


def queue(spec, previous=None, *, refresh_lids=False):
    cfg = validated(spec, existing=previous is not None)
    if cfg['quality'] in ('max', 'ultra') and shutil.disk_usage(jobs.STATE).free < 5 * 2**30:
        raise ValueError('Tarkennus ja 8K-iho vaativat 5 Gt vapaata levytilaa.')
    if shutil.disk_usage(jobs.STATE).free < 2 * 2**30:
        raise ValueError('Levytilaa on alle 2 Gt.')
    jid = uuid.uuid4().hex
    d = jobs.STATE / 'jobs' / jid
    d.mkdir()
    cfg['texture_id'] = uuid.uuid4().hex
    try:
        if spec.skin_detail == 'guide' and cfg['cleanup'] and cfg['quality'] in ('max', 'ultra'):
            ref = jobs.load_json(ROOT / 'static/reference-views.json', {}).get(spec.photos[0].image)
            if (
                not ref
                or not spec.photos[0].crop
                or ref.get('area') != spec.photos[0].crop.model_dump()
            ):
                raise ValueError('Hiukseton apukuva vaatii sen alkuperäisen eturajauksen.')
            guide = jobs.STATE / 'images' / uuid.UUID(ref['id']).hex / 'source.png'
            with Image.open(guide) as im:
                if im.width != im.height or im.width > 3072:
                    raise ValueError('Apukuvan mitat eivät sovi tähän työhön.')
            shutil.copyfile(guide, d / 'skin-guide.png')
            cfg['guide_sha'] = sha(d / 'skin-guide.png')
        if previous is not None:
            # Reuse frozen inputs without inheriting texture bindings.
            old = jobs.load_json(previous / 'capture.json')
            cfg['rebuilt_from'] = previous.name
            # Width edits have no candidate pool. A later full solve can still
            # reuse the last actual search, subject to input and seed hashes.
            if (previous / 'prior.png').exists():
                cfg['fill'] = dict(provenance.describe_fill(previous, old), new_steps=0)
            if old.get('width_only'):
                cfg['pool_source'] = old.get('pool_source', old['rebuilt_from'])
            for file, field in [('source.obj', 'parent_sha'), ('prior.png', 'prior_sha')]:
                if not (previous / file).exists():
                    if old.get(field):
                        raise ValueError('Alkuperäinen lähtöaineisto puuttuu.')
                    continue
                shutil.copyfile(previous / file, d / file)
                cfg[field] = sha(d / file)
                if old.get(field) and old[field] != cfg[field]:
                    raise ValueError('Lähtöaineisto on muuttunut.')
            if (
                (
                    refresh_lids
                    or spec.temple_width != old.get('temple_width', 0)
                    or spec.crown_mm != old.get('crown_mm', 0)
                    or (
                        spec.refine_lids != old.get('refine_lids', False)
                        and (previous / 'experts/eyes.npz').is_file()
                    )
                    or spec.match_tone != old.get('match_tone', False)
                    or spec.refine_ears != old.get('refine_ears', False)
                    or (
                        spec.quality in ('max', 'ultra')
                        and spec.skin_detail != old.get('skin_detail', 'classic')
                    )
                )
                and (
                    'engine' not in spec.model_fields_set
                    or spec.engine == old.get('engine', 'topos')
                )
                and spec.quality == old['quality']
                and spec.compact_search == old.get('compact_search', False)
                and spec.conservative_ears == old.get('conservative_ears', False)
                and (previous / 'solution.npz').is_file()
            ):
                cfg['width_only'] = True
                cfg['engine'] = old.get('engine', 'topos')
                spec.engine = cfg['engine']
                if old.get('input_order'):
                    cfg['input_order'] = old['input_order']
                # A width-only edit reuses the fitted cameras and frozen observations.
                # A fresh skin and expression set are bound to the new OBJ below.
                for pattern in [
                    'measured.json',
                    'image*.png',
                    'mask*.png',
                    'neck*.png',
                    'neck*.json',
                    'solution.npz',
                    'cameras.json',
                    'lighting.npy',
                    'ear-alignment.json',
                    'experts/*.npz',
                ]:
                    for path in previous.glob(pattern):
                        target = d / path.relative_to(previous)
                        target.parent.mkdir(exist_ok=True)
                        shutil.copyfile(path, target)
                if (previous / 'ear-initial.json').is_file():
                    shutil.copyfile(previous / 'ear-initial.json', d / 'ear-alignment.json')
        elif spec.parent:
            if jobs.row(spec.parent)['status'] != 'done':
                raise ValueError('Valitse valmis lähtöpää.')
            path, digest = textures.geometry(spec.parent, spec.seed)
            shutil.copyfile(path, d / 'source.obj')
            cfg['parent_sha'] = digest
            binding = textures.history(spec.parent)[1].get(spec.seed)
            if binding and cfg['cleanup']:
                prior, source = textures.color(binding['texture'], binding['variant'])
                shutil.copyfile(prior, d / 'prior.png')
                cfg['prior_sha'] = sha(prior)
                cfg['fill'] = provenance.pinned_fill(spec.parent, binding, source, prior)
        (d / 'capture.json').write_text(json.dumps(cfg))
        (d / 'request.json').write_text(spec.model_dump_json())
        with jobs.db() as c:
            c.execute(
                "INSERT INTO jobs(id,created,image,crops,count,status) VALUES(?,?,?,?,1,'queued')",
                (jid, time.time(), spec.photos[0].image, '{}'),
            )
    except Exception:
        shutil.rmtree(d)
        raise
    return jid


def run(worker, r, d):
    cfg = jobs.load_json(d / 'capture.json')
    tid = cfg['texture_id']
    tex = textures.folder(tid)
    tex.mkdir(exist_ok=True)
    python = ROOT / '.phase3-venv/bin/python'
    jid = r['id']

    def execute(interpreter, module, folder, expected, *args):
        return worker.execute(
            jobs.row(jid), d, [str(interpreter), '-m', module, str(folder), *args], expected, 'jobs'
        )

    if not (d / 'measured.json').is_file():
        result = execute(python, 'tools.heads.observe', d, [d / 'measured.json'])
        if result[0] != 'done':
            return result
    views = jobs.load_json(d / 'measured.json')['views']
    # The observer selects the anchor before any image-indexed network is run.
    # Persist the same order for future edits, camera downloads and comparisons.
    cfg = jobs.load_json(d / 'capture.json')
    primary = cfg['photos'][0]['image']
    if cfg.get('input_order'):
        request = jobs.load_json(d / 'request.json')
        request['photos'] = [dict(image=p['image'], crop=p.get('crop')) for p in cfg['photos']]
        request['focal_length'] = cfg['focal_length']
        (d / 'request.tmp').write_text(json.dumps(request))
        (d / 'request.tmp').replace(d / 'request.json')
    front = views[0]['crop']
    pictures.render_crops(jobs.STATE / 'images' / primary, dict(front=front), d)
    with jobs.db() as c:
        c.execute(
            'UPDATE jobs SET image=?,crops=? WHERE id=?',
            (primary, json.dumps(dict(front=front)), jid),
        )
    width_only = cfg.get('width_only', False)
    fa = cfg.get('engine') == 'faceanything'
    if fa and not width_only:
        result = execute(sys.executable, 'tools.heads.face_predict', d, [d / 'face-depth.npz'])
        if result[0] != 'done':
            return result
    if not fa and not width_only and not all(jobs.model_status(full=True).values()):
        raise ValueError('TOPOS-painojen tarkistus epäonnistui.')
    prior = cfg.get('fill', {})
    if cfg.get('prior_sha'):
        if (
            sha(d / 'prior.png') != cfg['prior_sha']
            or prior.get('color', cfg['prior_sha']) != cfg['prior_sha']
        ):
            raise ValueError('Peritty värikartta muuttui.')
        if not prior.get('pinned') and (
            prior.get('key') != provenance.fill_key(d, cfg)
            or not cfg['cleanup']
            or cfg['quality'] == 'quick'
        ):
            # No silent reuse across crops, steps, weights, workers or unverified legacy runs.
            cfg.pop('prior_sha')
            cfg.pop('fill', None)
            (d / 'capture.tmp').write_text(json.dumps(cfg))
            (d / 'capture.tmp').replace(d / 'capture.json')
    if not cfg.get('prior_sha') and not cfg.get('fill'):
        (d / 'prior.png').unlink(missing_ok=True)
    advanced = cfg['quality'] in ('ultra', 'max')
    for i, amount in [] if width_only or fa else plan(candidate_profile(cfg), views):
        pool = d / f'pool{i}'
        pool.mkdir(exist_ok=True)
        shutil.copyfile(d / f'image{i}.png', pool / 'input.png')
        if advanced:
            (pool / 'compact').touch()
        previous = (
            jobs.STATE / 'jobs' / cfg.get('pool_source', cfg.get('rebuilt_from', '')) / pool.name
        )
        key = provenance.pool_key(pool)
        receipt = pool / 'dependency.txt'
        if not receipt.exists() or receipt.read_text() != key:
            for marker in pool.glob('[0-9]*/done.json'):
                marker.unlink()
            (d / 'result.tmp').unlink(missing_ok=True)
            (pool / 'dependency.tmp').write_text(key)
            (pool / 'dependency.tmp').replace(receipt)
        same = (
            (previous / 'dependency.txt').exists()
            and (previous / 'dependency.txt').read_text() == key
            and cfg.get('rebuilt_from')
            and (previous / 'input.png').exists()
            and sha(previous / 'input.png') == sha(pool / 'input.png')
        )
        seeds = []
        for k in range(amount):
            dest = pool / str(k)

            def valid(path):
                record = jobs.load_json(path / 'done.json', {})
                if record.get('seed') != k:
                    return None
                for file in ['vertices.npy', 'head.obj'] if advanced else ['head.obj']:
                    if (path / file).is_file() and record.get('sha') == sha(path / file):
                        return file

            if valid(dest):
                continue
            file = valid(previous / str(k)) if same else None
            if file:
                dest.mkdir(exist_ok=True)
                for name in (file, 'done.json'):
                    shutil.copyfile(previous / str(k) / name, dest / name)
            else:
                seeds.append(str(k))
        if seeds:
            result = execute(
                sys.executable,
                'studio.infer',
                pool,
                [pool / k / 'done.json' for k in seeds],
                *seeds,
            )
            if result[0] != 'done':
                return result
    if advanced and not width_only and not fa:
        cfg['batch_reductions'] = sorted(
            {
                n
                for marker in d.glob('pool*/[0-9]*/done.json')
                for n in jobs.load_json(marker).get('oom_batches', [])
            },
            reverse=True,
        )
    if not (d / 'result.tmp').exists():
        if not width_only and cfg['quality'] != 'quick' and (ROOT / 'models/multifit').is_dir():
            out = d / 'experts'
            out.mkdir(exist_ok=True)
            for name in ['mid', 'david', 'eyes', 'fusion', 'mid.delight']:
                expected = out / (name.split('.')[-1] + '.npz')
                if expected.is_file():
                    continue
                env = python if name in ('mid', 'david') else sys.executable
                result = execute(env, 'tools.experts', d, [expected], str(out), name)
                if result[0] != 'done':
                    return result
        result = execute(
            python, 'tools.heads.solve', d, [d / 'result.tmp', d / 'compare/summary.json']
        )
        if result[0] != 'done':
            return result
    if cfg['cleanup'] and cfg['quality'] != 'quick' and not cfg.get('prior_sha'):
        if not textures.ready():
            raise ValueError('TOPOS-Texture-painot puuttuvat.')
        receipt = jobs.load_json(d / 'fill-receipt.json', {})
        if not (
            (d / 'metrics.json').is_file()
            and (d / 'raw.png').is_file()
            and receipt.get('key') == provenance.fill_key(d, cfg)
            and receipt.get('sha') == sha(d / 'raw.png')
            and receipt.get('metrics') == sha(d / 'metrics.json')
        ):
            for item in ('raw.png', 'metrics.json'):
                (d / item).unlink(missing_ok=True)
            result = execute(
                textures.PYTHON,
                'studio.texture_infer',
                d,
                [d / 'raw.png', d / 'metrics.json'],
                '2',
                str(cfg.get('fill_steps', 50)),
            )
            if result[0] != 'done':
                return result
        shutil.copyfile(d / 'raw.png', d / 'prior.png')
        cfg['fill'] = provenance.record_fill(d, cfg)
        (d / 'fill-receipt.tmp').write_text(
            json.dumps(
                dict(
                    key=cfg['fill']['key'],
                    sha=cfg['fill']['color'],
                    metrics=sha(d / 'metrics.json'),
                )
            )
        )
        (d / 'fill-receipt.tmp').replace(d / 'fill-receipt.json')
    (d / 'capture.tmp').write_text(json.dumps(cfg))
    (d / 'capture.tmp').replace(d / 'capture.json')
    result = execute(
        python, 'tools.heads.bake', d, [tex / 'result.json', tex / '0/face/preview.glb']
    )
    if result[0] != 'done':
        return result
    result = execute(sys.executable, 'tools.heads.expressions', d, [d / 'parts.npz'])
    if result[0] != 'done':
        return result
    current = jobs.row(jid)
    info = jobs.load_json(d / 'result.tmp')
    bound = tid
    if advanced and not cfg.get('color_4k') and cfg['cleanup'] and cfg['texture'] == 'pbr':
        # Finish both maps before publishing the binding. Keep a usable 4K
        # result even if the optional super-resolution stage cannot run.
        extra = uuid.uuid5(uuid.UUID(jid), 'head-8k').hex
        hd = textures.folder(extra)
        hd.mkdir(exist_ok=True)
        detail = jobs.load_json(tex / 'face.json')
        spec = textures.upscale_spec(extra, jid, 0, info['sha'], tid, tex / 'face.png', detail, 2)
        (hd / 'spec.json').write_text(json.dumps(spec))
        (d / 'progress.json').write_text(
            json.dumps(dict(stage='Viimeistellään 8K-iho ja pintakartat'))
        )
        if not (hd / 'result.json').is_file():
            result = worker.execute(
                current,
                hd,
                [sys.executable, '-m', 'studio.enhance', str(hd)],
                [hd / 'result.json', hd / 'face.json'],
                'jobs',
            )
        else:
            result = ('done', '')
        if result[0] == 'done':
            bound = extra
        elif result[0] != 'failed':
            return result
        else:
            (d / 'upscale-error.txt').write_text(result[1])
        current = jobs.row(jid)
        info['upscale'] = '8K' if bound != tid else '4K'
    if advanced:
        info['label'] = (
            ('Ultra' if cfg['quality'] == 'ultra' else 'Maksimi')
            + ' · '
            + str(len(views))
            + ' kuvaa'
        )
    if width_only or cfg.get('temple_width'):
        info['label'] = f'Ohimot {cfg["temple_width"]:+d} % · {len(views)} kuvaa'
    if advanced and cfg.get('skin_detail') == 'guide' and cfg.get('guide_sha'):
        info['label'] += ' · AI-ihodetaljit'
    if cfg.get('crown_mm'):
        info['label'] += f' · Päälaki −{cfg["crown_mm"]} mm'
    if fa:
        info['engine'] = 'faceanything'
        info['label'] = 'Face Anything · ' + info['label']
    if jobs.load_json(d / 'compare/summary.json', {}).get('eyelid_fit'):
        info['label'] += ' · Luomet'
    info.update(seconds=current['duration'], allocated=current['vram'])
    (d / '0/final.tmp').write_text(json.dumps(info))
    (d / '0/final.tmp').replace(d / '0/done.json')
    with jobs.db() as c:
        c.execute(
            "INSERT OR REPLACE INTO textures(id,created,job,mesh,seed,steps,status,duration,ram,vram) VALUES (?,?,?,0,2,?,'done',?,?,?)",
            (
                tid,
                time.time(),
                jid,
                cfg.get('fill', {}).get('new_steps', 0),
                current['duration'],
                current['ram'],
                current['vram'],
            ),
        )
        if bound != tid:
            c.execute(
                "INSERT OR REPLACE INTO textures(id,created,job,mesh,seed,steps,status,duration,ram,vram) VALUES (?,?,?,0,2,0,'done',?,?,?)",
                (
                    bound,
                    time.time(),
                    jid,
                    jobs.load_json(hd / 'result.json')['seconds'],
                    current['ram'],
                    current['vram'],
                ),
            )
        c.execute("INSERT OR REPLACE INTO bindings VALUES (?,0,?,'face')", (jid, bound))
        c.execute('UPDATE jobs SET selected=0 WHERE id=?', (jid,))
    return 'done', ''
