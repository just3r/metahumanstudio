"""Private draft views. Only an explicit approval creates a Studio image."""

import fcntl
import json
import os
import secrets
import shutil
import subprocess
import threading
import time
import uuid
from pathlib import Path
from typing import Literal

from PIL import Image, ImageOps
from pydantic import BaseModel, Field

from . import heads, jobs, pictures
from .geometry import ROOT

# Signed camera yaw, positive when the nose projects to the viewer's right.
TARGETS = {'left45': -45, 'left90': -90, 'right45': 45, 'right90': 90}
Key = Literal['right45', 'right90', 'left45', 'left90']
lock = threading.Lock()


class Request(BaseModel):
    basic: bool = False
    photos: list[heads.Photo] = Field(min_length=1, max_length=15)
    targets: list[Key] | None = Field(default=None, min_length=1, max_length=4)


class Approval(BaseModel):
    choices: dict[Key, int] = Field(max_length=4, strict=True)

    model_config = {"extra":"forbid","strict":True}


def missing(angles):
    return [
        k for k, yaw in TARGETS.items() if not any(abs(a - yaw) <= 19 for a in angles)
    ]


def plan(req):
    report = heads.check_views(heads.Capture(photos=req.photos))
    eligible = [
        i
        for i, p in enumerate(req.photos)
        if not (jobs.STATE / 'images' / p.image / 'hqhead.json').exists()
        and abs(report['angles'][i]) <= 18
        and abs(report['pitch'][i]) <= 20
    ]
    if not eligible:
        raise ValueError('Lisää suora alkuperäinen etukuva ja rajaa koko pää mukaan.')
    i = min(eligible, key=lambda j: abs(report['angles'][j]) + abs(report['pitch'][j]))
    todo = missing(report['angles'])
    if req.basic:
        # Basic has just three slots. A real oblique photo still covers that side.
        todo = [
            k
            for k in todo
            if abs(TARGETS[k]) == 90
            and not any(abs(a) > 18 and a * TARGETS[k] > 0 for a in report['angles'])
        ]
    if req.targets:
        todo = [k for k in todo if k in req.targets]
    return req.photos[i], todo, report['regions'][i]


def generate(req):
    if not lock.acquire(False):
        raise ValueError('Kuvakulmien luonti on jo käynnissä.')
    try:
        front, keys, region = plan(req)
        if not keys:
            return {'views': []}
        if len(req.photos) >= 15:
            raise ValueError('Kuvia on jo 15.')
        if not (ROOT / 'hqhead/.validated-3090').is_file():
            raise ValueError('HQ-Head odottaa RTX 3090 -varmennusta.')
        root = jobs.STATE / 'hq-drafts'
        root.mkdir(exist_ok=True, mode=0o700)
        for old in root.iterdir():
            if old.is_dir() and time.time() - old.stat().st_mtime > 86400:
                shutil.rmtree(old)
        token = uuid.uuid4().hex
        d = root / token
        d.mkdir(mode=0o700)
        try:
            return render(front, keys, d, region)
        except BaseException:
            shutil.rmtree(d, ignore_errors=True)
            raise
    finally:
        lock.release()


def candidate(front, keys, d, region, margin):
    with Image.open(jobs.STATE / 'images' / front.image / 'source.png') as im:
        im = im.convert('RGBA')
        x, y, n = (region[k] for k in ('x', 'y', 'size'))
        # Studio fits a tight face crop. HQ-Head expects hair, chin and room for rotation.
        if not front.crop:
            outer = round(n * margin)
            x = round(x + (n - outer) / 2)
            y = round(y + (n - outer) / 2)
            if im.width >= outer:
                x = max(0, min(x, im.width - outer))
            if im.height >= outer:
                y = max(0, min(y, im.height - outer))
            n = outer
        im = im.crop((x, y, x + n, y + n))
        im = ImageOps.contain(im, (512, 512), Image.Resampling.LANCZOS)
        canvas = Image.new('RGB', (512, 512), 'white')
        canvas.paste(
            im, ((512 - im.width) // 2, (512 - im.height) // 2), im.getchannel('A')
        )
        canvas.save(d / 'front.png')
    run(
        [ROOT / '.phase3-venv/bin/python', '-B', '-m', 'tools.hqangles', d, 'prepare'],
        d,
    )
    if d.name == '0':
        shutil.copyfile(d / 'front.png', d.parent / 'front-input.png')
    seed = secrets.randbits(31)
    with Path(os.getenv('STUDIO_GPU_LOCK', jobs.STATE / 'gpu.lock')).open('a') as gate:
        try:
            fcntl.flock(gate, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError(
                'Studio laskee toista työtä. Odota sen valmistumista.'
            ) from None
        for stage in ('low', 'high'):
            run(
                [
                    ROOT / '.hq-venv/bin/python',
                    '-B',
                    ROOT / 'tools/hqstage.py',
                    stage,
                    d,
                    str(seed),
                ],
                d,
            )
    run([ROOT / '.phase3-venv/bin/python', '-B', '-m', 'tools.hqangles', d], d)
    poses = jobs.load_json(d / 'poses.json', {})
    views = []
    for key in keys:
        target = TARGETS[key]
        options = [
            (abs(yaw - target), n, yaw)
            for n, yaw in poses.items()
            if abs(yaw - target) <= (15 if abs(target) == 90 else 18)
        ]
        if not options:
            continue
        _, n, yaw = min(options)
        shutil.copyfile(d / 'high' / f'{int(n)}.png', d / f'{key}.png')
        views.append({'key': key, 'yaw': round(yaw)})
    for stage in ('low', 'high'):
        shutil.rmtree(d / stage)
    (d / "front.png").unlink()
    return views, seed


def render(front, keys, d, region):
    views = []
    seeds = []
    counts = dict.fromkeys(keys, 0)
    for index, margin in enumerate((1.28, 1.32, 1.24, 1.30, 1.26, 1.22)):
        work = d / str(index)
        work.mkdir()
        wanted = [k for k in keys if counts[k] < 4]
        batch, seed = candidate(front, wanted, work, region, margin)
        seeds.append(seed)
        for view in batch:
            key = view['key']
            counts[key] += 1
            views.append(dict(view, candidate=index, resolution=1024))
            shutil.copyfile(work / f'{key}.png', d / f'{key}-{index}.png')
        if min(counts.values()) >= 4:
            break
    if not views:
        raise ValueError('Sopivia kuvakulmia ei löytynyt. Tarkista kasvojen rajaus.')
    with Path(os.getenv('STUDIO_GPU_LOCK', jobs.STATE / 'gpu.lock')).open('a') as gate:
        try:
            fcntl.flock(gate, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError(
                'Studio laskee toista työtä. Odota sen valmistumista.'
            ) from None
        run([ROOT / '.venv/bin/python', '-B', '-m', 'tools.hqupscale', d], d)
    (d / 'views.json').write_text(json.dumps(views))
    run([ROOT / '.phase3-venv/bin/python', '-B', '-m', 'tools.hqscore', d], d)
    views = json.loads((d / 'ranked.json').read_text())
    (d / 'manifest.json').write_text(
        json.dumps({'front': front.model_dump(), 'seed': seeds, 'views': views})
    )
    return {
        'token': d.name,
        'views': views,
        'missing': [k for k in keys if not counts[k]],
    }


def run(args, d):
    try:
        with (d / 'worker.log').open('ab') as out:
            subprocess.run(
                args,
                cwd=ROOT,
                timeout=1800,
                check=True,
                stdout=out,
                stderr=subprocess.STDOUT,
            )
    except (OSError, subprocess.SubprocessError) as e:
        raise ValueError(
            'HQ-Head keskeytyi. Tarkista mallipainot ja vapaa muisti.'
        ) from e


def approve(token, selected):
    if not lock.acquire(False):
        raise ValueError('Odota käynnissä olevan työn valmistumista.')
    try:
        d = jobs.STATE / 'hq-drafts' / token
        data = jobs.load_json(d / 'manifest.json', {})
        if not data:
            raise ValueError('Esikatselu on vanhentunut.')
        choices = {v['key']: v for v in data['views']
                   if selected.get(v['key']) == v['candidate']}
        if set(selected) != set(choices):
            raise ValueError('Tarkista hyväksyttävät kuvat.')
        accepted = []
        try:
            for k in selected:
                meta = pictures.upload(
                    (d / f'{k}-{selected[k]}.png').read_bytes(), jobs.STATE / 'images'
                )
                folder = jobs.STATE / 'images' / meta['id']
                accepted.append(meta)
                record = dict(
                    front=data['front'],
                    seed=data['seed'][choices[k]['candidate']],
                    approved=int(time.time()),
                    **choices[k],
                )
                (folder / 'hqhead.json').write_text(json.dumps(record))
                meta['hqhead'] = k
                (folder / 'meta.json').write_text(json.dumps(meta))
        except Exception:
            for meta in accepted:
                shutil.rmtree(jobs.STATE / 'images' / meta['id'], ignore_errors=True)
            raise
        shutil.rmtree(d)
        return {'images': accepted}
    finally:
        lock.release()
