"""Evaluate frozen trial colors using the same projected UV samples on each mesh."""

import os, json, sys, hashlib
from pathlib import Path as D
import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates
from studio import geometry as g, skin
from tools.phase3 import fit, live
from tools.heads.solve import project, calibrate

E = D(os.environ['E'])
S = 4096


def j(p):
    return json.loads(p.read_text())


def job(n):
    return D('state/jobs') / n


def tex(n):
    return D('state/textures') / j(job(n) / 'capture.json')['texture_id']


def rgb(p):
    return np.array(Image.open(p).convert('RGB'))


def sha(p):
    return hashlib.file_digest(open(p, 'rb'), 'sha256').hexdigest()


def scalar(x):
    return round(float(x), 6)


def metric(a, b):
    diff = a.astype('f') - b.astype('f')
    return dict(
        n=len(a),
        mae=scalar(np.abs(diff).mean()),
        p95=scalar(np.percentile(abs(diff), 95)),
        mean_shift=[scalar(x) for x in diff.mean(0)],
        max=scalar(np.max(abs(diff))),
    )


def sample(img, p):
    return np.stack(
        [
            map_coordinates(c.astype('f'), p[:, ::-1].T, order=1, mode='nearest')
            for c in img.transpose(2, 0, 1)
        ],
        axis=-1,
    )


point, st, tri0, _ = skin.layout()


def photos(n, src):
    v, normals, _, _, tri, _ = g.validate(job(n) / '0/head.obj')
    v -= fit.OFFSET
    folder = job(n) if src == 'fit' else D('state/eval')
    record = j(folder / 'measured.json')['views']
    fit.YAW[:] = [0] * len(record)
    sites = {}
    img = rgb((hd if high else tex(n)) / 'face.png')
    pred = sample(img, st * len(img) - 0.5)
    maps = dict(face=pred)
    for i, (pair, row) in enumerate(zip(live.inputs(record), record)):
        cam = (
            calibrate(live.anchors(v), i, pair, row)
            if src != 'fit'
            else np.load(folder / 'solution.npz')['cams'][i]
        )
        source = rgb(folder / f'image{i}.png')
        mask = np.array(Image.open(folder / f'mask{i}.png'))
        xy = project(v, cam)
        z = (v - fit.PIVOT) @ fit.rot(cam)[2]
        dp = g.raster(np.c_[xy * 3, z], tri, 1152)[0]
        ix, iy = np.rint(xy * 3).astype(int).clip(0, 1151).T
        good = (
            (abs(z - dp[iy, ix]) < 0.1)
            & (normals @ fit.rot(cam)[2] > 0.5)
            & np.all((xy > 2) & (xy < 382), axis=-1)
        )
        tx, ty = np.rint(xy * 512 / 384).astype(int).clip(0, 511).T
        target = sample(source, xy[point] * len(source) / 384)
        sites[i] = {}
        for label, idx in dict(skin=[1, 10], mouth=[12, 13], ears=[7, 8]).items():
            m = (good & np.isin(mask[ty, tx], idx))[point]
            if m.sum() < 10:
                continue
            sites[i][label] = {k: metric(val[m], target[m]) for k, val in maps.items()}
    return sites


hd = D('state/textures') / os.getenv('ENHANCED', 'missing')
if D('state/.trial').read_text().strip() != str(D.cwd()):
    raise SystemExit('Käytä testikopiota')
res = {}
for tag in sys.argv[1:]:
    n = 'trial' + ('Classic' if tag == '8K' else tag)
    high = tag == '8K'
    t = hd if high else tex(n)
    detail = j(t / 'face.json')
    res[tag] = dict(
        job=n,
        geometry=sha(job(n) / '0/head.obj'),
        prior=sha(job(n) / 'prior.png'),
        face=sha(t / 'face.png'),
        cams=sha(job(n) / 'solution.npz'),
        seams={'face': skin.png_seams(t / 'face.png')} if high else detail['png_seams'],
        overlap=detail.get('overlap'),
        coverage=detail.get('coverage'),
        fill_fraction=detail.get('fill_fraction'),
        fit=photos(n, 'fit'),
    )
    if tag not in ['Guide', 'Control'] and not tag.endswith('R'):
        res[tag]['held'] = photos(n, 'hold')
    print(
        tag,
        [
            round(x.get('skin', {}).get('face', {}).get('mae', -1), 3)
            for x in res[tag]['fit'].values()
        ],
        flush=True,
    )
    if tag.startswith('Fill') and not tag.startswith('Fill50'):
        valid = skin.seams(4096)[0]
        weights = np.asarray(Image.open(t / 'confidence.png'))
        base = rgb(tex('trialFill50R' if tag.endswith('R') else 'trialFill50a') / 'face.png')
        other = rgb(t / 'face.png')
        for key, m in [('observed', weights > 127), ('filled', weights < 10)]:
            mask = valid & m
            res[tag][key] = metric(base[mask], other[mask])
    (E / (tag + '-color.json')).write_text(json.dumps(res[tag], indent=2))
