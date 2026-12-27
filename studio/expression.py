"""Observations for the disposable Studio rig, in the calibrated 384-pixel frame."""

import json
import numpy as np
from . import skin, jobs
from .geometry import ROOT
from tools.phase3.fit import mp_ids


def reference(d, index):
    views = jobs.load_json(d / 'measured.json', {}).get('views', [])
    if index not in range(len(views)):
        raise KeyError()
    v = views[index]
    fan = np.array(v['fan'])
    mp = np.asarray(v.get('mp', []))
    if (
        len(mp) < 468
        or abs(v.get('pose', [90])[0]) > 28
        or v.get('reliability', 0) < 0.58
        or fan[[48, 54, 62, 66], 2].min() < 0.62
    ):
        raise ValueError('Ilme vaatii luotettavan, lähes suoran kasvokuvan.')
    discrepancy = mp[mp_ids, :2] - fan[:, :2]
    distance = np.linalg.norm(discrepancy, axis=1)
    if max(distance[[48, 54, 62, 66]]) > 7:
        raise ValueError('Huulihavainnot eivät täsmää riittävästi.')
    target = fan[:, :2] + 0.46 * np.clip(1 - distance / 16, 0, 1)[:, None] * discrepancy
    marks = json.loads((ROOT / 'tools/phase3/anchors.json').read_text())
    layout = np.unique(skin.layout()[0], return_index=True)[1]
    marks['vertices'] = layout[marks['vertices']].tolist()
    eyes = {}
    for side, start, iris in [('Right', 36, 468), ('Left', 42, 473)]:
        zone = slice(start, start + 6)
        if max(distance[zone]) > 6 or min(fan[zone, 2]) < 0.6:
            continue
        eye = target[zone]
        obs = dict(top=start + 1, bottom=start + 5)
        if len(mp) >= 478 and np.linalg.norm(eye[1] - eye[5]) > 6:
            center = mp[iris, :2]
            radial = np.linalg.norm(mp[iris + 1 : iris + 5, :2] - center, axis=1)
            if (
                np.all(center > eye.min(0))
                and np.all(center < eye.max(0))
                and radial.min() > 2
                and radial.max() < 1.6 * radial.min()
            ):
                obs['iris'] = center.tolist()
        eyes[side] = obs
    return dict(target=target.tolist(), marks=marks, eyes=eyes)
