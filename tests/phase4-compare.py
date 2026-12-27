"""Measure movement of the same subject in the browser rig and the offline DCC fit."""

from pathlib import Path
import json
import os
import numpy as np

root = Path('.candidate/p4')
out = Path('reports/phase4')
data = json.loads((root / 'studio.json').read_text())
points = json.loads(Path('tools/phase3/anchors.json').read_text())


def read(path):
    return np.memmap(path / 'studio.f32', dtype='<f4', mode='r').reshape(-1, 24049, 3)


v = read(root)
p = np.einsum('ij,tijk->tik', points['weights'], v[:, points['vertices']]) + np.array(
    points['offset']
)
dcc = (
    Path(os.environ['DCC'])
    if 'DCC' in os.environ
    else Path((out / 'final/dcc-dir').read_text().strip())
)
q = np.load(dcc / 'landmarks.npy')
neutral_mm = np.linalg.norm((p[0] - q[0]) * 10, axis=1).max()
print('neutral', neutral_mm)
assert p.shape == q.shape and neutral_mm < 0.005
p = (p - p[:1]) * 10
q = (q - q[:1]) * 10
rows = {}
for t in data['tracks']:
    name = t['name']
    sl = slice(t['first'], t['last'] + 1)
    if name == 'Puhe':
        speech = sl
    a, b = p[sl], q[sl]
    values = np.linalg.norm(a - b, axis=2)
    rows[name] = {
        'mean_mm': float(values.mean()),
        'p95_mm': float(np.percentile(values, 95)),
        'max_mm': float(values.max()),
        'point': int(values.max(0).argmax()),
    }
    print(name, *[round(x, 3) for x in rows[name].values()])
    for k in [8, 19, 44, 46, 54, 57]:
        if name in ['Hymy', 'Räpäytys', 'Puhe']:
            print(
                k, *[np.round(x[np.argmax(np.linalg.norm(x[:, k], axis=1)), k], 2) for x in (a, b)]
            )


def distances(m):
    # Median displacement of skin in each 3D neighbourhood per frame.
    # Exclude mouth lining and sockets by using the outward surface depth.
    x, y, z = m[0].T
    X = abs(x)
    regions = {
        'forehead': (X < 3.7) & (y > 10) & (y < 11.5) & (z > 5),
        'brow': (X > 1.5) & (X < 4.6) & (y > 8.3) & (y < 9.3) & (z > 6),
        'eyelid': (X > 2.6) & (X < 3.8) & (y > 6.9) & (y < 7.5) & (z > 7.5),
        'cheek': (X > 3.1) & (X < 4.8) & (y > 2.4) & (y < 4.1) & (z > 6),
        'ala': (X > 1.1) & (X < 1.6) & (y > 2.5) & (y < 3.3) & (z > 9.6),
        'mouth': (X < 2.1) & (abs(y) < 0.6) & (z > 9.7),
        'chin': (X < 1.4) & (y > -3.8) & (y < -2.9) & (z > 7),
    }
    result = {}
    for name, ids in regions.items():
        assert ids.sum() > 5
        mm = np.median(np.linalg.norm(m[speech][:, ids] - m[0, ids], axis=2) * 10, axis=1)
        result[name] = [round(float(a), 3) for a in [max(mm), np.median(mm), max(mm[:30])]]
    return result


motion = {'current': distances(v)}
if (root / 'old/studio.f32').exists():
    motion['previous'] = distances(read(root / 'old'))
for key in motion['current']:
    print(key, *[x[key] for x in motion.values()])
assert all(0.02 < x[0] < 14 for x in motion['current'].values())
assert motion['current']['brow'][2] > 0.5 and motion['current']['forehead'][2] > 0.1
assert motion['current']['eyelid'][0] > 2.5
report = dict(neutral_mm=float(neutral_mm), clips=rows, speech=motion)
(out / 'movement.json').write_text(json.dumps(report, indent=2, ensure_ascii=False))
