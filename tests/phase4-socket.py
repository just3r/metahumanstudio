"""Check the neutral lining against the input GLB after phase4-eyes.mjs."""

import json
import os
from pathlib import Path

import numpy as np

from studio import skin
from studio.geometry import raster


root = Path(os.getenv('EYE_CASES', '.candidate/p4/eyes'))
uv = skin.layout()[1]
rims = json.loads(Path('tools/heads/rims.json').read_text())


def read(name, dtype=np.float32):
    return np.fromfile(root / name, dtype).reshape(-1, 3)


before = read('unfitted')
after = read('rest-0-0')
tri = read('tri-0', np.int32)
inside = (abs(uv[:, 0] - 0.5) > 0.45) & (uv[:, 1] > 0.06) & (uv[:, 1] < 0.15)
moved = np.linalg.norm(after - before, axis=1) > 1e-6
assert not np.any(moved & ~inside), 'visible facial skin displaced by lining fit'


def normals(positions):
    a, b, c = positions[tri].transpose(1, 0, 2)
    return np.cross(b - a, c - a)


assert np.all((normals(before) * normals(after)).sum(1) > 0), 'inverted surface'
print('Neutral fit moved', moved.sum(), 'inner vertices, no flips')


def visible(face, eye, i):
    # Frontal orthographic depth test in a 38.4 mm square centred on each eye.
    center = (eye.min(0) + eye.max(0)) / 2

    def project(p):
        q = p - center
        q[:, :2] = q[:, :2] * [1000, -1000] + 192
        return q

    points = project(face)
    head, u = raster(points, tri, 384, uv[:, 0])
    _, v = raster(points, tri, 384, uv[:, 1])
    globe, _ = raster(project(eye), read(f'tri-{i}', np.int32), 384)
    lining = (abs(u - 0.5) > 0.45) & (v > 0.06) & (v < 0.15)
    return int(np.count_nonzero(lining & (globe > -100) & (globe < head)))


for side, index in [('Left', 4), ('Right', 5)]:
    rows = rims[side]
    assert len(rows) == 5 and all(len(row) == len(set(row)) == 60 for row in rows)
    assert len(set(sum(rows, []))) == 300
    rim = before[rows[2]]
    mm = np.linalg.norm(rim - np.roll(rim, 1, axis=0), axis=1) * 1000
    eye = read(f'rest-0-{index}') * 10
    a, b = [visible(p * 10, eye, index) for p in (before, after)]
    print(side, '5 x 60, median/max mm', round(float(np.median(mm)), 3),
          round(float(max(mm)), 3), 'lining px', a, '->', b)
    assert b <= a, (side, a, b)
print('PASS lining, topology and neutral skin')
