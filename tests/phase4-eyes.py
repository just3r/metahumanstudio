"""Measure corneal visibility, not screen colour, with a second renderer."""

from pathlib import Path
import numpy as np
import json
from studio.geometry import raster
import os

root = Path(os.getenv('EYE_CASES', '.candidate/p4/eyes'))
cases = json.loads((root / 'cases.json').read_text())
faces = {i: np.fromfile(root / f'tri-{i}', np.int32).reshape(-1, 3) for i in [0, 4, 5]}


def read(key, i):
    return np.fromfile(root / f'{key}-{i}', np.float32).reshape(-1, 3) * 100


def render(xyz, angles, origin, i):
    a = np.deg2rad(angles)
    r = np.array([[np.cos(a), 0, np.sin(a)], [0, -1, 0], [-np.sin(a), 0, np.cos(a)]])
    q = (xyz - origin) @ r.T
    q[:, :2] = q[:, :2] * 107 + 192
    return raster(q, faces[i], 384)[0]


measurements = {}
for j, side in [(4, 'Left'), (5, 'Right')]:
    eye = read('rest-0', j)
    center = (eye.max(0) + eye.min(0)) / 2
    for angle in [0, 33, -33]:
        for key, data in cases.items():
            skin = render(read(key, 0), angle, center, 0)
            shell = render(read(key, j), angle, center, j)
            visible = shell > skin + 0.0001
            by_x = visible.sum(0)
            if key == 'rest-0':
                area = visible.sum()
                extent = np.where(by_x > 1)[0]
                zones = np.array_split(extent, 5)
            pct = 100 * visible.sum() / area
            bins = [int(by_x[z].sum()) for z in zones]
            measurements.setdefault(side, {}).setdefault(angle, {})[key] = dict(
                percent=round(float(pct), 3), bins=bins, dy_mm=data['stats'][side]
            )
            if (angle == 0 and data['name'] == 'rest') or (data['value'] == 1 and pct > 0.01):
                print(side, angle, key, round(pct, 3), bins, data['stats'][side])
Path(os.getenv('EYE_REPORT', 'reports/phase4/eyes.json')).write_text(
    json.dumps(measurements, indent=2)
)
for side, angles in measurements.items():
    for angle, poses in angles.items():
        for key, data in poses.items():
            if key.endswith('-1'):
                assert not any(data['bins']), (side, angle, key, data)
    bins = np.asarray([angles[0]['rest-' + v]['bins'] for v in ['0', '0.25', '0.5', '0.75', '1']])
    assert np.all(np.diff(bins, axis=0) < 0), side
    assert np.all((bins[2] / bins[0] > 0.25) & (bins[2] / bins[0] < 0.75)), side
    upper, lower = angles[0]['rest-1']['dy_mm']
    assert upper < 0 < lower and -upper > 3 * lower
print('PASS 30 full closures, 5 width bands per eye, 3 camera angles, 5 expressions')
