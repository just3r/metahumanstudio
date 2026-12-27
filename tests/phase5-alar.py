"""Use the Phase 3 interpreter and a generated capture directory as the argument."""

import json
import sys
from pathlib import Path

import numpy as np

from studio import geometry as geo
from tools.heads.alar import field, measure, refine
from tools.heads.solve import areas
from tools.phase3.fit import OFFSET


def check(folder):
    report = json.loads((folder / 'compare/summary.json').read_text())
    v, _, _, _, tri, _ = geo.validate(folder / '0/head.obj')
    v -= OFFSET
    cams = np.load(folder / 'solution.npz')['cams']
    result, info = refine(folder, v, cams, tri, v)
    normal = areas(v, tri)
    ratios = (normal * areas(result, tri)).sum(1) / (normal * normal).sum(1)
    assert ratios.min() >= 0.56
    assert np.array_equal(v[field()[:, 1] == 0], result[field()[:, 1] == 0])
    if (report.get('alar') or {}).get('scale'):
        assert report['alar']['afterMm'] < report['alar']['beforeMm']
        assert np.linalg.norm(result - v, axis=1).max() < 0.05, 'repeat correction drift'
    print(
        'PASS',
        folder.name,
        'views',
        len(cams),
        'measurements',
        len(info['hits']),
        'repeat movement, mm',
        np.linalg.norm(result - v, axis=1).max() * 10,
    )


flat = np.full((384, 384), 85, 'f')
assert measure(flat, (192, 192), 22) is None
assert measure(flat, (380, 192), 22) is None
y, x = np.indices(flat.shape)
dark = flat - 72 * np.exp(-0.5 * (((x - 192) / 5) ** 2 + ((y - 189) / 2.5) ** 2))
assert measure(dark.astype('f'), (192, 192), 22)
assert measure(dark.T.astype('f'), (192, 192), 22) is None
for arg in sys.argv[1:]:
    check(Path(arg))
