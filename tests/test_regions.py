"""Regression cases for independent region scores, contour safety and UV protection."""

import subprocess
from pathlib import Path
import sys

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from tools.heads.regions import masks, scores
from tools.heads.solve import project


def test_region_limits():
    p = np.array([[0, -6, 9], [0, 3.8, 12], [0, 0.1, 10], [3, 7, 7.5], [0, -3, 9], [0, 3, 2]])
    regions = masks(p)
    for i, k in enumerate(['nose', 'mouth', 'eyes', 'jaw'], 1):
        assert regions[k].argmax() == i and regions[k][i] > 0.8
        assert not regions[k][[0, 5]].any()


def test_exclude_invisible_landmarks():
    c = np.array([0, 0, 0, 14, 192, 192, 2000, 192, 192])
    v = np.zeros((68, 3))
    uv = project(v, c)
    uv[28, 0] += 4
    uv[34, 0] += 30
    w = np.ones(68)
    w[34] = 0
    result = scores(v, [c], [(uv, w)], [1])
    assert result == dict(eyes=0, mouth=0, jaw=0, nose=0.5)


def test_shadow_protection_and_region_transfer():
    subprocess.run(['.phase3-venv/bin/python', '-B', str(Path(__file__).resolve())], check=True)


if __name__ == '__main__':
    from tools.heads.pigment import residual_shadows

    size = 1024
    y, x = np.indices((size, size), dtype='f') * 4
    shade = np.exp(-0.5 * (((x - 1750) / 51) ** 2 + ((y - 1950) / 47) ** 2))
    rgb = (1 - 0.25 * shade[:, :, None]) * np.array([180.0, 140.0, 110.0], dtype='f')
    skin = np.ones_like(x)
    mask = skin.astype(bool)
    before = rgb.copy()
    assert residual_shadows(rgb, skin * 0, skin, mask)['pixels'] == 0
    np.testing.assert_array_equal(rgb, before)
    report = residual_shadows(rgb, skin, skin * 15, mask)
    assert report['pixels'] > 100 and 0 < report['max_gain'] <= 0.176
    assert rgb[488, 437, 0] > before[488, 437, 0] + 4
    np.testing.assert_array_equal(rgb[y > 2240], before[y > 2240])
    np.testing.assert_array_equal(rgb[510:516, 464:474], before[510:516, 464:474])
    np.testing.assert_allclose(
        rgb[:, :, 0] / rgb[:, :, 1], before[:, :, 0] / before[:, :, 1], rtol=1e-6
    )


def regional_finalists_and_rejection():
    from scipy import sparse
    from studio import geometry
    from tools.heads.regions import rank, refine
    from tools.heads.precision import regional_errors
    from tools.phase3.fit import OFFSET
    from tools.phase3.live import anchors

    v, _, idx = geometry.template()[:3]
    v = v - OFFSET
    tri = np.ascontiguousarray(idx[:, [0, 1, 2, 0, 2, 3], 0].reshape(-1, 3))
    c = np.array([0.0, 0.0, 0.0, 16.0, 192.0, 204.0, 1800.0, 192.0, 192.0])
    nose = v.copy()
    nose[:, 0] += 0.09 * masks(v)['nose']
    mouth = v.copy()
    mouth[:, 0] -= 0.12 * masks(v)['mouth']
    target = nose + mouth - v
    obs = [(project(anchors(target), c), np.ones(68))]
    pool = {'a': nose, 'b': mouth}
    table = rank(pool, lambda p, i: c, obs, [1.0], {}, tri, lambda s: None)
    assert table['nose'][0]['name'] == 'a'
    assert table['mouth'][0]['name'] == 'b'

    def evaluate(q, cams):
        return regional_errors(q, cams, obs, tri, {}), cams, dict(error=0.01, support=1000)

    metrics, _, sample = evaluate(v, [c])
    for reject in (False, True):
        q, after, _, report = refine(
            v,
            (pool, table, [1.0]),
            obs,
            [c],
            tri,
            {},
            sparse.eye(len(v)),
            lambda q: np.array([reject]),
            evaluate,
            metrics,
            sample,
        )
        if reject:
            np.testing.assert_array_equal(q, v)
            assert not report['accepted']
        else:
            assert after['mouth'] < metrics['mouth'] and after['nose'] < metrics['nose']
            np.testing.assert_array_equal(q[v[:, 1] < -6], v[v[:, 1] < -6])


if __name__ == '__main__':
    regional_finalists_and_rejection()
