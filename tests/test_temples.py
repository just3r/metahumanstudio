"""Regression tests for the transition from the temples to the upper ear."""

import json

import numpy as np
import pytest

from tools.heads import temples
from tools.heads.ears import RIM
from tools.heads.solve import areas
from tools.phase3 import fit, live


@pytest.fixture
def mesh():
    v, _, idx = fit.geo.template()[:3]
    return v - fit.OFFSET, idx[:, [0, 1, 2, 0, 2, 3], 0].reshape(-1, 3)


@pytest.mark.parametrize('scale', [1, 1.18])
@pytest.mark.parametrize('percent', [-10, -8, 6])
def test_ear_transition(tmp_path, mesh, scale, percent):
    base, tri = mesh
    v = base * [scale, 1, 1]
    result, info = temples.apply(tmp_path, v, tri, percent)
    assert info['min_area_ratio'] > 0.36
    assert (info['after_mm'] - info['before_mm']) * percent > 0
    np.testing.assert_array_equal(live.anchors(v), live.anchors(result))
    fixed = (v[:, 1] <= 4.5) | (v[:, 2] >= 6.1)
    np.testing.assert_array_equal(result[fixed], v[fixed])
    np.testing.assert_array_equal(result[:, 1:], v[:, 1:])
    a, b = areas(v, tri), areas(result, tri)
    cosine = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
    angle = np.degrees(np.arccos(cosine.clip(-1, 1)))
    x, y, z = base[tri].mean(axis=1).T
    for side, ids in RIM.items():
        np.testing.assert_array_equal(result[ids], v[ids])
        upper = (x * side > 5.9) & (y > 5.4) & (y < 10.5) & (z < 2) & (z > -4)
        assert np.quantile(angle[upper], 0.99) < 27
        assert angle[upper].max() < 46


def test_width_reset_does_not_stack(tmp_path, mesh):
    v, tri = mesh
    edited, info = temples.apply(tmp_path, v, tri, -8)
    path = tmp_path / 'compare/summary.json'
    path.parent.mkdir()
    path.write_text(json.dumps({'temples': info}))
    base = temples.neutral(tmp_path, edited)
    restored, _ = temples.apply(tmp_path, base, tri, 0)
    np.testing.assert_array_equal(v, restored)
    (tmp_path / 'temple-base.npy').write_bytes(b'changed')
    with pytest.raises(ValueError, match='pohjapinta'):
        temples.neutral(tmp_path, edited)


def test_lower_only_crown(tmp_path, mesh):
    v, tri = mesh
    edited, info = temples.apply(tmp_path, v, tri, 0, 5)
    assert info['crown_mm'] == 5
    np.testing.assert_array_equal(live.anchors(v), live.anchors(edited))
    np.testing.assert_array_equal(v[:, [0, 2]], edited[:, [0, 2]])
    assert v[:, 1].max() - edited[:, 1].max() == pytest.approx(0.5)
    with pytest.raises(ValueError):
        temples.apply(tmp_path, v, tri, 0, 11)
