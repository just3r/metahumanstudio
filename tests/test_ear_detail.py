"""Ear-only displacement and conservative registration for other people's heads."""

import numpy as np
import pytest
from tools.heads.ears import RIM, bounds
from tools.heads.pinna import Sample, displacement, lobule, reliable, support
from tools.heads.ear_skin import registration, ear_surface
from tools.heads.solve import project
from tools.phase3 import fit, live


@pytest.mark.parametrize('sign', [-1, 1])
@pytest.mark.parametrize('profile', [False, True])
def test_one_ear_only(sign, profile):
    v = fit.geo.template()[0] - fit.OFFSET
    c = np.array([-87 * sign if profile else 0, 0, 0, 14, 192, 192, 1600, 192, 192])
    points = v[RIM[sign] * 5]
    start = project(points, c)
    conf = np.ones(55)
    goal = start + [2, -1]
    obs = Sample(0, sign, bounds(goal), goal, conf)
    delta = displacement(v, [c], project, [obs], [(start, points, conf)])
    np.testing.assert_array_equal(delta[:, 0 if profile else 2], 0)
    np.testing.assert_array_equal(delta[(support(v) == 0) | (v[:, 0] * sign < 0)], 0)
    np.testing.assert_array_equal(live.anchors(v + delta), live.anchors(v))
    end = project((v + delta)[RIM[sign] * 5], c)
    assert np.linalg.norm(goal - end) < np.linalg.norm(goal - start)
    # A horizontal flip must not transfer the lobe of a frontal view to its unseen side.
    if not profile:
        np.testing.assert_array_equal(lobule(v, [c], [obs], project), 0)


def test_refuse_unstable_measurement():
    t = np.linspace(0, 2 * np.pi, 55)
    xy = np.c_[200 + 17 * np.cos(t), 190 + 41 * np.sin(t)]
    box = bounds(xy)
    good = dict(xy=xy, confidence=np.full(55, 0.42), spread=np.full(55, 0.009))
    assert reliable(good, box)
    assert not reliable(None, box)
    assert not reliable(good, box + 25)
    assert not reliable(dict(good, spread=np.full(55, 0.09)), box)
    assert not reliable(dict(good, confidence=np.full(55, 0.1)), box)
    assert not reliable(dict(good, xy=xy * np.nan), box)


def test_skin_forward_sampling_is_bounded_and_local():
    points = np.tile([192.0, 192.0], (55, 1))
    row = dict(box=[171, 152, 213, 232], model=points, photo=points + [3, -2], weight=np.ones(55))
    field = registration([row])
    np.testing.assert_allclose(field[256, 256], [0.53 * 3, -0.53 * 2, 1], rtol=1e-5)
    np.testing.assert_array_equal(field[:140], 0)
    np.testing.assert_array_equal(registration([dict(row, weight=np.zeros(55))]), 0)
    field = registration([dict(row, photo=points + 200)])
    assert np.max(np.linalg.norm(field[:, :, :2], axis=2)) < 0.1 * 80


def test_surface_excludes_neck_and_face_landmarks():
    v, _, idx = fit.geo.template()[:3]
    v = v - fit.OFFSET
    field = ear_surface(v, idx[:, [0, 1, 2, 0, 2, 3], 0].reshape(-1, 3))
    np.testing.assert_array_equal(field[RIM[-1] + RIM[1]], 1)
    np.testing.assert_array_equal(field[v[:, 1] < -1], 0)
    np.testing.assert_array_equal(field[v[:, 2] > 5], 0)
