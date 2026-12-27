"""Regression checks for the calibrated fields, occlusions and jaw safety."""

import numpy as np
from tools.experts.parallax import refine as lift
from tools.heads.mandible import limit_folds

from tools.experts.sculpt import calibrate, refine, sample, support


def test_depth_has_no_metric_scale_or_fixed_sign():
    z = np.linspace(-6, 9, 500)
    for scale in [0.05, -2.7]:
        raw = scale * z + 13.2
        raw[:20] = 100
        w = np.ones(500)
        w[:20] = 0
        residual, quality = calibrate(raw, z, w)
        assert quality > 0.99
        np.testing.assert_allclose(residual[20:], 0, atol=1e-10)
    assert calibrate(z, z, np.zeros(500)) == (None, 0)
    assert calibrate(np.ones(500), z, np.ones(500)) == (None, 0)


def test_sampling_pixel_centers_and_neck_seam():
    m = np.arange(16, dtype=float).reshape(4, 4)
    np.testing.assert_array_equal(sample(m, np.array([[48.0, 48.0], [240.0, 144.0]])), [0, 6])
    points = np.array([[0, 0, 9], [0, -9, 4], [8, 5, 0], [0, 2, -6], [0, 14, 9]], float)
    np.testing.assert_array_equal(support(points), [1, 0, 0, 0, 0])


def test_quick_mode_unchanged(tmp_path):
    vertices = np.eye(3)
    v, stats = refine(tmp_path, vertices, None, [], [], vertices)
    assert v is vertices and stats is None
    v, info = lift(tmp_path, vertices, None, [None], [], vertices)
    assert v is vertices and not info


def test_projection_restores_inverted_triangle():
    v = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [8, 3, 6]], float)
    tri = np.array([[0, 1, 2]])
    move = np.zeros_like(v)
    move[2, 1] = -1.32
    safe = limit_folds(v, tri, move)
    for t in np.linspace(0, 1, 20):
        a, b, c = (v + safe * t)[tri[0]]
        assert np.cross(b - a, c - a)[2] > 0.2
    np.testing.assert_array_equal(safe[3], 0)
