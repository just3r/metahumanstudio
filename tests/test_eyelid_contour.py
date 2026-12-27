"""Camera, visibility and topology contracts for the optional lid refinement."""

import numpy as np
from tools.experts.eyes.contour import arc_offsets, refine
from tools.heads.solve import project


def test_closed_or_oblique_lid_is_not_a_neutral_reference():
    camera = np.array([0.0, 0, 0, 14, 192, 192, 1500, 192, 192])
    angle = np.arange(60) * np.pi / 30
    v = np.stack((3 - 1.3 * np.cos(angle), 7 + 0.44 * np.sin(angle), np.full(60, 8.0)), 1)
    ids = np.arange(60)
    observed = project(v, camera)
    target = np.concatenate((observed[:31:2], observed[np.arange(60, 29, -2) % 60]))
    target[:16, 1] -= 1.4
    obs = dict(lid=target[None, None])
    delta = arc_offsets(v, ids, obs, [0], [camera], 0)
    assert abs(delta[0]) + abs(delta[30]) < 1e-8
    assert 0.07 < delta[15] < 0.13
    assert abs(delta[45]) < 0.02
    oblique = camera.copy()
    oblique[0] = 51
    assert arc_offsets(v, ids, obs, [0], [oblique], 0) is None
    target[:, 1] = 192.0
    assert arc_offsets(v, ids, obs, [0], [camera], 0) is None
    target[0, 1] = np.nan
    assert arc_offsets(v, ids, obs, [0], [camera], 0) is None


def test_missing_or_legacy_measurements_keep_surface(tmp_path):
    v = np.eye(3)
    tri = np.arange(3)[None]
    assert refine(tmp_path, v, tri)[0] is v
    (tmp_path / 'experts').mkdir()
    np.savez(tmp_path / 'solution.npz', cams=np.ones((1, 9)))
    np.savez(tmp_path / 'experts/eyes.npz', iris=np.zeros((1, 2, 2)))
    out, scores = refine(tmp_path, v, tri)
    assert out is v and scores is None
