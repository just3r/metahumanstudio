"""Regression cases for incomplete photos and per-subject surface limits."""

import subprocess
import numpy as np
from tools.heads.ear_outline import outline
from tools.experts.eyes.canthus import limited, lining_step
from studio import geometry, skin


def test_mask_clipped_overlapping_or_missing():
    mask = np.zeros((512, 512), dtype='uint8')
    mask[:90, 50:93] = 7
    mask[160:250, 390:432] = 8
    for box in [[50, 0, 93, 90], [386, 159, 444, 299], [100, 130, 148, 280]]:
        assert outline(mask, np.array(box) * 0.75, -1) is None
    directions, expected = outline(mask, np.array([390, 160, 432, 250]) * 0.75, 1)
    assert np.isfinite(expected).all() and len(expected) == 43
    assert directions[0, 1] < 0 < directions[-1, 1]
    np.testing.assert_allclose(np.linalg.norm(directions, axis=1), 1)


def test_tiny_gap_or_conflicting_visible_edges_leave_surface_unchanged():
    from tools.phase3.fit import OFFSET

    v, _, idx, *_ = geometry.template()
    v = v - OFFSET
    tri = idx[:, [0, 1, 2, 0, 2, 3], 0].reshape(-1, 3)
    layout = skin.layout()[:2]
    cameras = np.zeros((2, 9))
    eyes = [dict(radius=1.3, center=[k * 3, 7, 7]) for k in (-1, 1)]
    rows = np.array([[0, 0, 0.12], [0, 1, 0.14], [1, 0, 0.8], [1, 1, 0.12]])
    disp = lining_step(v, tri, layout, eyes, rows, cameras)
    assert np.max(abs(disp)) == 0
    inner = limited(v, tri, layout, np.zeros_like(v))
    assert np.array_equal(disp, inner)


def test_projected_tone_adapts_to_photo():
    # OpenCV and ONNX Runtime are isolated in the surface worker environment.
    subprocess.run(['.phase3-venv/bin/python', '-B', 'tests/tone_check.py'], check=True)
