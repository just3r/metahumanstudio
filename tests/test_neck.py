"""Calibrated neck fitting, including occluded and missing observations."""

import numpy as np
import pytest
from PIL import Image
from tools.heads.neck import field, fit_neck, neck_mask, outline

from tools.heads.solve import project, safe
from tools.phase3 import fit, live


@pytest.fixture(scope='module')
def mesh():
    v, _, idx = fit.geo.template()[:3]
    tri = np.ascontiguousarray(idx[:, [0, 1, 2, 0, 2, 3], 0].reshape(-1, 3))
    return v - fit.OFFSET, tri


def reference(d, target, tri, c, exterior=0, flat=False, offset=142):
    lo, hi = [outline(target, tri, c, project, offset, s)[1] for s in (-1, 1)]
    x = np.arange(512)[None, :] + 0.5
    inside = (x > lo[:, None]) & (x < hi[:, None])
    (d / 'neck0.json').write_text(str(offset))
    Image.fromarray(np.where(inside, 14, exterior).astype('uint8')).save(d / 'neckmask0.png')
    tone = np.where(inside, 130, 130 if flat else 203)
    Image.fromarray(np.repeat(tone[:, :, None], 3, axis=2).astype('uint8')).save(d / 'neck0.png')


def camera(yaw):
    return np.array([yaw, 0.0, 0.0, 13.0, 192.0, 187.0, 1500.0, 192.0, 192.0])


@pytest.mark.parametrize('yaw', [0, 86, -86])
@pytest.mark.parametrize('sign', [-1, 1])
def test_fit_visible_neck(tmp_path, mesh, yaw, sign):
    v, tri = mesh
    c = camera(yaw)
    front = not yaw
    target = v.copy()
    delta = field(v, front) @ (
        np.array([0.1, 0.18, 0.13, 0.06]) if front else np.array([0.0, 0.12, 0.25, 0.35, 0.15])
    )
    boundary = neck_mask(v, tri)
    target[:, 0 if front else 2] += delta * sign * boundary
    reference(tmp_path, target, tri, c)
    q, info = fit_neck(tmp_path, v, tri, [c], project, lambda a: safe(v, a, tri)[0])
    row = info['views'][0]
    assert row['metric'] == ('width' if front else 'throat')
    assert row['after_px'] < 0.5 * row['before_px']
    assert 0 < info['max_shift_mm'] <= (5.4 if front else 10.5)
    assert safe(v, q, tri)[1] > 0.36
    np.testing.assert_array_equal(q[boundary == 0], v[boundary == 0])
    np.testing.assert_array_equal(q[v[:, 1] >= -3.1], v[v[:, 1] >= -3.1])
    np.testing.assert_array_equal(q[:, 1], v[:, 1])
    np.testing.assert_array_equal(live.anchors(v), live.anchors(q))


@pytest.mark.parametrize(
    'yaw,exterior,flat',
    [(0, 17, False), (78, 17, False), (77, 16, False), (80, 0, True), (40, 0, False)],
)
def test_no_fit_from_occlusion_or_weak_edges(tmp_path, mesh, yaw, exterior, flat):
    v, tri = mesh
    c = camera(yaw)

    def require_unchanged():
        q, info = fit_neck(tmp_path, v, tri, [c], project, lambda a: a)
        assert info['max_shift_mm'] == 0
        np.testing.assert_array_equal(q, v)

    require_unchanged()
    target = v.copy()
    target[:, 0] *= 0.86
    target[:, 2] -= 0.48
    reference(tmp_path, target, tri, c, exterior, flat)
    require_unchanged()


def test_width_and_depth_reproject_together(tmp_path, mesh):
    v, tri = mesh
    cams = [camera(8), camera(-82)]
    seam = neck_mask(v, tri)
    target = v.copy()
    target[:, 0] += seam * (field(v, True) @ [0.1, 0.18, 0.13, 0.06])
    target[:, 2] -= seam * (field(v, False) @ [0.0, 0.12, 0.25, 0.35, 0.15])
    reference(tmp_path, target, tri, cams[1])
    for src in tmp_path.glob('neck*0.*'):
        src.rename(tmp_path / src.name.replace('0.', '1.'))
    reference(tmp_path, target, tri, cams[0])
    q, data = fit_neck(tmp_path, v, tri, cams, project, lambda a: safe(v, a, tri)[0])
    assert [row['metric'] for row in data['views']] == ['width', 'throat']
    assert all(row['after_px'] < row['before_px'] for row in data['views'])
    np.testing.assert_array_equal(
        q[(v[:, 1] >= -6.5) & (v[:, 2] >= 3.1)], v[(v[:, 1] >= -6.5) & (v[:, 2] >= 3.1)]
    )
    np.testing.assert_array_equal(q[seam == 0], v[seam == 0])
    np.testing.assert_array_equal(live.anchors(v), live.anchors(q))
    # A rejected deformation must also report the original errors.
    unchanged, stats = fit_neck(tmp_path, v, tri, cams, project, lambda a: v)
    np.testing.assert_array_equal(unchanged, v)
    assert all(row['after_px'] == row['before_px'] for row in stats['views'])


def test_short_front_above_collar(tmp_path, mesh):
    """The photo ends just below the jaw. Only the upper neck can guide width."""
    v, tri = mesh
    c = camera(5)
    c[3:6] = [15, 183, 262]
    mask = neck_mask(v, tri)
    target = v.copy()
    target[:, 0] += mask * (field(v, True, True) @ [0.45, 0.64, 0.29, 0.10, 0])
    reference(tmp_path, target, tri, c, exterior=17, offset=0)
    q, report = fit_neck(tmp_path, v, tri, [c], project, lambda a: safe(v, a, tri)[0])
    row = report['views'][0]
    assert row['metric'] == 'width' and row['partial_hair']
    assert row['after_px'] < row['before_px'] * 0.5
    np.testing.assert_array_equal(q[mask == 0], v[mask == 0])
    np.testing.assert_array_equal(live.anchors(v), live.anchors(q))
    assert np.max(abs(v[:, 0] - q[:, 0])) <= 1.02


def test_partial_neck_rejects_occlusion(tmp_path, mesh):
    v, tri = mesh
    c = camera(0)
    c[5] = 262
    target = v.copy()
    target[:, 0] *= 0.88
    reference(tmp_path, target, tri, c, exterior=17, offset=0)
    q, report = fit_neck(tmp_path, v, tri, [c], project, lambda a: a)
    np.testing.assert_array_equal(q, v)
    assert report['max_shift_mm'] == 0


@pytest.mark.parametrize('yaw', [-86, 86])
def test_short_profile_preserves_chin_and_seam(tmp_path, mesh, yaw):
    v, tri = mesh
    c = camera(yaw)
    c[5] = 241
    seam = neck_mask(v, tri)
    target = v.copy()
    target[:, 2] += seam * (field(v, False, True) @ [0.46, 0.21, 0.09, 0, 0])
    reference(tmp_path, target, tri, c, offset=0)
    q, report = fit_neck(tmp_path, v, tri, [c], project, lambda a: safe(v, a, tri)[0])
    row = report['views'][0]
    assert row['metric'] == 'throat'
    assert row['after_px'] < row['before_px'] * 0.5
    fixed = (seam == 0) | (v[:, 1] >= -3.85) | (v[:, 2] >= 5.5)
    np.testing.assert_array_equal(q[fixed], v[fixed])
    np.testing.assert_array_equal(live.anchors(v), live.anchors(q))
