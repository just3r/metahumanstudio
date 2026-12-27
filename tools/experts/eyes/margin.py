"""Fair the projecting upper lid after the canthi and the socket have been fitted."""

import numpy as np
from scipy.sparse import csr_matrix
from studio import skin
from tools.experts.eyes.contour import RINGS
from tools.experts.eyes.aperture import deformation, measure, smooth


def arc(mm, ids, sign):
    # Work in physical coordinates. The rim samples cluster at the corners.
    x, y, z = mm[ids[-1, 5:27]].T
    x = sign * x
    if np.min(np.diff(x)) < 0.1 or not 14 < np.ptp(x) < 34:
        return None
    curve = np.polynomial.Polynomial.fit(x, y, 4)
    error = curve(x) - y
    if np.max(abs(error)) > 1.25 or not x[3] < x[curve(x).argmax()] < x[-4]:
        return None
    return x, y, z, error


def fair(v, tri, point):
    mm = 10 * v
    offset = np.zeros_like(v)
    fold = np.zeros_like(v)
    crease = np.zeros(len(v))
    for sign, side in ((-1, 'Right'), (1, 'Left')):
        ids = point[np.asarray(RINGS[side])]
        a = arc(mm, ids, sign)
        if a is None:
            continue
        x, y, z, error = a
        u = mm[:, 0] * sign
        above = mm[:, 1] - np.interp(u, x, y)
        front = mm[:, 2] - np.interp(u, x, z)
        ends = smooth((u - x[0]) / 3) * smooth((x[-1] - u) / 3)
        # Displace the inner wall and all rim layers together. Keep the lower
        # lid, tear duct, brow and temporal corner stationary.
        falloff = smooth((above + 2.6) / 2) * smooth((3 - above) / 2.65)
        weight = ends * falloff * smooth((front + 5) / 3) * smooth((5 - front) / 3)
        offset[:, 1] += weight * np.interp(u, x, error).clip(-0.6, 0.6)
        crease += (
            ends
            * smooth((above - 0.35) / 1.2)
            * smooth((6 - above) / 2)
            * smooth((front + 0.4) / 1.1)
        )
        crease[ids] = 0
        fold[:, 2] -= (
            ends
            * smooth((above - 0.2) / 3.1)
            * smooth((10 - above) / 5)
            * np.clip(front - 0.45, 0, 4)
            * 0.24
        )

    # Regularise the fold independently of the lid opening.
    src, dst = tri.ravel(), tri[:, [1, 2, 0]].ravel()
    length = np.linalg.norm(mm[src] - mm[dst], axis=1)
    mat = csr_matrix((1 / np.maximum(length, 0.05), (src, dst)), shape=(len(v), len(v)))
    mat = mat + mat.T
    total = np.maximum(np.asarray(mat.sum(1)), 1.0e-6)
    relaxed = mm.copy()
    for _ in range(5):
        relaxed[:, 1:] += 0.55 * crease[:, None] * ((mat @ relaxed[:, 1:]) / total - relaxed[:, 1:])
    return offset / 10, (0.6 * (relaxed - mm) + fold) / 10


def residuals(v, point):
    """RMS in mm over the interior margin, fitted separately on both eyes."""
    values = {}
    for sign, side in ((-1, 'Right'), (1, 'Left')):
        result = arc(10 * v, point[np.asarray(RINGS[side])], sign)
        if result is not None:
            values[side] = float(np.sqrt(np.mean(result[-1][3:-3] ** 2)))
    return values


def refine(d, v, tri):
    with np.load(d / 'solution.npz', allow_pickle=False) as rec:
        cams = rec['cams']
    with np.load(d / 'experts/eyes.npz', allow_pickle=False) as rec:
        if not {'iris', 'lid', 'lid_confidence', 'radius', 'gaze', 'confidence'} <= set(rec.files):
            return v, None
        obs = {k: rec[k] for k in ('iris', 'lid', 'lid_confidence')}
    if obs['lid'].shape != (len(cams), 2, 32, 2) or obs['lid_confidence'].shape != (len(cams), 2):
        return v, None
    layout = skin.layout()[:2]
    base = measure(d, v, tri, cams, obs, layout)
    if base is None:
        return v, None
    eyes, rows = base
    point = layout[0]
    before = residuals(v, point)
    if not before or max(before.values()) < 0.05:
        return v, None
    move, fold = fair(v, tri, point)
    for gain, soften in ((1, 0.6), (1, 0.4), (1, 0), (0.8, 0.3), (0.65, 0), (0.45, 0)):
        trial = v + gain * move + soften * fold
        metrics = deformation(v, trial, tri, v)
        if not (
            metrics['retention'] > 0.62
            and metrics['min_edge'] > 0.70
            and metrics['max_edge'] < 1.38
            and metrics['max_angle'] < 26
            and metrics['max_mm'] < 1
            and metrics['max_anchor_mm'] < 0.65
        ):
            continue
        after = residuals(trial, point)
        if before.keys() != after.keys() or any(after[k] > before[k] + 0.002 for k in before):
            continue
        if sum(after.values()) > 0.87 * sum(before.values()):
            continue
        check = measure(d, trial, tri, cams, obs, layout)
        if check is None:
            continue
        new, cur = check
        if not np.array_equal(rows[:, :2], cur[:, :2]):
            continue
        delta = cur[:, 2] - rows[:, 2]
        if delta.min() < -0.006 or any(delta[rows[:, 0] == i].mean() < -0.0025 for i in (0, 1)):
            continue
        if any(
            b['after_px'] > a['after_px'] + 0.05
            or b['after_radius_px'] > a['after_radius_px'] + 0.04
            or b['clearance_mm'] < min(0.17, a['clearance_mm'] - 0.01)
            for a, b in zip(eyes, new, strict=True)
        ):
            continue
        return trial, dict(
            **metrics,
            gain=gain,
            soften=soften,
            views=len(rows),
            before_mm=before,
            after_mm=after,
            iou_before=float(rows[:, 2].mean()),
            iou_after=float(cur[:, 2].mean()),
            worst_change=float(delta.min()),
        )
    return v, None
