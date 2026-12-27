"""Refine the geometry behind the inner lid from measured nasal coverage."""

import numpy as np
from studio import skin
from tools.experts.eyes.aperture import measure, deformation, smooth
from tools.phase3.live import anchors


def lining_step(v, tri, layout, eyes, rows, cams):
    point, uv = layout
    # Interior topology only. Never separate vertices along the split UV seam.
    inner = (abs(uv[:, 0] - 0.5) > 0.45) & (uv[:, 1] > 0.06) & (uv[:, 1] < 0.15)
    ids = np.setdiff1d(point[inner], point[~inner])
    delta = np.zeros_like(v)
    for k, eye in enumerate(eyes):
        sign = 1 if k == 0 else -1
        front = rows[(rows[:, 0] == k) & (abs(cams[rows[:, 1].astype(int), 0]) < 17), -1]
        radius = eye['radius']
        # Retain soft tissue at the tear duct, proportional to eye size.
        if not len(front) or np.ptp(front) > 0.31:
            continue
        excess = np.clip(np.median(front) - 0.19 * radius, 0, 0.38)
        x, y, z = ((v[ids] - eye['center']) / radius).T
        u = x * sign
        amount = (
            excess
            * smooth((u - 0.20) / 0.32)
            * smooth((1.05 - u) / 0.24)
            * smooth((z - 0.27) / 0.36)
        )
        amount *= np.exp(-(((y + 0.095) / 0.28) ** 2))
        delta[ids, 2] -= amount * 1.35
        delta[ids, 0] += sign * amount * 0.38
    edges = tri[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    i, j = edges[np.isin(edges[:, 0], ids)].T
    weights = 1 / np.maximum(np.sum((v[i] - v[j]) ** 2, axis=1), 0.01)
    total = np.bincount(i, weights, minlength=len(v))
    raw = delta.copy()
    for _ in range(10):
        updated = np.zeros_like(v)
        np.add.at(updated, i, delta[j] * weights[:, None])
        delta = 0.30 * raw + 0.70 * updated / np.maximum(total[:, None], 1)
    return delta


def limited(v, tri, layout, step):
    point, uv = layout
    inner = (abs(uv[:, 0] - 0.5) > 0.45) & (uv[:, 1] > 0.06) & (uv[:, 1] < 0.15)
    ids = np.setdiff1d(point[inner], point[~inner])
    edges = tri[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    i, j = edges[np.isin(edges[:, 0], ids)].T
    lengths = np.maximum(np.linalg.norm(v[i] - v[j], axis=1), 1e-6)
    out = step.copy()
    # Distribute local strain over adjacent triangles on the lining only.
    for _ in range(32):
        delta = out[i] - out[j]
        ratio = np.linalg.norm(delta, axis=1) / lengths
        correction = 0.38 * np.clip(1 - 0.36 / np.maximum(ratio, 1e-8), 0, 1)
        np.add.at(out, i, -delta * correction[:, None])
    return out


def refine(d, v, tri):
    with np.load(d / 'solution.npz', allow_pickle=False) as rec:
        cams = rec['cams']
    with np.load(d / 'experts/eyes.npz', allow_pickle=False) as rec:
        if not {'iris', 'lid', 'lid_confidence', 'radius', 'gaze', 'confidence'} <= set(rec.files):
            return v, None
        obs = {k: rec[k] for k in ('iris', 'lid', 'lid_confidence')}
    if (
        obs['lid'].shape != (len(cams), 2, 32, 2)
        or obs['lid_confidence'].shape != (len(cams), 2)
        or not np.isfinite(obs['lid_confidence']).all()
    ):
        return v, None
    layout = skin.layout()[:2]
    base = measure(d, v, tri, cams, obs, layout, nasal=True)
    if base is None:
        return v, None
    eyes, start = base
    step = lining_step(v, tri, layout, eyes, start, cams)
    if abs(step).max() < 0.01:
        return v, None
    front = abs(cams[start[:, 1].astype(int), 0]) < 17
    fixed = np.r_[0:37, 39, 42, 45, 48:68]
    for strength in (0.63, 0.49, 0.33, 0.2):
        test = v + limited(v, tri, layout, strength * step)
        checks = deformation(v, test, tri, v)
        if not (
            checks['retention'] > 0.69
            and checks['min_edge'] > 0.70
            and checks['max_edge'] < 1.42
            and checks['max_angle'] < 29
            and checks['max_mm'] < 1.57
            and checks['max_anchor_mm'] < 0.45
        ):
            continue
        if not np.array_equal(anchors(v)[fixed], anchors(test)[fixed]):
            continue
        outcome = measure(d, test, tri, cams, obs, layout, nasal=True)
        if not outcome:
            continue
        new, rows = outcome
        if not np.array_equal(rows[:, :2], start[:, :2]):
            continue
        if any(
            a['after_px'] > b['after_px'] + 0.018
            or a['after_radius_px'] > b['after_radius_px'] + 0.018
            for a, b in zip(new, eyes)
        ):
            continue
        diff = rows[:, 2] - start[:, 2]
        gain = start[front, -1] - rows[front, -1]
        if diff.min() < -0.002 or diff.mean() < 0.002 or gain.min() < -0.01 or gain.mean() < 0.013:
            continue
        return test, dict(
            **checks,
            views=int(front.sum()),
            before_mm=float(start[front, -1].mean() * 10),
            after_mm=float(rows[front, -1].mean() * 10),
            iou_before=float(start[:, 2].mean()),
            iou_after=float(rows[:, 2].mean()),
        )
    return v, None
