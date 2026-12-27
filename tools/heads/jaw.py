"""Fit the visible underside of the chin without changing the neck seam or the chin tip."""

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter1d, median_filter

from studio import geometry as geo
from tools.phase3.fit import PIVOT, rot


def smooth(x):
    t = np.clip(x, 0, 1)
    return t * t * (3 - 2 * t)


def surface(v, tri, c, project):
    R = rot(c)
    pos = np.c_[project(v, c) * 2, (v - PIVOT) @ R[2]]
    dep = geo.raster(pos, tri, 768)[0]
    x = np.arange(768)
    # First lower outline under the chin. Exclude neck, shoulders and teeth.
    candidates = (dep[:-1] > -100) & (dep[1:] < -100)
    y = candidates.argmax(0)
    z = dep[y, x]
    xy = (np.c_[x, y] + 0.5) / 2
    ab = ((xy - c[7:]) * (1 - z[:, None] * c[3] / c[6]) - c[4:6] + c[7:]) / [c[3], -c[3]]
    p = np.c_[ab, z] @ R + PIVOT
    ok = candidates.any(0) & (abs(p[:, 0]) < 2.7) & (p[:, 2] > 3.1) & (p[:, 2] < 8.5)
    ok &= (p[:, 1] < -2.85) & (p[:, 1] > -6.5)
    return p, y, ok


def reference(d, i, y):
    with Image.open(d / f'mask{i}.png') as im:
        lab = np.array(im.resize((768, 768), Image.Resampling.NEAREST))
    photo_path = d / f'image{i}.png'
    with Image.open(photo_path if photo_path.is_file() else d / f'view{i}.png') as im:
        photo = np.array(im.resize((768, 768), Image.Resampling.BICUBIC), float)
    # Hair, beard boundaries, clothes and pixels clipped by the crop are unreliable.
    ends = np.isin(lab[:-5], [1, 14]) & (lab[1:-4] == 0) & (lab[5:] == 0)
    x = np.arange(768)
    dist = np.abs(np.arange(len(ends))[:, None] - y)
    edge = np.argmin(np.where(ends, dist, 10000), 0)
    grad = np.linalg.norm(gaussian_filter1d(photo, 1.6, axis=0, order=1), axis=2)
    score = grad * np.exp(-0.5 * ((np.arange(768)[:, None] - edge) / 6) ** 2)
    k = score.argmax(0)
    target = median_filter(k, size=5)
    reliable = (
        ends.any(0) & (abs(target - y) < 38) & (score[k, x] > 2.5) & (target > 5) & (target < 761)
    )
    return target, reliable


def basis(points):
    x, y, z = points.T
    envelope = smooth((4.8 - abs(x)) / 3.5) * smooth((y + 10) / 4.3) * smooth((-1.4 - y) / 3.2)
    envelope *= smooth((z - 0.35) / 3.05) * smooth((7.65 - z) / 1.73)
    centers = np.linspace(3.2, 7.8, 8)
    return np.exp(-0.5 * ((z[:, None] - centers) / 0.87) ** 2) * envelope[:, None]


def fit_jaw(d, v, tri, cams, indices, project, protect):
    frames = {}
    blocks, targets = [], []
    for i in indices:
        c = cams[i]
        if abs(c[0]) < 64 or abs(c[1]) > 25 or abs(c[2]) > 23:
            continue
        p, y, ok = surface(v, tri, c, project)
        edge, valid = reference(d, i, y)
        use = valid & ok
        if use.sum() < 48:
            continue
        # Differentiate the calibrated camera at the contour. Work in centimetres.
        dy = project(p[use] + [0, 0.01, 0], c)[:, 1] - project(p[use], c)[:, 1]
        delta = (y[use] - edge[use]) / 2
        w = 1 / np.sqrt(1 + np.gradient(edge.astype(float))[use] ** 2)
        w *= np.minimum(1, 9 / np.maximum(abs(delta), 1)) ** 0.5
        blocks.append(basis(p[use]) * (-dy / 0.01 * w / c[3])[:, None])
        targets.append(delta * w / c[3])
        frames[i] = (edge, use, y)
    if not frames:
        return v, dict(views=[])
    A = np.vstack(blocks)
    b = np.hstack(targets)
    # Penalise abrupt curvature between adjacent sections under the chin.
    identity = np.eye(A.shape[1])
    bend = np.diff(identity, n=2, axis=0)
    params = np.linalg.solve(A.T @ A + identity * 1.9 + 1.5 * bend.T @ bend, A.T @ b)
    delta = basis(v) @ params
    delta /= (1 + (abs(delta) / 1.02) ** 6) ** (1 / 6)
    initial = [float(abs(y[use] - edge[use]).mean() / 2) for edge, use, y in frames.values()]
    best, loss = v, initial
    for amount in (1.0, 0.8, 0.55, 0.3):
        q = v.copy()
        q[:, 1] += delta * amount
        q = protect(q)
        errors = []
        for i, (edge, use, _) in frames.items():
            _, y, _ = surface(q, tri, cams[i], project)
            errors.append(float(abs(y[use] - edge[use]).mean() / 2))
        if np.mean(errors) < np.mean(loss) and np.all(np.array(errors) <= np.array(initial) + 0.15):
            best, loss = q, errors
    return best, dict(
        views=list(frames),
        before=initial,
        after=loss,
        samples=[int(use.sum()) for edge, use, y in frames.values()],
        max_shift_mm=float(10 * np.max(abs(best[:, 1] - v[:, 1]))),
    )
