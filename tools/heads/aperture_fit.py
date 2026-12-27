"""Fit visible nostril openings independently, preserving the shared rig topology."""

import json
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import sparse
from scipy.optimize import minimize
from scipy.sparse.linalg import spsolve
from scipy.ndimage import gaussian_filter
from studio import geometry as geo
from tools.heads.alar import measure
from tools.heads.nose import apertures, occlusion, ease, N, X, Y
from tools.heads.solve import project
from tools.phase3.fit import PIVOT, rot, OFFSET


def observe(v, tri, c, pair):
    ao = occlusion(v, tri)
    shifts = []
    widths = []
    errors = []
    for center, target, roi in pair:
        xy = (project(v, c) - center) * 48 / c[3] + N / 2
        pos = np.c_[xy, (v - PIVOT) @ rot(c)[2]]
        dep, val = geo.raster(pos, tri, N, ao)
        pred = ease(0.68, 0.24, val) * (dep > -100)

        def moments(m):
            w = m * roi
            w = w / max(1, w.sum())
            mid = np.array([(w * X).sum(), (w * Y).sum()])
            return mid, np.sqrt((w * (X - mid[0]) ** 2).sum())

        if not 30 < (pred * roi).sum() < 1050:
            return None
        a, wa = moments(target)
        b, wb = moments(pred)
        shifts.append((a - b) * [1, -1])
        widths.append(np.clip(wa / max(wb, 0.05) - 1, -0.28, 0.45))
        errors.append(np.linalg.norm(gaussian_filter((pred - target) * roi, 3)))
    return np.array(shifts), np.array(widths), np.array(errors)


def depth_from_side(d, v, cams):
    # Only use a measured, near-profile rim for anterior motion.
    values = []
    for i, c in enumerate(cams):
        if not 70 <= abs(c[0]) <= 98 or max(abs(c[1:3])) > 20:
            continue
        rim, outer = (557, 17272) if c[0] > 0 else (3628, 11237)
        center = project((0.64 * v[rim] + 0.36 * v[outer])[None], c)[0]
        with Image.open(d / f'image{i}.png') as src:
            photo = np.asarray(src.convert('L'), dtype='f')
        scale = len(photo) / 384
        m = measure(photo, center * scale, c[3] * scale)
        if m is not None:
            values.append(np.sign(c[0]) * m[0][0] - 0.117)
    return float(np.clip(np.median(values), -0.15, 0.19)) if values else 0.0


def motion(v, tri, shifts, widths, depth, stress, neutral, reference):
    # Smooth displacement on the nose patch. Vertices outside are fixed.
    t = geo.template()[0] - OFFSET
    x, y, z = t.T
    r = abs(x)
    active = (r < 2.1) & (y > 1.45) & (y < 4.2) & (z > 9.02) & (z < 10.95)
    ids = np.flatnonzero(active)
    i, j = np.unique(np.sort(tri[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)), axis=0).T
    keep = active[i] | active[j]
    i, j = i[keep], j[keep]
    I = sparse.eye(len(v), format='csr')[:, ids]
    E = I[i] - I[j]
    size = np.linalg.norm(v[i] - v[j], axis=1)
    L = E.T @ sparse.diags(0.13 / np.maximum(size, 0.05)) @ E
    a = json.loads((Path(__file__).parents[1] / 'phase3/anchors.json').read_text())
    marks = (
        sparse.csr_matrix(
            (
                np.ravel(a['weights']),
                (np.repeat(np.arange(68), len(a['weights'][0])), np.ravel(a['vertices'])),
            ),
            shape=(68, len(v)),
        )
        @ I
    )
    core = np.exp(
        -0.5 * (((r - 0.81) / 0.33) ** 2 + ((y - 2.56) / 0.17) ** 2 + ((z - 10.08) / 0.37) ** 2)
    )
    central = np.exp(
        -0.5
        * ((x[ids] / 0.32) ** 2 + ((y[ids] - 2.13) / 0.32) ** 2 + ((z[ids] - 10.2) / 0.43) ** 2)
    )
    w = core[ids] ** 1.25 * 2.7 + central * 2
    penalty = L + 0.5 * (L @ L) + 95 * (marks.T @ marks) + sparse.diags(0.006 + w)
    index = (x[ids] > 0).astype(int)
    delta = shifts[index].copy()
    a = r[ids]
    side = np.sign(x[ids])
    spread = ease(0.17, 0.55, a)
    # Derive the arch and septum motion from the measured discrepancy,
    # including its sign. Never apply fixed offsets to an aligned nose.
    lift = delta[:, 1].copy()
    delta[:, 0] = spread * (delta[:, 0] * 0.91 + side * widths[index] * (a - 0.81))
    delta[:, 1] = 0.48 * np.mean(shifts[:, 1]) * (1 - spread) + spread * lift * (
        1
        + 0.35 * np.exp(-(((a - 0.755) / 0.20) ** 2))
        - 0.26 * ease(0.86, 1.08, a)
        - 0.25 * ease(10.03, 9.7, z[ids])
    )
    delta = np.c_[delta, depth * spread]
    # Regularize the relative oriented triangle areas in neutral and expression poses.
    selected = active[tri].any(1)
    faces = tri[selected]
    subset, ix = np.unique(faces, return_inverse=True)
    loc = np.searchsorted(subset, ids)
    f = ix.reshape(-1, 3)
    # Use the same pre-polish reference surfaces as the final safety check.
    # An already compressed fold cannot tolerate the same shift as a flat area.
    orig = np.stack([v[subset], v[subset]] + [(v + m)[subset] for m, _ in stress])
    ref = np.stack(
        [neutral[selected], reference[selected]] + [area[selected] for _, area in stress]
    )
    floor = np.array([0.735, 0.435] + [0.515] * len(stress))[:, None]
    unit = ref / np.maximum(np.sum(ref**2, axis=2, keepdims=True), 1e-14)

    def energy(u):
        m = u.reshape(-1, 3)
        field = np.zeros((len(subset), 3))
        field[loc] = m
        q = orig + field
        a, b, c = q[:, f].transpose(2, 0, 1, 3)
        rel = np.sum(np.cross(b - a, c - a) * unit, axis=2)
        err = np.minimum(0, rel - floor)
        g = penalty @ m - weights
        cost = (m * (g - weights)).sum() / 2 + 5 * (err**2).sum()
        if err.min() < 0:
            pose, k = np.where(err < 0)
            h = 10 * err[pose, k, None] * unit[pose, k]
            grad = np.zeros_like(field)
            for i, (l, r) in enumerate(((b, c), (c, a), (a, b))):
                np.add.at(grad, f[k, i], np.cross(l[pose, k] - r[pose, k], h))
            g += grad[loc]
        return cost, g.ravel()

    weights = delta * w[:, None]
    res = minimize(
        energy,
        spsolve(penalty.tocsc(), weights).ravel(),
        jac=True,
        method='L-BFGS-B',
        options=dict(maxiter=200),
    )
    out = np.zeros_like(v)
    if np.isfinite(res.fun) and np.isfinite(res.x).all():
        out[ids] = res.x.reshape(-1, 3)
    return out


def refine(d, v, cams, tri, stress, unstable, acceptable, neutral, reference):
    log = {'scale': 0.0}
    front = apertures(d, v, cams)
    if not front:
        return v, log
    i, pair = front
    start = observe(v, tri, cams[i], pair)
    if start is None:
        return v, log
    shifts, widths, error = start
    before = np.linalg.norm(shifts, axis=1)
    log.update(view=i, beforeMm=(10 * before).tolist(), beforeShape=error.tolist())
    if before.max() < 0.075 or before.max() > 0.48:
        return v, log
    depth = depth_from_side(d, v, cams)
    change = motion(v, tri, shifts, widths, depth, stress, neutral, reference)
    if not depth:
        change[:, 2] = 0  # No inferred depth from a frontal photograph alone.
    maximum = np.linalg.norm(change, axis=1).max()
    if maximum < 0.01:
        return v, log
    for fraction in (0.94, 0.8, 0.65, 0.5, 0.35, 0.2):
        scale = fraction * min(1, 0.48 / maximum)
        q = v + scale * change
        if unstable(q).any():
            continue
        obs = observe(q, tri, cams[i], pair)
        if obs is None:
            continue
        after = np.linalg.norm(obs[0], axis=1)
        if (after > before + 0.008).any() or after.sum() > 0.88 * before.sum():
            continue
        if (obs[2] > error * 1.025).any() or obs[2].sum() > 0.97 * error.sum():
            continue
        if not acceptable(q):
            continue
        log.update(
            scale=float(scale),
            shiftMm=float(10 * scale * maximum),
            depthMm=10 * depth,
            afterMm=(10 * after).tolist(),
            afterShape=obs[2].tolist(),
        )
        return q, log
    return v, log
