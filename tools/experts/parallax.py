"""Lift sidewall and vermilion landmarks along the strongest frontal view's rays.

Restrict to tracks with real parallax. Never interpret a far nostril as visible
in a side shot. Freeze FAN anchor locations and the profile ridge.
"""

import json
from pathlib import Path

import numpy as np
from scipy.linalg import null_space
from scipy.spatial.distance import cdist

from studio import geometry as geo
from tools.experts.sculpt import dot, sample
from tools.heads.jaw import smooth
from tools.heads.solve import areas, project
from tools.phase3 import live
from tools.phase3.fit import PIVOT, rot


def visible_depth(v, tri, c):
    pos = np.c_[project(v, c) * 4, (v - PIVOT) @ rot(c)[2]]
    return geo.raster(pos, tri, 1536)[0]


def fit_region(v, tri, cameras, data, primary, depths, kind, hold, reference):
    ids = np.arange(185, 197) if kind == 'nose' else np.arange(48, 84, 2)
    c = cameras[primary]
    uv = data['lp'][primary, ids]
    depth = sample(depths[primary], uv)
    xy = ((uv - c[7:]) * (1 - depth[:, None] * c[3] / c[6]) - c[4:6] + c[7:]) / [c[3], -c[3]]
    p = np.c_[xy, depth] @ rot(c) + PIVOT
    # Avoid projecting a point on the wrong side of an occlusion.
    keep = (p[:, 2] > 7.35) & (data['lp_spread'][primary, ids] < 1.45)
    keep &= abs(p[:, 0]) < (2.65 if kind == 'nose' else 3.2)
    if kind == 'nose':
        keep &= (p[:, 1] > 1.8) & (p[:, 1] < 7.3)
    else:
        keep &= abs(p[:, 1]) < 1.6
    ids, p = ids[keep], p[keep]
    if len(ids) < 5:
        return v, {}
    direction = rot(c)[2]
    targets = []
    for i, cam in enumerate(cameras):
        if i == primary or abs(cam[0] - c[0]) < 13:
            continue
        uv = project(p, cam)
        residual = data['lp'][i, ids] - uv
        visible = abs((p - PIVOT) @ rot(cam)[2] - sample(depths[i], uv)) < 0.16
        near = (abs(cam[0]) < 22) | (p[:, 0] * np.sign(cam[0]) < 0.12)
        agree = (np.linalg.norm(residual, axis=1) < 7.0) & (data['lp_spread'][i, ids] < 1.55)
        support = np.flatnonzero(visible & near & agree)
        if not len(support):
            continue
        jac = (project(p + direction * 0.001, cam) - uv) / 0.001
        targets.append((i, support, jac, residual))
    if not targets:
        return v, {}
    # Continuous local change of depth. Barycentric anchor constraints leave
    # the solved camera and the standard 68 reference measurements intact.
    x, y, z = v.T
    envelope = smooth((z - 6.8) / 1.4) * smooth((abs(x) - 0.27) / 0.8)
    if kind == 'nose':
        envelope *= (
            smooth((y - 1.6) / 0.98) * smooth((7.3 - y) / 1.55) * smooth((3.0 - abs(x)) / 0.95)
        )
    else:
        envelope *= smooth((1.85 - abs(y)) / 0.85) * smooth((3.75 - abs(x)) / 1.18)
    kernels = np.vstack([p, p * [-1, 1, 1], p + [0, 0.42, 0], p - [0, 0.42, 0]])
    sel = np.flatnonzero(envelope > 0)
    B = np.zeros((len(v), len(kernels)))
    B[sel] = np.exp(-0.5 * cdist(v[sel], kernels, 'sqeuclidean') / 0.59**2) * envelope[sel, None]
    ref = json.loads(Path(live.__file__).with_name('anchors.json').read_text())
    C = np.einsum('ij,ijk->ik', ref['weights'], B[np.array(ref['vertices'])])
    B = B @ null_space(C, rcond=1e-6)
    if not B.shape[1]:
        return v, {}
    # Evaluate each lifted point using interpolated skin displacements.
    from scipy.spatial import cKDTree

    r, ix = cKDTree(v).query(p, k=5)
    w = 1 / (0.0001 + r**2)
    W = ((w / w.sum(1, keepdims=True))[:, :, None] * B[ix]).sum(1)

    def score(coeff, test):
        values = []
        movement = (W @ coeff)[:, None] * direction
        for i, k, jac, e in targets:
            if i in test:
                residual = e + project(p, cameras[i]) - project(p + movement, cameras[i])
                values.extend(np.linalg.norm(residual[k], axis=1))
        return round(float(np.mean(values)), 5) if values else None

    def solve(which):
        lhs, rhs = [], []
        for i, k, jac, e in targets:
            if i not in which:
                continue
            weight = 1 / np.sqrt(1 + (np.linalg.norm(e[k], axis=1) / 3) ** 2)
            lhs.append(
                (jac[k, :, None] * W[k, None, :] * weight[:, None, None]).reshape(-1, B.shape[1])
            )
            rhs.append((e[k] * weight[:, None]).ravel())
        if not lhs:
            return np.zeros(B.shape[1])
        A, b = np.vstack(lhs), np.hstack(rhs)
        coeff = np.linalg.solve(A.T @ A + 54 * np.eye(B.shape[1]), A.T @ b)
        return coeff * min(1, 0.119 / max(np.max(abs(B @ coeff)), 1.0e-6))

    all_views = set(range(len(cameras)))
    zero = np.zeros(B.shape[1])
    before = score(zero, all_views)
    h0, h1 = score(zero, hold), score(solve(all_views - set(hold)), hold)
    info = {
        'tracks': sum(len(k) for _, k, _, _ in targets),
        'before_px': before,
        'withheld_before_px': h0,
        'withheld_after_px': h1,
        'scale': 0.0,
    }
    if h1 is not None and h1 >= h0:
        return v, info
    coeff = solve(all_views)
    initial = areas(v, tri)
    seed = areas(reference, tri)
    for t in (1.0, 0.75, 0.5, 0.25):
        a = v + (B @ coeff)[:, None] * direction * t
        new = areas(a, tri)
        if (dot(new, initial) / dot(initial, initial)).min() < 0.76:
            continue
        if (dot(new, seed) / dot(seed, seed)).min() <= 0.36:
            continue
        if np.max(abs(live.anchors(a) - live.anchors(v))) > 1.0e-5:
            continue
        after = score(t * coeff, all_views)
        if after + 0.005 < before:
            info.update(scale=t, after_px=after, max_mm=float(10 * np.max(abs(B @ coeff)) * t))
            return a, info
    return v, info


def refine(d, v, tri, cameras, hold, reference):
    if len(cameras) < 2 or not (d / 'experts/mid.npz').exists():
        return v, {}
    primary = int(np.argmin([abs(c[0]) for c in cameras]))
    if abs(cameras[primary][0]) > 15:
        return v, {}
    depths = [visible_depth(v, tri, c) for c in cameras]
    info = {}
    with np.load(d / 'experts/mid.npz', allow_pickle=False) as archive:
        data = {k: archive[k] for k in ('lp', 'lp_spread')}
    for key in ('nose', 'lip'):
        v, info[key] = fit_region(v, tri, cameras, data, primary, depths, key, hold, reference)
    return v, info
