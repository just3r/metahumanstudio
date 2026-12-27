"""Calibrated multiview refinement of an existing head, in centimetres.

Depth predictions have an arbitrary scale and offset. Calibrate per image,
discard inconsistent views and solve surface gradients on the visible skin.
All corrections are smooth in 3D, including at the existing UV cuts.
"""

import numpy as np
from scipy import sparse
from scipy.ndimage import map_coordinates
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree

from studio import geometry as geo
from tools.heads.jaw import smooth
from tools.heads.pinna import normals
from tools.heads.solve import areas, project, sculpt, surface
from tools.phase3.fit import PIVOT, rot
from tools.phase3.live import anchors


def sample(field, uv, order=1):
    xy = ((uv[:, ::-1] * (len(field) / 384)) - 0.5).T
    if field.ndim == 2:
        return map_coordinates(field, xy, order=order, mode='nearest')
    return np.stack([sample(x, uv, order) for x in field.transpose(2, 0, 1)], axis=1)


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1.0e-8)


def dot(a, b):
    return (a * b).sum(-1)


def support(v):
    x, y, z = v.T
    return (
        smooth((z - 2.8) / 2.8)
        * smooth((6.95 - abs(x)) / 1.65)
        * smooth((13.5 - y) / 2.5)
        * smooth((y + 6.35) / 2.3)
    )


def calibrate(source, z, w):
    """IRLS on confident overlapping skin, without inferring metric camera baseline."""
    ok = np.isfinite(source) & (w > 0.12)
    if ok.sum() < 150 or np.std(source[ok]) < 1e-6 or np.std(z[ok]) < 0.2:
        return None, 0.0
    X = np.c_[source[ok], np.ones(ok.sum())]
    a = w[ok]
    for _ in range(4):
        coeff = np.linalg.lstsq(a[:, None] * X, a * z[ok], rcond=None)[0]
        a = w[ok] / np.sqrt(1 + ((X @ coeff - z[ok]) / 0.28) ** 2)
    corr = abs(np.corrcoef(source[ok], z[ok])[0, 1])
    residual = source * coeff[0] + coeff[1] - z
    return np.nan_to_num(residual).clip(-0.65, 0.65), float(corr)


def surface_field(v, tri, cams, maps, stats, balance=None):
    """Screened Poisson integration of tangent corrections and depth residuals."""
    n = normals(v, tri)
    valid = support(v)
    depth, dw = np.zeros((2, len(v)))
    target, nw = np.zeros_like(v), np.zeros(len(v))
    for i, cam in enumerate(cams):
        R = rot(cam)
        uv = project(v, cam)
        z = (v - PIVOT) @ R[2]
        rendered = geo.raster(np.c_[uv * 3, z], tri, 1152)[0]
        front = (dot(n, R[2]) - 0.2).clip(0, 0.8) / 0.8
        visible = (np.abs(z - sample(rendered, uv, 0)) < 0.105) & np.all((uv > 2) & (uv < 382), 1)
        w = valid * visible * front
        if 'mid' in maps:
            labels = sample(maps['mid']['seg'][i], uv, 0)
            w *= np.isin(labels, [1, 2, 3, 10, 12, 13, 14])
            w *= sample(maps['mid']['seg_conf'][i], uv).clip(0.1, 1.0)
        contribution = 1.0 if balance is None else balance[i]
        info = {'visible': int((w > 0.05).sum()), 'weight': float(contribution)}
        stats['cameras'].append(info)

        def add_depth(key, raw, weight, strength, z=z, info=info, front=front):
            diff, corr = calibrate(raw, z, weight)
            info[key] = round(corr, 4)
            if diff is None or corr <= 0.68:
                return
            reliable = strength * smooth((corr - 0.68) / 0.24)
            a = contribution * weight * reliable / (1 + (diff / 0.46) ** 2)
            depth[:] += a * diff * front
            dw[:] += a

        def add_normal(key, raw, weight, strength, info=info):
            observed = unit(np.nan_to_num(raw))
            agreement = dot(observed, n)
            ok = weight > 0.15
            if ok.sum() < 100:
                return
            info[key] = round(float(np.median(agreement[ok])), 4)
            if info[key] < 0.79:
                return
            a = contribution * weight * strength * smooth((agreement - 0.65) / 0.3)
            target[:] += a[:, None] * (observed - n)
            nw[:] += a

        if 'david' in maps:
            D = maps['david']
            mask = w * sample(D['alpha'][i], uv).clip(0, 1)
            add_depth('david_r', sample(D['depth'][i], uv), mask, 0.62)
            add_normal('david_cos', sample(D['normals'][i], uv) @ R, mask, 0.85)

        if 'fusion' in maps:
            f = maps['fusion']
            pixel = w * sample(f['pvalid'][i].astype('f'), uv, 0)
            kn = sample(f['normals'][i], uv)
            add_normal('pixel_cos', kn, pixel, 1.0)
            if 'xyz' in f:
                raw = sample(f['xyz'][i], uv)
                conf = sample(f['conf'][i], uv)
                quality = np.clip(conf / max(np.percentile(conf, 80), 1e-5), 0, 1)
                add_depth('vggt_r', raw @ f['extrins'][i, 2, :3], quality * w, 0.75)
            if 'fused_xyz' in f:
                raw = sample(f['fused_xyz'][i], uv)
                ok = sample(f['fused_valid'][i].astype('f'), uv) > 0.99
                add_depth('fusion_r', raw @ R[2], ok * pixel, 1.45)

    # Fit the *change* in each tangential slope. This preserves existing relief.
    slopes = target / (nw[:, None] + 0.75)
    slope_w = nw / (nw + 0.6)
    edges = np.unique(np.sort(tri[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), 1), axis=0)
    a, b = edges.T
    u = v[b] - v[a]
    length = np.maximum(0.09, np.linalg.norm(u, axis=1))
    w = np.sqrt(0.4 + 0.6 * np.minimum(slope_w[a], slope_w[b])) / length
    diff = -0.5 * dot(slopes[a] + slopes[b], u)
    G = sparse.csr_matrix(
        (np.c_[-w, w].ravel(), (np.arange(len(w)).repeat(2), edges.ravel())), shape=(len(w), len(v))
    )
    A = G.T @ G + sparse.diags(2.4 + 2.7 * dw + 12 * (1 - valid))
    h = spsolve(A, G.T @ (w * diff) + depth * 2.7)
    # Continuous radial interpolation keeps the lip seams, nostrils and lids together.
    tree = cKDTree(v)
    K = tree.sparse_distance_matrix(tree, 1.18, output_type='coo_matrix').tocsr()
    r = K.data / 1.18
    K.data[:] = (1 - r) ** 4 * (4 * r + 1)
    displacement = (K @ (h[:, None] * n)) / K.sum(1).A
    return displacement * valid[:, None]


# Homologous features only. LP's outer nostril points are not FAN's nasal base.
LP = {
    8: 126,
    27: 199,
    30: 201,
    33: 202,
    **dict(zip(range(36, 48), range(0, 48, 4))),
    48: 48,
    50: 54,
    51: 57,
    52: 60,
    54: 66,
    57: 75,
    62: 90,
    66: 102,
}


def tracks(cams, maps, p, obs):
    mid, eyes = maps.get('mid'), maps.get('eyes')
    for i, c in enumerate(cams):
        pred = project(p, c)
        uv, weight = obs[i]
        for k, j in LP.items():
            if weight[k] < 0.1 or abs(c[0]) > 50:
                continue
            if mid is not None and mid['lp_spread'][i, j] < 1.9:
                q = mid['lp'][i, j]
                if np.linalg.norm(q - pred[k]) < 7:
                    strength = 0.28 if k in (27, 30, 33) else (0.62 if k >= 48 else 0.51)
                    if k >= 48 and abs(uv[62, 1] - uv[66, 1]) > 8:
                        continue
                    yield i, k, q, strength, 'lip' if k >= 48 else 'lp'
            if eyes is not None and 36 <= k < 48:
                side, j = divmod(k - 36, 6)
                score = eyes['lid_confidence'][i, side]
                if score < 0.58 or j in (0, 3):
                    continue
                line = eyes['lid'][i, side].reshape(2, 16, 2)[int(j > 3)]
                x, y = pred[k]
                if not line[0, 0] < x < line[-1, 0]:
                    continue
                yp = np.interp(x, *line.T)
                if abs(yp - y) < 6:
                    yield i, k, np.array([x, yp]), score * 0.92, 'lid'


def local_fit(v, cams, maps, obs, stats):
    """Small regularized field, jointly constrained by independent feature tracks."""
    p = anchors(v)
    targets = list(tracks(cams, maps, p, obs))
    basis = p[list(LP)]
    widths = np.array([1.32 if k <= 33 else 0.78 for k in LP])

    def design(x):
        return (
            np.exp(-0.5 * ((x[:, None, :] - basis) ** 2).sum(-1) / widths**2) * support(x)[:, None]
        )

    B = design(p)
    blocks, rhs = [], []
    for i, c in enumerate(cams):
        pred = project(p, c)
        J = np.stack([(project(p + e, c) - pred) / 0.001 for e in np.eye(3) * 0.001], -1)
        uv, w = obs[i]
        for k in range(68):
            if w[k] < 0.1:
                continue
            weight = 1.18 * w[k]
            blocks.append(weight * np.kron(B[k], J[k]))
            rhs.append(weight * np.clip(uv[k] - pred[k], -2.4, 2.4))
        for view, k, q, weight, _ in targets:
            if view == i:
                blocks.append(weight * np.kron(B[k], J[k]))
                rhs.append(weight * np.clip(q - pred[k], -3, 3))
    if not targets:
        return np.zeros_like(v), targets
    A, b = np.vstack(blocks), np.hstack(rhs)
    coeff = np.linalg.solve(A.T @ A + np.eye(A.shape[1]) * 53, A.T @ b)
    return design(v) @ coeff.reshape(-1, 3), targets


def refine(
    folder,
    v,
    tri,
    cams,
    obs,
    reference,
    include=('david', 'mid', 'eyes', 'fusion'),
    profiles=None,
    recalibrate=None,
    balance=None,
):
    maps = {}
    for key in include:
        path = folder / (key + '.npz')
        if path.is_file():
            with np.load(path, allow_pickle=False) as archive:
                maps[key] = {k: archive[k] for k in archive.files}
    if not maps:
        return v, None
    stats = {'workers': list(maps), 'cameras': []}
    shape = surface_field(v, tri, cams, maps, stats, balance)
    detail, tracks_used = local_fit(v, cams, maps, obs, stats)
    x, y, _z = v.T
    # Lower confidence in depth within small mucosal folds and the profile silhouette.
    eye = np.exp(-(((abs(x) - 3.2) / 1.9) ** 2) - ((y - 6.7) / 1.13) ** 2)
    center = np.exp(-((x / 1.75) ** 2))
    delta = (1 - 0.63 * eye - 0.63 * center)[:, None] * shape + detail
    delta /= (1 + (np.linalg.norm(delta, axis=1, keepdims=True) / 0.18) ** 4) ** 0.25
    ref = areas(reference, tri)
    before = areas(v, tri)

    def profile_error(a, cameras):
        error = []
        for i, (edge, ok) in profiles.items():
            _, x, good = surface(a, cameras[i], tri, i)
            if np.count_nonzero(good & ok) > 60:
                error.append(float(np.abs(x - edge)[good & ok].mean()))
        return float(np.mean(error)) if error else 0

    if profiles and recalibrate:
        # A depth improvement can still move a grazing silhouette. Recalibrate
        # cameras between the contour and landmark steps, including rolled poses.
        original_error = profile_error(v, cams)
        fitted = v + delta
        for _ in range(2):
            fitted = sculpt(fitted, recalibrate(fitted), profiles, tri)
            adjust, _ = local_fit(fitted, recalibrate(fitted), maps, obs, stats)
            fitted += 0.68 * adjust
        off = fitted - v
        delta = off / np.maximum(1, np.linalg.norm(off, axis=1, keepdims=True) / 0.32)
        stats['profile_before'] = original_error

    def evaluate(a):
        err = {}
        proj = [project(anchors(a), c) for c in (recalibrate(a) if recalibrate else cams)]
        for i, k, q, w, kind in tracks_used:
            err.setdefault(kind, []).append(float(np.linalg.norm(q - proj[i][k])))
        out = {k: round(float(np.mean(e)), 4) for k, e in err.items()}
        out['fan'] = round(
            float(
                np.mean(
                    [
                        np.average(np.linalg.norm(uv - pr, axis=1), weights=w * w)
                        for pr, (uv, w) in zip(proj, obs)
                    ]
                )
            ),
            4,
        )
        return out

    stats['before'] = evaluate(v)
    for scale in [1.0, 0.8, 0.6, 0.4, 0.25, 0.1, 0.0]:
        candidate = v + delta * scale
        new = areas(candidate, tri)
        ratio = float(np.min(dot(ref, new) / dot(ref, ref)))
        if ratio <= 0.36 or np.min(dot(before, new) / dot(before, before)) < 0.72:
            continue
        score = evaluate(candidate)
        if scale and score['fan'] > stats['before']['fan'] * 1.015:
            continue
        if profiles and recalibrate:
            err = profile_error(candidate, recalibrate(candidate))
            if scale and err > original_error + 0.005:
                continue
            stats['profile_after'] = err
        stats.update(
            scale=scale,
            after=score,
            area=ratio,
            tracks=len(tracks_used),
            peak_mm=float(np.linalg.norm(delta, axis=1).max() * 10 * scale),
        )
        return candidate, stats
    return v, None
