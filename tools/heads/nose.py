"""Local shape fit of the nasal openings and profile, in canonical centimetres."""

import cv2 as cv
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

from studio import geometry as geo
from tools.heads.alar import measure
from tools.heads.nostrils import ease
from tools.heads.solve import areas, project, surface
from tools.phase3.fit import OFFSET, PIVOT, rot
from tools.phase3.live import anchors


def basis():
    # Separate lateral, vertical, width and slope controls on the two wings.
    x, y, z = (geo.template()[0] - OFFSET).T
    r = abs(x)
    mask = ease(1.38, 2.1, y) * ease(5.5, 4.2, y) * ease(8.82, 9.85, z) * ease(2.42, 1.66, r)
    modes = []

    def add(axis, shape):
        modes.append((mask * shape)[:, None] * np.eye(3)[axis])

    for side in (-1, 1):
        wing = ease(0.03, 0.54, side * x) * np.exp(
            -0.5 * (((r - 0.97) / 0.69) ** 2 + ((y - 2.59) / 0.65) ** 2)
        )
        corner = wing * np.exp(
            -0.5 * (((r - 0.96) / 0.21) ** 2 + ((y - 2.52) / 0.23) ** 2 + ((z - 9.96) / 0.33) ** 2)
        )
        add(0, side * corner)
        add(1, corner)
        add(
            1,
            wing
            * np.exp(
                -0.5
                * (((r - 0.82) / 0.24) ** 2 + ((y - 2.39) / 0.17) ** 2 + ((z - 9.63) / 0.32) ** 2)
            ),
        )
        add(
            1,
            wing
            * np.exp(
                -0.5
                * (((r - 0.75) / 0.22) ** 2 + ((y - 2.68) / 0.27) ** 2 + ((z - 10.38) / 0.34) ** 2)
            ),
        )
        arch = wing * ease(9.54, 10.03, z)
        add(0, side * arch)
        add(1, arch)
        add(
            1,
            wing
            * np.exp(
                -0.5
                * (((r - 0.94) / 0.26) ** 2 + ((y - 2.39) / 0.27) ** 2 + ((z - 9.60) / 0.42) ** 2)
            ),
        )
        add(
            0,
            side
            * wing
            * np.exp(
                -0.5
                * (((r - 1.11) / 0.32) ** 2 + ((y - 2.58) / 0.28) ** 2 + ((z - 9.99) / 0.36) ** 2)
            ),
        )
        add(0, side * wing)
        add(1, wing)
        add(0, side * wing * (r - 0.87) / 0.48)
        add(1, wing * (r - 0.87) / 0.48)
        add(1, wing * (z - 10.12) / 0.5)
        add(1, wing * np.exp(-0.5 * ((r - 0.78) / 0.25) ** 2) * ease(9.78, 10.36, z))
        add(1, wing * (y - 2.52) / 0.48)
    tip = np.exp(-0.5 * ((r / 0.83) ** 2 + ((y - 3.42) / 0.76) ** 2)) * ease(9.9, 10.87, z)
    add(0, tip * x / 0.62)
    add(1, tip)
    add(2, tip)
    add(2, tip * (y - 3.42) / 0.75)
    base = np.exp(-0.5 * ((x / 0.42) ** 2 + ((y - 2.3) / 0.48) ** 2))
    add(1, base)
    add(2, base)
    return np.stack(modes, -1)


def occlusion(v, tri):
    n = np.zeros_like(v)
    normals = areas(v, tri)
    for i in range(3):
        np.add.at(n, tri[:, i], normals)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-10)
    return geo.ambient(v, n, tri)


# Work in fixed local windows, with 48 samples per centimetre.
N = 72
Y, X = (np.indices((N, N)) + 0.5 - N / 2) / 48


def apertures(d, v, cams):
    for i, c in sorted(enumerate(cams), key=lambda p: abs(p[1][0])):
        if abs(c[0]) > 16 or abs(c[1]) > 17 or abs(c[2]) > 14:
            continue
        with Image.open(d / f'image{i}.png') as im:
            photo = np.array(im.convert('L'), dtype='f')
        scale = len(photo) / 384
        if c[3] * scale < 12:
            continue
        pair = []
        for rim, outer in ((557, 17272), (3628, 11237)):
            center = project((0.64 * v[rim] + 0.36 * v[outer])[None], c)[0]
            m = measure(photo, center * scale, c[3] * scale)
            if m is None:
                break
            center = center + m[0] * c[3]
            u = (center[0] + c[3] * X) * scale - 0.5
            w = (center[1] + c[3] * Y) * scale - 0.5
            patch = cv.remap(photo, u.astype('f'), w.astype('f'), cv.INTER_CUBIC)
            light = np.percentile(patch[Y < -0.38], 65)
            if light < 15:
                break
            contrast = 1 - patch / light
            target = ease(0.32, 0.65, contrast)
            roi = ease(0.72, 0.49, np.hypot(X, 1.27 * Y))
            if not 100 < (target * roi).sum() < 1050:
                break
            pair.append((center, target, roi))
        if len(pair) == 2:
            return i, pair
    return None


def refine(d, v, cams, tri, profiles, unstable, obs=None):
    front = apertures(d, v, cams)
    report = dict(scale=0.0)
    if not front:
        return v, report
    i, pair = front
    c = cams[i]
    report['front'] = i
    modes = basis()
    active = np.any(modes != 0, axis=(1, 2))
    ids, inv = np.unique(tri[np.any(active[tri], axis=1)], return_inverse=True)
    faces = np.ascontiguousarray(inv.reshape(-1, 3), dtype=np.int32)
    ao = occlusion(v, tri)[ids]
    side = []
    for j, (edge, ok) in profiles.items():
        cam = cams[j]
        if not 70 <= abs(cam[0]) <= 105:
            continue
        p, x, valid = surface(v, cam, tri, j)
        use = valid & ok & (p[:, 1] > 2.5) & (p[:, 1] < 5.4) & (p[:, 2] > 9.6) & (abs(edge - x) < 5)
        if use.sum() < 32:
            continue
        # Track the current silhouette at fixed scanlines, including its
        # vertical movement on the sloping underside of the tip.
        slope = np.gradient(cv.GaussianBlur(x[:, None], (1, 13), 2).ravel()) * 2

        _, nearest = cKDTree(v[ids]).query(p[use])
        side.append(
            (
                cam,
                nearest,
                np.clip(slope[use], -3, 3),
                x[use] - edge[use],
                project(v[ids[nearest]], cam),
            )
        )
    report['profiles'] = len(side)
    if not side:
        modes[:, :, -5:] = 0  # No tip depth, vertical or septum inference without a profile.

    # Find upper rim points at the depth discontinuity above the recessed wall.
    arches = []
    for center, target, roi in pair:
        xy = (project(v[ids], c) - center) * (48 / c[3]) + N / 2
        pos = np.c_[xy, (v[ids] - PIVOT) @ rot(c)[2]]
        dep, val = geo.raster(pos, faces, N, ao)
        tree = cKDTree(pos)
        for col in range(18, 55, 2):
            candidates = np.where(
                (dep[:-1, col] - dep[1:, col] > 0.13)
                & (dep[1:, col] > -50)
                & (val[1:, col] < 0.68)
                & (Y[:-1, col] > -0.32)
                & (Y[:-1, col] < 0.31)
            )[0]
            if not len(candidates):
                continue
            row = candidates[0]
            near = np.flatnonzero((target[:, col] * roi[:, col]) > 0.37)
            if len(near) < 3:
                continue
            _, k = tree.query([col + 0.5, row + 0.5, dep[row, col]])
            if abs(row + 1.0 - near[0]) <= 10:
                arches.append((k, row + 1.0 - near[0]))
    report['rimSamples'] = len(arches)
    if arches:
        rim_ids, rim_error = np.array(arches).T
        rim_ids = rim_ids.astype(int)
        rim_y = project(v[ids[rim_ids]], c)[:, 1]

    def residual(q, light):
        pos = np.c_[project(q, c), (q - PIVOT) @ rot(c)[2]]
        out = []
        for center, target, roi in pair:
            local = pos.copy()
            local[:, :2] = (pos[:, :2] - center) * (48 / c[3]) + N / 2
            dep, val = geo.raster(local, faces, N, light)
            pred = ease(0.68, 0.24, val) * (dep > -100)
            # Compare soft silhouettes including the corners and the inner arch.
            diff = cv.GaussianBlur((pred - target) * roi, (15, 15), 3.0)

            def shape(image):
                weight = image * roi
                weight /= max(1.0, weight.sum())
                x = X - (weight * X).sum()
                y = Y - (weight * Y).sum()
                return np.array(
                    [(weight * x * x).sum(), (weight * y * y).sum(), (weight * x * y).sum()]
                )

            out.append(
                np.r_[diff[::3, ::3].ravel() / 3, (shape(pred) - shape(target)) * [42, 62, 54]]
            )
        if arches:
            dy = (pos[rim_ids, 1] - rim_y) * 48 / c[3]
            out.append((rim_error + dy) * 0.08)
        for cam, nearest, slope, err, original in side:
            dx, dy = (project(q[nearest], cam) - original).T
            out.append((err + dx - slope * dy) * 0.18 / np.sqrt(len(side)))
        return out

    def errors(parts):
        return np.array([np.linalg.norm(r) for r in parts])

    origin = v[ids]
    initial = residual(origin, ao)
    start = errors(initial)
    report['before'] = start.tolist()
    M = modes[ids]

    def delta(k):
        return M @ k

    coeff = np.zeros(M.shape[2])

    # Each mode is a displacement field. Penalise changes to the seven
    # nasal landmarks using the same view weights as the global fit.
    marks = anchors(v)[29:36]
    anchor_motion = np.stack(
        [(anchors(v + m)[29:36] - marks).ravel() for m in modes.transpose(2, 0, 1)], axis=1
    )
    preserve = np.repeat([5, 5, 5, 5, 8, 5, 5], 3)[:, None] * anchor_motion
    target_marks = np.zeros(len(preserve))
    if obs is not None:
        constraints = [preserve * 0.48]
        targets = [target_marks]
        for cam, (uv, w) in zip(cams, obs, strict=True):
            base = project(marks, cam)
            weight = 0.79 * w[29:36, None] / np.sqrt(len(cams))
            targets.append(((uv[29:36] - base) * weight).ravel())
            constraints.append(
                np.stack(
                    [
                        (
                            (project(marks + 0.01 * step.reshape(-1, 3), cam) - base) * 100 * weight
                        ).ravel()
                        for step in anchor_motion.T
                    ],
                    axis=1,
                )
            )
        preserve = np.vstack(constraints)
        target_marks = np.hstack(targets)
    # Symmetric finite differences track visibility changes across the rim.
    for _ in range(3):
        q = origin + delta(coeff)
        diff = np.hstack(residual(q, ao))
        J = np.array(
            [
                (np.hstack(residual(q + 0.035 * m, ao)) - np.hstack(residual(q - 0.035 * m, ao)))
                / 0.07
                for m in M.transpose(2, 0, 1)
            ]
        ).T
        penalty = np.diag(
            [10, 10, 10, 10, 4, 4, 4, 4, 4, 4, 5, 4, 6, 5, 6] * 2 + [6, 6, 5, 6, 6, 6]
        )
        coeff = np.clip(
            np.linalg.solve(
                J.T @ J + penalty**2 + preserve.T @ preserve,
                J.T @ (J @ coeff - diff) + preserve.T @ target_marks,
            ),
            -0.185,
            0.185,
        )
    motion = modes @ coeff
    motion *= min(1, 0.21 / max(1e-9, np.linalg.norm(motion, axis=1).max()))
    for scale in [1, 0.8, 0.6, 0.4, 0.2]:
        proposal = v + scale * motion
        if unstable(proposal).any():
            continue
        score = errors(residual(proposal[ids], occlusion(proposal, tri)[ids]))
        if (score > start + 0.025).any() or score[:2].sum() > 0.965 * start[:2].sum():
            continue
        report.update(
            scale=scale,
            after=score.tolist(),
            shiftMm=float(10 * scale * np.linalg.norm(motion, axis=1).max()),
        )
        return proposal, report
    return v, report
