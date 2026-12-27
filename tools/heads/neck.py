"""Fit visible neck widths and throat profiles in calibrated views (cm, Y up).

The neck window shares the face camera. Only its vertical origin is different.
Keep the jaw, the back of the head and the open body boundary fixed.
"""

import json
from dataclasses import dataclass

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.spatial import cKDTree

from studio import geometry as geo
from tools.heads.jaw import smooth
from tools.phase3.fit import PIVOT, rot

SIZE = 512
SCALE = SIZE / 384


def outline(v, tri, camera, project, offset, sign):
    """Return world samples at the left or right silhouette and the screen edge."""
    R = rot(camera)
    uv = (project(v, camera) - [0, offset]) * (2 * SCALE)
    depth = geo.raster(np.c_[uv, (v - PIVOT) @ R[2]], tri, SIZE * 2)[0]
    rows = 2 * np.arange(SIZE) + 1
    inside = depth[rows] > -100
    cols = (2 * SIZE - 1 - inside[:, ::-1].argmax(1)) if sign > 0 else inside.argmax(1)
    z = depth[rows, cols]
    xy = (np.c_[cols, rows] + 0.5) / (2 * SCALE) + [0, offset]
    local = (
        (xy - camera[7:]) * (1 - z[:, None] * camera[3] / camera[6]) - camera[4:6] + camera[7:]
    ) / [camera[3], -camera[3]]
    world = np.c_[local, z] @ R + PIVOT
    return world, (cols + int(sign > 0)) / 2, inside.any(1)


def observed(photo, lab, estimated, sign, front):
    """Choose a supported skin boundary close to the projection. Reject clothing."""
    exterior = np.isin(lab, [0, 17]) if front else lab == 0
    transitions = (lab == 14) & np.roll(exterior, -sign, 1) & np.roll(exterior, -4 * sign, 1)
    transitions &= np.roll(lab == 14, 6 * sign, 1)
    transitions[:, :7] = transitions[:, -7:] = False
    x = np.arange(SIZE)
    dist = np.abs(x - estimated[:, None])
    boundary = np.argmin(np.where(transitions, dist, 1e4), axis=1)
    grad = np.linalg.norm(gaussian_filter1d(photo, 1.65, axis=1, order=1), axis=2)
    score = grad * np.exp(-0.5 * ((x - boundary[:, None]) / 4.5) ** 2)
    rows = np.arange(SIZE)
    peak = score.argmax(1)
    edge = median_filter(peak, size=5) + 0.5
    ok = transitions.any(1) & (edge > 8) & (edge < SIZE - 8)
    ok &= (
        (score[rows, peak] > 2.0)
        & (abs(edge - estimated) < (38 if front else 26))
        & (abs(edge - boundary) < 9)
    )
    ok &= (abs(np.gradient(gaussian_filter1d(edge, 2))) < 1.3) & (abs(peak - edge) < 4)
    hair = np.any(
        [lab[rows, np.clip(boundary + k * sign, 0, SIZE - 1)] == 17 for k in (1, 2, 3, 4)], axis=0
    )
    return edge, ok, hair


def neck_mask(v, tri):
    # All seam vertices stay identical, including the lateral tips above the low front.
    edges = np.sort(tri[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2))
    E, counts = np.unique(edges, axis=0, return_counts=True)
    boundary = np.unique(E[counts == 1])
    return smooth(cKDTree(v[boundary]).query(v)[0] / 2.5) if len(boundary) else np.ones(len(v))


def field(p, front, upper=False):
    """Smooth deformation across the neck, attenuated before the jaw and shoulders."""
    x, y, z = p.T
    if front:
        # Feather the upper neck behind the jaw angle while keeping the
        # chin and the front landmarks fixed even for short portraits.
        top, span, depth = (1.35, 2.45, 3.0) if upper else (3.1, 2.3, 1.0)
        weight = smooth((-y - top) / span) * smooth((y + 12.0) / 3.2)
        weight *= smooth((depth - z) / 2.7) * smooth((z + 9) / 3.0) * smooth((8.5 - abs(x)) / 2.8)
        weight *= np.clip(x / 4.4, -1, 1)
        centers = [-5.0, -6.8, -8.6, -10.4]
        radius = 1.33
        if upper:
            centers = [-3.6, *centers]
    else:
        # Blend the throat into the underside of the jaw without moving
        # the chin tip. A partial profile may end above the larynx.
        top, span = (3.85, 2.15) if upper else (6.5, 2.6)
        weight = smooth((-y - top) / span) * smooth((y + 17.9) / 4.3)
        weight *= smooth((z + 4.4) / 4.2) * smooth((9 - abs(x)) / 4.6)
        if upper:
            weight *= smooth((5.5 - z) / 1.8)
        centers = [-6.4, -8.5, -10.6, -12.7, -14.8]
        radius = 1.82
    return weight[:, None] * np.exp(-0.5 * ((y[:, None] - centers) / radius) ** 2)


@dataclass
class Observation:
    view: int
    front: bool
    sides: tuple
    offset: float
    use: np.ndarray
    target: np.ndarray
    pred: np.ndarray
    hair: np.ndarray
    samples: list
    center: np.ndarray

    def residual(self, v, tri, camera, project):
        width = sum(
            sign * outline(v, tri, camera, project, self.offset, sign)[1] for sign in self.sides
        )
        return (self.target - width)[self.use]


def observations_for(d, v, tri, cams, project):
    observations = []
    for i, c in enumerate(cams):
        front = abs(c[0]) <= 14
        if not (front or 69 <= abs(c[0]) <= 104) or abs(c[1]) > 18 or abs(c[2]) > 14:
            continue
        path = d / f'neck{i}.json'
        if not path.is_file():
            continue
        offset = json.loads(path.read_text())
        with Image.open(d / f'neck{i}.png') as im:
            photo = np.array(im.resize((SIZE, SIZE), Image.Resampling.BICUBIC), float)
        with Image.open(d / f'neckmask{i}.png') as im:
            lab = np.array(im)
        sides = (-1, 1) if front else (1 if c[0] > 0 else -1,)
        use = np.ones(SIZE, bool)
        hair = np.zeros(SIZE, bool)
        target = np.zeros(SIZE)
        pred = np.zeros(SIZE)
        samples = []
        center = np.zeros(SIZE)
        short = front and offset < 96
        outward = np.ones(SIZE, bool)
        for sign in sides:
            p, x, valid = outline(v, tri, c, project, offset, sign)
            edge, ok, covered = observed(photo, lab, x, sign, front)
            use &= (
                valid
                & ok
                & (p[:, 1] < (-3.15 if short else -4.7))
                & (p[:, 1] > (-9.8 if front else -14.2))
            )
            if front:
                use &= (sign * p[:, 0] > 2.45) & (p[:, 2] < (1.1 if short else 0.6))
                outward &= sign * (edge - x) > 0
            else:
                use &= (abs(p[:, 0]) < 5) & (p[:, 2] < 4.0) & (p[:, 2] > -1.5)
            hair |= covered
            target += sign * edge
            pred += sign * x
            step = np.eye(3)[0 if front else 2] * 0.01
            deriv = (project(p + step, c) - project(p, c))[:, 0] * SCALE / 0.01
            samples.append((sign, p, deriv))
            center += (edge - x) / 2
        if front:
            # Hair can cover skin. Never use a hair edge to narrow the neck.
            gap = target - pred
            # Larger discrepancies need both edges to support widening. A
            # translated face or hair across one cheek is not enough.
            consistent = (abs(gap) < 0.19 * pred) | (outward & (gap < 0.32 * pred))
            use &= (~hair | (gap > 0)) & consistent
        use &= np.convolve(use.astype(float), np.ones(11), mode='same') >= 8
        if use.sum() < (12 if short else 16 if front else 32):
            continue
        observations.append(
            Observation(i, front, sides, offset, use, target, pred, hair, samples, center)
        )
    return observations


def contour_error(observations, v, tri, cams, project):
    """Use identical measured scanlines for all identity candidates."""
    values = []
    for row in observations:
        gap = row.residual(v, tri, cams[row.view], project)
        if row.front:
            gap = np.where(row.hair[row.use], np.maximum(gap, 0), gap)
        values.append(float(np.mean(np.minimum(abs(gap), 32)) / SCALE))
    return float(np.mean(values)) if values else 0.0


def fit_neck(d, v, tri, cams, project, protect):
    observations = observations_for(d, v, tri, cams, project)
    meta = {'views': [], 'max_shift_mm': 0.0}
    if not observations:
        return v, meta
    seam = neck_mask(v, tri)
    best = v.copy()

    def errors_for(q, group):
        return np.array(
            [np.mean(abs(row.residual(q, tri, cams[row.view], project))) / SCALE for row in group]
        )

    accepted = []
    for front in (True, False):
        group = [item for item in observations if item.front == front]
        if not group:
            continue
        A, b, centers = [], [], []
        # A quarter-frame or less of extra vertical coverage leaves only
        # the upper neck visible. Use one basis for all views of this axis.
        upper = any(row.offset < 96 for row in group)
        for row in group:
            use = row.use
            scale = cams[row.view][3] * SCALE * len(row.sides)
            delta = (row.target[use] - row.pred[use]) / scale
            robust = np.minimum(1, 0.64 / np.maximum(abs(delta), 1e-6)) ** 0.5
            robust *= np.where(row.hair[use], 0.65, 1.0)
            jac = sum(
                sign * deriv[use, None] * field(p[use], front, upper)
                for sign, p, deriv in row.samples
            )
            A.append(jac * (robust / scale)[:, None])
            b.append(delta * robust)
            centers.append(row.center[use] * (2 / scale) * robust)
        A = np.vstack(A)
        reg = np.eye(A.shape[1])
        bend = np.diff(reg, n=2, axis=0)
        normal = A.T @ A + 1.35 * reg + 2.2 * bend.T @ bend
        coeff = np.linalg.solve(normal, A.T @ np.hstack(b))
        basis = field(v, front, upper)
        motion = basis @ coeff
        limit = 1.02 if upper else 0.54 if front else 1.05
        motion /= (1 + (motion / limit) ** 6) ** (1 / 6)
        if upper and front:
            # Account for unequal left/right gaps but never reverse the
            # direction of a width correction on either side.
            shift = np.linalg.solve(normal + 4 * reg, A.T @ np.hstack(centers))
            bound = np.minimum(0.38, abs(motion) * 0.65)
            motion += np.clip(abs(basis) @ shift, -bound, bound)
        motion = seam * np.clip(motion, -limit, limit)
        before = errors_for(v, group)
        errors = before
        origin = best
        for fraction in (1.0, 0.74, 0.45, 0.2):
            q = origin.copy()
            q[:, 0 if front else 2] += fraction * motion
            q = protect(q)
            candidate = errors_for(q, group)
            if np.all(candidate <= before + 0.08) and candidate.mean() < errors.mean() - 0.05:
                # Depth can change the apparent width in a perspective camera.
                if accepted and np.any(
                    errors_for(q, accepted)
                    > np.array([row['after_px'] for row in meta['views']]) + 0.08
                ):
                    continue
                errors = candidate
                best = q
        accepted.extend(group)
        for row, start, finish in zip(group, before, errors):
            meta['views'].append(
                {
                    'view': row.view,
                    'metric': 'width' if front else 'throat',
                    'samples': int(row.use.sum()),
                    'before_px': float(start),
                    'after_px': float(finish),
                    'partial_hair': bool(row.hair[row.use].any()),
                }
            )
    if any(item.front for item in accepted) and any(not item.front for item in accepted):
        for row, value in zip(meta['views'], errors_for(best, accepted)):
            row['after_px'] = float(value)
    meta['max_shift_mm'] = float(10 * np.linalg.norm(best - v, axis=1).max())
    return best, meta
