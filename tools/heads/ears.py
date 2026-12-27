"""Adapt the paired auricles from segmented, visible ear contours in calibrated photos."""

import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.optimize import least_squares

# Helix, lobule and tragus on TOPOS in the original unsplit vertex order.
RIM = {
    -1: [13948, 1150, 1078, 14463, 15422, 1237, 19060, 18973, 13890, 14364, 18956],
    1: [7970, 4117, 4149, 8482, 9434, 4308, 22073, 8080, 8030, 8385, 21969],
}


def components(mask):
    labels, _ = ndimage.label(np.isin(mask, [7, 8]))
    for k, (y, x) in enumerate(ndimage.find_objects(labels), 1):
        a, b = (x.stop - x.start), (y.stop - y.start)
        if a < 12 or b < 24 or not 0.22 < a / b < 1.10:
            continue
        if not (x.start and y.start and x.stop < mask.shape[1] and y.stop < mask.shape[0]):
            continue
        if (labels[y, x] == k).mean() < 0.38:
            continue
        yield np.array([x.start, y.start, x.stop, y.stop]) * 384 / len(mask)


def bounds(uv):
    return np.r_[uv.min(0), uv.max(0)]


def reshape(points, params):
    # The two ears share depth and scale. The frontal views control protrusion independently.
    x, y, z = points.T
    z0, sz, y0, sy, left, right = params
    return np.c_[
        x + np.where(x < 0, left, right),
        y + y0 + sy * (y - 4.65),
        z + z0 + sz * (z + 2.0),
    ]


def center(b):
    return (b[:2] + b[2:]) * 0.5


def adjust(d, v, cams, project, protect=None):
    samples = []
    for i, cam in enumerate(cams):
        angle = cam[0]
        if 16 < abs(angle) < 62:
            continue
        with Image.open(d / f'mask{i}.png') as im:
            boxes = list(components(np.asarray(im)))
        for sign, ids in RIM.items():
            side = abs(angle) >= 62
            if (side and sign * angle > 0) or not boxes:
                continue
            rim = v[ids]
            start = bounds(project(rim, cam))
            box = min(boxes, key=lambda b: np.linalg.norm(center(start) - center(b)))
            h = start[3] - start[1]
            if not (0.63 * h < box[3] - box[1] < 1.28 * h):
                continue
            if np.linalg.norm(center(start) - center(box)) > h * 0.41:
                continue
            # The parser excludes some of the lobule and the rim at the hairline.
            goal = box + h * np.array([-0.015, -0.024, 0.015, 0.023])
            axes = [0, 1, 2, 3] if side else [0 if sign < 0 else 2, 1, 3]
            samples.append((i, ids, axes, goal, side))

    if not samples:
        return v, dict(views=[])

    def errors(vertices):
        return np.hstack(
            [
                (bounds(project(vertices[ids], cams[i])) - goal)[axes]
                for i, ids, axes, goal, side in samples
            ]
        )

    def objective(p):
        return np.r_[errors(reshape(v, p)), p / [0.62, 0.145, 0.34, 0.075, 0.27, 0.27] * 2.0]

    limit = np.array([1.62, 0.30, 0.70, 0.19, 0.47, 0.47])
    if not any(row[-1] for row in samples):
        limit[:2] = 1e-6
    init = np.zeros(6)
    p = least_squares(objective, init, bounds=(-limit, limit), loss='soft_l1', f_scale=4).x

    if not any(row[-1] for row in samples):
        p[:2] = 0.0

    def smooth(w):
        t = np.clip(w, 0, 1)
        return t * t * (3 - 2 * t)

    x, y, z = v.T
    # Keep the tragus attached. Fade into the temple, rear skull and neck, away from the face.
    w = smooth((abs(x) - 4.4) / 2.75) * smooth((8.8 - abs(y - 4.7)) / 5.2)
    w *= smooth((z + 9.05) / 4.6) * smooth((2.85 - z) / 3.98)
    move = reshape(v, p) - v
    move[:, 2] = np.clip(move[:, 2], -2.35, 2.35)
    result = v + move * w[:, None]
    if protect is not None:
        result = protect(result)
    if abs(errors(result)).mean() >= abs(errors(v)).mean():
        result = v
    return result, dict(
        views=sorted(set(r[0] for r in samples)),
        profiles=sorted(set(r[0] for r in samples if r[-1])),
        parameters=p.tolist(),
        before_px=float(abs(errors(v)).mean()),
        target_px=float(abs(errors(result)).mean()),
    )
