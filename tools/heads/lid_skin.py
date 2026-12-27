"""Reconstruct the unfolding lid from adjacent skin in the fitted UV atlas."""

import json
from pathlib import Path
import cv2 as cv
import numpy as np
from tools.heads.nostrils import ease

RIMS = json.loads(Path(__file__).with_name('rims.json').read_text())


def repair(colors, xyz, vertices, point, uv):
    size = len(colors)
    report = {}
    if len(vertices) != 24049 or len(point) != 24408:
        return report
    for side, rings in RIMS.items():
        margin = np.array(rings[2])
        landmarks = vertices[point[margin]]
        span = np.linalg.norm(landmarks[0] - landmarks[30])
        if not 1.6 < span < 4.8:
            continue
        coords = uv[margin] * size
        # The skin and the tiny islands inside the socket share the same 3D
        # position. Work exclusively from the skin side of the UV split.
        x0, y0 = coords.mean(0)
        width = np.ptp(coords[:, 0])
        if not 0.067 * size < width < 0.12 * size:
            continue
        left, top = np.floor([x0 - 0.82 * width, y0 - 0.77 * width]).astype(int)
        right, bottom = np.ceil([x0 + 0.82 * width, y0 + 0.64 * width]).astype(int)
        patch = np.s_[top:bottom, left:right]
        rgb = colors[patch]
        y, x = np.mgrid[top:bottom, left:right].astype('f') + 0.5
        u = (x - x0) / width

        def arc(points):
            order = np.argsort(points[:, 0])
            return np.interp(x[0], points[order, 0], points[order, 1])[None, :]

        above = (arc(coords[:31]) - y) / width
        below = (y - arc(coords[[0, *range(59, 29, -1)]])) / width
        horiz = ease(0.66, 0.41, abs(u))
        # Smooth measurement in the underlying face rather than the photo.
        z = xyz[2][patch]
        exposed = ease(-0.64, -0.23, (z - np.median(landmarks[:, 2])) / span)
        donor = (below > 0.3) & (below < 0.47) & (abs(u) < 0.46) & (exposed > 0.85)
        if donor.sum() < 40:
            continue
        cheek = np.median(rgb[donor], axis=0)
        if min(cheek) < 8:
            continue

        def blur(t, sigma):
            return cv.GaussianBlur(t, (0, 0), max(0.55, sigma * width))

        tone = cv.cvtColor(rgb, cv.COLOR_RGB2GRAY)
        ref = float(np.median(tone[donor]))
        upper = ease(-0.01, 0.058, above) * ease(0.59, 0.43, above)
        lower = ease(-0.008, 0.054, below) * ease(0.33, 0.145, below)
        weight = (upper + lower) * horiz * exposed
        check = (upper > 0.7) & (weight > 0.7)
        if check.sum() < 20 or (tone[check] < 0.73 * ref).mean() < 0.035:
            report[side] = dict(pixels=0)
            continue
        # Exclude projected iris, sclera and shadow from the low-frequency
        # substrate. Retain the gradient from the tear duct to the temple.
        reference = ease(0.7, 0.91, tone / ref) * ease(1.34, 1.08, tone / ref) * exposed
        reference *= 1 - ease(0.04, 0.3, weight)
        local = blur(rgb * reference[:, :, None], 0.14)
        total = blur(reference, 0.14)
        skin = (local + 0.072 * cheek) / (total + 0.072)[:, :, None]
        # The upper tarsus is slightly warmer and darker than the cheek.
        skin *= 1 - (0.056 * upper + 0.018 * lower)[:, :, None]
        skin *= np.array([1.019, 0.992, 0.985])
        low = blur(rgb, 0.012)
        detail = np.clip(rgb - low, -5, 5)
        contrast = ease(0.85, 0.55, tone / ref) + ease(1.13, 1.35, tone / ref)
        alpha = weight * (0.855 + 0.142 * contrast)
        rgb += (skin + detail - rgb) * alpha[:, :, None]
        # Narrow root of the upper lash line follows the actual margin,
        # independent of the displaced lash and iris in the photograph.
        edge = np.exp(-(((above - 0.036) / 0.021) ** 2)) * ease(0.51, 0.32, abs(u)) * exposed
        rgb *= 1 - edge[:, :, None] * np.array([0.18, 0.225, 0.235])
        after = cv.cvtColor(rgb, cv.COLOR_RGB2GRAY)
        report[side] = dict(
            pixels=int((alpha > 0.1).sum()),
            reference=round(ref, 2),
            before=round(float(np.percentile(tone[check], 10)), 2),
            after=round(float(np.percentile(after[check], 10)), 2),
        )
    return report
