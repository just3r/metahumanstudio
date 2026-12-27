"""Fit the alar rim to dark apertures detected using the calibrated photo views."""

import cv2 as cv
import numpy as np
from PIL import Image

from studio import geometry as geo
from tools.heads.nostrils import ease
from tools.heads.solve import areas, project
from tools.phase3.fit import OFFSET


def measure(image, center, scale):
    """Measure a compact, horizontal dark trough relative to neighbouring skin."""
    rows, cols = image.shape
    if scale < 6 or rows != cols:
        return None
    yy, xx = np.mgrid[-54:44, -54:55].astype('f') / 48
    u, v = center
    tx = (u + scale * xx - 0.5).astype('f')
    ty = (v + scale * yy - 0.5).astype('f')
    if min(tx.min(), ty.min()) < 0 or tx.max() >= cols - 1 or ty.max() >= rows - 1:
        return None
    patch = cv.remap(image, tx, ty, cv.INTER_CUBIC)
    patch = cv.GaussianBlur(patch, (0, 0), 2)
    ref = np.percentile(patch[(yy < -0.43) & (abs(xx) < 0.67)], 64)
    if ref < 15:
        return None
    shade = 1 - patch / ref
    region = ((xx / 0.82) ** 2 + ((yy + 0.19) / 0.54) ** 2) < 1
    score = shade * np.exp(-0.5 * ((xx / 0.59) ** 2 + ((yy + 0.18) / 0.5) ** 2))
    peak = np.argmax(score * region)
    if shade.flat[peak] < 0.42:
        return None
    near = region & (((xx - xx.flat[peak]) / 0.7) ** 2 + ((yy - yy.flat[peak]) / 0.34) ** 2 < 1)
    w = np.maximum(0, shade - 0.32) * near
    if w.sum() < 12:
        return None
    w /= w.sum()
    dx, dy = (w * xx).sum(), (w * yy).sum()
    sx, sy = np.sqrt((w * (xx - dx) ** 2).sum()), np.sqrt((w * (yy - dy) ** 2).sum())
    if not (0.057 < sx < 0.38 and 0.034 < sy < 0.19 and sx > 1.17 * sy):
        return None
    return np.array([dx, dy]), float(sy)


def field():
    # Defined on the common topology in cm. Values follow the same tissue on
    # every subject. Keep the septum, philtrum, nose tip and cheek crease fixed.
    x, y, z = (geo.template()[0] - OFFSET).T
    r = abs(x)
    envelope = np.exp(-0.5 * ((y - 2.67) / 0.79) ** 2)
    envelope *= ease(0.25, 0.87, r) * ease(9.58, 10.04, z)
    wing = envelope * np.exp(-0.5 * (((r - 1.1) / 0.54) ** 2 + ((z - 10.14) / 0.55) ** 2))
    bridge = envelope * np.exp(-0.5 * (((r - 0.82) / 0.62) ** 2 + ((z - 9.83) / 0.61) ** 2))
    arch = wing * (1 + 0.42 * ease(0.83, 1.12, r))
    return np.column_stack([np.sign(x) * wing, arch, bridge])


def refine(d, v, cams, tri, reference):
    basis = field()
    rows, targets, hits, pixel_sizes = [], [], [], []
    for i, c in enumerate(cams):
        if abs(c[1]) > 25 or abs(c[2]) > 25 or abs(c[0]) > 98:
            continue
        with Image.open(d / f'image{i}.png') as src:
            image = np.array(src.convert('L'), dtype='f')
        for side, rim, lateral in [(-1, 557, 17272), (1, 3628, 11237)]:
            if side * c[0] > 17:
                continue
            origin = 0.64 * v[rim] + 0.36 * v[lateral]
            center = project(origin[None], c)[0]
            m = measure(image, center * len(image) / 384, c[3] * len(image) / 384)
            if m is None:
                continue
            offset, spread = m
            # The shadow centroid lies just below the rim. From the side, the
            # rim landmark is behind its apparent apex on the silhouette.
            profile = abs(np.sin(np.deg2rad(c[0])))
            offset[1] -= spread * (1.07 - 0.21 * profile)
            offset[0] -= np.sign(c[0]) * profile**2 * 0.117
            delta = np.diag(0.64 * basis[rim] + 0.36 * basis[lateral])
            jac = (project(origin + 0.01 * delta, c) - center).T * (100 / c[3])
            rows.append(jac)
            targets.append(offset)
            hits.append([i, side])
            pixel_sizes.append(10 * 384 / (c[3] * len(image)))
    log = dict(hits=hits, scale=0.0)
    if len(hits) < 2:
        return v, log
    # Robust joint fit. A hidden side shares the adjustment, never a texture
    # copy. No depth estimate from a single near-frontal camera.
    A, b = np.vstack(rows), np.hstack(targets)
    x = np.zeros(3)
    for _ in range(5):
        w = 1 / np.hypot(1, (A @ x - b) / 0.095)
        x = np.linalg.solve((A.T * w) @ A + np.diag([0.48, 0.24, 0.10]), (A.T * w) @ b)
        x = np.clip(x, [-0.08, -0.14, -0.17], [0.105, 0.37, 0.245])
        if max(abs(cams[i][0]) for i, side in hits) < 24:
            x[2] = 0
    if np.linalg.norm(x) < 0.048:
        return v, log
    before, base = areas(v, tri), areas(reference, tri)
    from tools.heads.precision import ratios, stress_tests

    stress = list(stress_tests(d, v, tri))

    def error(dx):
        return float(np.mean(np.linalg.norm((A @ dx - b).reshape(-1, 2), axis=1)))

    log['beforeMm'] = 10 * error(np.zeros(3))
    # The centre of a blurred opening is uncertain. Avoid chasing a
    # subpixel change in only one direction on subsequent fits.
    minimum_gain = max(0.20, float(np.median(pixel_sizes)) * 0.4, 0.20 * log['beforeMm'])
    for scale in [1.0, 0.8, 0.6, 0.4, 0.2]:
        if error(scale * x) * 10 > log['beforeMm'] - minimum_gain:
            break
        q = v + basis * x * scale
        new = areas(q, tri)
        if ratios(before, new).min() < 0.56 or ratios(base, new).min() <= 0.36:
            continue
        if any(ratios(a, areas(q + m, tri)).min() < 0.43 for m, a in stress):
            continue
        log.update(
            scale=scale, afterMm=10 * error(x * scale), adjustmentMm=(10 * scale * x).tolist()
        )
        return q, log
    return v, log
