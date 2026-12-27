"""Project observed neck skin into the UV atlas using the fitted cameras."""

import json

import cv2 as cv
import numpy as np

from studio import geometry as geo
from tools.heads.solve import project
from tools.phase3.fit import PIVOT, rot


def sample(d, i, correct):
    file = d / f'neck{i}.json'
    if not file.is_file():
        return
    offset = json.loads(file.read_text())
    labels = cv.imread(str(d / f'neckmask{i}.png'), cv.IMREAD_GRAYSCALE)
    valid = (labels == 14).astype('uint8')
    # Erode hair, straps, clothing, face and the photograph boundary before filtering.
    valid[[0, -1], :] = valid[:, [0, -1]] = 0
    fade = np.clip((cv.distanceTransform(valid, cv.DIST_L2, 5) - 5) / 17, 0, 1)
    if (fade > 0.7).sum() < 500:
        return
    img = cv.cvtColor(cv.imread(str(d / f'neck{i}.png')), cv.COLOR_BGR2RGB).astype('f')
    size = len(img)
    if correct:
        # Estimate broad lighting on skin only. Preserve the observed muscle and collar lines.
        w = cv.resize(fade, (size, size))

        def smooth(a):
            return cv.GaussianBlur(a, (0, 0), size * 0.045)

        broad = smooth(img * w[:, :, None]) / np.maximum(smooth(w)[:, :, None], 0.001)
        detail = np.clip(img - broad, -32, 32)
        img = broad + detail * 1.14
    return img, fade, offset


def project_neck(d, v, n, tri, cams, mask, xyz, colors, cleanup, view_weights=None, coverage=None):
    x, y, z = xyz
    ids = np.where(mask & (y < -4.7) & (y > -16.9) & (abs(x) < 9.0) & (z > -5.2))
    if not ids[0].size:
        return {}
    points = np.column_stack([a[ids] for a in xyz])
    X, Y, Z = points.T
    weights = np.zeros(len(points), 'f')
    sums = np.zeros((len(points), 3), 'f')
    contributions = {}
    for i, c in enumerate(cams):
        if abs(c[0]) > 104 or abs(c[1]) > 24 or abs(c[2]) > 22:
            continue
        data = sample(d, i, cleanup)
        if data is None:
            continue
        img, valid, offset = data
        R = rot(c)[2].astype('f')
        pos = np.c_[(project(v, c) - [0, offset]) * 3, (v - PIVOT) @ R]
        depth, normal = geo.raster(pos, tri, 1152, n @ R)
        strength = min(1.6, len(img) / 384) ** 1.35
        if view_weights is not None:
            strength *= view_weights[i]
        count = 0
        # Remap only the visible UV samples. OpenCV limits either dimension to 32766.
        for start in range(0, len(points), 30000):
            sl = slice(start, start + 30000)
            p = points[sl]
            uv = (project(p, c) - [0, offset]).astype('f')[:, None, :]
            vis = cv.remap(depth, uv * 3, None, cv.INTER_NEAREST, borderValue=-999).ravel()
            angle = cv.remap(normal, uv * 3, None, cv.INTER_NEAREST).ravel()
            w = np.clip(1 - abs((p - PIVOT) @ R - vis) / 0.18, 0, 1)
            w *= np.clip((angle - 0.18) / 0.82, 0, 1) ** 4 * strength
            w *= cv.remap(valid, uv * (512 / 384), None, cv.INTER_LINEAR).ravel()
            rgb = cv.remap(img, uv * (len(img) / 384), None, cv.INTER_CUBIC)[:, 0]
            sums[sl] += w[:, None] * rgb
            weights[sl] += w
            count += int(np.count_nonzero(w > 0.02))
        contributions[str(i)] = count
    if not contributions:
        return {}
    rgb = sums / np.maximum(weights[:, None], 1e-6)
    fade = np.clip((-Y - 4.7) / 2.6, 0, 1) * np.clip((Y + 16.9) / 3.2, 0, 1)
    fade *= np.clip((9 - abs(X)) / 3.2, 0, 1) * np.clip((Z + 5.2) / 4.3, 0, 1)
    confidence = fade * np.clip(weights / 0.55, 0, 1)
    if cleanup:
        # Retain underlying fine skin detail, bound the effect of shadows and colour shifts.
        base = colors[ids]
        change = np.clip(rgb - base, -44, 44)
        colors[ids] = base + (confidence * 0.81)[:, None] * change
    else:
        take = confidence > 0.05
        colors[tuple(a[take] for a in ids)] = rgb[take]
        if coverage is not None:
            coverage[tuple(a[take] for a in ids)] = True
    return contributions


def remove_shadows(colors, xyz, mask):
    """Remove baked chin and hair shadows from neck albedo, keeping pore contrast."""
    x, y, z = xyz
    region = mask & (y < 1.6) & (y > -13) & (abs(x) < 7.8)
    ref = region & (y < -8) & (y > -11.5) & (abs(x) < 4.8)
    if ref.sum() < 120:
        return dict(pixels=0)
    # Estimate the lit skin tone on the same neck. Never derive it from a
    # fixed complexion, the background or the dark patch immediately below the jaw.
    luma = cv.cvtColor(colors, cv.COLOR_RGB2GRAY)
    target = float(np.percentile(luma[ref], 57))
    if target < 8:
        return dict(pixels=0)
    rows, cols = np.where(region)
    u = abs(x[rows, cols])
    h = y[rows, cols]
    f = z[rows, cols]

    def ramp(v):
        t = np.clip(v, 0, 1)
        return t * t * (3 - 2 * t)

    # Protect the chin, lower face, ear lobes, clavicles and shoulder boundary.
    limit = -2.6 + 3.9 * ramp((5.5 - f) / 5.5)
    blend = ramp((limit - h) / 1.9) * ramp((h + 12.8) / 4.3) * ramp((7.65 - u) / 1.6)
    blend *= ramp((f + 8.8) / 4)
    blur = lambda a: cv.GaussianBlur(a, (0, 0), max(1.0, len(colors) / 880))
    # Normalize at seams and exclude the UV gutter. A short blur removes
    # shadows at the scale of the neck crease while retaining freckles.
    valid = mask.astype('f')
    low = blur(luma * valid)[rows, cols] / np.maximum(0.001, blur(valid)[rows, cols])
    deficit = np.maximum(0, target * 0.987 - low)
    amount = 0.95 * blend * np.minimum(deficit, target * 0.44)
    active = amount > 1
    rgb = colors[rows, cols]
    # Lift luminance without amplifying the red cast of a dark projection.
    colors[rows, cols] = np.minimum(
        255, rgb + amount[:, None] * np.array([1.06, 1, 0.95], dtype='f')
    )
    return dict(
        pixels=int(active.sum()),
        target=target,
        maxLift=float(amount.max()),
        before=float(luma[rows, cols][active].mean()) if active.any() else None,
        after=float((luma[rows, cols] + amount)[active].mean()) if active.any() else None,
    )
