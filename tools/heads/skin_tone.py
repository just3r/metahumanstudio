"""Estimate a bounded low-frequency albedo correction from the calibrated front camera."""

import cv2 as cv
import numpy as np
from studio import geometry
from tools.phase3.fit import PIVOT, rot
from tools.heads.solve import project
from tools.heads.jaw import smooth


def blur(a, s):
    return cv.GaussianBlur(a, (0, 0), s)


def residual(target, current, weight, scale, limit):
    """Treat luminance and chromaticity separately, with weak influence from outliers."""
    diff = target - current
    luminance = cv.cvtColor(diff, cv.COLOR_RGB2GRAY)
    chroma = diff - luminance[:, :, None]
    valid = weight * smooth((68 - abs(luminance)) / 34) * smooth((47 - abs(chroma).max(2)) / 26)
    valid = valid.astype('f')
    total = blur(valid, scale)
    raw = np.clip(luminance, -limit, limit)[:, :, None] * 0.78 + np.clip(chroma, -13, 13) * 0.94
    shift = blur(raw * valid[:, :, None], scale) / np.maximum(total[:, :, None], 0.035)
    return shift, smooth(total / 0.36)


def fold_contrast(photo, predicted, weight):
    """Keep local pinna relief across oblique folds without copying hair or hard shadows."""
    delta = cv.cvtColor(photo - predicted, cv.COLOR_RGB2GRAY)
    weight = (weight * smooth((62 - abs(delta)) / 28)).astype('f')
    num = delta * weight
    fine = blur(weight, 1.15)
    coarse = blur(weight, 5.2)
    band = blur(num, 1.15) / np.maximum(fine, 1e-5)
    band -= blur(num, 5.2) / np.maximum(coarse, 1e-5)
    trust = smooth(fine / 0.42) * smooth(coarse / 0.24)
    return trust * np.clip(band, -14, 14)


def match(colors, xyz, mask, v, tri, nz, c, photo, labels, guide=None, ear=None):
    if abs(c[0]) > 23 or abs(c[2]) > 22 or (labels == 1).sum() < 8000:
        return None
    # Estimate on a quarter resolution UV grid to preserve high-frequency skin detail.
    N = len(colors) // 4

    def small(img):
        return cv.resize(img, (N, N), interpolation=cv.INTER_AREA)

    current = small(colors)
    pos = np.stack([small(axis) for axis in xyz], -1)
    valid = small(mask.astype('f')) > 0.99
    R = rot(c).astype('f')
    proj = np.c_[project(v, c) * 3, (v - PIVOT) @ R[2]]
    depth = geometry.raster(proj, tri, 1152)[0]
    q = (pos - PIVOT.astype('f')) @ R[2]
    screen = project(pos.reshape(-1, 3), c).reshape(N, N, 2).astype('f')

    def sample(img, mode=cv.INTER_LINEAR):
        return cv.remap(img, screen * (len(img) / 384), None, mode)

    support = smooth((0.27 - abs(q - sample(depth, cv.INTER_NEAREST))) / 0.20) * valid
    facing = small(nz)
    visible = support * smooth((facing - 0.12) / 0.51)

    def region(ids, radius):
        use = np.isin(labels, ids).astype('uint8')
        return sample(smooth((cv.distanceTransform(use, cv.DIST_L2, 5) - 1) / radius))

    # A parser classifies the shadow just under hair as skin. Exclude it using
    # distance to the hair/background classes, scaled by the face size.
    inside = np.isin(labels, [1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13, 14]).astype('uint8')
    distance = cv.distanceTransform(inside, cv.DIST_L2, 5)
    span = np.sqrt(float((labels == 1).sum()))
    clear = sample(smooth((distance / span - 0.032) / 0.088))
    skin = region([1, 10], 6) * visible * clear
    lips = region([12, 13], 3) * visible
    neck = region([14], 8) * visible
    photo = cv.resize(photo, (512, 512), interpolation=cv.INTER_AREA).astype('f')
    target = sample(blur(photo, 1.3))
    sites = skin > 0.65
    if sites.sum() < 800:
        return None
    ref = np.median(target[sites], axis=0)
    if np.min(ref) < 8 or np.max(ref) > 248:
        return None
    # The optional pre-registered guide may only adjust colour modestly,
    # within the original photo's skin mask. Keep the source as the anchor.
    if guide is not None:
        aux = sample(
            blur(cv.resize(guide, (512, 512), interpolation=cv.INTER_AREA).astype('f'), 3.1)
        )
        err = aux - target
        gate = smooth((38 - abs(err).max(2)) / 19)
        target += 0.63 * gate[:, :, None] * np.clip(err, -12, 12)
    # Approximate the broad camera-facing studio light. Do not copy isolated
    # shadow edges into the albedo or raise the blacks of the eye cavities.
    predicted = current * (1 - 0.055 * (1 - np.clip(facing, 0, 1)))[:, :, None]
    field, conf = residual(target, predicted, skin, 6.6, 18)
    overall = np.median(field[sites], axis=0).clip(-8, 8)
    x, y, z = pos.transpose(2, 0, 1)
    # Continue the observed forehead colour into unobserved parts of the scalp.
    brow = sites & (y > 9) & (abs(x) < 5.4)
    scalp = np.median(field[brow], axis=0).clip(-12, 12) if brow.sum() > 120 else overall
    fallback = overall + (scalp - overall) * smooth((y - 7.5) / 4.3)[:, :, None]
    # Never carry a silhouette or a strip of shadow onto the scalp.
    conf *= blur(clear, 3)
    change = fallback + (field - fallback) * conf[:, :, None]
    for area, sigma, limit in [(lips, 3.8, 14), (neck, 10, 14)]:
        correction, trust = residual(target, predicted, area, sigma, limit)
        change += (correction - change) * trust[:, :, None]
    ear_samples = 0
    if ear is not None:
        # Keep helix and concha colour separate from the cheeks and hair.
        auricle = small(ear)
        ears = region([7, 8], 4) * support * auricle * smooth((facing - 0.03) / 0.32)
        ear_samples = int((ears > 0.24).sum())
        if ear_samples > 75:
            correction, trust = residual(target, predicted * 0.932, ears, 6, 24)
            # At the helix, the front and profile views can see different
            # sides of a fold. Restore the visible frontal contrast only,
            # leaving the profile's broad colour and the occluded side intact.
            fold = fold_contrast(sample(blur(photo, 0.72)), predicted * 0.932, ears)
            # Diffuse across the fold where the two photo angles meet.
            for sign in (-1, 1):
                local = (ears > 0.24) & (x * sign > 0)
                if local.sum() < 35:
                    continue
                center = np.median(correction[local], axis=0)
                tone = center + (correction - center) * trust[:, :, None] * 0.60
                tone += 0.86 * fold[:, :, None]
                change += (tone - change) * (auricle * (x * sign > 0))[:, :, None]
    amount = np.clip((current.mean(2) - 12) / 35, 0, 1) * valid
    change = change.clip(-19, 19) * amount[:, :, None]
    before = np.median(abs(predicted[sites] - target[sites]), axis=0)
    after = np.median(abs(predicted[sites] + change[sites] - target[sites]), axis=0)
    if not np.isfinite(change).all() or after.mean() > before.mean() + 0.12:
        return None
    for ch in range(3):
        colors[:, :, ch] += cv.resize(
            change[:, :, ch], (len(colors), len(colors)), interpolation=cv.INTER_LINEAR
        )
    return dict(
        samples=int(sites.sum()),
        ear_samples=ear_samples,
        guide=guide is not None,
        skin_rgb=ref.tolist(),
        median_shift=overall.tolist(),
        scalp_shift=scalp.tolist(),
        before=before.tolist(),
        after=after.tolist(),
    )


def ducts(colors, xyz, mask, v, point, photo, labels):
    """Colour the inner lid from the adjacent skin and each photo's lip pigment."""
    from tools.heads.lid_skin import RIMS

    src = cv.resize(photo, (512, 512), interpolation=cv.INTER_AREA).astype('f')
    if (labels == 1).sum() < 8000:
        return 0
    dermis = np.median(src[labels == 1], axis=0)
    lips = np.isin(labels, [12, 13])
    mucosa = np.median(src[lips], axis=0) if lips.sum() > 100 else dermis
    if dermis.min() < 8:
        return 0
    mucosa = dermis + np.clip(mucosa - dermis, -0.39 * dermis, 0.12 * dermis)
    size = len(colors)
    count = 0
    for side, sign in [('Right', -1), ('Left', 1)]:
        ring = v[point[np.array(RIMS[side][2])]]
        start = ring[0]
        width = np.linalg.norm(ring[30] - start)
        if not 1.6 < width < 4.8:
            continue
        region = (
            np.s_[int(size * 0.06) : int(size * 0.15), : int(0.05 * size)]
            if sign < 0
            else np.s_[int(size * 0.06) : int(size * 0.15), int(0.95 * size) :]
        )
        x, y, z = [(p[region] - start[k]) / width for k, p in enumerate(xyz)]
        u = x * sign
        amount = mask[region] * smooth((u + 0.05) / 0.085) * smooth((0.34 - u) / 0.15)
        amount *= smooth((0.24 - abs(y)) / 0.12) * smooth((z + 0.36) / 0.12)
        # Gentle gradients into the moist inner wall, without an iris projection.
        tone = (0.47 * dermis + 0.53 * mucosa) * np.array([1.13, 1.08, 1.07])
        base = colors[region]
        variation = np.clip(base - blur(base, 3), -5, 5)
        base += (tone + variation - base) * amount[:, :, None] * 0.91
        count += int((amount > 0.3).sum())
    return count
