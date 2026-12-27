"""Reduce photographed illumination on the final PBR colour layer, before relief.

Operate on relative luminance, with the original hue and the fine reflectance
detail left in place. In a single photo the separation is underdetermined.
"""

import cv2 as cv
import numpy as np

from tools.heads.lid_skin import RIMS
from tools.heads.nostrils import ease


def gray(rgb):
    return cv.cvtColor(rgb, cv.COLOR_RGB2GRAY)


def blur(a, sigma):
    return cv.GaussianBlur(a, (0, 0), sigma)


class Evidence:
    """Accumulate visible skin votes without storing a full UV map per view."""

    def __init__(self, size):
        self.skin = np.zeros((size, size), 'f')
        self.moment = np.zeros_like(self.skin)

    def add(self, r, region, wt, sample, u, t):
        self.skin[r] += wt * cv.remap(region, u * (512 / 384), t * (512 / 384), cv.INTER_LINEAR)
        self.moment[r] += wt * gray(sample) ** 2

    def finish(self, colors, weights):
        divisor = np.maximum(weights, 1e-5)
        self.skin /= divisor
        self.skin *= ease(0.015, 0.23, weights)
        self.moment /= divisor
        self.moment -= gray(colors) ** 2
        np.maximum(self.moment, 0, out=self.moment)
        np.sqrt(self.moment, out=self.moment)

    def correct(self, colors, light_uv):
        # Restrict the shading field to the areas that were classified as skin
        # in the actual set of contributing views. No smoothing across holes.
        size = len(colors)
        n = min(size, 1024)

        def reduce(a):
            return cv.resize(a, (n, n), interpolation=cv.INTER_AREA)

        skin = reduce(self.skin)
        w = ease(0.53, 0.94, skin)
        src = reduce(colors)
        luma = gray(src)
        good = (w > 0.7) & (luma > 15) & (luma < 246)
        if good.sum() < 600:
            return dict(samples=0)
        ref = float(np.median(luma[good]))
        w *= ease(0.35, 0.68, luma / ref) * ease(1.82, 1.43, luma / ref)
        value = np.log(np.maximum(luma, 5) / ref)
        chroma = src / np.maximum(luma, 5)[:, :, None]
        # Robust low pass at pore, shadow and whole-face scales. Suppress
        # leakage from dark hair, cut-outs, lip edges and intense highlights.
        w *= ease(0.55, 0.21, abs(value))
        local = blur(w, 2.4)
        mid = blur(w, 16)
        fine = blur(w * value, 2.4) / np.maximum(local, 0.01)
        broad = blur(w * value, 16) / np.maximum(mid, 0.01)
        tint = blur(w[:, :, None] * chroma, 10) / np.maximum(blur(w, 10), 0.01)[:, :, None]
        same = ease(0.16, 0.035, np.max(abs(tint - chroma), axis=2))
        variation = reduce(self.moment) / np.maximum(luma, 15)
        disagree = ease(0.025, 0.11, variation)
        # Input has already undergone camera-space lighting correction.
        # Apply the bounded residual after all prior, tone and detail layers.
        model = reduce(light_uv) if light_uv is not None else np.zeros_like(w)
        residual = -(fine - broad) * (0.30 + 0.37 * disagree) * ease(0.15, 0.55, mid)
        residual += -0.19 * broad + 0.96 * model
        trust = ease(0.24, 0.79, local) * same * w
        field = blur(trust * np.clip(residual, -0.12, 0.15), 1.2)
        field -= float(np.median(field[good])) * trust
        gain = cv.resize(np.exp(field) - 1, (size, size), interpolation=cv.INTER_LINEAR)
        gain *= ease(0.42, 0.91, self.skin)
        colors *= 1 + gain[:, :, None]
        return dict(
            samples=int(good.sum()),
            changed=int((abs(gain) > 0.005).sum()),
            low=float(gain.min()),
            high=float(gain.max()),
            rgb_median=ref,
            multiview_samples=int((good & (disagree > 0.5)).sum()),
        )


def upper_lids(colors, xyz, v, point, uv):
    """Suppress a displaced fold/lash shadow in the extended upper lid.

    Work on the main UV island in millimetres relative to the *current* rim.
    A thin photographic fold stretches over many texels on a lowered lid.
    Pool in physical space so this stretch cannot dominate the illumination
    estimate. Exclude the lash root, brow, tear duct and lower lid.
    """
    size = len(colors)
    report = {}
    for side, sign in (('Right', -1), ('Left', 1)):
        ids = np.asarray(RIMS[side][-1])
        ring = v[point[ids]]
        x, y, z = ring[3:28].T
        x = sign * x
        span = np.ptp(ring[:, 0])
        if not (1.6 < span < 4.2 and np.all(np.diff(x) > 0.003)):
            continue
        coords = uv[ids] * size
        cx, cy = coords.mean(0)
        width = np.ptp(coords[:, 0])
        if not 0.067 * size < width < 0.12 * size:
            continue
        region = np.s_[
            int(cy - 0.95 * width) : int(cy + 0.16 * width),
            int(cx - 0.72 * width) : int(cx + 0.72 * width),
        ]
        rgb = colors[region]
        u = sign * xyz[0][region]
        above = (xyz[1][region] - np.interp(u, x, y)) / span
        outward = (xyz[2][region] - np.interp(u, x, z)) / span
        along = (u - x[0]) / (x[-1] - x[0])
        # At the outer corner the rim drops much faster than the crease.
        # Continue over the temple, following the slope and depth of the rim.
        temple = ease(0.75, 1.01, along)
        lateral = ease(-0.08, 0.14, along) * ease(1.38, 1.17, along)
        height = above / (1 + 0.62 * temple)
        zone = (
            lateral
            * ease(0.026, 0.078, above)
            * ease(0.286, 0.217, height)
            * ease(-0.025, 0.017, outward + 0.26 * ease(0.98, 1.33, along))
        )
        core = zone > 0.7
        if core.sum() < 100:
            continue
        value = gray(rgb)
        ref = float(np.median(value[core]))
        if not 14 < ref < 240:
            continue
        # Build a compact grid in physical coordinates. Average each cell
        # independently before estimating the underlying vertical gradient.
        row = np.clip(height * 240, 0, 85).astype('f')
        col = np.clip(along * 240 + 24, 0, 359).astype('f')
        index = np.rint(row).astype(int) * 360 + np.rint(col).astype(int)
        donor = (zone * ease(0.5, 0.8, value / ref) * ease(1.55, 1.21, value / ref)).astype('f')

        def pool(a):
            return (
                np.bincount(index.ravel(), weights=a.ravel(), minlength=86 * 360)
                .reshape(86, 360)
                .astype('f')
            )

        total = pool(donor)
        valid = total.clip(0, 1)

        def diffuse(img):
            return cv.GaussianBlur(img, (0, 0), 9, sigmaY=21, borderType=cv.BORDER_CONSTANT)

        target = diffuse(pool(value * donor) / np.maximum(total, 1e-5) * valid) / np.maximum(
            diffuse(valid), 0.001
        )
        target = cv.remap(target, col, row, cv.INTER_LINEAR)
        # Correct only coherent contrast. Retain tiny variations within
        # the skin and fade away from the band before reaching the brows.
        fine = blur(value, max(0.62, width * 0.004))
        contrast = (target - fine) / ref
        detect = core & (contrast > 0.065)
        if detect.sum() < max(8, 0.004 * core.sum()):
            continue
        shift = zone * np.clip(target - fine, -0.14 * ref, 0.32 * ref)
        shift *= ease(0.27, 0.57, value / ref) * ease(1.75, 1.35, value / ref)
        shift *= ease(0.002, 0.035, abs(contrast))
        shift += zone * np.clip(fine - value, -0.023 * ref, 0.023 * ref) * 0.37
        rgb += shift[:, :, None].astype('f')
        report[side] = dict(
            pixels=int((abs(shift) > 1).sum()),
            reference=ref,
            shadow_before=float(np.mean(value[detect])),
            shadow_after=float(np.mean(gray(rgb)[detect])),
        )
    return report


def residual_shadows(colors, skin, disagreement, valid):
    """Lift broad residual shadows on the main TOPOS face island only.

    Use a local robust skin reference and multi-view evidence. The multiplier
    is spatially smooth and achromatic, preserving the original pore pattern.
    """
    s = len(colors) / 4096
    top, left = round(1500 * s), round(1050 * s)
    window = np.s_[top : round(2260 * s), left : round(3046 * s)]
    patch = colors[window]
    y, x = np.indices(patch.shape[:2], dtype='f')
    x = np.abs((x + left + 0.5) / s - 2048)
    y = (y + top + 0.5) / s

    def band(u, a, b, c, d):
        return ease(a, b, u) * ease(d, c, u)

    # Keep a generous exclusion around the eyelid margin, inner nasal
    # returns, septum, lip border and UV cuts.
    under = band(x, 190, 325, 640, 820) * band(y, 1600, 1665, 1760, 1870)
    wing = band(x, 70, 130, 305, 455) * band(y, 1760, 1890, 2070, 2175)
    floor = band(x, 5, 45, 225, 370) * band(y, 2045, 2100, 2140, 2210)
    cavity = np.hypot((x - 171) / 101, (y - 2052) / 72)
    support = np.maximum.reduce([under, wing, floor]) * ease(1.0, 1.48, cavity)
    support *= ease(0.39, 0.86, skin[window]) * valid[window]
    lum = gray(patch)
    if not np.any(support > 0.25):
        return {'pixels': 0}

    def smooth(a, r):
        return blur(a, max(0.6, r * s))

    w = ease(0.45, 0.90, skin[window]) * valid[window] * band(lum, 28, 58, 224, 247)

    def mean(a, weight, r):
        return smooth(weight * a, r) / np.maximum(0.001, smooth(weight, r))

    low = mean(lum, w, 10)
    broad = mean(lum, w, 73)
    # Lit neighbours with similar chromaticity are safer than an average
    # which includes the cast shadow and shaded inner walls.
    donors = (
        w
        * ease(0.86, 1.02, low / np.maximum(broad, 1))
        * ease(1.32, 1.16, low / np.maximum(broad, 1))
    )
    ref = mean(lum, donors, 63)
    chroma = patch / np.maximum(lum, 10)[:, :, None]
    diff = np.maximum.reduce(
        [abs(mean(chroma[:, :, k], w, 12) - mean(chroma[:, :, k], donors, 63)) for k in range(3)]
    )
    trust = ease(0.24, 0.065, diff) * ease(0.025, 0.20, smooth(donors, 63))
    # A weaker lift when only one view sees this part of the skin.
    confidence = ease(0.015, 0.095, mean(disagreement[window], w, 12) / np.maximum(1, low))
    deficit = np.maximum(0, (0.985 * ref - low) / np.maximum(1, low))
    candidate = (
        np.minimum(0.175, deficit * (0.44 + 0.36 * confidence))
        * trust
        * ease(0.38, 0.66, low / np.maximum(ref, 1))
    )
    gain = smooth(candidate, 10) * support
    gain = np.minimum(gain, np.maximum(0, 254 / np.maximum(patch.max(axis=2), 1) - 1))
    patch *= 1 + gain[:, :, None]
    report = dict(pixels=int((gain > 0.005).sum()), max_gain=float(gain.max()))
    for name, zone in [('wings', wing), ('below', floor), ('eyes', under)]:
        use = (zone > 0.5) & (gain > 0.005)
        if use.any():
            report[name] = dict(
                pixels=int(use.sum()),
                before=float(lum[use].mean()),
                after=float(gray(patch)[use].mean()),
                multiview=float(confidence[use].mean()),
            )
    return report
