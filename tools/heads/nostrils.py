"""Remove displaced photographic nostril shadows from the outer nasal lobule.

Input is the canonical TOPOS texture in sRGB code values, after view fusion.
The alar rim separates two nearby but unrelated surfaces in the UV atlas.
Detect only broad dark basins above the rim. Never transfer their colour
onto the inside wall, which already carries its own occlusion.
"""

import cv2 as cv
import numpy as np


def ease(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def repair(colors, xyz, vertices, point, uv, observed_weight=None):
    # Corresponding tip / anterior rim / internal lining vertices on the
    # canonical head. Re-evaluate positions for each fit, independently per side.
    size = len(colors)
    mapping = np.unique(point, return_index=True)[1]
    result = []
    for side, tip, lip, lining in [(1, 4747, 3629, 5609), (-1, 17472, 557, 17116)]:
        record = dict(side=side, pixels=0)
        result.append(record)
        if len(vertices) != 24049 or len(mapping) != len(vertices):
            continue
        a, b, c = vertices[[tip, lip, lining]]
        # Do not assume the same nasal width, height or projection on other jobs.
        if not (a[0] * side > 0 and b[2] > c[2] and a[2] > c[2]):
            continue
        center, rim, inner = uv[mapping[[tip, lip, lining]]] * size
        unit = np.linalg.norm(inner - center)
        if not (0.012 * size < unit < 0.035 * size):
            continue
        left, top = np.floor(center - [2.4 * unit, 1.94 * unit]).astype(int)
        right, bottom = np.ceil(center + [2.4 * unit, 1.6 * unit]).astype(int)
        if left < 0 or right > size or top < 0 or bottom > size:
            continue
        patch = np.s_[top:bottom, left:right]
        rgb = colors[patch]
        x, y, z = (axis[patch] for axis in xyz)
        iy, ix = np.mgrid[top:bottom, left:right].astype('f') + 0.5
        u, v = (ix - center[0]) * side / unit, (iy - center[1]) / unit
        # Both tests must agree. Protect the inner surface even for a very
        # dark, averted nose, as well as the opposite side and alar crease.
        depth = ease(-0.2, 0.21, (z - c[2]) / (a[2] - c[2]))
        exterior = depth * ease(-0.45, 0.45, x * side / abs(a[0]))
        exterior *= ease(0.18, -0.19, (iy - rim[1]) / unit)
        exterior *= ease(1.0, 0.42, ((u + 0.16) / 2.28) ** 2 + ((v + 0.04) / 1.35) ** 2)
        exterior *= ease(1.0, 0.8, abs(y - a[1]) / 1.65)
        if np.count_nonzero(exterior > 0.75) < 10:
            continue

        def blur(t, sigma, unit=unit):
            return cv.GaussianBlur(t, (0, 0), max(0.5, sigma * unit))

        low = blur(rgb, 0.012)
        tone = cv.cvtColor(low, cv.COLOR_RGB2GRAY)
        reference = (depth > 0.9) & (v > -1.35) & (v < -0.68) & (abs(u) < 1.43) & (x * side > 0)
        if reference.sum() < 12:
            continue
        light = float(np.median(tone[reference]))
        if light < 12:
            continue
        # Resolve one shadow at a time. A freckle, a shallow gradient or an
        # entirely clean side must leave no trace of the operation.
        dark = (tone < 0.74 * light) & (exterior > 0.25)
        count, labels, stats, _ = cv.connectedComponentsWithStats(dark.astype('uint8'), 8)
        seeds = np.zeros_like(dark)
        for k in range(1, count):
            if stats[k, cv.CC_STAT_AREA] < 0.042 * unit**2:
                continue
            use = labels == k
            core = use & (exterior > 0.65) & (tone < 0.63 * light) & (abs(u) < 1.18)
            if core.sum() > 0.009 * unit**2:
                seeds |= use
        if not seeds.any():
            continue
        reach = cv.distanceTransform((~seeds).astype('uint8'), cv.DIST_L2, 5) / unit
        weight = exterior * ease(0.86, 0.09, reach)
        # Interpolate low-frequency diffuse colour from lit skin on this side
        # of the same nose, retaining pores and fine chromatic detail in place.
        good = ease(0.74, 0.94, tone / light) * ease(1.36, 1.14, tone / light)
        good *= depth * ease(0.22, 0, (iy - rim[1]) / unit) * (x * side > 0)
        mean = blur(good, 0.54)
        donor = blur(low * good[:, :, None], 0.54) / np.maximum(mean, 0.0001)[:, :, None]
        donor *= 0.985
        d = cv.cvtColor(donor - low, cv.COLOR_RGB2GRAY)
        weight *= ease(-0.12, -0.005, d / light) * ease(0.001, 0.036, mean)
        delta = (donor - low) * weight[:, :, None]
        # Feather the low-frequency correction rather than blurring skin.
        # The second cutoff keeps every texel on the inner return intact.
        delta = blur(delta, 0.007) * ease(0.2, 0.11, (iy - rim[1]) / unit)[:, :, None]
        rgb += delta
        if observed_weight is not None:
            # Front-only captures may have no observation OR learned prior
            # inside the nostril. Estimate attenuation only on the recessed
            # return, while preserving measured inner walls.
            back = 4697 if side > 0 else 17265
            deep = vertices[back]
            mid = uv[mapping[back]] * size
            wx, wy = mid - inner
            along = np.clip(
                ((ix - inner[0]) * wx + (iy - inner[1]) * wy) / max(1.0, wx * wx + wy * wy), 0, 1
            )
            dist = np.hypot(ix - inner[0] - along * wx, iy - inner[1] - along * wy) / unit
            pocket = ease(0.47, 0.035, dist) * ease(0.025, 0.31, (iy - rim[1]) / unit)
            pocket *= ease(0.09, 0.39, (b[2] - z) / max(0.12, b[2] - deep[2]))
            pocket *= ease(0.06, 0.005, observed_weight[patch])
            pocket = blur(pocket, 0.042) * ease(0.075, 0.025, observed_weight[patch])
            rgb *= 1 - pocket[:, :, None] * np.array([0.59, 0.78, 0.76])
            record['return_pixels'] = int((pocket > 0.12).sum())
        record.update(
            pixels=int(np.count_nonzero(weight > 0.01)),
            core=int(seeds.sum()),
            reference=round(light, 2),
            before=round(float(tone[seeds].mean()), 2),
            after=round(
                float((tone + cv.cvtColor(delta.astype('f'), cv.COLOR_RGB2GRAY))[seeds].mean()), 2
            ),
        )
    return result


def alar_color(colors, vertices, point, uv):
    """Reject displaced shadows on the wing and preserve the recessed lining.

    Coordinates are in the immutable TOPOS UV layout, in 4K units. Both sides
    are sampled independently. No shape, skin colour or lighting is transferred
    between subjects or from the other nostril.
    """
    if len(vertices) != 24049 or len(colors) < 1024:
        return []
    mapping = np.unique(point, return_index=True)[1]
    if len(mapping) != len(vertices):
        return []
    scale = len(colors) / 4096
    report = []
    for side, rim, lining in [(-1, 557, 17116), (1, 3628, 11086)]:
        u, v = uv[mapping[lining]]
        if side > 0:
            u = 1 - u
        if abs(4096 * u - 1881) > 3 or abs(4096 * v - 2043) > 3:
            continue
        if vertices[rim, 2] < vertices[lining, 2] or vertices[rim, 0] * side < 0:
            continue
        start, stop, left = [round(a * scale) for a in (1830, 2180, 1600)]
        a = colors[start:stop] if side < 0 else colors[start:stop, ::-1]
        patch = a[:, left : len(colors) // 2]
        y, x = np.indices(patch.shape[:2], dtype='f')
        x, y = (x + left + 0.5) / scale, (y + start + 0.5) / scale

        def blur(values, radius):
            return cv.GaussianBlur(values, (0, 0), radius * scale)

        lum = cv.cvtColor(patch, cv.COLOR_RGB2GRAY)
        ref = np.median(lum[(x > 1760) & (x < 1900) & (y > 1890) & (y < 1930)])
        if ref < 15:
            continue
        exterior = ease(1690, 1760, x) * ease(1930, 1878, x)
        exterior *= ease(1880, 1942, y) * ease(2090, 1998, y)
        # Match only broad shadowed patches. Preserve the alar crease, pores
        # and freckles. The projected colour prior can contain the same shadow.
        low = blur(patch, 6)
        good = ease(0.75, 0.97, lum / ref) * ease(1.48, 1.19, lum / ref)
        density = blur(good, 39)
        donor = blur(patch * good[:, :, None], 39) / np.maximum(0.01, density)[:, :, None]
        diff = 0.985 * donor - low
        # Feather in UV space. A hard threshold on the original intensity
        # traces the edge of a projected shadow as a thin line after upscaling.
        contrast = cv.cvtColor(diff, cv.COLOR_RGB2GRAY) / ref
        confidence = blur(ease(-0.02, 0.10, blur(contrast, 7)), 9)
        weight = exterior * confidence * ease(0.05, 0.17, density)
        # A soft cutoff on the return keeps the illumination correction off
        # the inside of the nose even at grazing angles.
        dx, dy = x - 1874, y - 2047
        r = np.hypot((dx * 0.87 - dy * 0.5) / 54, (dy * 0.87 + dx * 0.5) / 23)
        weight *= ease(0.83, 1.43, r)
        # Suppress the discontinuity where a grazing camera runs out of
        # visible samples. Keep fine texture away from that transition.
        high = patch - low
        fade = ease(0.014, 0.07, blur(abs(cv.cvtColor(high, cv.COLOR_RGB2GRAY)), 4) / ref)
        high *= 0.32 + 0.56 * fade[:, :, None]
        patch += weight[:, :, None] * (diff - high)
        transition = ease(0.03, 0.23, weight) * ease(0.90, 0.42, weight)
        patch += transition[:, :, None] * (blur(patch, 4.5) - patch)
        # Limit the diffuse fill in the cavity to nearby, shaded skin. Leave
        # already-dark observations intact and fade across the internal wall.
        inner = ease(1.47, 0.32, r)
        limit = ref * np.array([0.63, 0.35, 0.30])
        patch += np.minimum(0, limit - patch) * inner[:, :, None]
        report.append(dict(side=side, wingPixels=int(np.sum(weight > 0.2))))
    return report
