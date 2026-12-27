"""Preserve local contrast from the most detailed view, independently of colour fusion."""

import cv2 as cv
import numpy as np


def blur(a, sigma):
    return cv.GaussianBlur(a, (0, 0), sigma)


def gray(rgb):
    return cv.cvtColor(rgb, cv.COLOR_RGB2GRAY).astype('f')


def confidence(labels):
    # White of eye, lash, cavity, hair, background and mouth interiors are excluded.
    interior = np.isin(labels, [1, 2, 3, 10, 12, 13]).astype('uint8')
    return blur(np.clip((cv.distanceTransform(interior, cv.DIST_L2, 5) - 1) / 5, 0, 1), 1.1)


def registered(photo, labels, guide):
    from tools.heads.observe import load_parser, segment, rt

    opt = rt.SessionOptions()
    opt.intra_op_num_threads = 3
    target = segment(load_parser(opt), guide.astype('uint8'))
    valid = (labels == 1) & (target == 1)
    if valid.sum() < 15000:
        return None
    coarse = [
        cv.resize(gray(img), (512, 512), interpolation=cv.INTER_AREA) for img in (photo, guide)
    ]
    if (
        min(im[valid].std() for im in coarse) < 1
        or np.corrcoef(coarse[0][valid], coarse[1][valid])[0, 1] < 0.67
    ):
        return None
    # Flow only registers high spatial frequencies, never changes face landmarks.
    ref, aux = [np.clip(x, 0, 255).astype('uint8') for x in coarse]
    flow = cv.calcOpticalFlowFarneback(ref, aux, None, 0.5, 3, 21, 4, 7, 1.5, 0)
    flow = blur(flow, 3)
    known = np.clip((12 - np.linalg.norm(flow, axis=2)) / 6, 0, 1)
    n = len(guide)
    x, y = np.meshgrid(np.arange(n, dtype='f'), np.arange(n, dtype='f'))
    dx, dy = (cv.resize(flow, (n, n)) * (n / 512)).transpose(2, 0, 1)
    # Let the hairless guide contribute texture on the exposed upper scalp,
    # even where there was hair in the source. Never project a hair contour.
    real = cv.resize(confidence(labels), (n, n))
    u, v = x + dx * real, y + dy * real
    target_mask = cv.remap(
        confidence(target),
        (u + 0.5) * (512 / n) - 0.5,
        (v + 0.5) * (512 / n) - 0.5,
        cv.INTER_LINEAR,
    )
    target_mask *= cv.resize(known, (n, n)) * real + (1 - real)
    field = cv.remap(gray(guide), u, v, cv.INTER_CUBIC, borderMode=cv.BORDER_REFLECT)
    return field, target_mask


def bands(photo, labels, guide=None):
    """Residuals in sRGB levels. Clip before projection to avoid haloing silhouettes."""
    guide_data = registered(photo, labels, guide) if guide is not None else None
    size = len(guide) if guide_data is not None else len(photo)
    res = size / 1024
    src = cv.resize(gray(photo), (size, size), interpolation=cv.INTER_CUBIC)
    support = cv.resize(confidence(labels), (size, size))
    medium = blur(src, max(1.05, 2.8 * res))
    low = blur(src, max(3.2, 12 * res))
    observed = 0.52 * np.clip(src - medium, -11, 11) + 0.24 * np.clip(medium - low, -18, 18)
    layer = observed * support
    guide_weight = np.zeros_like(src)
    if guide_data is not None:
        aux, gate = guide_data
        # Reject displaced edges (notably eyelids, lips and nostrils) locally.
        delta = abs(blur(aux, 3 * res) - medium)
        gate *= np.clip((32 - delta) / 20, 0, 1) * support + (1 - support)
        high = aux - blur(aux, 3.5 * res)
        band = blur(aux, 3.5 * res) - blur(aux, 12 * res)
        fine = 0.99 * np.clip(high, -14, 14) + 0.26 * np.clip(band, -12, 12)
        layer = layer * (1 - 0.82 * gate) + fine * gate
        guide_weight = gate
    return np.dstack([layer, support, guide_weight]), guide_data is not None


def transfer(colors, xyz, mask, vertices, tri, normals, camera, photo, labels, guide):
    from studio import geometry
    from tools.heads.solve import project
    from tools.phase3.fit import rot, PIVOT

    info, used = bands(photo, labels, guide)
    scale = len(info) / 384
    R = rot(camera).astype('f')
    c = camera
    pos = np.c_[project(vertices, c) * 4, (vertices - PIVOT) @ R[2]]
    depth = geometry.raster(pos, tri, 1536)[0]
    x, y, z = xyz
    cut = cv.distanceTransform(mask.astype('uint8'), cv.DIST_L2, 3)
    total = 0
    energy = 0.0
    for top in range(0, len(colors), 128):
        r = slice(top, top + 128)
        w, h, q = [R[k, 0] * x[r] + R[k, 1] * (y[r] - 4) + R[k, 2] * (z[r] - 7) for k in range(3)]
        den = np.maximum(0.15, 1 - q * float(c[3] / c[6]))
        u = (w * float(c[3]) + float(c[4] - c[7])) / den + float(c[7])
        t = (-h * float(c[3]) + float(c[5] - c[8])) / den + float(c[8])
        visibility = cv.remap(depth, u * 4, t * 4, cv.INTER_NEAREST, borderValue=-999)
        trust = np.clip((0.19 - abs(q - visibility)) / 0.13, 0, 1)
        trust *= np.clip((normals[r] - 0.12) / 0.5, 0, 1) * np.clip((cut[r] - 2) / 14, 0, 1)
        trust *= np.clip((y[r] + 4.3) / 1.8, 0, 1) * np.clip((z[r] + 0.1) / 3, 0, 1)
        detail, real, guide_w = cv.remap(info, u * scale, t * scale, cv.INTER_LINEAR).transpose(
            2, 0, 1
        )
        # Keep photo projection inside known skin except for the guide's bald scalp.
        trust *= np.maximum(real, guide_w * np.clip((y[r] - 10) / 2, 0, 1))
        # Taper around the nostril openings and mouth line after the local repairs.
        trust *= 1 - 0.96 * np.exp(-((x[r] / 1.8) ** 4 + ((y[r] - 2.75) / 0.74) ** 4))
        trust *= 1 - 0.92 * np.exp(-((x[r] / 2.55) ** 4 + (y[r] / 0.25) ** 2))
        under = np.exp(-(((abs(x[r]) - 3.32) / 2.05) ** 4 + ((y[r] - 6.25) / 1.52) ** 4))
        trust *= 1 - 0.43 * under
        shift = detail * trust
        colors[r] += shift[:, :, None]
        total += int((trust > 0.3).sum())
        energy += float(np.sum(abs(shift), dtype=np.float64))
    return dict(
        guide=used,
        source_px=len(photo),
        detail_px=len(info),
        samples=total,
        mean_change=energy / max(1, total),
    )
