"""Rest-pose guide interpolation for the Studio swept hairstyle. Units are cm."""

import numpy as np
from mathutils import Vector


def settle(guides, tree):
    # Relax the free lengths under gravity. Keep the styled bends, fix roots
    # and project each segment back to its rest length after applying load.
    delta = np.diff(guides, axis=1)
    lengths = np.linalg.norm(delta, axis=2, keepdims=True)
    total = lengths.sum(axis=1)
    short = total < 27
    free = np.clip((182 - guides[:, 1:, 2]) / 10, 0, 1)
    load = 0.25 * free + short * np.linspace(0, 1.65, free.shape[1]) ** 2
    delta[:, :, 2] -= load * lengths[:, :, 0]
    delta *= lengths / np.maximum(np.linalg.norm(delta, axis=2, keepdims=True), 1e-6)
    guides[:, 1:] = guides[:, :1] + np.cumsum(delta, axis=1)
    for curve in guides:
        # Choose the shoulder side once per lock. Nearest-surface projection
        # alone can switch sides and push a strand through the collarbone.
        if curve[-1, 2] < 165 and curve[-1, 1] < 0:
            depth = curve[:, 1].copy()
            clearance = 0.65 + 0.19 * np.clip(-depth[-1], 0, 7)
            for i, (x, y, z) in enumerate(curve):
                if z > 168:
                    continue
                hit = tree.ray_cast((x, -20, max(z, 155.5)), (0, 1, 0), 30)[0]
                # Extend the sloping chest beyond the cropped bust so tips
                # can continue to hang in front of the bottom edge.
                slope = -0.62 * np.clip(164 - z, 0, 11) + 0.28 * (abs(x) - 7)
                front = min(slope, hit.y) if hit else slope
                depth[i] = min(y, front - clearance)
            for _ in range(5):
                depth[1:-1] = np.minimum(
                    depth[1:-1],
                    0.25 * depth[:-2] + 0.5 * depth[1:-1] + 0.25 * depth[2:],
                )
            curve[:, 1] = depth
        for i, point in enumerate(curve[1:], 1):
            hit, normal, _, dist = tree.find_nearest(point)
            if normal.dot(Vector(point) - hit) < 0 and point[2] > 154 and dist < 3.5:
                curve[i] = hit + normal * 0.045
    return guides


def wisps(tree, count, t, rng):
    # Cast from the brow and temples. Vary the hairline, length and
    # departure angle continuously across the scalp.
    paths = []
    for _ in range(count * 3):
        x = rng.uniform(-6.9, 6.9)
        z = 183.65 - 0.048 * x * x + 0.19 * np.sin(1.7 * x) + rng.normal(0, 0.23)
        hit, normal, _, _ = tree.ray_cast((x, -18, z), (0, 1, 0), 19)
        if hit is None:
            continue
        side = 1 if x > 1.4 else -1
        direction = Vector((0.82 * side, 0.45, rng.uniform(0.18, 1.2)))
        direction -= direction.dot(normal) * normal
        u = t[:, None]
        span = rng.uniform(0.7, 3.7)
        path = np.array(hit) + u * span * np.array(direction.normalized())
        lift = rng.uniform(0.025, 0.31) * np.sin(u * 3.5) + 0.05 * u
        path += lift * np.array(normal)
        path[:, 2] += rng.uniform(-0.45, 0.16) * t**2
        paths.append(path)
        if len(paths) == count:
            return np.array(paths, dtype="f")
    raise ValueError("Insufficient scalp coverage for the hairline")


def grow(points, groups, tree, style):
    cine = style == "cinematic"
    count, baby, locks = (180000, 2600, 6300) if cine else (120000, 1200, 3300)
    steps = points.shape[1]
    t = np.linspace(0, 1, steps)
    rng = np.random.default_rng(763)
    # Retain short crown fillers separately. Keep the main sweeps, reduce
    # the number of horizontal tufts and widely dispersed secondary guides.
    group = np.repeat(np.arange(len(groups)), groups)
    length = np.linalg.norm(np.diff(points, axis=1), axis=2).sum(axis=1)
    weight = np.where((group < 2480) & (group % 10 >= 3), 0.16, 1.0)
    weight[(length < 27) & (length > 8)] *= 0.055
    weight[length < 8] *= 0.68
    pick = rng.choice(len(points), locks, replace=False, p=weight / weight.sum())
    guides = points[pick].copy()
    for _ in range(2):
        guides[:, 1:-1] = (
            0.25 * guides[:, :-2] + 0.5 * guides[:, 1:-1] + 0.25 * guides[:, 2:]
        )
    # A common wave through adjacent layers with independent secondary locks.
    x, y, z = guides.transpose(2, 0, 1)
    free = np.clip((180 - z) / 13, 0, 1)
    phase = rng.uniform(-1, 1, (locks, 1))
    x += free * (
        0.86 * np.sin(z * 0.41 + phase * 0.6) + 0.37 * np.sin(z * 0.83 + phase * 2)
    )
    y += free * 0.65 * np.cos(z * 0.45 + phase)
    guides = settle(guides, tree)
    sizes = 5 + rng.multinomial(
        count - baby - 5 * locks, rng.dirichlet(np.full(locks, 2.4))
    )
    out = np.empty((count, steps, 3), dtype="f")
    diam = np.clip(
        rng.lognormal(np.log(0.0051 if cine else 0.0061), 0.21, count), 0.0025, 0.009
    )
    start = 0
    u = t[None, :, None]
    for g, size in zip(guides, sizes, strict=True):
        end = start + size
        n = (size, 1, 1)
        w = rng.uniform(0.068, 0.166)
        loose = rng.random(n) < (0.095 if cine else 0.055)
        diam[start:end] *= np.where(loose[:, 0, 0], 0.67, 1.0)
        phase = rng.uniform(0, 2 * np.pi, (size, 1, 3))
        turn = u * rng.uniform(6, 16, n)
        # Roots occupy a wider patch, tips taper into distinct locks.
        offset = rng.normal(0, w, (size, 1, 3)) * (1 - 0.55 * np.sin(u * 2.68))
        offset += (0.025 + 0.036 * u) * np.sin(phase + turn)
        offset += (
            loose
            * np.sin(np.pi * u)
            * rng.uniform(0.22, 0.96, n)
            * np.sin(phase + 0.48 * turn)
        )
        if cine:
            offset += 0.011 * np.sin(phase + turn * 2.7) * u
        # Shorten a fraction of fibres along the actual path, not across it.
        index = t[None, :] * (steps - 1) * (1 - rng.beta(1, 6, (size, 1)) * 0.29 * t**2)
        i = np.minimum(index.astype(int), steps - 2)
        out[start:end] = g[i] + (g[i + 1] - g[i]) * (index - i)[:, :, None] + offset
        start = end
    out[start:] = wisps(tree, baby, t, rng)
    diam[start:] = rng.uniform(0.0022, 0.0042, baby)
    for strand in out:
        strand[0] = tree.find_nearest(strand[0])[0]
        for k in range(1, steps):
            p = strand[k]
            if p[2] < 154:
                continue
            hit, normal, _, _ = tree.find_nearest(p, 0.85)
            if hit is not None and normal.dot(Vector(p) - hit) < 0:
                strand[k] = hit + normal * 0.014
    taper = 1 - 0.97 * t[None, :] ** rng.uniform(2.4, 5.6, (count, 1))
    radii = (0.5 * diam[:, None] * taper).astype("f")
    return out, radii, sizes.tolist() + [1] * baby
