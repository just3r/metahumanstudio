"""Fit the two linear ARKit blink targets to the actual neutral TOPOS rim.

The studio rig has nonlinear pose correctives. A portable GLB has just one
weight per eye, so bake the full-closure boundary and solve the surrounding
tissue in the original welded geometry, before splitting the UV seam.
"""

import json
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix, diags
from scipy.sparse.linalg import spsolve

RINGS = json.loads((Path(__file__).parents[1] / 'tools/heads/rims.json').read_text())


def blink(v, tri, point, center, side):
    sign = 1 if side == 'Left' else -1
    rings = point[np.asarray(RINGS[side])]
    margin = rings[2]
    x, y, z = v[margin].T
    width = x[30] - x[0]
    if not 1.6 < sign * width < 4.2:
        return None
    t = np.clip((x - x[0]) / width, 0, 1)
    q = 4 * t * (1 - t)

    def sample(idx):
        order = idx[np.argsort(x[idx] * sign)]
        return [np.interp(x * sign, x[order] * sign, values[order]) for values in [y, z]]

    top, zt = sample(np.arange(31))
    bottom, zb = sample(np.r_[0, 30:60])
    # The upper lid closes most of the opening. The contact line tapers
    # to the actual inner and outer corners, irrespective of iris position.
    line = y[0] + (y[30] - y[0]) * t - 0.103 * q
    goal = 0.76 * line + 0.24 * (0.81 * bottom + 0.19 * top)
    upper = np.arange(60) < 30
    dy = goal - y + np.where(upper, -0.012, 0.012) * q
    dz = 0.54 * zt + 0.46 * zb + 0.053 * q + np.where(upper, 0.016, -0.016) * q - z
    pins = np.column_stack([np.zeros_like(x), dy, dz])
    pins[[0, 30]] = 0
    delta = np.zeros_like(v)
    delta[rings] = np.array([0.94, 0.99, 1, 0.997, 0.976])[:, None, None] * pins
    u, h, d = (v - center).T
    support = (abs(u) < 3.32) & (v[:, 0] * sign > 0) & (abs(h) < 2.65) & (d > -0.42)
    if not support[rings].all():
        return None

    # Inverse edge lengths give the same stiffness as the live rig. Pin
    # the outer boundary to rest so the eyebrow and cheek remain free.
    edges = np.unique(np.sort(tri[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), 1), axis=0)
    i, j = edges.T
    weights = 1 / np.maximum(0.018, np.linalg.norm(v[i] - v[j], axis=1))
    graph = csr_matrix((weights, (i, j)), shape=(len(v), len(v)))
    graph = graph + graph.T
    active = support & ((graph @ (~support).astype(float)) == 0)
    active[rings] = False
    ids = np.flatnonzero(active)
    local = graph[ids]
    total = np.asarray(local.sum(1)).ravel()
    stiffness = (
        np.where(h[ids] > 0, 0.36, 1.04) * np.diff(local.indptr) ** 2 / np.maximum(total, 0.001)
    )
    system = diags(total + stiffness) - local[:, ids]
    delta[ids, 1:] = spsolve(system.tocsc(), local @ delta[:, 1:])
    if not np.isfinite(delta).all() or abs(delta).max() > 1.65:
        return None
    return guard(v, tri[support[tri].any(axis=1)], delta)


def guard(v, tri, delta):
    """Bound signed projected area over the entire linear morph, including interior minima."""

    def dot(a, b):
        return np.einsum('ij,ij->i', a, b)

    p, q, r = v[tri].transpose(1, 0, 2)
    u, w = q - p, r - p
    normal = np.cross(u, w)
    square = dot(normal, normal)
    for _ in range(80):
        a, b, c = delta[tri].transpose(1, 0, 2)
        du, dw = b - a, c - a
        linear = dot(normal, np.cross(du, w) + np.cross(u, dw))
        quad = dot(normal, np.cross(du, dw))
        # Concave polynomials have a minimum at rest or at full closure.
        time = np.where(quad > 0, np.clip(-linear / (2 * np.maximum(quad, 1.0e-24)), 0, 1), 1)
        area = square + time * (linear + time * quad)
        bad = (area < 0.105 * square) & (square > 1.0e-19)
        if not bad.any():
            return delta
        t = time[bad, None]
        n = normal[bad]
        g = np.cross(w[bad] + t * dw[bad], n)
        h = np.cross(n, u[bad] + t * du[bad])
        step = (0.14 * square[bad] - area[bad]) / np.maximum(
            dot(g, g) + dot(h, h) + dot(g + h, g + h), 1e-22
        )
        scale = 0.72 * step[:, None] / np.maximum(t, 0.03)
        for indices, diff in zip(tri[bad].T, (-g - h, g, h), strict=True):
            np.add.at(delta, indices, diff * scale)
    return None
