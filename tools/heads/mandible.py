"""Skin weights from lip geodesics and a screened membrane on the unsplit mesh."""

import numpy as np
from scipy.sparse import diags, eye
from scipy.sparse.linalg import spsolve

from tools.heads.jaw import smooth


def _dot(a, b):
    return np.einsum('ij,ij->i', a, b)


def limit_folds(v, tri, motion):
    """Project the most compressed triangles back above a positive signed area.

    The test uses the rest frame, so only use it for the small mandibular rotation.
    PBD corrections share each constraint over its three incident vertices.
    """

    def basis(x, faces):
        a, b, c = x[faces].transpose(1, 0, 2)
        return b - a, c - a

    normals = np.cross(*basis(v, tri))
    square = _dot(normals, normals)
    # Check the whole range including the larger jaw opening in the slider view.
    for t in (1.0, 0.54, 1.0):
        active = np.arange(len(tri))
        for it in range(18):
            faces = tri[active]
            u, w = basis(v + t * motion, faces)
            n = normals[active]
            margin = 0.24 * square[active] - _dot(n, np.cross(u, w))
            bad = margin > 0
            if not bad.any():
                break
            gb = np.cross(w[bad], n[bad])
            gc = np.cross(n[bad], u[bad])
            grad = np.stack([-gb - gc, gb, gc], 1)
            step = margin[bad] / np.maximum((grad**2).sum((1, 2)), 1.0e-24)
            correction = grad * (step / t)[:, None, None]
            ids = faces[bad].ravel()
            val, inv, counts = np.unique(ids, return_inverse=True, return_counts=True)
            np.add.at(motion, ids, correction.reshape(-1, 3) / counts[inv, None])
            if not it:
                active = np.flatnonzero(np.isin(tri, val).any(1))
    return motion


def shape(v, tri, base, top, bottom, graph):
    x, y, z = v.T
    valid = np.isfinite(top) & np.isfinite(bottom)
    falloff = (
        smooth((5.5 - abs(x)) / 2.7) * smooth((4 - abs(y)) / 2.4) * smooth((z - 4.9) / 2) * valid
    )
    if not valid.any():
        return base
    part = np.zeros(len(v))
    part[valid] = 0.5 + 0.5 * np.tanh((top[valid] - bottom[valid]) / 2.3)
    # The upper lip follows the jaw very little. Allow the corners to slide
    # medially, then diffuse the transition into the existing ICT motion.
    target = np.stack([-0.067 * x * part, -0.095 - 2.53 * part, -part * (1.17 - 0.16 * y)], axis=1)
    affinity = graph.copy()
    affinity.data[:] = np.maximum(0.032, graph.data) ** -1.7
    affinity = affinity + affinity.T
    laplacian = diags(affinity.sum(1).A[:, 0]) - affinity
    solved = spsolve(
        eye(len(v), format='csr') + 0.65 * laplacian, base + (target - base) * falloff[:, None]
    )
    result = base + (solved - base) * falloff[:, None]
    return limit_folds(v, tri, result)
