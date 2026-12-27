"""Fit the common neutral rig topology to calibrated Face Anything depth maps."""

import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates, gaussian_filter, binary_erosion
from studio import geometry as geo
from tools.phase3.fit import PIVOT, rot
from tools.heads.solve import project, areas, safe


def observe(v, tri, c, depth, confidence, K, mask):
    # Re-estimate depth scale and optical-axis tilt per camera. Predicted
    # extrinsics can be inconsistent, in particular on opposing profiles.
    n = len(depth)
    axis = rot(c)[2]
    z = (v - PIVOT) @ axis
    uv = project(v, c) * n / 384
    visible = geo.raster(np.c_[uv * 2, z], tri, n * 2)[0]

    def sample(im, scale=1, order=1):
        return map_coordinates(
            im, (uv[:, ::-1] * scale - 0.5).T, order=order, mode='constant', cval=0
        )

    skin = binary_erosion(np.isin(mask, [1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14]), iterations=3)
    face = sample(mask, order=0)
    ok = sample(skin, order=0) & (abs(sample(visible, 2, 0) - z) < 0.16)
    normals = np.zeros_like(v)
    cross = areas(v, tri)
    for k in range(3):
        np.add.at(normals, tri[:, k], cross)
    facing = normals @ axis / np.maximum(np.linalg.norm(normals, axis=1), 1e-8)
    raw = sample(depth)
    conf = sample(confidence)
    ok &= (facing > 0.22) & (raw > 0) & (conf > 0) & np.isfinite(raw) & np.isfinite(conf)
    support = ok & (face != 14) & (v[:, 1] > -4) & (v[:, 1] < 13)
    if support.sum() < 120 or not np.isfinite(K).all() or K[0, 0] <= 0:
        return None
    scale = K[0, 0] / (np.median(raw[support]) * c[3] * n / 384)
    dz = (np.median(raw[support]) - raw) * scale - z
    plane = np.c_[np.ones(len(v)), (uv - n / 2) / n]
    good = support.copy()
    for _ in range(4):
        coeff = np.linalg.lstsq(plane[good], dz[good], rcond=None)[0]
        residual = dz - plane @ coeff
        good = support & (abs(residual) <= np.percentile(abs(residual[support]), 82))
    quality = np.median(abs(residual[support]))
    if quality > 1.3:
        return None
    w = np.clip(conf / np.median(conf[support]), 0.12, 1.6) * np.clip(facing, 0, 1) ** 2
    w *= np.where(face == 14, 0.42, 1) * np.where(np.isin(face, [4, 5, 11]), 0.12, 1)
    w *= np.minimum(1, 0.38 / max(quality, 0.01)) / np.hypot(1, residual / 0.65)
    ok &= abs(residual) < 2.4
    return (
        axis,
        residual,
        np.where(ok, w, 0),
        dict(
            points=int(ok.sum()),
            neck=int((ok & (face == 14)).sum()),
            ears=int((ok & np.isin(face, [7, 8])).sum()),
            medianMm=float(quality * 10),
        ),
    )


def reconstruct(d, base, cams, tri, progress, records=None):
    with np.load(d / 'face-depth.npz', allow_pickle=False) as data:
        depths, conf, K = [data[k] for k in ('depth', 'conf', 'intrinsics')]
        report = dict(model='Face Anything', sha256=str(data['sha']), passes=[])
    if len(depths) != len(cams(base)):
        raise ValueError('Syvyyskarttojen määrä ei vastaa kuvia.')
    n = len(depths[0])
    masks = [
        np.array(Image.open(d / f'mask{i}.png').resize((n, n), Image.Resampling.NEAREST))
        for i in range(len(depths))
    ]
    v = base.copy()
    for level, (radius, bound) in enumerate(
        [(1.45, 0.49), (0.85, 0.33), (0.48, 0.21), (0.31, 0.115)]
    ):
        progress(f'Face Anything · Sovitetaan syvyyspinnat yhtenäiseen päähän {level + 1}/4')
        step = max(0.16, radius * 0.46)
        coord = (v - v.min(0)) / step + 2
        shape = tuple(np.ceil(coord.max(0)).astype(int) + 3)
        idx = tuple(np.rint(coord).astype(int).T)

        def spread(x):
            grid = np.zeros(shape)
            np.add.at(grid, idx, x)
            return map_coordinates(gaussian_filter(grid, radius / step), coord.T, order=1)

        A = np.zeros((len(v), 3, 3))
        b = np.zeros_like(v)
        views = []
        for i, c in enumerate(cams(v)):
            result = observe(v, tri, c, depths[i], conf[i], K[i], masks[i])
            if result is None:
                continue
            axis, r, w, info = result
            if records and records[i].get('synthetic'):
                from tools.heads.regions import masks as region_masks
                w = w * (1. - .92 * region_masks(v)['mouth'])
            views.append(dict(view=i, **info))
            # Each map constrains only the line-of-sight component.
            A += spread(w)[:, None, None] * np.outer(axis, axis)
            b += spread(np.where(w > 0, w * np.clip(r, -1, 1), 0))[:, None] * axis
        if not views:
            raise ValueError('Face Anything ei löytänyt riittävää näkyvää ihon pintaa.')
        density = spread(np.ones(len(v)))
        offset = np.linalg.solve(
            A + np.eye(3) * (0.055 * density[:, None, None] + 0.0007), b[:, :, None]
        )[:, :, 0]
        offset /= np.maximum(1, np.linalg.norm(offset, axis=1, keepdims=True) / bound)
        offset *= np.clip((v[:, 1:2] + 13) / 4, 0, 1)
        # Submillimetre folds often share the same voxel. Smooth the vector
        # field in physical space rather than averaging one side of the fold.
        from scipy.spatial import cKDTree

        dist, ids = cKDTree(v).query(v, k=48)
        weight = np.exp(-0.5 * (dist / 0.25) ** 2)
        weight /= weight.sum(axis=1, keepdims=True)
        for _ in range(2):
            offset = np.einsum('ij,ijk->ik', weight, offset[ids])
        offset[v[:, 1] < -13] = 0
        q, ratio = safe(v, v + offset, tri)
        report['passes'].append(
            dict(
                views=views,
                retention=ratio,
                shiftMm=float(10 * np.linalg.norm(q - v, axis=1).max()),
            )
        )
        v = q
    report['shiftMm'] = float(10 * np.linalg.norm(v - base, axis=1).max())
    if not np.isfinite(v).all() or report['shiftMm'] < 0.01:
        raise ValueError('Face Anything -sovitus ei tuottanut kelvollista muotoa.')
    return v, report
