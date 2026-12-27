"""Refine visible eyelid openings with the calibrated globes and fixed head cameras.

Call refine(job, vertices_cm, triangles, original_template) after writing the calibrated
solution.npz, before exporting head.obj. No files are modified by this module.
"""

import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree
from studio import skin
from tools.phase3 import live
from tools.heads.expressions import sphere
from tools.heads.solve import areas, project
from tools.experts.eyes.fit import fit_globes, frame, sockets
from tools.experts.eyes.validate import depth


def measure(d, v, tri, cams, record, layout, *, nasal=False):
    """Compare visible cornea to the measured silhouettes, including occlusion by skin."""
    globes = fit_globes(d, v, sockets(v, *layout))
    if not globes:
        return None
    normals, _, quads = sphere()
    triangles = np.ascontiguousarray(quads[:, [0, 1, 2, 0, 2, 3]].reshape(-1, 3), dtype=np.int32)
    result = []
    for k, key in enumerate(('Eye_R', 'Eye_L')):
        eye = globes[key]
        p = np.asarray(eye['center'])
        shell = (normals @ frame(np.asarray(eye['axis'])).T) * (eye['radius'] + 0.013) + p
        for i in eye['views']:
            camera = cams[i]
            if record['lid_confidence'][i, k] < 0.62 or abs(camera[2]) > 18:
                continue
            center = record['iris'][i, k]
            lid = record['lid'][i, k]
            path = np.r_[lid[:16], lid[16:][::-1]]
            if not np.isfinite(path).all() or abs(path - center).max() > 29.5:
                continue
            polygon = Image.new('L', (480, 480))
            ImageDraw.Draw(polygon).polygon(((path - center) * 8 + 240).ravel().tolist(), 1)
            target = np.asarray(polygon) > 0
            skin_depth = depth(v, tri, camera, center)
            seen = depth(shell, triangles, camera, center) > skin_depth + 0.001
            if min(seen.sum(), target.sum()) < 1000:
                continue
            x0, x1 = np.flatnonzero(seen.any(0))[[0, -1]]
            y0, y1 = np.flatnonzero(target.any(0))[[0, -1]]
            cols = np.arange(480)
            cols = cols[(abs(cols - 240) < 0.26 * (x1 - x0)) & seen.any(0) & target.any(0)]
            if len(cols) < 40:
                continue
            # Project a known upwards translation to determine pixel scale at the eye.
            scale = 80 * (
                project(p[None, :], camera)[0, 1]
                - project((p + [0, 0.1, 0])[None, :], camera)[0, 1]
            )
            if scale <= 1:
                continue
            upper = np.median(seen[:, cols].argmax(0) - target[:, cols].argmax(0)) / scale
            lower = np.median(target[::-1, cols].argmax(0) - seen[::-1, cols].argmax(0)) / scale
            iou = np.sum(seen & target) / np.sum(seen | target)
            row = (k, i, iou, upper, lower, (y1 - y0) / (x1 - x0) - 1)
            if nasal:
                # Measure the gap at the nasal end of the visible sclera. The
                # captured mask also includes a small section of tear duct.
                sign = 1 if k == 0 else -1
                edge = max(sign * y0, sign * y1) - max(sign * x0, sign * x1)
                row += (float(edge / scale),)
            result.append(row)
    rows = np.asarray(result)
    if any(sum(r[0] == k and abs(cams[int(r[1]), 0]) < 17 for r in result) < 1 for k in (0, 1)):
        return None
    return list(globes.values()), rows


def smooth(x):
    t = x.clip(0, 1)
    return t * t * (3 - 2 * t)


def displacement(v, globes, rows):
    """Move the lid envelope while locking the registered corner and rim landmarks."""
    mapping = json.loads(Path(live.__file__).with_name('anchors.json').read_text())
    indices = np.asarray(mapping['vertices'])
    points = indices[36:48]
    weights = np.asarray(mapping['weights'])[36:48]
    origins = np.einsum('ki,kij->kj', weights, v[points])
    outside = np.unique(np.r_[indices[:36], indices[48:]])
    protected = smooth(cKDTree(v[outside]).query(v)[0] / 0.54)
    support = np.zeros(len(v))
    delta = np.zeros_like(v)
    rings = sockets(v, *skin.layout()[:2])
    for k, globe in enumerate(globes):
        values = rows[rows[:, 0] == k, 3:]
        upper, lower, width = np.median(values, axis=0)
        # Reject strongly conflicting views (blink, glasses, extreme foreshortening).
        if np.median(abs(values[:, 0] - upper)) > 0.15 or abs(upper) > 0.59:
            return None
        lift = np.clip(0.75 * upper, -0.09, 0.155)
        bottom = np.clip(0.5 * lower, -0.027, 0.027)
        stretch = np.clip(0.18 * width, -0.026, 0.03)
        center = np.asarray(globe['center'])
        local = v - center
        x, y, z = local.T
        w = (
            smooth((2.02 - abs(x)) / 1.18)
            * smooth((1.68 - abs(y)) / 1.29)
            * smooth((z + 0.15) / 0.90)
        )
        w *= smooth((abs(v[:, 0]) - 1.47) / 0.48) * protected
        # Blend out by the temporal canthus. Avoid displacing the temple silhouette.
        ring = v[rings[k][0]]
        w *= smooth((np.max(abs(ring[:, 0])) + 0.17 - abs(v[:, 0])) / 0.80)
        support += w
        part = 0.5 + 0.5 * np.tanh((y + 0.015) / 0.22)
        gap = np.linalg.norm(local, axis=1) - globe['radius']
        # Ease the skin under the lid over the upper hemisphere, only by a small fraction
        # of the requested lift. Keep both tear ducts and the lower lid in front.
        delta[:, 0] += w * stretch * x
        # Do not pull up the highest point of the socket. Moving it shifts
        # the fitted globe and can break a blink combined with a cheek raise.
        upper_rim = ring[np.argmax(ring[:, 1])]
        retain = smooth(np.linalg.norm(v - upper_rim, axis=1) / 0.9)
        delta[:, 1] += w * (part * lift * retain + (1 - part) * bottom)
        delta[:, 2] -= smooth((0.25 - gap) / 0.29) * w * part * max(0, lift) * 0.38
    # Subtract a smooth local field that satisfies each barycentric anchor constraint.
    active = np.flatnonzero(support)
    basis = np.zeros((len(v), len(points)))
    distance2 = np.sum((v[active, None, :] - origins[None, :, :]) ** 2, axis=2)
    basis[active] = np.exp(-distance2 * (0.5 / 0.2**2)) * support[active, None]
    matrix = np.einsum('ki,kij->kj', weights, basis[points])
    if not np.isfinite(matrix).all() or np.linalg.cond(matrix) > 80:
        return None
    drift = np.einsum('ki,kij->kj', weights, delta[points])
    delta -= basis @ np.linalg.solve(matrix, drift)
    return delta


def deformation(v, updated, tri, reference):
    old = areas(v, tri)
    new = areas(updated, tri)
    seed = areas(reference, tri)

    def dot(a, b):
        return np.einsum('ij,ij->i', a, b)

    def length(x):
        return np.linalg.norm(x[tri] - x[tri[:, [1, 2, 0]]], axis=2)

    ratio = length(updated) / length(v)
    cosine = dot(new, old) / np.sqrt(dot(new, new) * dot(old, old))
    return dict(
        area=float(np.min(dot(seed, new) / dot(seed, seed))),
        retention=float(np.min(dot(old, new) / dot(old, old))),
        min_edge=float(ratio.min()),
        max_edge=float(ratio.max()),
        max_angle=float(np.rad2deg(np.arccos(cosine.min().clip(-1, 1)))),
        max_anchor_mm=float(
            np.linalg.norm(live.anchors(updated) - live.anchors(v), axis=1).max() * 10
        ),
        max_mm=float(np.linalg.norm(updated - v, axis=1).max() * 10),
    )


def refine(d, v, tri, reference, obs=None):
    """Use only the regional segmentation. All 68 fitted head anchors remain fixed."""
    if not (d / 'experts/eyes.npz').is_file() or not (d / 'solution.npz').is_file():
        return v, {}
    with np.load(d / 'solution.npz', allow_pickle=False) as data:
        cams = data['cams']
    with np.load(d / 'experts/eyes.npz', allow_pickle=False) as data:
        record = {k: data[k] for k in ('iris', 'lid', 'lid_confidence')}
    tri = np.ascontiguousarray(tri, dtype=np.int32)
    layout = skin.layout()[:2]
    base = measure(d, v, tri, cams, record, layout)
    if base is None:
        return v, {}
    globes, initial = base
    stats = dict(scale=0.0, iou_before=float(initial[:, 2].mean()))
    offset = displacement(v, globes, initial)
    if offset is None:
        return v, stats
    for gain in (1.0, 0.82, 0.64, 0.45, 0.28):
        x = v + gain * offset
        geometry = deformation(v, x, tri, reference)
        if not (
            geometry['area'] > 0.36
            and geometry['retention'] > 0.74
            and geometry['min_edge'] > 0.79
            and geometry['max_edge'] < 1.46
            and geometry['max_angle'] < 32
            and geometry['max_anchor_mm'] < 1.0e-6
            and geometry['max_mm'] < 1.8
        ):
            continue
        revised = measure(d, x, tri, cams, record, layout)
        if revised is None:
            continue
        eyes, current = revised
        if not np.array_equal(initial[:, :2], current[:, :2]):
            continue
        gain_iou = current[:, 2] - initial[:, 2]
        if gain_iou.mean() < 0.008 or gain_iou.min() < -0.006:
            continue
        if any(
            a['after_px'] > b['after_px'] + 0.06
            or a['after_radius_px'] > b['after_radius_px'] + 0.04
            for a, b in zip(eyes, globes)
        ):
            continue
        stats.update(
            geometry,
            scale=gain,
            iou_after=float(current[:, 2].mean()),
            views=[
                dict(
                    eye=('Eye_R', 'Eye_L')[int(a[0])],
                    view=int(a[1]),
                    before=float(a[2]),
                    after=float(b[2]),
                )
                for a, b in zip(initial, current)
            ],
        )
        return x, stats
    return v, stats
