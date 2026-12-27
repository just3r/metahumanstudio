"""Refine both lid arcs against calibrated, visible eye masks on TOPOS."""

import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import savgol_filter
from scipy.sparse import coo_matrix, diags
from scipy.sparse.csgraph import dijkstra

from studio import skin
from tools.phase3 import live
from tools.heads.solve import project
from tools.experts.eyes.aperture import measure, deformation, smooth

RINGS = json.loads(Path(__file__).parents[2].joinpath('heads/rims.json').read_text())


def arc_offsets(v, ids, observations, views, cams, k):
    """Project a complete 60 point loop. Keep the two corners stationary."""
    offsets = []
    for i in views:
        c = cams[i]
        if abs(c[0]) > 38 or c[3] <= 0:
            continue
        uv = project(v[ids], c)
        lid = observations['lid'][i, k]
        if not np.isfinite(lid).all() or np.ptp(lid[:, 0]) < 10:
            continue
        # Ignore closed or very narrow eyes in a neutral capture.
        if np.ptp(lid[:, 1]) < 0.16 * np.ptp(lid[:, 0]):
            continue
        change = np.zeros(60)
        for path, target in [(np.arange(31), lid[:16]), (np.arange(31, 60), lid[16:])]:
            x, y = target[np.argsort(target[:, 0])].T
            change[path] = (uv[path, 1] - np.interp(uv[path, 0], x, y)) / c[3]
        offsets.append(change)
    if not offsets:
        return None
    curve = np.median(offsets, axis=0)
    if np.median(abs(np.array(offsets) - curve)) > 0.15 or np.median(abs(curve)) > 0.46:
        return None
    curve = gaussian_filter1d(curve, 2, mode='wrap')
    curve[:31] = curve[:31].clip(-0.13, 0.205)
    curve[31:] = curve[31:].clip(-0.065, 0.08)
    # Smooth the resulting upper arc as well as the corrections. A smoothed
    # displacement alone leaves pre-existing small ripples in the lid.
    y = v[ids[:31], 1] + curve[:31] * 0.65
    curve[:31] += (
        np.clip((savgol_filter(y, 13, 2) - y) * 1.65, -0.08, 0.08)
        * np.sin(np.arange(31) * np.pi / 30) ** 2
    )
    return curve * np.minimum(1, np.sin(np.arange(60) * np.pi / 30) ** 2 * 2.35)


def field(v, tri, data, rows, cams, point):
    seed = np.zeros(len(v))
    lock = np.zeros(len(v), bool)
    for k, side in enumerate(['Right', 'Left']):
        ids = point[np.asarray(RINGS[side])]
        curve = arc_offsets(v, ids[2], data, rows[rows[:, 0] == k, 1].astype(int), cams, k)
        if curve is None:
            return None
        # All five rings move together, so the lid thickness is maintained.
        seed[ids] = curve[None, :]
        lock[ids] = True
    edges = tri[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    i, j = np.unique(np.sort(edges, axis=1), axis=0).T
    dist = np.linalg.norm(v[i] - v[j], axis=1)
    graph = coo_matrix((dist, (i, j)), shape=(len(v), len(v))).tocsr()
    indices = np.array(
        json.loads(Path(live.__file__).with_name('anchors.json').read_text())['vertices']
    )
    protected = np.unique(np.r_[indices[:36], indices[48:], indices[[36, 39, 42, 45]]])
    gap = dijkstra(graph, directed=False, indices=protected, min_only=True, limit=0.68)
    reach = dijkstra(graph, directed=False, indices=np.flatnonzero(lock), min_only=True, limit=2.1)
    guard = smooth(gap / 0.68) * smooth((2.1 - reach) / 1.15)
    graph.data = 1 / np.maximum(graph.data, 0.01)
    graph += graph.T
    degree = graph.sum(1).A.ravel()
    weights = diags(1 / degree) @ graph
    step = seed.copy()
    decay = 1 / (1 + 0.006 / np.sqrt(degree))
    for _ in range(110):
        step = (weights @ step) * decay
        step[lock] = seed[lock]
    for _ in range(7):
        step = 0.4 * step + 0.6 * (weights @ step)
    return step * guard


def lining(v, tri, eyes, layout):
    """Clear the iris without moving any exterior or shared UV vertices."""
    point, uv = layout
    inner = (abs(uv[:, 0] - 0.5) > 0.45) & (uv[:, 1] > 0.06) & (uv[:, 1] < 0.15)
    ids = np.setdiff1d(point[inner], point[~inner])
    delta = np.zeros_like(v)
    for k, side in enumerate(['Right', 'Left']):
        ring = v[point[np.array(RINGS[side][2])[:31]]]
        eye = eyes[k]
        sign = 2 * k - 1
        radius = eye['radius']
        xyz = v[ids] - eye['center']
        x, y, z = xyz.T
        xs = sign * ring[:, 0]
        order = np.argsort(xs)
        top = np.interp(sign * v[ids, 0], xs[order], ring[order, 1]) - eye['center'][1]
        height = top - y
        dist = np.linalg.norm(xyz, axis=1) - radius
        weight = (
            smooth((0.90 - abs(x) / radius) / 0.38)
            * smooth((y + 0.165) / 0.285)
            * smooth((dist + 0.30) / 0.26)
            * smooth((z - 0.3) / 0.38)
        )
        delta[ids, 1] += weight * np.clip(height + 0.07, 0, 0.235)
        delta[ids, 2] -= weight * np.clip(height + 0.02, 0, 0.135) * 0.42
        medial = (
            smooth((-sign * x / radius - 0.29) / 0.29)
            * smooth((1.02 + sign * x / radius) / 0.18)
            * smooth((0.68 - abs(y)) / 0.31)
            * smooth((z - 0.35) / 0.48)
        )
        delta[ids, 2] -= medial * 0.09
        delta[ids, 1] -= medial * 0.02
    # Diffuse on the socket only. Neighbours on the outer mesh remain at zero.
    edges = tri[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    edges = edges[np.isin(edges[:, 0], ids)]
    i, j = edges.T
    weights = 1 / np.maximum(np.sum((v[i] - v[j]) ** 2, axis=1), 0.01)
    total = np.bincount(i, weights, minlength=len(v))
    raw = delta.copy()
    for _ in range(8):
        updated = np.zeros_like(v)
        np.add.at(updated, i, delta[j] * weights[:, None])
        delta = 0.44 * raw + 0.56 * updated / np.maximum(total[:, None], 1)
    return delta


def refine(d, v, tri):
    """Only commit a bounded improvement confirmed by both rendered globes."""
    if not (d / 'experts/eyes.npz').exists() or not (d / 'solution.npz').exists():
        return v, None
    with np.load(d / 'solution.npz', allow_pickle=False) as rec:
        cams = rec['cams']
    with np.load(d / 'experts/eyes.npz', allow_pickle=False) as rec:
        if not {'iris', 'lid', 'lid_confidence', 'radius', 'gaze', 'confidence'} <= set(rec.files):
            return v, None
        obs = {k: rec[k] for k in ('iris', 'lid', 'lid_confidence')}
    if (
        cams.ndim != 2
        or cams.shape[1] != 9
        or obs['lid'].shape != (len(cams), 2, 32, 2)
        or obs['lid_confidence'].shape != (len(cams), 2)
        or not np.isfinite(obs['lid_confidence']).all()
    ):
        return v, None
    layout = skin.layout()[:2]
    base = measure(d, v, tri, cams, obs, layout)
    if base is None:
        return v, None
    globes, initial = base
    step = field(v, tri, obs, initial, cams, layout[0])
    if step is None:
        return v, None
    for gain in (0.88, 0.74, 0.62, 0.48, 0.35, 0.22):
        trial = v.copy()
        trial[:, 1] += gain * step
        stats = deformation(v, trial, tri, v)
        if not (
            stats['retention'] > 0.65
            and stats['min_edge'] > 0.74
            and stats['max_edge'] < 1.38
            and stats['max_angle'] < 26
            and stats['max_anchor_mm'] < 1.05
            and stats['max_mm'] < 1.5
        ):
            continue
        result = measure(d, trial, tri, cams, obs, layout)
        if result is None:
            continue
        eyes, current = result
        if not np.array_equal(initial[:, :2], current[:, :2]):
            continue
        improved = current[:, 2] - initial[:, 2]
        if improved.mean() < 0.009 or improved.min() < -0.003:
            continue
        if any(improved[initial[:, 0] == k].mean() < 0.003 for k in (0, 1)):
            continue
        if any(
            a['after_px'] > b['after_px'] + 0.06
            or a['after_radius_px'] > b['after_radius_px'] + 0.04
            for a, b in zip(eyes, globes)
        ):
            continue
        # Test the inner wall independently, including its effect on the
        # recalibrated globe. Drop this step if the outer arc was a better fit.
        offset = lining(trial, tri, eyes, layout)
        accepted = 0.0
        for strength in (0.85, 0.7, 0.54, 0.38, 0.22):
            candidate = trial + strength * offset
            metrics = deformation(v, candidate, tri, v)
            if not (
                metrics['retention'] > 0.65
                and metrics['min_edge'] > 0.74
                and metrics['max_edge'] < 1.38
                and metrics['max_angle'] < 31
                and metrics['max_anchor_mm'] < 1.50
                and metrics['max_mm'] < 1.9
            ):
                continue
            check = measure(d, candidate, tri, cams, obs, layout)
            if check is None:
                continue
            updated, rows = check
            if not np.array_equal(rows[:, :2], current[:, :2]):
                continue
            extra = rows[:, 2] - current[:, 2]
            if (
                extra.min() < -0.001
                or extra.mean() < 0.003
                or (rows[:, 2] - initial[:, 2]).min() < -0.003
            ):
                continue
            if any(
                a['after_px'] > b['after_px'] + 0.06
                or a['after_radius_px'] > b['after_radius_px'] + 0.04
                for a, b in zip(updated, globes)
            ):
                continue
            accepted = strength
            trial, stats, current = candidate, metrics, rows
            improved = current[:, 2] - initial[:, 2]
            break
        return trial, dict(
            **stats,
            gain=gain,
            lining_gain=accepted,
            views=len(improved),
            before=float(initial[:, 2].mean()),
            after=float(current[:, 2].mean()),
            worst_change=float(improved.min()),
        )
    return v, None
