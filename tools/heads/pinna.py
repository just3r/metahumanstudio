"""Calibrated ear refinement on the unsplit head mesh. No photos or identity constants."""

from dataclasses import dataclass
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from studio import geometry as geo
from tools.phase3.fit import rot, PIVOT
from tools.heads.ears import RIM, bounds, center, components
from tools.heads.jaw import smooth


@dataclass
class Sample:
    i: int
    sign: int
    box: np.ndarray
    target: np.ndarray
    weights: np.ndarray


def reliable(pred, box):
    if pred is None:
        return False
    xy = np.array(pred['xy'])
    height = box[3] - box[1]
    extent = np.ptp(xy, axis=0)
    return (
        np.isfinite(xy).all()
        and np.median(pred['confidence']) > 0.27
        and np.median(pred['spread']) < 0.022
        and 0.73 * height < extent[1] < 1.36 * height
        and 0.18 < extent[0] / extent[1] < 1.05
        and np.linalg.norm(center(bounds(xy)) - center(box)) < 0.18 * height
    )


def observe(net, d, v, cams, project):
    from tools.heads.ear_landmarks import estimate

    samples = []
    for i, c in enumerate(cams):
        if abs(c[0]) > 105 or abs(c[1]) > 25 or abs(c[2]) > 30:
            continue
        path = d / f'image{i}.png'
        if not path.is_file():
            path = d / f'view{i}.png'
        if not path.is_file():
            continue
        with Image.open(d / f'mask{i}.png') as im:
            mask = np.asarray(im)
        boxes = list(components(mask))
        if not boxes:
            continue
        with Image.open(path) as im:
            original = np.array(im.convert('RGB'))
        for sign, ids in RIM.items():
            if sign * c[0] > 16:
                continue
            rim = bounds(project(v[ids], c))
            box = min(boxes, key=lambda b: np.linalg.norm(center(b) - center(rim)))
            h = rim[3] - rim[1]
            if not (
                0.67 * h < box[3] - box[1] < 1.32 * h
                and np.linalg.norm(center(box) - center(rim)) < 0.35 * h
            ):
                continue
            pred = estimate(net, original, box)
            if not reliable(pred, box):
                continue
            xy = np.array(pred['xy'])
            # Verify the predicted orientation and the parser support inside the pinna.
            if (xy[36, 0] - xy[8, 0]) * sign >= -h * 0.095:
                continue
            u, w = np.floor(xy[20:] * 512 / 384).astype(int).clip(0, 511).T
            if np.mean(np.isin(mask[w, u], [7, 8])) < 0.68:
                continue
            weights = np.clip((np.array(pred['confidence']) - 0.16) / 0.27, 0, 1)
            weights *= np.clip(1.25 - np.array(pred['spread']) * 25, 0, 1)
            samples.append(Sample(i, sign, box, xy, weights))
    return samples


def normals(v, tri):
    n = np.zeros_like(v)
    a, b, c = v[tri].transpose(1, 0, 2)
    cross = np.cross(b - a, c - a)
    for k in range(3):
        np.add.at(n, tri[:, k], cross)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-8)


def render(v, tri, c, project, n, ao):
    R = rot(c)
    pos = np.c_[project(v, c) * 2, (v - PIVOT) @ R[2]]
    light = (0.25 + 0.68 * np.clip((n @ R.T) @ [-0.3, 0.57, 0.71], 0, 1)) * ao
    dep, g = geo.raster(pos, tri, 768, light)
    rgb = np.where(
        (dep > -100)[:, :, None], np.sqrt(g.clip(0))[:, :, None] * [232, 225, 222], [58, 63, 70]
    )
    return rgb.astype('uint8'), dep


def support(p):
    x, y, z = p.T
    return (
        smooth((abs(x) - 5.25) / 1.95)
        * smooth(y / 1.35)
        * smooth((10.0 - y) / 2.75)
        * smooth((z + 6.6) / 3.3)
        * smooth((2.5 - z) / 1.35)
    )


def measure_model(net, v, tri, cams, project, ao, samples):
    from tools.heads.ear_landmarks import estimate

    n = normals(v, tri)
    frames = {}
    results = []
    for sample in samples:
        c = cams[sample.i]
        if sample.i not in frames:
            frames[sample.i] = render(v, tri, c, project, n, ao)
        rgb, depth = frames[sample.i]
        pred = estimate(net, rgb, sample.box)
        if not reliable(pred, sample.box):
            results.append(None)
            continue
        xy = np.array(pred['xy'])
        u = project(v, c)
        x, y = np.rint(u * 2).astype(int).clip(0, 767).T
        visible = (
            (abs((v - PIVOT) @ rot(c)[2] - depth[y, x]) < 0.18)
            & (support(v) > 0.28)
            & (v[:, 0] * sample.sign > 0)
        )
        if visible.sum() < 25:
            results.append(None)
            continue
        dist, idx = cKDTree(u[visible]).query(xy, k=3)
        w = 1 / (0.4 + dist**2)
        p = np.einsum('ij,ijk->ik', w / w.sum(1, keepdims=True), v[visible][idx])
        conf = sample.weights * np.clip(1.35 - dist[:, 0] / 6, 0, 1)
        conf *= np.clip((np.array(pred['confidence']) - 0.16) / 0.23, 0, 1)
        results.append((xy, p, conf))
    return results


def displacement(v, cams, project, samples, measurements):
    """Fit local vector fields. Front views control width and profiles control depth."""
    delta = np.zeros_like(v)
    for sign in (-1, 1):
        ids = np.where((support(v) > 0) & (sign * v[:, 0] > 0))[0]
        if not len(ids):
            continue
        center_points = v[RIM[sign]]
        # Include the ear root, inner bowl and lower rim.
        center_points = np.vstack([center_points, center_points[[1, 2, 7]] + [-0.6 * sign, 0, 0.7]])

        def basis(p):
            k = np.exp(-0.5 * cdist(p, center_points, 'sqeuclidean') / 1.16**2)
            return k / np.maximum(1, k.sum(1, keepdims=True)) * support(p)[:, None]

        blocks, goals = [], []
        for s, (xy, pts, conf) in zip(samples, measurements):
            if s.sign != sign:
                continue
            c = cams[s.i]
            h = s.box[3] - s.box[1]
            J = np.stack(
                [(project(pts + a, c) - project(pts, c)) / 0.01 for a in np.eye(3) * 0.01], -1
            )
            if abs(c[0]) < 50:
                J[:, :, 2] = 0
            if abs(c[0]) > 65:
                J[:, :, 0] = 0
            residual = s.target - xy
            weights = (
                conf
                * np.minimum(1, 0.11 * h / np.maximum(np.linalg.norm(residual, axis=1), 0.01))
                ** 0.5
            )
            weights[14:20] *= 1.38
            weights[35:50] *= 1.14
            weights /= c[3]
            block = np.einsum('iac,ij,i->iacj', J, basis(pts), weights)
            blocks.append(block.reshape(len(pts) * 2, -1))
            goals.append((residual * weights[:, None]).ravel())
        if not blocks:
            continue
        A = np.vstack(blocks)
        beta = np.linalg.solve(A.T @ A + np.eye(A.shape[1]) * 0.86, A.T @ np.hstack(goals))
        delta[ids] = basis(v[ids]) @ beta.reshape(3, -1).T
    return delta


def lobule(v, cams, samples, project):
    """Match the lower silhouette, which can still be pointed with correct 2D centroids."""
    move = np.zeros_like(v)
    for sign, ids in RIM.items():
        root = v[ids[6]]
        near = np.flatnonzero((np.linalg.norm(v - root, axis=1) < 2.06) & (support(v) > 0.25))
        if not len(near):
            continue
        pts = v[near]
        corrections = []
        for sample in samples:
            c = cams[sample.i]
            if sample.sign != sign or abs(c[0]) < 64 or min(sample.weights[14:20]) < 0.35:
                continue
            u, w = project(pts, c).T
            arc = sample.target[12:20]
            x, y = -sign * arc[:, 0], arc[:, 1]
            if (np.diff(x) < 0.5).any() or np.argmax(y) not in (4, 5, 6):
                continue
            # Compare parallel vertical lines in the calibrated image. The envelope
            # should use the bottom skin, never the nearby cheek or the back of the jaw.
            grid = np.linspace(x[0], x[-1], 35)
            radius = c[3] * 0.16
            envelope = (w[:, None] - 0.5 * ((-sign * u[:, None] - grid) / radius) ** 2).max(0)
            error = (envelope - np.interp(grid, x, y)) / c[3]
            # Remove the camera's constant vertical bias. This pass only
            # rounds the tip relative to the already fitted lobe.
            error -= np.mean(error)
            delta = np.interp(-sign * u, grid, error.clip(-0.29, 0.34))
            vis = smooth((w - y.max() + c[3] * 1.8) / (c[3] * 1.6))
            corrections.append(delta * vis)
        if corrections:
            weight = smooth((2.06 - np.linalg.norm(pts - root, axis=1)) / 1.1) * support(pts)
            move[near, 1] = weight * np.median(corrections, axis=0)
    return move


def fit_detail(d, v, tri, cams, project, protect, *, texture_map=None):
    from tools.heads.ear_landmarks import rt, session

    if texture_map is not None:
        texture_map.unlink(missing_ok=True)
    opt = rt.SessionOptions()
    opt.intra_op_num_threads = 2
    net = session(opt)
    if net is None:
        return v, dict(views=[], reason='missing')
    samples = observe(net, d, v, cams, project)
    if not samples:
        return v, dict(views=[], reason='visibility')
    ao = geo.ambient(v, normals(v, tri), tri)
    current = measure_model(net, v, tri, cams, project, ao, samples)
    rows = [
        (s, r)
        for s, r in zip(samples, current)
        if r is not None
        and (r[2] > 0.2).sum() > 32
        and np.median(np.linalg.norm(s.target - r[0], axis=1)) < 0.22 * (s.box[3] - s.box[1])
    ]
    if not rows:
        return v, dict(views=[], reason='confidence')
    samples, current = zip(*rows)

    def score(data):
        return np.array([np.linalg.norm(s.target - a[0], axis=1) for s, a in zip(samples, data)])

    before = best = score(current)
    q = v
    for _ in range(3):
        step = displacement(q, cams, project, samples, current)
        improved = False
        for amt in (1.0, 0.7, 0.4):
            mv = q + step * amt - v
            mv /= np.maximum(1, np.linalg.norm(mv, axis=1, keepdims=True) / 0.86)
            proposal = protect(v + mv)
            if np.max(abs(proposal - q)) < 0.01:
                break
            trial = measure_model(net, proposal, tri, cams, project, ao, samples)
            if any(row is None for row in trial):
                continue
            error = score(trial)
            if error.mean() < best.mean() - 0.035 and np.all(error.mean(1) <= before.mean(1)):
                q, best, current = proposal, error, trial
                improved = True
                break
        if not improved:
            break
    step = lobule(q, cams, samples, project)
    lobe = 0
    if np.max(abs(step)) > 0.02:
        for gain in (1.0, 0.6, 0.3):
            mv = q + step * gain - v
            mv /= np.maximum(1, np.linalg.norm(mv, axis=1, keepdims=True) / 0.86)
            proposal = protect(v + mv)
            trial = measure_model(net, proposal, tri, cams, project, ao, samples)
            if any(row is None for row in trial):
                continue
            error = score(trial)
            if (
                np.all(error.mean(1) <= before.mean(1))
                and error.mean() < best.mean() + 0.04
                and error[:, 14:20].mean() < best[:, 14:20].mean()
            ):
                q, best, current, lobe = proposal, error, trial, gain
                break
    if texture_map is not None:
        import json

        payload = [
            dict(
                view=s.i,
                box=s.box.tolist(),
                model=r[0].tolist(),
                photo=s.target.tolist(),
                weight=r[2].tolist(),
            )
            for s, r in zip(samples, current)
        ]
        texture_map.write_text(json.dumps(payload))
    records = []
    for s, a, b in zip(samples, before, best):
        records.append(
            dict(
                view=s.i,
                side=s.sign,
                box=s.box.tolist(),
                before=float(a.mean()),
                after=float(b.mean()),
                lobe_before=float(a[14:20].mean()),
                lobe_after=float(b[14:20].mean()),
                inner_before=float(a[20:].mean()),
                inner_after=float(b[20:].mean()),
            )
        )
    return q, dict(
        views=records,
        lobule_gain=lobe,
        mean_before=float(before.mean()),
        mean_after=float(best.mean()),
        max_shift_mm=float(10 * np.linalg.norm(q - v, axis=1).max()),
    )


def final_pass(d, surface, tri, cameras, project):
    """Use the final camera poses. Keep well-constrained face and scalp outside the solve."""
    from tools.heads.ear_skin import ear_surface
    from tools.heads.solve import areas
    from tools.phase3 import live, fit

    gate = ear_surface(geo.template()[0] - fit.OFFSET, tri)[:, None]
    base = areas(surface, tri)
    fixed = live.anchors(surface)

    def limit(proposal):
        delta = (proposal - surface) * gate
        delta /= np.maximum(1, np.linalg.norm(delta, axis=1, keepdims=True) / 0.32)
        for t in (1, 0.75, 0.5, 0.25):
            trial = surface + t * delta
            ratio = (base * areas(trial, tri)).sum(1) / (base**2).sum(1)
            if ratio.min() > 0.72 and np.array_equal(fixed, live.anchors(trial)):
                return trial
        return surface

    path = d / 'ear-final.json'
    result, info = fit_detail(d, surface, tri, cameras, project, limit, texture_map=path)
    if info.get('views') and info['mean_after'] < info['mean_before'] - 0.035:
        path.replace(d / 'ear-alignment.json')
        return result, info
    path.unlink(missing_ok=True)
    return surface, None
