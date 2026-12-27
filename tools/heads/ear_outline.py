"""Refine the free helix and lobule using the actual ear silhouettes in near-frontal views."""

import json
import numpy as np
from PIL import Image
from scipy.spatial.distance import cdist
from scipy.ndimage import label
from studio import geometry as geo
from tools.phase3 import fit
from tools.heads.ears import RIM
from tools.heads.ear_skin import ear_surface
from tools.heads.pinna import support
from tools.experts.eyes.aperture import deformation


def outline(mask, box, sign):
    """Use only the detected component inside the landmarker-verified bounds."""
    labels, _ = label(np.isin(mask, [7, 8]))
    x, y, r, b = np.rint(np.array(box) * len(mask) / 384).astype(int).clip(0, len(mask))
    patch = labels[y:b, x:r]
    if np.count_nonzero(patch) < 180:
        return
    loc = np.bincount(patch.ravel())[1:].argmax() + 1
    j, i = np.where(labels == loc)
    if min(j) <= 0 or min(i) <= 0 or max(j) + 1 >= len(mask) or max(i) + 1 >= len(mask):
        return
    if not (0.92 * (b - y) <= np.ptp(j) + 1 <= 1.08 * (b - y)):
        return
    xy = (np.column_stack((i, j)) + 0.5) * 384 / len(mask)
    # Supporting lines of the outer convex rim, including the underside of the lobe.
    theta = np.linspace(-1.36, 1.56, 43)
    dirs = np.column_stack((sign * np.cos(theta), np.sin(theta)))
    return dirs, (xy @ dirs.T).max(0) + 0.33


def refine(d, v, tri, cams, project, conservative=False):
    cams = np.asarray(cams)
    path = d / 'ear-alignment.json'
    if not path.exists():
        return v, None
    rows = json.loads(path.read_text())
    gate = ear_surface(geo.template()[0] - fit.OFFSET, tri) * support(v)
    initial = v.copy()
    results = []
    envelopes = []
    for sign in (-1, 1):
        ids = np.flatnonzero((v[:, 0] * sign > 0) & (gate > 0.0))
        if not len(ids):
            continue
        rim = gate[ids] > 0.75
        if not rim.any():
            continue
        samples = []
        for rec in rows:
            i = rec['view']
            box = rec['box']
            if i >= len(cams) or abs(cams[i, 0]) > 16 or abs(cams[i, 2]) > 12:
                continue
            if abs(
                np.mean(rec['model'], axis=0)[0] - project(v[RIM[sign]], cams[i])[:, 0].mean()
            ) > 0.51 * (box[3] - box[1]):
                continue
            if np.median(rec['weight']) < 0.32:
                continue
            with Image.open(d / f'mask{i}.png') as im:
                target = outline(np.asarray(im), box, sign)
            if target is None:
                continue
            dirs, goal = target
            err = goal - (project(v[ids[rim]], cams[i]) @ dirs.T).max(0)
            if abs(err).mean() > 0.095 * (box[3] - box[1]) or abs(err).max() > 0.19 * (
                box[3] - box[1]
            ):
                continue
            samples.append((i, dirs, goal))
        if conservative and len({s[0] for s in samples}) < 2:
            continue
        if not samples:
            continue
        knots = v[RIM[sign]]
        w = np.exp(-0.5 * cdist(v[ids], knots, 'sqeuclidean') / 0.84**2)
        basis = w / np.maximum(1, w.sum(1, keepdims=True)) * gate[ids, None]

        def errors(q):
            return np.array(
                [
                    goal - (project(q[ids[rim]], cams[i]) @ dirs.T).max(0)
                    for i, dirs, goal in samples
                ]
            )

        before = errors(v)
        blocks = []
        goals = []
        for (i, dirs, goal), err in zip(samples, before):
            c = cams[i]
            pts = v[ids[rim]]
            uv = project(pts, c)
            sel = (uv @ dirs.T).argmax(0)
            J = np.stack(
                [(project(pts + axis, c) - uv) / 0.01 for axis in np.eye(3)[:2] * 0.01], -1
            )
            deriv = np.einsum('ijk,ij->ik', J[sel], dirs)
            block = np.einsum('ik,ij->ikj', deriv, basis[rim][sel])
            blocks.append(block.reshape(len(err), -1) / c[3])
            goals.append(np.clip(err / c[3], -0.38, 0.38))
        A = np.vstack(blocks)
        beta = np.linalg.solve(A.T @ A + np.eye(A.shape[1]) * 0.36, A.T @ np.hstack(goals))
        diff = basis @ beta.reshape(2, -1).T
        diff /= np.maximum(1, np.linalg.norm(diff, axis=1, keepdims=True) / 0.32)
        # Diffuse changes in the narrow attachment zone, where the surface
        # can turn sharply even across a single template edge.
        edges = tri[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
        i, j = edges[np.isin(edges[:, 0], ids)].T
        lengths = np.maximum(np.linalg.norm(v[i] - v[j], axis=1), 1e-6)
        field = np.zeros_like(v)
        field[ids, :2] = diff
        for _ in range(32):
            change = field[i] - field[j]
            ratio = np.linalg.norm(change, axis=1) / lengths
            correction = 0.24 * np.clip(1 - 0.205 / np.maximum(ratio, 1e-8), 0, 1)
            np.add.at(field, i, -change * correction[:, None])
        diff = field[ids, :2]
        for amt in [1, 0.8, 0.6, 0.4, 0.2]:
            trial = v.copy()
            trial[ids, :2] += diff * amt
            stats = deformation(v, trial, tri, v)
            if not (
                stats['retention'] > 0.69
                and stats['min_edge'] > 0.73
                and stats['max_edge'] < 1.33
                and stats['max_angle'] < 22
                and stats['max_mm'] < 3.3
                and stats['max_anchor_mm'] < 1e-6
            ):
                continue
            after = errors(trial)
            if (abs(after).mean(1) > abs(before).mean(1) + 0.04).any() or abs(after).mean() > abs(
                before
            ).mean() - 0.08:
                continue
            envelopes.append((ids[rim], samples, before))
            results.append(
                dict(sign=sign, views=[s[0] for s in samples], before=float(abs(before).mean()))
            )
            v = trial
            break
    if not results:
        return initial, None
    return joint(initial, v, tri, gate, cams, project, rows, path, results, envelopes)


def joint(start, outline, tri, gate, cams, project, rows, path, results, envelopes):
    """Keep the silhouette gain only if the independent landmark fit also improves."""
    from tools.heads import pinna
    from tools.heads.ear_landmarks import rt, session

    options = rt.SessionOptions()
    options.intra_op_num_threads = 2
    net = session(options)
    if net is None:
        return start, None
    observations = []
    for r in rows:
        center = np.array(r['model']).mean(0)
        sign = min(
            (-1, 1),
            key=lambda side: np.linalg.norm(
                project(start[RIM[side]], cams[r['view']]).mean(0) - center
            ),
        )
        observations.append(
            pinna.Sample(
                r['view'], sign, np.array(r['box']), np.array(r['photo']), np.array(r['weight'])
            )
        )

    def evaluate(q):
        ao = geo.ambient(q, pinna.normals(q, tri), tri)
        measurements = pinna.measure_model(net, q, tri, cams, project, ao, observations)
        if any(m is None for m in measurements):
            return None, None
        err = np.array(
            [np.linalg.norm(s.target - m[0], axis=1) for s, m in zip(observations, measurements)]
        )
        return measurements, err

    _, base = evaluate(start)
    if base is None:
        return start, None
    seed = start + 0.76 * (outline - start)
    fitted, _ = evaluate(seed)
    if fitted is None:
        return start, None
    correction = pinna.displacement(seed, cams, project, observations, fitted) * gate[:, None]
    allowed = {r['sign'] for r in results}
    for side in (-1, 1):
        if side not in allowed:
            correction[start[:, 0] * side > 0] = 0
    edges = tri[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    i, j = edges[gate[edges[:, 0]] > 0].T
    lengths = np.maximum(np.linalg.norm(start[i] - start[j], axis=1), 1e-6)
    best = None
    for gain in (0.88, 0.65, 0.46, 0.28):
        delta = seed - start + gain * correction
        for _ in range(24):
            diff = delta[i] - delta[j]
            ratio = np.linalg.norm(diff, axis=1) / lengths
            np.add.at(
                delta,
                i,
                -diff * (0.22 * np.clip(1 - 0.175 / np.maximum(ratio, 1e-8), 0, 1))[:, None],
            )
        trial = start + delta
        checks = deformation(start, trial, tri, start)
        if not (
            checks['retention'] > 0.60
            and checks['min_edge'] > 0.68
            and checks['max_edge'] < 1.38
            and checks['max_angle'] < 26
            and checks['max_mm'] < 3.25
            and checks['max_anchor_mm'] < 1e-6
        ):
            continue
        means = []
        for ids, views, before in envelopes:
            after = np.array(
                [goal - (project(trial[ids], cams[i]) @ dirs.T).max(0) for i, dirs, goal in views]
            )
            if abs(after).mean() >= abs(before).mean() - 0.04 or np.any(
                abs(after).mean(1) > abs(before).mean(1) + 0.09
            ):
                break
            means.append(float(abs(after).mean()))
        if len(means) != len(results):
            continue
        updated, err = evaluate(trial)
        if (
            err is None
            or err.mean() > base.mean() - 0.035
            or err[:, 20:].mean() > base[:, 20:].mean()
            or err[:, 14:20].mean() > base[:, 14:20].mean()
        ):
            continue
        if np.any(err.mean(1) > base.mean(1) + 0.32):
            continue
        cost = err.mean() + 0.58 * np.mean(means)
        if best is None or cost < best[0]:
            best = (cost, trial, means, updated, err, checks)
    if best is None:
        return start, None
    _, trial, means, obs, errors, checks = best
    for r, m in zip(rows, obs):
        r['model'] = m[0].tolist()
    path.write_text(json.dumps(rows))
    for record, value in zip(results, means):
        record['after'] = value
    return trial, dict(
        outlines=results,
        **checks,
        points_before=float(base.mean()),
        points_after=float(errors.mean()),
        inner_before=float(base[:, 20:].mean()),
        inner_after=float(errors[:, 20:].mean()),
        lobule_before=float(base[:, 14:20].mean()),
        lobule_after=float(errors[:, 14:20].mean()),
    )
