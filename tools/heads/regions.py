"""Rank decoded identities by facial region, then test bounded local transfers."""

import numpy as np
from tools.phase3.live import anchors
from tools.heads.solve import project, surface

GROUPS = {'eyes': slice(36, 48), 'nose': slice(27, 36), 'mouth': slice(48, 68), 'jaw': slice(3, 14)}


def scores(marks, cams, obs, weights):
    errors = np.stack(
        [
            np.linalg.norm(project(marks, c) - uv, axis=1)
            for c, (uv, w) in zip(cams, obs, strict=True)
        ]
    )
    confidence = np.array([w * w for uv, w in obs]) * np.asarray(weights)[:, None]
    return {
        name: float(np.average(errors[:, sl], weights=confidence[:, sl]))
        for name, sl in GROUPS.items()
        if confidence[:, sl].sum() > 0
    }


def rank(pool, camera, obs, weights, profiles, tri, progress):
    tables = {k: [] for k in GROUPS}
    for index, (name, v) in enumerate(pool.items()):
        if index % 32 == 0:
            progress(f'Verrataan silmiä, nenää, suuta ja leukaa {index + 1}/{len(pool)}')
        p = anchors(v)
        cams = [camera(p, i) for i in range(len(obs))]
        local = scores(p, cams, obs, weights)
        # Compare the same rows near the reference nose for every candidate.
        nose = []
        for i, (edge, ok) in profiles.items():
            uv = obs[i][0]
            lo, hi = np.sort(uv[[28, 33], 1])
            rows = ok & (np.arange(len(edge)) * 0.5 > lo) & (np.arange(len(edge)) * 0.5 < hi)
            if rows.sum() < 24:
                continue
            _, x, visible = surface(v, cams[i], tri, i)
            nose.append(np.where(visible, abs(edge - x), 20)[rows].clip(0, 20).mean())
        if nose and 'nose' in local:
            local['nose'] = 0.45 * local['nose'] + 0.55 * float(np.mean(nose))
        for key, value in local.items():
            tables[key].append((value, name))
    return {
        k: [dict(name=name, score=cost) for cost, name in sorted(rows)[:6]]
        for k, rows in tables.items()
        if rows
    }


def masks(v):
    x, y, z = v.T
    r = abs(x)

    def window(cx, cy, rx, ry):
        t = np.clip(1 - ((r - cx) / rx) ** 2 - ((y - cy) / ry) ** 2, 0, 1)
        return t * t * (3 - 2 * t) * np.clip((z - 4.8) / 2.5, 0, 1)

    return dict(
        eyes=window(3.2, 6.8, 2.95, 2.05),
        nose=window(0, 3.8, 2.6, 2.65),
        mouth=window(0, 0.15, 4.35, 2.25),
        jaw=window(0, -2.9, 7.0, 2.5) * np.clip((z - 5.8) / 1.8, 0, 1),
    )


def refine(v, options, obs, cams, tri, profiles, graph, unstable, evaluate, metrics, sample):
    from tools.heads.precision import regional_errors

    pool, tables, weights = options
    log = {'candidates': tables, 'accepted': {}}
    regions = masks(v)
    current = v
    for key, rows in tables.items():
        local = scores(anchors(current), cams, obs, weights)
        proposals = []
        # Estimate local weights in the span of region finalists. Relative
        # fields remove the common bias of raw heads against a polished one.
        fields = []
        for row in rows:
            donor = pool[row['name']]
            # Feather broad shape differences. Keep the recipient's fine detail.
            delta = donor - current
            for _ in range(5):
                delta = 0.4 * delta + 0.6 * (graph @ delta)
            delta *= regions[key][:, None]
            delta /= np.maximum(1, np.linalg.norm(delta, axis=1, keepdims=True) / 0.36)
            fields.append(delta)
        fields = np.stack(fields)
        modes = fields - fields.mean(axis=0)
        sl = GROUPS[key]
        marks = anchors(current)[sl]
        targets, design = [], []
        steps = [anchors(current + mode)[sl] - marks for mode in modes]
        for c, (uv, w), balance in zip(cams, obs, weights, strict=True):
            xy = project(marks, c)
            # Use the gradient of the robust reprojection error. Avoid letting
            # one distant landmark dominate a nearly aligned lip or eye.
            distance = np.linalg.norm(uv[sl] - xy, axis=1)
            wt = w[sl, None] * np.sqrt(balance / np.maximum(0.35, distance[:, None]))
            targets.append(((uv[sl] - xy) * wt).ravel())
            design.append(
                np.stack(
                    [((project(marks + 0.01 * step, c) - xy) * 100 * wt).ravel() for step in steps],
                    axis=1,
                )
            )
        A, b = np.vstack(design), np.hstack(targets)
        coeff = np.linalg.solve(A.T @ A + np.eye(len(rows)) * 2.5, A.T @ b)
        coeff = np.clip(coeff, -0.4, 0.4)
        blend = np.einsum('i,ijk->jk', coeff, modes)
        blend /= max(1, np.linalg.norm(blend, axis=1).max() / 0.115)
        variants = [
            (row['name'], field, (0.32, 0.18, 0.09))
            for row, field in zip(rows, fields, strict=True)
        ]
        variants.append(('blend', blend, (1.0, 0.75, 0.5, 0.25)))
        if profiles and key in ('nose', 'jaw', 'mouth'):
            # Separate lateral discrepancies from an already accurate profile.
            variants.append(('lateral', blend * np.array([1.0, 0.0, 0.0]), (1.0, 0.5)))
        for label, delta, fractions in variants:
            for fraction in fractions:
                q = current + fraction * delta
                val = scores(anchors(q), cams, obs, weights)
                gain = local[key] - val[key]
                if gain < 0.008 or any(val[k] > local[k] + 0.025 for k in local):
                    continue
                proposals.append((gain, label, fraction, q))
        best = None
        for gain, name, fraction, q in sorted(proposals, key=lambda x: -x[0])[:8]:
            if unstable(q).any():
                continue
            checks = regional_errors(q, cams, obs, tri, profiles)
            if any(checks.get(k, np.inf) > metrics[k] + 0.025 for k in metrics if k != 'photo'):
                continue
            value = gain + metrics.get('profile', 0) - checks.get('profile', 0)
            if value > 0.005 and (not best or value > best[0]):
                best = value, q, name, fraction
        if best:
            _, q, name, fraction = best
            check, _, photo = evaluate(q, cams)
            if (
                photo['error'] > sample['error'] * 1.005 + 0.00001
                or photo['support'] < sample['support'] * 0.99
            ):
                continue
            log['accepted'][key] = dict(
                name=name,
                coefficients=coeff.tolist() if name in ('blend', 'lateral') else None,
                fraction=fraction,
                before=local[key],
                after=scores(anchors(q), cams, obs, weights)[key],
                maxMm=float(10 * np.linalg.norm(q - current, axis=1).max()),
            )
            current, metrics, sample = q, check, photo
    return current, metrics, sample, log
