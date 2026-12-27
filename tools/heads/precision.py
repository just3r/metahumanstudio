"""Refine a common neutral surface against all cameras, retaining the best valid pass."""

import json

import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree

from studio.search import directions
from tools.heads.photometry import Reprojection
from tools.heads.solve import areas, project, surface
from tools.phase3 import fit
from tools.phase3.live import anchors


def regional_errors(v, cams, obs, tri, profiles):
    marks = anchors(v)
    groups = {
        'face': slice(68),
        'eyes': slice(36, 48),
        'mouth': slice(48, 60),
        'nose': slice(27, 36),
        'chin': slice(6, 11),
        'brows': slice(17, 27),
    }
    values = {k: [] for k in groups}
    values['profile'] = []
    for i, (c, (uv, w)) in enumerate(zip(cams, obs, strict=True)):
        err = np.linalg.norm(project(marks, c) - uv, axis=1)
        for key, ids in groups.items():
            if w[ids].sum() > 0:
                values[key].append(np.average(err[ids], weights=w[ids] ** 2))
        if i in profiles:
            edge, valid = profiles[i]
            _, x, ok = surface(v, c, tri, i)
            if np.count_nonzero(valid & ok) > 60:
                values['profile'].append(np.mean(np.abs(edge - x)[valid & ok]))
    return {k: float(np.mean(d)) for k, d in values.items() if d}


def loss(metrics):
    weights = dict(
        face=1.0, eyes=0.19, nose=0.21, mouth=0.19, chin=0.08, brows=0.018, profile=0.35, photo=6
    )
    return sum(weights[k] * v for k, v in metrics.items())


def directions3d(p, c):
    xy = project(p, c)
    return np.stack([(project(p + h, c) - xy) * 1000 for h in np.eye(3) * 0.001], -1)


def correction(v, camset, obs, radius, profile, tri, balance):
    """Solve local 3D displacements, damp unobserved directions and blend into nearby skin."""
    p = anchors(v)
    A = np.zeros((len(p), 3, 3))
    b = np.zeros((len(p), 3))
    for c, (uv, w), strength in zip(camset, obs, balance, strict=True):
        e = uv - project(p, c)
        w2 = w**2 / np.sqrt(1 + (np.linalg.norm(e, axis=1) / 1.8) ** 2)
        # A silhouette landmark can slide along the chin as the camera turns.
        # With enough views, favour agreement over a single outlying profile.
        if len(camset) >= 3:
            w2[8] = 1.0 / np.hypot(0.20, np.linalg.norm(e[8]))
        w2 *= strength
        J = directions3d(p, c) / c[3]
        jt = J.transpose(0, 2, 1) * w2[:, None, None]
        A += jt @ J
        b += (jt @ (e / c[3])[:, :, None])[:, :, 0]
    change = np.linalg.solve(A + np.eye(3) * (0.26 + 0.08 * sum(balance)), b[:, :, None])[:, :, 0]
    # Do not let a single silhouette determine depth or collapse the eyelid.
    change /= np.maximum(1, np.linalg.norm(change, axis=1, keepdims=True) / 0.094)
    dist, ix = cKDTree(p).query(v, k=7)
    weights = np.exp(-0.5 * (dist / radius) ** 2)
    shift = np.sum(change[ix] * weights[:, :, None], axis=1) / (
        0.48 + weights.sum(1, keepdims=True)
    )
    for i, (edge, valid) in profile.items():
        c = camset[i]
        points, x, visible = surface(v, c, tri, i)
        ok = visible & valid & (np.abs(x - edge) < 5)
        if ok.sum() < 60:
            continue
        tree = cKDTree(points[ok])
        distance, idx = tree.query(v, k=10)
        wt = np.exp(-0.5 * (distance / 0.54) ** 2)
        dd = (edge - x)[ok] * np.sign(fit.YAW[i]) / c[3]
        fraction = balance[i] / sum(balance[j] for j in profile)
        shift[:, 2] += 0.64 * fraction * (np.sum(wt * dd[idx], 1) / (wt.sum(1) + 2))
    if len(camset) >= 3:
        # Maintain one coherent chin tip, even on the finest pass.
        blend = np.exp(-0.5 * (np.linalg.norm(v - p[8], axis=1) / 0.85) ** 2)
        shift += blend[:, None] * (change[8] - shift)
    return shift


def ratios(ref, changed):
    return np.sum(ref * changed, 1) / np.maximum(1e-20, np.sum(ref * ref, 1))


def stress_tests(d, v, tri):
    from tools.heads.expressions import transfer

    result, _, delta, _, _ = transfer(d, v, tri)
    names = result['names']
    for keys, weight in [
        (('jawOpen',), 0.32),
        (('mouthSmileLeft', 'mouthSmileRight'), 0.4),
        (('eyeBlinkLeft', 'eyeBlinkRight'), 0.38),
        (('mouthFunnel',), 0.55),
    ]:
        m = sum(delta[names.index(key)] for key in keys) * weight
        yield m, areas(v + m, tri)


def refine(
    d,
    initial,
    reference,
    previous,
    camera,
    obs,
    tri,
    profiles,
    quality,
    progress,
    face_depth=False,
    regional=None,
    prior_cams=None,
):
    size, limit = (1024, 10) if quality == 'ultra' else (2048, 20)
    if face_depth:
        limit *= 2
    photos = Reprojection(d, len(obs), size)

    def evaluate(v, fixed=None):
        cams = camera(v) if fixed is None else fixed
        measurement = photos.measure(v, cams, tri)
        metrics = regional_errors(v, cams, obs, tri, profiles)
        if len(obs) > 1:
            metrics.update(photo=measurement['error'])
        return metrics, cams, measurement

    current = initial
    metrics, cams, sample = evaluate(current)
    report = dict(
        quality=quality,
        grid=size,
        sourcePixels=photos.native,
        initial=metrics,
        passes=[],
        usedPrevious=False,
        motionChecks=['jawOpen', 'smile', 'blink', 'funnel'],
    )
    if previous is not None:
        old, c0, s0 = evaluate(previous)
        if prior_cams is not None:
            saved, _, reprojection = evaluate(previous, prior_cams)
            if loss(saved) <= loss(old):
                old, c0, s0 = saved, prior_cams, reprojection
                report['priorCalibration'] = True
        report['previous'] = old
        # The previous solution of these same photos can be a better starting point.
        if loss(old) <= loss(metrics) or any(
            metrics[k] > value * 1.11 + 0.045 for k, value in old.items() if k != 'photo'
        ):
            current = reference = previous
            metrics, cams, sample = old, c0, s0
            report['usedPrevious'] = True
    origin = current.copy()
    frozen = face_depth or report['usedPrevious'] and report.get('priorCalibration', False)
    start = metrics
    ref = areas(reference, tri)
    neutral = areas(origin, tri)
    stress = list(stress_tests(d, origin, tri))
    _, y, z = origin.T
    # Keep body seam, hidden scalp and thin inner mucosa stable.
    support = (
        np.clip((y + 7) / 3, 0, 1) * np.clip((z - 1.6) / 3, 0, 1) * np.clip((14.6 - y) / 3, 0, 1)
    )
    i, j = tri.ravel(), np.roll(tri, 1, 1).ravel()
    graph = sparse.csr_matrix((np.ones(len(i)), (i, j)), shape=(len(origin), len(origin)))
    graph = graph + graph.T
    graph = sparse.diags(1 / np.maximum(graph.sum(1).A.ravel(), 1)) @ graph

    def unstable(q):
        n = areas(q, tri)
        bad = (ratios(ref, n) <= 0.36) | (ratios(neutral, n) < 0.67)
        for delta, area in stress:
            bad |= ratios(area, areas(q + delta, tri)) < 0.43
        return bad

    def keep(q):
        # Atomic checkpoint also survives a cancelled or interrupted worker.
        with (d / 'best.tmp').open('wb') as f:
            np.savez(f, vertices=q, score=loss(metrics), cameras=cams)
        (d / 'best.tmp').replace(d / 'best.npz')

    keep(origin)
    if regional:
        from tools.heads.regions import refine as refine_regions

        progress('Tarkistetaan paikalliset muodot kaikissa kuvissa ja ilmeissä')
        current, metrics, sample, report['regions'] = refine_regions(
            current, regional, obs, cams, tri, profiles, graph, unstable, evaluate, metrics, sample
        )
        if report['regions']['accepted']:
            frozen = True
            keep(current)
    radii = [1.10, 0.72, 0.46, 0.32] if quality == 'max' else [1.10, 0.55]
    level = 0
    for it in range(limit):
        progress(f'Pintavertailu {it + 1}/{limit} · {size} px')
        radius = radii[level]
        shift = correction(current, cams, obs, radius, profiles, tri, sample['balance'])
        photo = photos.gradient(current, sample)
        for _ in range(6):
            photo = graph @ photo
        shift += 0.45 * photo
        shift = shift * support[:, None]
        for _ in range(2):
            shift = 0.48 * shift + 0.52 * (graph @ shift)
        shift[support == 0] = 0
        # A thin eyelid or a tight lip corner can otherwise stop refinement
        # everywhere. Freeze only the problematic patch and feather its rim.
        bad = unstable(current + shift)
        if bad.any():
            pinned = np.zeros(len(current))
            pinned[tri[bad].ravel()] = 1
            for _ in range(5):
                pinned = np.maximum(pinned, graph @ pinned)
            shift *= (1 - pinned[:, None]) ** 2
        record = dict(step=it + 1, radius=radius, scale=0, score=loss(metrics))
        for scale in [1, 0.5, 0.2, 0.08]:
            q = current + scale * shift
            delta = q - origin
            q = origin + delta / np.maximum(
                1, np.linalg.norm(delta, axis=1, keepdims=True) / (0.32 if face_depth else 0.155)
            )
            if unstable(q).any():
                continue
            check, c1, s1 = evaluate(q, cams if frozen else None)
            if set(check) != set(metrics) or loss(check) >= loss(metrics) - 0.00008:
                continue
            if any(check[k] > start[k] * 1.035 + 0.014 for k in start if k != 'photo'):
                continue
            if (
                s1['support'] < sample['support'] * 0.96
                or s1['error'] > sample['error'] * 1.018 + 0.00005
            ):
                continue
            current, metrics, cams, sample = q, check, c1, s1
            keep(q)
            record.update(score=loss(metrics), scale=scale)
            break
        report['passes'].append(record)
        if not record['scale'] or it + 1 >= (level + 1) * (limit // len(radii)):
            level += 1
            if level == len(radii):
                break
    from tools.heads.alar import refine as fit_alar

    progress('Sovitetaan nenänsiivet näkyviin sierainaukkoihin')
    shaped, report['alar'] = fit_alar(d, current, cams, tri, reference)
    if report['alar']['scale']:
        metrics, cams, sample = evaluate(shaped, cams if frozen else None)
        current = shaped
        keep(current)
    from tools.heads.nose import refine as fit_nose

    progress('Verrataan sierainten muotoa, nenänkärkeä ja väliseinää kuviin')
    shaped, detail = fit_nose(d, current, cams, tri, profiles, unstable, obs)
    report['noseDetail'] = detail
    if detail['scale']:
        # Preserve the camera calibrated from the entire face. Refitting
        # it to shifted nostril rims can move the unrelated jaw and eyes.
        check, calibrated, measured = evaluate(shaped, cams)
        if (
            all(
                check.get(k, np.inf) <= metrics[k] + limit
                for k, limit in [
                    ('face', 0.08),
                    ('nose', 0.18),
                    ('eyes', 0.08),
                    ('mouth', 0.08),
                    ('chin', 0.10),
                ]
                if k in metrics
            )
            and check.get('profile', 0) <= metrics.get('profile', 0) + 0.025
        ):
            current, metrics, cams, sample = shaped, check, calibrated, measured
            keep(current)
        else:
            detail.update(scale=0.0, rejected='landmarks')
    if face_depth:
        from tools.heads.aperture_fit import refine as fit_openings

        progress('Sovitetaan sierainaukkojen sijainti ja kaarevuus')

        def acceptable(q):
            check = regional_errors(q, cams, obs, tri, profiles)
            return all(
                check.get(k, np.inf)
                <= value + {'face': 0.08, 'nose': 0.18, 'profile': 0.025}.get(k, 0.04)
                for k, value in metrics.items()
                if k != 'photo'
            )

        shaped, rims = fit_openings(
            d, current, cams, tri, stress, unstable, acceptable, neutral, ref
        )
        if rims['scale']:
            check, _, photo = evaluate(shaped, cams)
            if (
                photo['error'] <= sample['error'] * 1.018 + 0.00005
                and photo['support'] >= sample['support'] * 0.96
            ):
                current, metrics, sample = shaped, check, photo
                keep(current)
            else:
                rims.update(scale=0.0, rejected='photo')
        report['openings'] = rims
    report.update(
        final=metrics,
        accepted=sum(bool(p['scale']) for p in report['passes']),
        directions=directions([c[0] for c in cams], [c[1] for c in cams], primary=0),
        visible=sample['support'],
        shiftMm=float(np.linalg.norm(current - origin, axis=1).max() * 10),
        area=float(ratios(ref, areas(current, tri)).min()),
    )
    np.save(d / 'lighting.npy', sample['lamps'], allow_pickle=False)
    (d / 'precision.json').write_text(json.dumps(report, indent=2, allow_nan=False))
    return current, report, cams
