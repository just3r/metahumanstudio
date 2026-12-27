"""Perspective bundle fitting in centimetres, with visibility-aware profile refinement."""

import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.optimize import least_squares

from studio import geometry as geo
from tools.phase3 import fit, live
from tools.phase3.fit import OFFSET, PIVOT, rot


def project(p, c):
    a = (p - PIVOT) @ rot(c).T
    return (a[:, :2] * [c[3], -c[3]] + c[4:6] - c[7:9]) / np.maximum(
        0.15, 1 - a[:, 2:] * c[3] / c[6]
    ) + c[7:9]


def calibrate(p, i, pair, rec, fixed=None, focal_scale=1):
    uv, w = pair
    start = fit.camera(p, i, pair)
    center = rec['center']
    factor = np.hypot(*rec['size']) / np.hypot(36, 24) * 384 / rec['crop']['size']
    f0 = fixed * factor if fixed else max(start[3] * 127, factor * 30) * focal_scale
    # A too-short manual lens may put the model behind the optical centre.
    if f0 / start[3] < 12:
        raise ValueError(f'Kuvan {i + 1} polttoväli ei sovi tähän rajaukseen.')

    def pack(a):
        return np.r_[a[:6], f0 if fixed else f0 * np.exp(a[6]), center]

    def residual(a):
        e = (project(p, pack(a)) - uv) * w[:, None]
        return np.r_[
            e.ravel(),
            (a[:4] - start[:4]) / [3.0, 4.0, 4.0, 0.04 * start[3]],
            0 if fixed else 9 * a[6],
        ]

    init = start if fixed else np.r_[start, 0.0]
    sol = least_squares(
        residual,
        init,
        loss='soft_l1',
        f_scale=3.4,
        max_nfev=18,
        bounds=(
            [-180, -85, -100, 1, -1200, -1200] + ([] if fixed else [-1.4]),
            [180, 85, 100, 150, 1600, 1600] + ([] if fixed else [1.4]),
        ),
    )
    return pack(sol.x)


def bundle(p, basis, obs, camera, views, lam, limit=13, trace=None, weights=None):
    k = basis.shape[-1]
    alpha = np.zeros(k)
    for it in range(limit):
        if trace is not None:
            trace['iterations'] += 1
        a = p + basis @ alpha
        blocks = []
        goals = []
        for i in views:
            uv, w = obs[i]
            c = camera(a, i)
            pred = project(a, c)
            # Derivatives include projective foreshortening for off-axis crops.
            J = np.stack([(project(a + h, c) - pred) / 0.001 for h in np.eye(3) * 0.001], -1)
            err = (uv - pred) / c[3]
            wt = w * np.minimum(1, 0.23 / (np.linalg.norm(err, axis=1) + 0.0001)) ** 0.5
            # Scale the residual and its Jacobian together, leaving each camera
            # free to converge even if its direction has many near-duplicates.
            if weights is not None:
                wt *= np.sqrt(weights[i])
            wt *= 0.89 + 0.31 * np.exp(-0.5 * (c[0] / 18) ** 2)
            A = ((J @ basis) * wt[:, None, None] / c[3]).reshape(-1, k)
            b = (err * wt[:, None]).ravel()
            C = np.stack(
                [((project(a, c + h) - pred) * wt[:, None]).ravel() for h in np.eye(9)[:6] * 0.001],
                1,
            )
            Q = np.linalg.qr(C)[0]
            blocks.append(A - Q @ (Q.T @ A))
            goals.append(b - Q @ (Q.T @ b))
        A = np.vstack(blocks)
        b = np.hstack(goals)
        da = np.linalg.solve(A.T @ A + np.eye(k) * lam**2, A.T @ b - lam**2 * alpha)
        alpha += 0.78 * da
        if np.linalg.norm(da) < 0.0008:
            break
    return alpha


def boundary(d, i):
    # Localise the skin/background edge at subpixel resolution near the segmentation.
    photo = np.array(Image.open(d / f'image{i}.png').resize((768, 768)), float)
    mask = np.array(Image.open(d / f'mask{i}.png').resize((768, 768), Image.Resampling.NEAREST))
    right = fit.YAW[i] > 0
    if not right:
        photo = photo[:, ::-1]
        mask = mask[:, ::-1]
    sel = (mask > 0) & (mask < 14)
    edge = 767 - sel[:, ::-1].argmax(1)
    grad = np.linalg.norm(gaussian_filter1d(photo, 1.3, axis=1, order=1), axis=2)
    xx = np.arange(768)
    score = grad * np.exp(-0.5 * ((xx - edge[:, None]) / 8) ** 2)
    x = score.argmax(1)
    x = median_filter(x, size=5)
    valid = sel.any(1) & (edge < 767) & (score.max(1) > 1.0) & (x > 16)
    return ((x if right else 767 - x) + 0.5) / 2, valid


def surface(v, c, tri, i):
    pos = np.c_[project(v, c) * 4, (v - PIVOT) @ rot(c)[2]]
    dep, _ = geo.raster(pos, tri, 1536)
    y = np.arange(768) * 2
    x = 1535 - np.argmax(dep[y, ::-1] > -100, 1) if fit.YAW[i] > 0 else np.argmax(dep[y] > -100, 1)
    z = dep[y, x]
    xy = (np.c_[x, y] + 0.5) / 4
    local = ((xy - c[7:]) * (1 - z[:, None] * c[3] / c[6]) - c[4:6] + c[7:]) / [c[3], -c[3]]
    p = np.c_[local, z] @ rot(c) + PIVOT
    return (
        p,
        xy[:, 0],
        (z > -50) & (p[:, 1] > -4.1) & (p[:, 1] < 11.65) & (p[:, 2] > 6.2) & (abs(p[:, 0]) < 2.6),
    )


def sculpt(v, cams, profiles, tri):
    if not profiles:
        return v
    y = np.linspace(-4.4, 12, 30)

    def design(p):
        return np.exp(
            -0.5 * ((p[:, 1:2] - y) / 0.70) ** 2 - 0.5 * (p[:, :1] / 1.58) ** 2
        ) * np.clip((p[:, 2:] - 5.5) / 2.3, 0, 1)

    basis = design(v)
    alpha = np.zeros(len(y))
    a = v.copy()
    for _ in range(7):
        blocks = []
        goals = []
        for i, (target, valid) in profiles.items():
            c = cams[i]
            p, x, ok = surface(a, c, tri, i)
            w = (ok & valid & (np.abs(x - target) < 12)) / np.sqrt(1 + (2 * np.gradient(x)) ** 2)
            blocks.append(design(p) * w[:, None])
            goals.append(np.sign(fit.YAW[i]) * (target - x) / c[3] * w)
        A = np.vstack(blocks)
        b = np.hstack(goals)
        alpha += 0.62 * np.linalg.solve(A.T @ A + 8 * np.eye(len(y)), A.T @ b - 8 * alpha)
        a[:, 2] = v[:, 2] + 0.42 * np.tanh(basis @ alpha / 0.42)
    return a


def areas(v, tri):
    a, b, c = v[tri].transpose(1, 0, 2)
    return np.cross(b - a, c - a)


def safe(v, target, tri):
    ref = areas(v, tri)
    for t in (1, 0.84, 0.68, 0.5, 0.34, 0.2, 0):
        a = v + t * (target - v)
        ratio = (ref * areas(a, tri)).sum(1) / (ref**2).sum(1)
        if ratio.min() > 0.36:
            return a, float(ratio.min())


def save_cameras(d, records, cams, types):
    items = []
    for i, (rec, c) in enumerate(zip(records, cams)):
        w, h = rec['size']
        f = c[6] * rec['crop']['size'] / 384
        # The GLB and camera files share Y up, +Z front and metres. Camera looks along -Z.
        pose = np.eye(4)
        pose[:3, :3] = rot(c).T
        offset = np.array([c[4] - c[7], c[8] - c[5], -c[6]]) / c[3]
        pose[:3, 3] = (PIVOT - offset @ rot(c)) / 100
        items.append(
            dict(
                photo=i,
                image_size=[w, h],
                intrinsics=dict(fx=f, fy=f, cx=w / 2, cy=h / 2),
                focal_length_mm=f * np.hypot(36, 24) / np.hypot(w, h),
                focal_length_type=types[i],
                camera_to_world=pose.tolist(),
                crop=rec['crop'],
            )
        )
    (d / 'cameras.json').write_text(json.dumps(dict(items=items), indent=2))


def fit_contours(d, best, target, tri, cams, progress, *, defer_neck=False):
    from tools.heads.ears import adjust

    progress('Sovitetaan korvat etu- ja sivukuvista')
    face, _ = safe(best, target, tri)

    def protect(adjusted, origin):
        ref = areas(best, tri)
        for t in (1, 0.9, 0.8, 0.6, 0.4, 0.2):
            proposal = origin + t * (adjusted - origin)
            if np.min((ref * areas(proposal, tri)).sum(1) / (ref**2).sum(1)) > 0.36:
                return proposal
        return origin

    auricles, ears = adjust(d, face, cams(face), project, lambda q: protect(q, face))
    ears['max_shift_mm'] = float(10 * np.linalg.norm(auricles - face, axis=1).max())
    from tools.heads.jaw import fit_jaw

    progress('Verrataan leuan alareunaa näkyviin profiileihin')
    final, jaw = fit_jaw(
        d, auricles, tri, cams(auricles), fit.SIDE, project, lambda q: protect(q, auricles)
    )
    # The phase3 live solver has no later precision pass.
    neck = None
    if not defer_neck:
        from tools.heads.neck import fit_neck

        progress('Sovitetaan näkyvä kaulan leveys ja kurkun profiili')
        origin = final
        final, neck = fit_neck(d, origin, tri, cams(origin), project, lambda q: protect(q, origin))
    from tools.heads.pinna import fit_detail

    progress('Sovitetaan korvien ulkoreunat, poimut ja korvanipukat')
    origin = final
    final, ears['detail'] = fit_detail(
        d,
        origin,
        tri,
        cams(origin),
        project,
        lambda q: protect(q, origin),
        texture_map=d / 'ear-alignment.json',
    )
    final, ratio = safe(best, final, tri)
    return final, ratio, ears, jaw, neck


def run(d, locked=None):
    t = time.monotonic()
    cfg = json.loads((d / 'capture.json').read_text())
    records = json.loads((d / 'measured.json').read_text())['views']
    count = len(records)
    advanced = cfg['quality'] in ('ultra', 'max')
    from studio.search import candidate_profile, measured, plan

    fa = cfg.get('engine') == 'faceanything'
    layout = [] if fa else plan(candidate_profile(cfg), records)
    weights = np.array(measured(records, primary=0)['weights'])
    search_views = {i for i, n in layout}
    precision = None
    search = None
    focal_scale = np.ones(count)
    indices = list(range(count))
    fit.YAW[:] = [0] * count
    obs = live.inputs(records)
    for i, (uv, w) in enumerate(obs):
        w[[36, 39, 42, 45, 48, 54]] *= 1.16
        w[31:36] *= 0.78
        if i in fit.SIDE:
            w[8] = 0.79
        # A smile or a blink must not flatten the neutral mouth and eye rims.
        if np.linalg.norm(uv[62] - uv[66]) > 9:
            w[48:] *= 0.42
        if records[i].get('synthetic'):
            w[48:68] *= 0.18
        if records[i]['mp'] and i in fit.FRONT:
            for a in (36, 42):
                if np.linalg.norm(uv[a + 1] - uv[a + 5]) < 5:
                    w[a + 1 : a + 6] *= 0.4
    if cfg.get('width_only'):
        from tools.heads.temples import neutral

        previous = d.parent / cfg['rebuilt_from']
        before, _, _, _, tri, _ = geo.validate(previous / '0/head.obj')
        before -= OFFSET
        base = neutral(previous, before)
        cameras = np.load(d / 'solution.npz', allow_pickle=False)['cams']
        stats = json.loads((previous / 'compare/summary.json').read_text())
        stats['baseline'] = previous.name
        profiles = {i: boundary(d, i) for i in fit.SIDE}
        return finish(d, cfg, t, stats, base, before, tri, obs, lambda _: cameras, profiles)
    method = cfg.get('focal_length', 'auto')
    fixed = [None] * count
    types = ['estimated_per_image'] * count
    if isinstance(method, (list, float, int)):
        fixed = method if isinstance(method, list) else [method] * count
        types = ['manual'] * count
    elif method == 'auto' and all(r['exif'] for r in records):
        fixed = [r['exif'] for r in records]
        types = ['exif'] * count

    def camera(p, i):
        return calibrate(p, i, obs[i], records[i], fixed[i], focal_scale[i])

    def error(p, i):
        uv, w = obs[i]
        return float(
            np.average(np.linalg.norm(project(p, camera(p, i)) - uv, axis=1), weights=w * w)
        )

    hold = []
    # Keep novel directions in training. Validate against redundant views
    # outside the seed set, then include all observations in the final solve.
    if count >= 4:
        from studio.search import separation

        measured_views = measured(records, primary=0)
        distance = separation(measured_views['angles'], measured_views['pitch'])
        for i in sorted(set(indices) - search_views, key=lambda j: weights[j]):
            if any(distance[i, j] < 14 for j in indices if j != i and j not in hold):
                hold.append(i)
            if len(hold) >= min(3, count // 2):
                break
    train = [i for i in indices if i not in hold]

    def score(p, which):
        return float(np.average([error(p, i) for i in which], weights=weights[which]))

    # Compact candidates share the immutable template faces and texture coordinates.
    template = geo.DATA / 'template.obj'
    _, _, _, _, tri, _ = geo.validate(template)
    pool = {}
    for view, amount in layout:
        for seed in range(amount):
            folder = d / f'pool{view}' / str(seed)
            obj = folder / 'head.obj'
            array = folder / 'vertices.npy'
            path = array if advanced and array.is_file() else obj
            if geo.sha(path) != json.loads((folder / 'done.json').read_text())['sha']:
                raise ValueError('Pääehdokas on muuttunut.')
            points = np.load(path, allow_pickle=False) if path == array else geo.read_obj(path)[0]
            if points.shape != geo.template()[0].shape or not np.isfinite(points).all():
                raise ValueError('Virheellinen pääehdokas.')
            pool[str(path.relative_to(d))] = points - OFFSET
    if fa:
        pool['Face Anything'] = (
            geo.validate(d / 'source.obj')[0] if (d / 'source.obj').is_file() else geo.template()[0]
        ) - OFFSET
    if not fa and (d / 'source.obj').is_file():
        pool['source.obj'] = geo.validate(d / 'source.obj')[0] - OFFSET

    def progress(stage):
        (d / 'stage.tmp').write_text(json.dumps(dict(stage=stage)))
        (d / 'stage.tmp').replace(d / 'progress.json')

    progress(f'Verrataan {len(pool)} päämallia')
    if method == 'auto_common':
        if len(set(tuple(r['size']) for r in records)) > 1:
            raise ValueError('Yhteinen polttoväli vaatii samankokoiset kuvat.')
        p = live.anchors(next(iter(pool.values())))
        mm = np.median(
            [
                camera(p, i)[6]
                * records[i]['crop']['size']
                / 384
                * np.hypot(36, 24)
                / np.hypot(*records[i]['size'])
                for i in indices
            ]
        )
        fixed = [mm] * count
        types = ['estimated_common'] * count
    scores = {}
    for k, (name, v) in enumerate(pool.items()):
        if advanced and k % 10 == 0:
            progress(f'Verrataan muotoja {k + 1}/{len(pool)}')
        scores[name] = score(live.anchors(v), train)
    ranked = sorted(pool, key=scores.get)
    if locked is not None:
        if locked not in pool:
            raise ValueError('Lukittua ehdokasta ei löydy.')
        ranked = [locked]
    elif advanced and not fa:
        # Only freely estimated, independent cameras may vary. EXIF, shared and
        # manual intrinsics are fixed throughout all trials.
        p = live.anchors(pool[ranked[0]])
        trials = []
        for i in indices:
            if fixed[i] is not None:
                continue
            options = (
                [0.73, 1.0, 1.35] if cfg['quality'] == 'ultra' else [0.61, 0.8, 1.0, 1.24, 1.56]
            )
            errors = []
            for value in options:
                focal_scale[i] = value
                errors.append(error(p, i) + 0.26 * np.log(value) ** 2)
            focal_scale[i] = options[int(np.argmin(errors))]
            trials.append(dict(view=i, scales=options, cost=errors, selected=focal_scale[i]))
        # Optimize several independent identities before final selection. The
        # previous source remains eligible even when outside the shortlist.
        shortlist, limit = (4, 25) if cfg['quality'] == 'ultra' else (10, 30)
        candidates = ranked[:shortlist]
        if 'source.obj' in pool and 'source.obj' not in candidates:
            candidates[-1] = 'source.obj'
        search = dict(
            count=sum(n for i, n in layout),
            pools=layout,
            lenses=trials,
            iterations=0,
            budget=shortlist * limit,
            solutions=[],
        )
        for ix, name in enumerate(candidates):
            progress(f'Sovitetaan vaihtoehto {ix + 1}/{len(candidates)}')
            p = live.anchors(pool[name])
            basis, _ = fit.kernel(pool[name], p)
            coeff = bundle(
                p, basis, obs, camera, train, 0.24 if count > 1 else 0.5, limit, search, weights
            )
            estimate = p + basis @ coeff
            train_err = score(estimate, train)
            test_err = score(estimate, hold) if hold else train_err
            cost = (
                0.42 * train_err
                + 0.58 * test_err
                + 0.08 * scores[name]
                + 0.012 * float(np.linalg.norm(coeff))
            )
            search['solutions'].append(
                dict(name=name, cost=cost, training=train_err, test=test_err if hold else None)
            )
    # Compare neck silhouettes only on the same supported rows for all
    # finalists. Bound their influence to a tie-break between close faces.
    if locked is None and len(ranked) > 1:
        from tools.heads.neck import observations_for, contour_error

        def candidate_cams(name):
            anchors = live.anchors(pool[name])
            return [camera(anchors, i) for i in indices]

        finalists = (
            search['solutions']
            if advanced
            else [dict(name=name, cost=scores[name]) for name in ranked[:4]]
        )
        lead = min(finalists, key=lambda row: row['cost'])['name']
        rows = observations_for(d, pool[lead], tri, candidate_cams(lead), project)
        if rows:
            for row in finalists:
                name = row['name']
                residual = contour_error(rows, pool[name], tri, candidate_cams(name), project)
                row['neck_px'] = residual
                row['cost'] += min(0.035, 0.002 * residual)
        winner = min(finalists, key=lambda x: x['cost'])['name']
        ranked.remove(winner)
        ranked.insert(0, winner)
    best = pool[ranked[0]]
    base = best.copy()
    if len(ranked) > 2 and ranked[0] != 'source.obj':
        median = np.mean([pool[n] for n in ranked[:3]], 0)
        # Keep fine eyelid, lip and nostril topology from one coherent decode.
        x, y, z = best.T
        mask = np.exp(-0.5 * ((abs(x) - 3.35) / 1.8) ** 2 - 0.5 * ((y - 6.9) / 1.1) ** 2)
        mask += np.exp(-0.5 * (x / 3.3) ** 2 - 0.5 * (y / 1.6) ** 2)
        base = safe(best, best + 0.56 * (median - best) * (1 - np.clip(mask[:, None], 0, 1)), tri)[
            0
        ]
    progress('Sovitetaan perspektiivi ja muoto eri jäykkyyksillä')
    p = live.anchors(base)
    basis, field = fit.kernel(base, p)
    validation = []
    if hold:
        for lam in (
            [0.09, 0.14, 0.18, 0.22, 0.29, 0.35, 0.45, 0.55]
            if advanced
            else [0.14, 0.22, 0.35, 0.55]
        ):
            coeff = bundle(p, basis, obs, camera, train, lam, weights=weights)
            validation.append(dict(penalty=lam, error=score(p + basis @ coeff, hold)))
    lam = (
        min(validation, key=lambda r: r['error'])['penalty']
        if hold
        else (0.28 if count > 1 else 0.50)
    )
    alpha = bundle(p, basis, obs, camera, indices, lam, weights=weights)
    delta = field(base) @ alpha
    delta /= (1 + (np.linalg.norm(delta, axis=1, keepdims=True) / 0.64) ** 4) ** 0.25
    a = base + delta
    progress('Tarkennetaan nenän, huulten ja leuan ääriviivat')
    profiles = {i: boundary(d, i) for i in fit.SIDE}

    for i, (_, valid) in profiles.items():
        if records[i].get('synthetic'):
            y = obs[i][0][48:60, 1]
            rows = np.arange(len(valid)) * .5
            padding = max(3., float(np.ptp(y)) * .32)
            valid[(rows >= y.min()-padding) & (rows <= y.max()+padding)] = False

    def cams(x):
        return [camera(live.anchors(x), i) for i in indices]

    from tools.heads.dense import depthfit

    if fa:
        from tools.heads.face_surface import reconstruct

        registered, _ = safe(best, a, tri)
        a, dense = reconstruct(d, registered, cams, tri, progress, records)
        best = a.copy()
        from tools.heads.precision import regional_errors, loss, correction

        calibrated = cams(a)
        # Couple FA depth with tangential landmark and lateral contour constraints.
        # Keep the calibrated lens fixed while correcting the residual.
        metrics = regional_errors(a, calibrated, obs, tri, profiles)
        for radius in (1.7, 1.35, 1.1, 0.85, 0.66, 0.48):
            shift = correction(a, calibrated, obs, radius, profiles, tri, weights)
            for fraction in (1, 0.45, 0.2):
                q, ret = safe(best, a + fraction * shift, tri)
                if ret < 0.55:
                    continue
                errors = regional_errors(q, calibrated, obs, tri, profiles)
                if set(errors) == set(metrics) and loss(errors) < loss(metrics):
                    a, metrics = q, errors
                    break
        dense['registration'] = metrics
    else:
        a, dense = depthfit(d, a, cams(a), records, tri, project, fit.SIDE)
    target = sculpt(a, cams(a), profiles, tri)
    final, ratio, ears, jaw, _ = fit_contours(d, best, target, tri, cams, progress, defer_neck=True)
    experts = None
    if (d / 'experts').is_dir():
        from tools.experts.sculpt import refine

        progress('Sovitetaan pinnan syvyys, luomet ja huulet eri kuvakulmista')
        final, experts = refine(
            d / 'experts',
            final,
            tri,
            cams(final),
            obs,
            best,
            profiles=profiles,
            recalibrate=cams,
            balance=weights,
        )
        if experts:
            ratio = experts['area']
    old = pool.get('source.obj', next(iter(pool.values())))
    baseline = None
    if cfg.get('rebuilt_from'):
        previous = d.parent / cfg['rebuilt_from'] / '0/head.obj'
        if previous.is_file() and previous.parent.parent.parent.resolve() == d.parent.resolve():
            old = geo.read_obj(previous)[0] - OFFSET
            baseline = cfg['rebuilt_from']
    cameras = cams(final)
    save_cameras(d, records, cameras, types)
    np.savez(d / 'solution.npz', cams=cameras)
    if experts:
        from tools.experts.parallax import refine as lift
        from tools.experts.eyes.aperture import refine as eyelids

        progress('Tarkistetaan nenän sivut, huulirajat ja silmäaukot')
        final, experts['parallax'] = lift(d, final, tri, cameras, hold, best)
        final, experts['aperture'] = eyelids(d, final, tri, best)
        ref = areas(best, tri)
        ratio = float(np.min((ref * areas(final, tri)).sum(1) / (ref * ref).sum(1)))
        if ratio <= 0.36:
            raise ValueError('Kasvojen paikallinen sovitus ylitti turvallisen muodonmuutoksen.')
    if advanced:
        from tools.heads.precision import refine as polish
        from tools.heads.temples import neutral

        regional = None
        if locked is None and len(pool) > 1 and count >= 2:
            from tools.heads.regions import rank as rank_regions

            regional = (
                pool,
                rank_regions(pool, camera, obs, weights, profiles, tri, progress),
                weights,
            )
        # Rebuilding an already polished head must not recalibrate its
        # cameras from the recently shifted nose, mouth and lid landmarks.
        prior_cams = None
        if regional and baseline:
            parent = d.parent / baseline
            if (parent / 'solution.npz').is_file() and (parent / 'capture.json').is_file():
                prior_cfg = json.loads((parent / 'capture.json').read_text())
                if all(
                    cfg.get(k) == prior_cfg.get(k)
                    for k in ('photos', 'focal_length', 'input_order')
                ):
                    with np.load(parent / 'solution.npz', allow_pickle=False) as archive:
                        saved = archive['cams']
                    if saved.shape == np.shape(cameras) and np.isfinite(saved).all():
                        prior_cams = saved
        progress('Tarkistetaan valaistus ja ilmeiden liikeradat')
        final, precision, cameras = polish(
            d,
            final,
            best,
            neutral(d.parent / baseline, old) if baseline and not fa else None,
            cams,
            obs,
            tri,
            profiles,
            cfg['quality'],
            progress,
            face_depth=fa,
            regional=regional,
            prior_cams=prior_cams,
        )
        ratio = precision['area']
        if (
            fa
            or prior_cams is not None
            or precision['noseDetail']['scale']
            or precision.get('regions', {}).get('accepted')
        ):
            # Keep downstream landmarks, skin projection and previews aligned.
            calibrate_before = cams

            def cams(x):
                if x is old:
                    return prior_cams if prior_cams is not None else calibrate_before(x)
                return cameras

        save_cameras(d, records, cameras, types)
        np.savez(d / 'solution.npz', cams=cameras)
    elif cfg['quality'] == 'high':
        from tools.heads.alar import refine as fit_alar

        final, alar = fit_alar(d, final, cams(final), tri, best)
        if alar['scale']:
            cameras = cams(final)
            save_cameras(d, records, cameras, types)
            np.savez(d / 'solution.npz', cams=cameras)
            ref = areas(best, tri)
            ratio = float(np.min((ref * areas(final, tri)).sum(1) / (ref * ref).sum(1)))
    # Precision may restore an earlier head. Fit the neck against the
    # actual winning geometry and its final calibrated cameras.
    from tools.heads import jaw as jawline
    from tools.heads.neck import fit_neck
    from tools.heads.precision import ratios, stress_tests

    progress('Sovitetaan kaulan leveys ja leuan liittymä lopulliseen päähän')
    origin = final
    reused = precision and precision['usedPrevious']
    ref = areas(origin if reused else best, tri)
    stress = list(stress_tests(d, origin, tri)) if advanced else []
    # Keep a fixed set of jaw samples. A throat adjustment must not trade
    # a better profile for a worse chin-to-neck transition.
    lines = {}
    for i in fit.SIDE:
        _, y, visible = jawline.surface(origin, tri, cameras[i], project)
        edge, valid = jawline.reference(d, i, y)
        use = visible & valid
        if use.sum() >= 48:
            lines[i] = (edge, use, float(np.mean(abs(y - edge)[use]) / 2))

    def jaw_error(q, i):
        edge, use, _ = lines[i]
        _, y, _ = jawline.surface(q, tri, cameras[i], project)
        return float(np.mean(abs(y - edge)[use]) / 2)

    def protect_neck(proposal):
        n = areas(proposal, tri)
        if ratios(ref, n).min() <= 0.36 or ratios(origin_area, n).min() < 0.67:
            return origin
        for delta, area in stress:
            if ratios(area, areas(proposal + delta, tri)).min() < 0.43:
                return origin
        if any(jaw_error(proposal, i) > start + 0.08 for i, (_, _, start) in lines.items()):
            return origin
        return proposal

    origin_area = areas(origin, tri)
    final, neck = fit_neck(d, origin, tri, cameras, project, protect_neck)
    ratio = min(ratio, float(ratios(ref, areas(final, tri)).min()))
    if lines:
        neck['jaw'] = [
            dict(view=i, samples=int(use.sum()), before_px=start, after_px=jaw_error(final, i))
            for i, (_, use, start) in lines.items()
        ]
        if reused:
            # The first-pass jaw was replaced along with its parent surface.
            jaw = dict(
                views=list(lines),
                before=[r['before_px'] for r in neck['jaw']],
                after=[r['after_px'] for r in neck['jaw']],
                samples=[r['samples'] for r in neck['jaw']],
            )
    stats = dict(
        engine=cfg.get('engine', 'topos'),
        baseline=baseline,
        precision=precision,
        alar=precision['alar'] if precision else (alar if cfg['quality'] == 'high' else None),
        search=search,
        experts=experts,
        dense=dense,
        ears=ears,
        underside=jaw,
        neck=neck,
        validation=[],
        seed=0,
        labels=[f'{i + 1} · {round(c[0])}°' for i, c in enumerate(cameras)],
        min_area_ratio=ratio,
        candidates=scores,
        locked_candidate=locked,
        internal_validation='held-out' if hold else 'empty',
        selected=ranked[0],
        penalty=lam,
        held_out=hold,
        geometry_weights=weights.tolist(),
        seed_views=layout,
        trials=validation,
    )
    finish(d, cfg, t, stats, final, old, tri, obs, cams, profiles)


def finish(d, cfg, t, stats, final, old, tri, obs, cams, profiles):
    from tools.heads import temples

    count = len(obs)
    folder = d / 'compare'
    folder.mkdir(exist_ok=True)
    raw = d / 'topos/results/pred_mesh'
    raw.mkdir(parents=True, exist_ok=True)
    template = geo.DATA / 'template.obj'
    percent = cfg.get('temple_width', 0)
    lids = cfg.get('refine_lids', False) and (d / 'experts/eyes.npz').exists()
    if percent or lids or cfg.get('refine_ears') or cfg.get('crown_mm') or cfg.get('width_only'):
        final, edit = temples.apply(d, final, tri, percent, cfg.get('crown_mm', 0))
        edit['only'] = bool(cfg.get('width_only'))
        stats['temples'] = edit
        stats['min_area_ratio'] = min(stats['min_area_ratio'], edit['min_area_ratio'])
    else:
        stats.pop('temples', None)
    if 'initial_ears' in stats:
        stats['ears'] = stats.pop('initial_ears')
    stats.pop('ear_outline', None)
    stats.pop('canthus', None)
    if cfg.get('refine_ears'):
        from tools.heads.pinna import final_pass

        path = d / 'ear-alignment.json'
        if path.is_file():
            (d / 'ear-initial.json').write_bytes(path.read_bytes())
        final, detail = final_pass(d, final, tri, cams(final), project)
        if detail:
            stats['initial_ears'] = stats['ears']
            stats['ears'] = dict(stats['ears'] or {}, detail=detail)
        from tools.heads.ear_outline import refine as fit_outline

        final, outlines = fit_outline(
            d, final, tri, cams(final), project, conservative=cfg.get('conservative_ears', False)
        )
        if outlines:
            stats['ear_outline'] = outlines
            stats['min_area_ratio'] = min(stats['min_area_ratio'], outlines['retention'])
    stats.pop('eyelid_fit', None)
    stats.pop('lid_margin', None)
    if lids:
        from tools.experts.eyes.contour import refine as fit_lids

        final, check = fit_lids(d, final, tri)
        if check:
            stats['eyelid_fit'] = check
            stats['min_area_ratio'] = min(stats['min_area_ratio'], check['retention'])
        from tools.experts.eyes.canthus import refine as fit_corners

        final, corners = fit_corners(d, final, tri)
        if corners:
            stats['canthus'] = corners
            stats['min_area_ratio'] = min(stats['min_area_ratio'], corners['retention'])
        from tools.experts.eyes.margin import refine as finish_lids

        final, margin = finish_lids(d, final, tri)
        if margin:
            stats['lid_margin'] = margin
            stats['min_area_ratio'] = min(stats['min_area_ratio'], margin['retention'])
    if not cfg.get('width_only') and any(p.get('hqhead') for p in cfg['photos']):
        from tools.heads.hq_lips import constrain
        from tools.heads.precision import stress_tests
        records = json.loads((d / 'measured.json').read_text())['views']
        tests = list(stress_tests(d, final, tri)) if cfg['quality'] in ('max','ultra') else []
        final, report = constrain(final, tri, obs, cams(final), records, tests)
        if report:
            stats['hqLips'] = report
            stats['min_area_ratio'] = min(stats['min_area_ratio'], report.get('minAreaRatio',1.))
    fit.write_obj(final, d / '0', template)
    (d / '0/source.obj').replace(raw / 'input_seed0_pred.obj')
    result = d / '0/head.obj'

    def preview(v, name):
        normals = np.zeros_like(v)
        cross = areas(v, tri)
        for j in range(3):
            np.add.at(normals, tri[:, j], cross)
        normals /= np.linalg.norm(normals, axis=1, keepdims=True)
        ao = geo.ambient(v, normals, tri)
        metrics = []
        for i, c in enumerate(cams(v)):
            src = Image.open(d / f'image{i}.png').resize((768, 768), Image.Resampling.LANCZOS)
            src.save(folder / f'source-{i}.webp', quality=94)
            pos = np.c_[project(v, c) * 2, (v - PIVOT) @ rot(c)[2]]
            light = (0.25 + 0.68 * np.clip((normals @ rot(c).T) @ [-0.3, 0.57, 0.71], 0, 1)) * ao
            dep, g = geo.raster(pos, tri, 768, light)
            rgb = np.where(
                (dep > -100)[:, :, None],
                np.sqrt(g.clip(0))[:, :, None] * [232, 225, 222],
                [58, 63, 70],
            )
            Image.fromarray(rgb.astype('uint8')).save(folder / f'{name}-{i}.webp', quality=94)
            draw = ImageDraw.Draw(src)
            uv, w = obs[i]
            pred = project(live.anchors(v), c)
            for u, b in zip(uv[w > 0.4], pred[w > 0.4]):
                draw.line([tuple(u * 2), tuple(b * 2)], fill='#ffc850', width=2)
                for (x, y), color in zip([u * 2, b * 2], ['#fff1c1', '#08c6cf']):
                    draw.ellipse([x - 3, y - 3, x + 3, y + 3], color)
            src.save(folder / f'{name}-points-{i}.webp', quality=92)
            err = np.linalg.norm(pred - uv, axis=1)

            def metric(l, h):
                return round(float(np.average(err[l:h], weights=w[l:h] ** 2)), 3)

            row = dict(
                px=metric(0, 68),
                eyes=metric(36, 48),
                nose=metric(30, 36),
                mouth=metric(48, 60),
                chin=metric(8, 9),
            )
            if i in profiles:
                edge, ok = profiles[i]
                _, x, valid = surface(v, c, tri, i)
                if (ok & valid).sum() > 60:
                    row['profile'] = round(float(abs(edge - x)[ok & valid].mean()), 3)
            metrics.append(row)
        return metrics

    (d / 'progress.json').write_text(json.dumps({'stage': 'Tarkistetaan topologia ja kuvaparit'}))
    before = preview(old, 'before')
    after = preview(final, 'refined')
    stats['views'] = [dict(before=m, refined=r) for m, r in zip(before, after, strict=True)]
    stats['max_change_mm'] = float(np.linalg.norm(final - old, axis=1).max() * 10)
    (folder / 'summary.json').write_text(json.dumps(stats, indent=2))
    elapsed = time.monotonic() - t
    provenance = {}
    parent = cfg.get('rebuilt_from')
    if parent and Path(parent).name == parent and parent not in ('.', '..'):
        source = d.parent / parent / '0/done.json'
        if source.is_file():
            test_source = json.loads(source.read_text()).get('testSource')
            if test_source:
                provenance['testSource'] = test_source
    (d / 'result.tmp').write_text(
        json.dumps(
            dict(
                **provenance,
                seed=0,
                compute=elapsed,
                seconds=elapsed,
                allocated=0,
                sha=geo.sha(result),
                label='Monikuvamalli' if count > 1 else 'Muotokuva',
            )
        )
    )
    print(stats, elapsed, flush=True)


if __name__ == '__main__':
    run(Path(sys.argv[1]))
