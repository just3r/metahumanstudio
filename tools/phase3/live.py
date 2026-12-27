"""Conservative multi-view deformation of an existing head. Runs once in a worker process."""

from pathlib import Path
import json, time, sys
import numpy as np
from PIL import Image, ImageDraw
from studio import geometry as geo
from tools.phase3 import fit


def inputs(records):
    fit.FRONT.clear()
    fit.SIDE.clear()
    views = []
    for i, rec in enumerate(records):
        fan = np.asarray(rec['fan'])
        uv = fan[:, :2].copy()
        w = np.ones(68)
        w[:17] = 0.48
        w[17:27] = 0.18
        w[27:30] = 0.3
        w[60:] = 0.25
        width = max(40, abs(uv[16, 0] - uv[0, 0]))
        offset = (2 * uv[30, 0] - uv[0, 0] - uv[16, 0]) / width
        side = abs(offset) > 1.18 or abs(uv[36, 0] - uv[45, 0]) < 0.24 * width
        pose = rec.get('pose')
        frontal = abs(pose[0]) < 15 if pose else abs(offset) < 0.32 and not side
        if pose:
            side = abs(pose[0]) >= 63
            offset = pose[0] / 43
        if frontal:
            fit.FRONT.append(i)
            fit.YAW[i] = 0
        elif side:
            fit.SIDE.append(i)
            fit.YAW[i] = np.sign(offset) * 87
            for section in (
                [range(22, 27), range(34, 36), range(42, 48), range(52, 57)]
                if offset > 0
                else [range(17, 22), range(31, 33), range(36, 42), [48, 49, 50, 58, 59]]
            ):
                w[list(section)] = 0
            w[60:] = 0
        else:
            fit.YAW[i] = np.clip(offset * 43, -66, 66)
        if pose:
            fit.YAW[i] = pose[0]
            # Fade the far eye and cheek progressively as they turn out of sight.
            if not side and abs(pose[0]) > 33:
                hidden = [*range(22, 27), 34, 35, *range(42, 48)] if offset > 0 else [
                    *range(17, 22), 31, 32, *range(36, 42)
                ]
                w[hidden] *= np.clip((65 - abs(pose[0])) / 32, 0.08, 1)
        if i not in fit.FRONT:
            w[:17] = 0
        if rec['mp']:
            mp = np.array(rec['mp'])[fit.mp_ids, :2]
            uv += (
                0.46 * np.clip(1 - np.linalg.norm(uv - mp, axis=1) / 16, 0, 1)[:, None] * (mp - uv)
            )
        w[[8, 30]] = 1.15
        views.append((uv, w))
    return views


def anchors(v):
    a = json.loads(Path(__file__).with_name('anchors.json').read_text())
    return np.einsum('ij,ijk->ik', a['weights'], v[np.array(a['vertices'])]) + np.array(a['offset'])


def preview(v, n, tri, folder, pairs, name):
    ao = geo.ambient(v, n, tri)
    marks = anchors(v)
    metrics = []
    for i, (uv, w) in enumerate(pairs):
        c = fit.camera(marks, i, (uv, w))
        src = Image.open(folder.parent / f'view{i}.png').resize(
            (768, 768), Image.Resampling.LANCZOS
        )
        src.save(folder / f'source-{i}.webp', quality=92)
        screen = np.c_[fit.project(v, c) * 2, (v - fit.PIVOT) @ fit.rot(c)[2]]
        light = (0.25 + 0.68 * np.clip((n @ fit.rot(c).T) @ [-0.3, 0.57, 0.71], 0, 1)) * ao
        dep, g = geo.raster(screen, tri, 768, light)
        rgb = np.where(
            (dep > -100)[:, :, None], np.sqrt(g[:, :, None]) * [232, 225, 222], [58, 63, 70]
        )
        Image.fromarray(rgb.clip(0, 255).astype('uint8')).save(
            folder / f'{name}-{i}.webp', quality=92
        )
        draw = ImageDraw.Draw(src)
        pred = fit.project(marks, c)
        for a, b in zip(uv[w > 0.4], pred[w > 0.4]):
            draw.line([tuple(a * 2), tuple(b * 2)], fill='#ffc850', width=2)
            for (x, y), color in zip([a * 2, b * 2], ['#fff1c1', '#08c6cf']):
                draw.ellipse([x - 3, y - 3, x + 3, y + 3], color)
        src.save(folder / f'{name}-points-{i}.webp', quality=92)
        error = np.linalg.norm(pred - uv, axis=1)

        def score(a, b):
            return round(float(np.average(error[a:b], weights=w[a:b] ** 2)), 3)

        metrics.append(
            dict(
                px=score(0, 68),
                eyes=score(36, 48),
                nose=score(30, 36),
                mouth=score(48, 60),
                chin=score(8, 9),
            )
        )
    return metrics


def run(d):
    start = time.monotonic()
    config = json.loads((d / 'refine.json').read_text())
    reference = d / 'source.obj'
    assert geo.sha(reference) == config['geometry']
    v, n, _, _, tri, _ = geo.validate(reference)
    v -= fit.OFFSET
    pairs = inputs(json.loads((d / 'measured.json').read_text())['views'])
    (d / 'progress.json').write_text(json.dumps(dict(stage='Sovitetaan kamerat ja kasvojen muoto')))
    p = anchors(v)
    basis, apply = fit.kernel(v, p)
    a = fit.solve(p, basis, pairs, range(len(pairs)), 0.32)
    delta = apply(v) @ a
    delta /= np.sqrt(1 + (np.linalg.norm(delta, axis=1, keepdims=True) / 0.56) ** 4) ** 0.5

    def areas(x):
        l, m, r = x[tri].transpose(1, 0, 2)
        return np.cross(m - l, r - l)

    ref = areas(v)
    for scale in [1, 0.75, 0.5, 0.25]:
        final = v + scale * delta
        ratio = (ref * areas(final)).sum(1) / (ref**2).sum(1)
        if ratio.min() > 0.36:
            break
    else:
        raise ValueError('Geometrian jatkuvuustarkistus epäonnistui.')
    extra = {}
    if all((d / f'mask{i}.png').is_file() for i in range(len(pairs))):
        from tools.heads.solve import fit_contours

        def cams(mesh):
            results = []
            marks = anchors(mesh)
            for i, pair in enumerate(pairs):
                c = fit.camera(marks, i, pair)
                results.append(np.r_[c, 135 * c[3], c[4:6]])
            return results

        def progress(stage):
            (d / 'progress.json').write_text(json.dumps(dict(stage=stage)))

        final, _, ears, underside, neck = fit_contours(d, v, final, tri, cams, progress)
        ratio = (ref * areas(final)).sum(1) / (ref**2).sum(1)
        extra = dict(ears=ears, underside=underside, neck=neck)

    folder = d / 'compare'
    folder.mkdir(exist_ok=True)
    raw = d / 'topos/results/pred_mesh'
    raw.mkdir(parents=True, exist_ok=True)
    (d / 'progress.json').write_text(json.dumps(dict(stage='Tarkistetaan UV ja mittapisteet')))
    fit.write_obj(final, d / '0', reference)
    (d / '0/source.obj').replace(raw / 'input_seed0_pred.obj')
    result = d / '0/head.obj'
    _, n1, _, _, _, _ = geo.validate(result)
    before = preview(v, n, tri, folder, pairs, 'before')
    after = preview(final, n1, tri, folder, pairs, 'refined')
    if np.mean([m['px'] for m in after]) >= np.mean([m['px'] for m in before]):
        raise ValueError('Kuvat eivät parantaneet sovitusta. Kokeile tarkempia rajauksia.')
    stats = dict(
        **extra,
        views=[dict(before=m, refined=r) for m, r in zip(before, after)],
        validation=[],
        seed=0,
        labels=['Etukuva'] + [f'Kuva {k + 1}' for k in range(1, len(pairs))],
        max_change_mm=float(np.linalg.norm(final - v, axis=1).max() * 10),
        min_area_ratio=float(ratio.min()),
    )
    (folder / 'summary.json').write_text(json.dumps(stats))
    elapsed = round(time.monotonic() - start, 2)
    (d / '0/done.tmp').write_text(
        json.dumps(
            dict(
                seed=0,
                compute=elapsed,
                seconds=elapsed,
                allocated=0,
                sha=geo.sha(result),
                label='Kuvista sovitettu',
            )
        )
    )
    (d / '0/done.tmp').replace(d / '0/done.json')


if __name__ == '__main__':
    run(Path(sys.argv[1]))
