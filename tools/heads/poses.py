"""Estimate camera poses before selecting a primary image or generating candidates."""

import json

import cv2 as cv
import numpy as np

from studio import geometry
from studio.search import measured
from tools.phase3 import fit, live


def estimate(d, views, cfg):
    from tools.heads.solve import calibrate, project

    fit.YAW[:] = [0] * len(views)
    pairs = live.inputs(views)
    marks = live.anchors(geometry.template()[0] - fit.OFFSET)
    method = cfg.get('focal_length', 'auto')
    use_exif = method == 'auto' and all(v.get('exif') for v in views)
    for i, (row, pair) in enumerate(zip(views, pairs, strict=True)):
        fixed = (
            method[i]
            if isinstance(method, list)
            else (
                method if isinstance(method, (float, int)) else (row['exif'] if use_exif else None)
            )
        )
        c = calibrate(marks, i, pair, row, fixed)
        if not np.isfinite(c).all() or abs(c[0]) > 112:
            raise ValueError(
                f'Kuvan {i + 1} kasvot eivät näy riittävästi. Kokeile toista rajausta.'
            )
        uv, weight = pair
        errors = np.linalg.norm(project(marks, c) - uv, axis=1)
        error = float(np.average(errors, weights=weight**2))
        fan = np.asarray(row['fan'])
        conf = float(np.mean(fan[:, 2]))
        # Compare focus in the same 384px frame, excluding hair and background.
        frame = cv.imread(str(d / f'view{i}.png'), cv.IMREAD_GRAYSCALE)
        mask = cv.imread(str(d / f'mask{i}.png'), cv.IMREAD_GRAYSCALE)
        mask = cv.resize(mask, (384, 384), interpolation=cv.INTER_NEAREST)
        valid = cv.erode(
            np.isin(mask, [1, 2, 3, 10, 12, 13]).astype('uint8'), np.ones((5, 5), 'uint8')
        )
        detail = np.abs(cv.Laplacian(cv.GaussianBlur(frame.astype('f'), (5, 5), 0.8), cv.CV_32F))
        sharp = float(np.percentile(detail[valid > 0], 88)) if valid.sum() > 250 else 0
        pixels = np.clip(row['crop']['size'] / 720, 0.1, 1)
        quality = 0.50 + 0.24 * pixels + 0.26 * np.clip(sharp / 4.5, 0, 1)
        quality *= np.clip(conf / 0.82, 0.65, 1) * np.clip(1.13 - error / 32, 0.5, 1)
        if row.get('synthetic'):
            quality *= 0.35
        row.update(
            pose=c[:3].tolist(), reliability=float(quality), landmark_error=error, focus=sharp
        )
    locked = cfg.get('fixed_primary') or cfg.get('guide_sha') or cfg.get('input_order')
    report = measured(views, primary=0 if locked else None)
    if views[report['primary']].get('synthetic'):
        originals = [i for i, v in enumerate(views) if not v.get('synthetic')]
        primary = min(originals, key=lambda i: abs(views[i]['pose'][0]) + abs(views[i]['pose'][1]))
        report = measured(views, primary=primary)
    report['pixels'] = [v['crop']['size'] for v in views]
    report['roll'] = [v['pose'][2] for v in views]
    return report


def select(d, views, cfg, primary):
    """Move the anchor once, preserving intrinsics, panels and optional neck captures."""
    order = [primary, *(i for i in range(len(views)) if i != primary)]
    if primary:
        for stem, suffix in (
            ('image', 'png'),
            ('view', 'png'),
            ('mask', 'png'),
            ('neck', 'png'),
            ('neckmask', 'png'),
            ('neck', 'json'),
        ):
            sources = []
            for i in order:
                path = d / f'{stem}{i}.{suffix}'
                sources.append(path.replace(path.with_suffix('.moving')) if path.exists() else None)
            for i, path in enumerate(sources):
                if path is not None:
                    path.replace(d / f'{stem}{i}.{suffix}')
        for field in ('photos', 'focal_length'):
            if isinstance(cfg.get(field), list):
                cfg[field] = [cfg[field][i] for i in order]
        views[:] = [views[i] for i in order]
    cfg.setdefault('input_order', order)
    (d / 'capture.tmp').write_text(json.dumps(cfg, allow_nan=False))
    (d / 'capture.tmp').replace(d / 'capture.json')
