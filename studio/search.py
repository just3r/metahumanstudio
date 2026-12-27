"""Plan TOPOS seeds and balance repeated photos using continuous camera directions."""

import numpy as np


def coverage(views):
    # Fallback for older saved measurements without fitted camera poses.
    angles = []
    for view in views:
        uv = np.asarray(view['fan'])
        w = max(40, abs(uv[16, 0] - uv[0, 0]))
        offset = (2 * uv[30, 0] - uv[0, 0] - uv[16, 0]) / w
        side = abs(offset) > 1.18 or abs(uv[36, 0] - uv[45, 0]) < 0.24 * w
        angles.append(float(np.sign(offset) * 80 if side else np.clip(offset * 43, -66, 66)))
    return directions(angles, primary=0)


def separation(angles, pitch):
    """Great-circle distances between camera axes. Rolling a photo adds no parallax."""
    y, p = np.deg2rad([angles, pitch])
    axes = np.column_stack((np.sin(y) * np.cos(p), np.sin(p), np.cos(y) * np.cos(p)))
    return np.rad2deg(np.arccos(np.clip(axes @ axes.T, -1, 1)))


def directions(angles, pitch=None, quality=None, primary=None):
    yaw = np.asarray(angles, float)
    tilt = np.zeros_like(yaw) if pitch is None else np.asarray(pitch, float)
    quality = np.ones_like(yaw) if quality is None else np.asarray(quality, float)
    if not len(yaw) or not np.isfinite([yaw, tilt, quality]).all():
        raise ValueError('Kuvakulmia ei voitu arvioida.')
    span = separation(yaw, tilt)
    frontal = np.hypot(yaw, tilt * 0.84)
    if primary is None:
        primary = int(np.argmin(frontal - 18 * quality))
    # A burst from one direction should not outweigh the other cheek. Let the
    # clearer shot carry more of that direction's weight. Keep every fitted view.
    nearby = np.exp(-0.5 * (span / 10.0) ** 2)
    density = nearby @ quality
    balance = quality / np.maximum(quality, density) ** 0.92
    balance *= quality**0.75
    # Additional identities come from the best separated usable observations.
    extra = []
    for _ in range(min(2, len(yaw) - 1)):
        used = [primary, *extra]
        score = np.minimum(span[:, used].min(axis=1), 92) * quality
        score[used] = -1
        extra.append(int(np.argmax(score)))
    order = [primary, *sorted(extra, key=lambda i: span[i, primary])]
    missing = []
    if frontal.min() > 19:
        missing.append('suorempi kasvokuva')
    if span.max() < 12:
        missing.append('kuva toisesta suunnasta')
    elif min(yaw) > -9 or max(yaw) < 9:
        missing.append('kuva vastakkaiselta puolelta')
    return dict(
        order=order,
        primary=primary,
        missing=missing,
        angles=yaw.tolist(),
        pitch=tilt.tolist(),
        complete=not missing,
        spread=round(float(span.max()), 1),
        quality=quality.tolist(),
        repeated=[
            [i, j]
            for i in range(len(yaw))
            for j in range(i)
            if span[i, j] < 10 and yaw[i] * yaw[j] >= 0
        ],
        weights=balance.tolist(),
    )


def measured(views, primary=None, cameras=None):
    if not all('pose' in row for row in views):
        return coverage(views)
    pose = np.asarray([row['pose'] for row in views] if cameras is None else cameras)
    return directions(pose[:, 0], pose[:, 1], [r['reliability'] for r in views], primary)


def plan(quality, views):
    if quality == 'quick':
        return [(0, 2)]
    order = measured(views, primary=0)['order']
    if quality == 'high':
        return list(zip(order, [8, 4, 4][: len(order)], strict=True))
    n = 64 if quality == 'ultra' else 128
    amounts = [n, n if len(order) == 2 else n // 2, n // 2]
    return list(zip(order, amounts[: len(order)], strict=True))


def candidate_profile(cfg):
    """Geometry refinement and seed budget are independent in the 16 + Ultra trial."""
    if cfg['quality'] == 'ultra' and cfg.get('compact_search'):
        return 'high'
    return cfg['quality']
