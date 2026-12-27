"""Follow additional surface points across views. Unseen points never enter the solve."""

import numpy as np
from PIL import Image
from scipy.spatial.distance import cdist

from studio import geometry as geo
from studio.search import measured, separation
from tools.phase3.fit import PIVOT, rot
from tools.phase3.live import anchors


def depthfit(d, verts, cams, records, tri, project, side):
    eligible = [
        i for i, c in enumerate(cams) if records[i]['mp'] and i not in side and abs(c[0]) < 55
    ]
    if not eligible:
        return verts, dict(points=0)
    primary = min(
        eligible,
        key=lambda i: (
            abs(cams[i][0])
            + 0.004 * (max(r['crop']['size'] for r in records) - records[i]['crop']['size'])
        ),
    )
    c = cams[primary]

    def render(cam):
        return geo.raster(np.c_[project(verts, cam) * 4, (verts - PIVOT) @ rot(cam)[2]], tri, 1536)[
            0
        ]

    def sample(im, xy):
        p = np.rint(xy * 4).astype(int).clip(0, 1535)
        return im[p[:, 1], p[:, 0]]

    def allowed(i, xy):
        mask = np.array(Image.open(d / f'mask{i}.png'))
        p = np.rint(xy * 512 / 384).astype(int).clip(0, 511)
        return np.isin(mask[p[:, 1], p[:, 0]], [1, 2, 3, 10])

    xy = np.array(records[primary]['mp'])[:468, :2]
    z = sample(render(c), xy)
    local = ((xy - c[7:]) * (1 - z[:, None] * c[3] / c[6]) - c[4:6] + c[7:]) / [c[3], -c[3]]
    pos = np.c_[local, z] @ rot(c) + PIVOT
    x, y, f = pos.T
    valid = (z > -20) & allowed(primary, xy) & (f > 4) & (y > -3.9) & (y < 12.5) & (abs(x) < 6.4)
    valid &= ~((abs(y - 6.83) < 1.02) & (abs(abs(x) - 3.24) < 1.8)) & ~(
        (abs(y) < 1.18) & (abs(x) < 2.9)
    )
    if valid.sum() < 40:
        return verts, dict(points=0)
    q = pos[valid]
    # Smooth, nearly symmetric corrections along the head depth axis, with pinned landmarks.
    centers = np.array([[x, y, 8.2] for y in np.arange(-3, 13, 1.8) for x in np.arange(0, 7, 1.7)])

    def field(p):
        a = p.copy()
        a[:, 0] = abs(a[:, 0])
        b = np.exp(-0.5 * (cdist(a, centers) / 1.8) ** 2)
        return b * np.clip((p[:, 2:] - 2) / 4, 0, 1) * np.clip((p[:, 1:2] + 5) / 2, 0, 1)

    B = field(q)
    blocks = []
    goals = []
    views = []
    tracks = []
    views_fit = measured(records, primary=primary, cameras=cams)
    span = separation(views_fit['angles'], views_fit['pitch'])
    for i in eligible:
        if i == primary or span[i, primary] < 6:
            continue
        r = cams[i]
        obs = np.array(records[i]['mp'])[:468, :2][valid]
        pix = project(q, r)
        e = obs - pix
        ok = (
            (abs(sample(render(r), pix) - (q - PIVOT) @ rot(r)[2]) < 0.24)
            & allowed(i, obs)
            & (np.linalg.norm(e, axis=1) < 12)
        )
        if ok.sum() < 40:
            continue
        # Reject global translation bias and detector drift before solving for local depth.
        e -= np.median(e[ok], axis=0)
        jac = (project(q + [0, 0, 0.01], r) - pix) * 100
        w = ok / np.sqrt(1 + (np.linalg.norm(e, axis=1) / 3.7) ** 2)
        w *= np.sqrt(views_fit['weights'][i]) * min(1.0, span[i, primary] / 15)
        blocks.append((B[:, None, :] * (jac * w[:, None])[:, :, None]).reshape(-1, len(centers)))
        goals.append((e * w[:, None]).ravel())
        tracks.append((e, jac, ok))
        views.append(i)
    if not blocks:
        # Single-view depth is a weak prior, never a measured profile.
        prior = records[primary].get('relative_z')
        if not prior:
            return verts, dict(points=len(q), mode='no-parallax')
        relative = -np.asarray(prior)[:468][valid]
        ref = z[valid]
        A = np.c_[relative, np.ones(len(relative))]
        depth = A @ np.linalg.lstsq(A, ref, rcond=None)[0]
        blocks = [B * 4]
        goals = [(depth - ref).clip(-0.5, 0.5) * 2.5]
    M = np.vstack(blocks)
    b = np.hstack(goals)
    lock = field(anchors(verts))
    a = np.linalg.solve(M.T @ M + 260 * np.eye(len(centers)) + 180 * lock.T @ lock, M.T @ b)

    def displacement(p):
        x, y, z = p.T
        protection = 1 - np.exp(
            -0.5 * ((abs(x) - 3.35) / 1.24) ** 2 - 0.5 * ((y - 6.86) / 1.05) ** 2
        )
        protection *= 1 - np.exp(-0.5 * (x / 2.5) ** 2 - 0.5 * (y / 1.53) ** 2)
        protection *= 1 - 0.88 * np.exp(-0.5 * (x / 1.23) ** 2)
        return 0.25 * np.tanh(field(p) @ a / 0.25) * protection

    stats = dict(
        points=len(q),
        reference=primary,
        views=views,
        mode='parallax' if views else 'relative-depth',
    )
    if tracks:

        def err(scale):
            return float(
                np.mean(
                    [
                        np.linalg.norm(
                            (e - scale * j * displacement(q)[:, None])[ok], axis=1
                        ).mean()
                        for e, j, ok in tracks
                    ]
                )
            )

        stats.update(before=err(0), after=err(1))
        if stats['after'] >= stats['before']:
            return verts, stats
    result = verts.copy()
    result[:, 2] += displacement(verts)
    stats['peak_mm'] = float(abs(result - verts).max() * 10)
    return result, stats
