"""Calibrate a neutral pair of globes without moving the head or changing its UVs."""

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from tools.heads.solve import project
from tools.phase3.fit import rot

BASE_IRIS = 0.441
SKIN_MARGIN = 0.026  # cm, leaves space for the additional .013 cm corneal shell


def frame(axis):
    """Rotation that carries the neutral +Z pole to the measured optical axis."""
    return Rotation.from_rotvec(
        np.r_[-axis[1], axis[0], 0.0]
        * (np.arcsin(np.linalg.norm(axis[:2])) / max(1e-10, np.linalg.norm(axis[:2])))
    ).as_matrix()


def optics(c, center, radius, axis, ratio):
    # The centre of the iris plane is behind the apex of the cornea.
    p = center + axis * radius * np.sqrt(1 - ratio**2)
    limb = frame(axis)[:, 0] * radius * ratio
    uv = project(np.array([p, p + limb, p - limb]), c)
    return uv[0], np.linalg.norm(uv[1] - uv[2]) * 0.5


def sockets(v, point, uv):
    masks = []
    for sign in (-1, 1):
        ids = np.unique(
            point[(uv[:, 1] > 0.078) & (uv[:, 1] < 0.13) & (sign * (uv[:, 0] - 0.5) > 0.458)]
        )
        lo, hi = v[ids].min(0), v[ids].max(0)
        radius = (hi[0] - lo[0]) * 0.59
        center = (lo + hi) * 0.5
        center[0] -= sign * 0.104
        center[1] += 0.024
        inset = 0.42 + 0.335 * np.clip((hi[2] - lo[2] - 0.83) / 0.4, 0, 1)
        center[2] = hi[2] - 0.872 * radius - inset
        masks.append((ids, lo, hi, center, radius))
    return masks


def fit_globes(d, v, sockets):
    path = d / 'experts/eyes.npz'
    if not path.is_file() or not (d / 'solution.npz').is_file():
        return {}
    with np.load(path, allow_pickle=False) as rec:
        iris, conf, radii, gaze = [
            rec[k].astype(float) for k in ('iris', 'confidence', 'radius', 'gaze')
        ]
    with np.load(d / 'solution.npz', allow_pickle=False) as solution:
        cams = solution['cams']
    n = len(cams)
    if (
        iris.shape != (n, 2, 2)
        or gaze.shape != (n, 2, 3)
        or conf.shape != (n, 2)
        or radii.shape != (n, 2)
    ):
        return {}
    if not all(np.isfinite(a).all() for a in (iris, gaze, conf, radii, cams)):
        return {}
    valid = (
        (conf.min(1) > 0.40) & (abs(cams[:, 0]) < 50) & (abs(cams[:, 2]) < 30) & (radii.min(1) > 2)
    )
    indices = np.flatnonzero(valid)
    if not len(indices) or np.min(abs(cams[indices, 0])) > 16:
        return {}
    # Use one shared gaze for the neutral frame. Averted gaze is not stored as asymmetry.
    axes = np.array([gaze[i] @ rot(cams[i]) for i in indices])
    direction = np.median(axes, axis=(0, 1))
    if direction[2] < 0.90:
        return {}
    anchors = np.stack([m[3] for m in sockets])
    sizes = np.array([m[4] for m in sockets])
    skin = []
    relief = np.zeros(10)
    for k, (ids, _, _, center, radius) in enumerate(sockets):
        close = np.linalg.norm(v - center, axis=1) < radius + 0.6
        close[ids] = False
        if not close.any():
            return {}
        near = v[close]
        skin.append(near)
        clearance = np.linalg.norm(near - center, axis=1).min() - radius
        # A bad initial socket must not legitimise a penetration of the lower lid.
        # Permit extra backward motion for that eye only, without relaxing the margin.
        relief[3 * k + 2] = np.clip(2 * (SKIN_MARGIN - clearance), 0, 0.22)
    scales = np.array([np.cos(np.deg2rad(cams[i, 0])) ** 3 for i in indices])[:, None]
    weights = np.sqrt(conf[indices] * scales)
    depth = min(0.11, np.ptp(cams[indices, 0]) * 0.003 + 0.001)

    # Compensate a slight horizontal bias in eye centres using separate offsets.
    # Rotation and apparent iris size are shared to avoid crossed or unequal eyes.
    def decode(p):
        centers = anchors + p[:6].reshape(2, 3)
        axis = np.r_[p[6:8], np.sqrt(1 - p[6:8] @ p[6:8])]
        return centers, sizes * (1 + p[8]), axis, BASE_IRIS + p[9]

    def errors(p):
        centers, radius, axis, ratio = decode(p)
        coords = np.empty((len(indices), 2, 2))
        sizes_uv = np.empty((len(indices), 2))
        for j, i in enumerate(indices):
            for k in range(2):
                coords[j, k], sizes_uv[j, k] = optics(cams[i], centers[k], radius[k], axis, ratio)
        return coords - iris[indices], sizes_uv - radii[indices]

    def residual(p):
        centers, radius, axis, ratio = decode(p)
        xy, dr = errors(p)
        guard = np.concatenate(
            [
                np.maximum(
                    radius[k] + SKIN_MARGIN - np.linalg.norm(skin[k] - centers[k], axis=1), 0
                )
                for k in range(2)
            ]
        )
        return np.r_[
            (xy * weights[:, :, None]).ravel(),
            (0.62 * dr * weights).ravel(),
            p[:6] / np.tile([0.145, 0.095, 0.075], 2),
            p[8] / 0.024,
            p[9] / 0.063,
            (p[6:8] - direction[:2]) / 0.073,
            p[6:8] / 0.105,
            guard * 140,
        ]

    bounds = np.r_[np.tile([0.17, 0.094, depth], 2), 0.115, 0.115, 0.038, 0.070]
    start = np.zeros(10)
    fitted = least_squares(
        residual, start, bounds=(-bounds - relief, bounds), loss='soft_l1', f_scale=1.6, max_nfev=40
    ).x
    prior = np.linalg.norm(errors(start)[0], axis=2)
    prior_size = np.abs(errors(start)[1])
    for gain in (1.0, 0.86, 0.68, 0.45, 0.25):
        p = gain * fitted
        centers, radius, axis, ratio = decode(p)
        xy, dr = errors(p)
        dist = np.linalg.norm(xy, axis=2)
        gaps = [np.linalg.norm(skin[k] - centers[k], axis=1).min() - radius[k] for k in range(2)]
        if min(gaps) < SKIN_MARGIN - 0.003:
            continue
        if not (dist.mean() + 0.04 < prior.mean() and (dist.mean(0) < prior.mean(0) + 0.02).all()):
            continue
        if (
            dist[np.argmin(abs(cams[indices, 0]))].mean()
            > prior[np.argmin(abs(cams[indices, 0]))].mean() + 0.04
        ):
            continue
        if abs(dr).mean() > prior_size.mean() + 0.02:
            continue
        return {
            key: dict(
                center=centers[k].tolist(),
                radius=float(radius[k]),
                axis=axis.tolist(),
                iris_ratio=float(ratio),
                views=indices.tolist(),
                before_px=float(prior[:, k].mean()),
                after_px=float(dist[:, k].mean()),
                before_radius_px=float(prior_size[:, k].mean()),
                after_radius_px=float(abs(dr[:, k]).mean()),
                clearance_mm=float(gaps[k] * 10),
            )
            for k, key in enumerate(('Eye_R', 'Eye_L'))
        }
    return {}


def iris_uv(uv, ratio):
    """Map the procedural eye material to the measured angular extent on the globe."""
    arc = np.arcsin(ratio)
    scale = (0.49 * 0.98) / arc
    local = (uv - 0.5) * [2 * np.pi, np.pi]
    t = np.clip((1.45 - np.linalg.norm(local, axis=1)) / 0.77, 0, 1)
    return uv + (uv - 0.5) * (scale - 1) * (t * t * (3 - 2 * t))[:, None]
