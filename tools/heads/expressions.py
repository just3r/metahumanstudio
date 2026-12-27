"""Transfer ICT FaceKit expression displacements to the fitted TOPOS surface."""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.interpolate import RBFInterpolator
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from studio import geometry as geo
from studio import skin
from tools.phase3.fit import OFFSET, model
from tools.phase3.live import anchors
from tools.experts.eyes.fit import fit_globes, frame, iris_uv, sockets


def motion():
    data = np.load(model / 'expressions.npz')
    out = {}
    for key, m in zip(data['names'], data['motions']):
        name = key.replace('_L', 'Left').replace('_R', 'Right')
        if name.startswith(('browInnerUp', 'cheekPuff')):
            name = key.split('_')[0]
        out[name] = out.get(name, 0) + m
    assert len(out) == 51
    return list(out), np.array(list(out.values()))


def sphere():
    u, v = np.meshgrid(np.linspace(0, 1, 65), np.linspace(0, 1, 33))
    a, b = (u - 0.5) * np.pi * 2, (0.5 - v) * np.pi
    pos = np.stack([np.cos(b) * np.sin(a), np.sin(b), np.cos(b) * np.cos(a)], -1).reshape(-1, 3)
    p = np.arange(u.size).reshape(u.shape)[:-1, :-1].ravel()
    return pos, np.stack([u, v], -1).reshape(-1, 2), np.stack([p, p + 65, p + 66, p + 1], 1)


def transfer(d, v, tri):
    names, m = motion()
    mean = np.load(model / 'basis.npz')['mean'] + [0, 3.54, -1.56]
    lm = json.loads((model / 'vertex_indices.json').read_text())['idx_to_landmark_verts']
    landmarks = anchors(v)
    src = mean[lm]
    # Regularise extrapolation at the temples, skull and neckline.
    pins = mean[:9409:80]
    pins = pins[(pins[:, 2] < 1) | (pins[:, 1] > 13)]
    warp = RBFInterpolator(
        np.vstack([src, pins]), np.vstack([landmarks - src, np.zeros_like(pins)]), smoothing=0.23
    )
    aligned = mean + warp(mean)
    dist, ix = cKDTree(aligned[:9409]).query(v, k=7)
    weights = 1 / (0.003 + dist**2) ** 1.35
    weights /= weights.sum(1, keepdims=True)
    delta = np.array([np.einsum('ij,ijk->ik', weights, k[ix]) for k in m])
    x, y, z = v.T
    delta *= np.clip((z + 4) / 6, 0, 1)[None, :, None] * np.clip((y + 9) / 4, 0, 1)[None, :, None]
    # A gentle surface filter suppresses marker discontinuities on the lower jaw.
    src_i = tri.ravel()
    dst_i = np.roll(tri, 1, axis=1).ravel()
    from scipy.sparse import csr_matrix

    adj = csr_matrix((np.ones(len(src_i)), (src_i, dst_i)), shape=(len(v), len(v)))
    adj = adj + adj.T
    den = np.maximum(1, adj.sum(axis=1).A)
    for k in delta:
        for i in range(2):
            k[:] = 0.47 * k + 0.53 * (adj @ k) / den
    # Distance along the mesh distinguishes the two lips even when spatially touching.
    from scipy.sparse.csgraph import dijkstra

    edges = np.unique(np.sort(tri[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), 1), axis=0)
    i, j = edges.T
    graph = csr_matrix((np.linalg.norm(v[i] - v[j], axis=1), (i, j)), shape=adj.shape)
    top, bottom = dijkstra(graph, directed=False, indices=[2907, 2881])
    region = (np.minimum(top, bottom) < 4.0) & (abs(x) < 3.5) & (z > 6.0)
    part = np.zeros(len(v))
    part[region] = np.clip(0.5 + (top[region] - bottom[region]) * 0.46, 0, 1)
    w = np.clip((3.22 - abs(x)) / 0.99, 0, 1) * np.clip((2.3 - abs(y)) / 0.91, 0, 1) * region
    jaw = delta[names.index('jawOpen')]
    lower = np.c_[0.01 * x, np.full_like(x, -3.39), np.full_like(x, -1.67)]
    upper = np.c_[np.zeros_like(x), np.full_like(x, -0.17), np.zeros_like(x)]
    jaw += (upper + (lower - upper) * part[:, None] - jaw) * w[:, None]
    jaw *= 0.8
    if (d / 'experts' / 'mid.npz').is_file():
        from tools.heads.mandible import shape

        jaw[:] = shape(v, tri, jaw, top, bottom, graph)
    for side in ['Left', 'Right']:
        smile = delta[names.index('mouthSmile' + side)]
        center = np.exp(-0.5 * (x / 1.82) ** 2) * w
        smile[:, 1] += center * (0.11 - 0.28 * part)
    point, uv, _, _ = skin.layout()
    result = dict(names=names)
    regions = sockets(v, point, uv)
    measured = fit_globes(d, v, regions)
    for sign, side in [(1, 'Left'), (-1, 'Right')]:
        _, lo, hi, iris, radius = regions[int(sign > 0)]
        refined = measured.get('Eye_' + side[0])
        if refined:
            iris = np.array(refined['center'])
            radius = refined['radius']
        u = x - iris[0]
        dy = y - iris[1]

        def smooth(a, b, f):
            t = np.clip((f - a) / (b - a), 0, 1)
            return t * t * (3 - 2 * t)

        amount = (
            (1 - smooth(0.92, 1.58, abs(u)))
            * (1 - smooth(0.65, 1.52, abs(dy)))
            * smooth(lo[2] - 0.75, lo[2] - 0.08, z)
        )
        lid = delta[names.index('eyeBlink' + side)]
        lid[:] = 0
        lid[:, 1] = amount * (0.12 * (u / 1.26) ** 2 + 0.032 * u * sign - 0.16 - dy) * 0.995
        front = iris[2] + np.sqrt(
            np.maximum(0, (radius + 0.11) ** 2 - u * u - (dy + lid[:, 1]) ** 2)
        )
        lid[:, 2] = (
            np.maximum(0, front - z)
            * smooth(lo[2] - 0.65, lo[2] - 0.05, z)
            * (1 - smooth(1.05, 1.42, abs(u)))
            * (1 - smooth(0.9, 1.38, abs(dy)))
        )
        ns, st, faces = sphere()
        if refined:
            ns = ns @ frame(np.array(refined['axis'])).T
            st = iris_uv(st, refined['iris_ratio'])
        for part in ('Eye', 'Cornea'):
            name = part + side
            pos = ns * (radius + (0.013 if part == 'Cornea' else 0))
            changes = np.zeros((51, *pos.shape), 'f')
            for axis, ang, tag in [
                ('y', -23 * sign, 'In'),
                ('y', 27 * sign, 'Out'),
                ('x', -21, 'Up'),
                ('x', 24, 'Down'),
            ]:
                changes[names.index('eyeLook' + tag + side)] = (
                    Rotation.from_euler(axis, ang, degrees=True).apply(pos) - pos
                )
            result.update(
                {name: pos + iris, name + 'UV': st, name + 'Faces': faces, name + 'Delta': changes}
            )
    return result, measured, delta, aligned, m


def main(d):
    (d / 'stage.tmp').write_text(
        json.dumps(dict(stage='Sovitetaan silmät, hampaat ja 51 ilmemuotoa'))
    )
    (d / 'stage.tmp').replace(d / 'progress.json')
    obj = d / '0/head.obj'
    v, _, _, _, tri, _ = geo.validate(obj)
    v -= OFFSET
    result, measured, delta, aligned, m = transfer(d, v, tri)
    names = result['names']
    result['sha'] = geo.sha(obj)
    mouth = aligned[14062:21451].copy()
    mouth[:, 2] -= 0.22
    mouth_delta = m[:, 14062:21451].copy()
    mouth_delta[names.index('jawOpen')] *= 0.8
    faces = []
    material = ''
    for line in (model / 'generic_neutral_mesh.obj').read_text().splitlines():
        if line.startswith('usemtl '):
            material = line.split()[1]
        if line.startswith('f ') and material in ('M_Teeth', 'M_GumsTongue'):
            f = [int(k.split('/')[0]) - 14063 for k in line.split()[1:]]
            faces.append(f if len(f) == 4 else f + [-1])
    st = np.c_[
        0.5 + mouth[:, 0] / 9,
        np.clip(0.5 - mouth[:, 1] / 8, 0.05, 0.95) * 0.45
        + np.where(np.arange(len(mouth)) < 2977, 0.53, 0.02),
    ]
    result.update(
        Teeth=mouth,
        TeethFaces=faces,
        TeethUV=st,
        TeethDelta=mouth_delta,
        HeadDelta=delta.astype('f'),
    )
    assert np.isfinite(delta).all() and np.all(np.abs(delta).max((1, 2)) > 1.0e-4)
    np.savez_compressed(d / 'parts.npz', **result)
    if (d / 'experts').is_dir():
        report = d / 'experts' / 'eye-fit.json'
        report.with_suffix('.tmp').write_text(json.dumps(measured, allow_nan=False))
        report.with_suffix('.tmp').replace(report)


if __name__ == '__main__':
    main(Path(sys.argv[1]))
