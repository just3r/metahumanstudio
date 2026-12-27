"""Six calibrated views. Compare common landmarks, solve cameras and smooth 3D motion.
All annotation coordinates refer only to these two checksum-locked source files.
"""

import json, os, time
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from scipy.spatial.transform import Rotation
from studio import geometry as geo
from tools.phase3.ict import model
from tools.phase3.fixture import portrait_fixture

D = Path('reports/phase3')
OLD = [os.getenv('PHASE3_PORTRAIT_JOB', 'portrait'), os.getenv('PHASE3_STRIP_JOB', 'strip')]
OFFSET = np.array([0, 171.2, -0.69])
REF = Path('state/jobs') / OLD[1] / '2/head.obj'
PIVOT = np.array([0, 4, 7])
YAW = [0, 0, 30, 90, 30, 90]
FRONT = [0, 1]
SIDE = [3, 5]


# Multi-PIE ordering on the frontal, orthographic TOPOS reference at 40 px/cm.
def landmarks(mesh, tri):
    xy = portrait_fixture()['reference']
    pos = mesh.copy()
    pos[:, :2] = pos[:, :2] * [40, -40] + [400, 520]
    dep, _ = geo.raster(pos, tri, 800)
    pts = []
    for j, (x, y) in enumerate(xy):
        z = dep[y, x]
        if j < 17:
            if j == 8:
                z = 8.1
            else:
                # Front contour excludes the visible ear and the neck.
                z = [2.6, 3, 3.8, 4.4, 5, 5.9, 6.6, 7.4][min(j, 16 - j)]
        assert z > 0, (j, z)
        pts.append([(x - 400) / 40, (520 - y) / 40, z])
    return np.array(pts)


# Interpolate local displacements. Avoid changing correspondences between variants.
def sample(v, points):
    d, ix = cKDTree(v).query(points, k=6)
    w = 1 / (0.0005 + d * d)
    w /= w.sum(axis=1, keepdims=True)
    return lambda a: np.einsum('ij,ij...->i...', w, a[ix])


def contour(v):
    # Sagittal ridge at anatomically selected elevations, including vermilion and chin.
    y = np.array(
        [
            12,
            11,
            10,
            9.1,
            8.35,
            7.45,
            6.5,
            5.5,
            4.45,
            3.55,
            2.85,
            2.1,
            1.55,
            0.81,
            0.04,
            -0.96,
            -1.74,
            -2.36,
            -3.07,
            -3.76,
            -4.18,
        ]
    )
    a = v[(abs(v[:, 0]) < 0.95) & (v[:, 2] > 6)]
    out = []
    for h in y:
        q = a[np.argmax(a[:, 2] - 6 * (a[:, 1] - h) ** 2 - 0.48 * a[:, 0] ** 2)]
        out.append([0, q[1], q[2]])
    return np.array(out)


def silhouette(i):
    im = np.array(Image.open(D / f'source{i}.png'), float)
    sel = im[:, :, 0] - im[:, :, 2] > 19
    # Two profiles look in the same direction. Do not invent a mirrored camera.
    y = np.arange(im.shape[0])
    x = sel.shape[1] - 1 - np.argmax(sel[y, ::-1], axis=1)
    return np.c_[x, y]


mp_ids = [
    127,
    234,
    93,
    132,
    58,
    172,
    136,
    149,
    152,
    378,
    365,
    397,
    288,
    361,
    323,
    454,
    356,
    70,
    63,
    105,
    66,
    107,
    336,
    296,
    334,
    293,
    300,
    168,
    6,
    197,
    1,
    98,
    97,
    2,
    326,
    327,
    33,
    160,
    158,
    133,
    153,
    144,
    362,
    385,
    387,
    263,
    373,
    380,
    61,
    40,
    37,
    0,
    267,
    270,
    291,
    321,
    314,
    17,
    84,
    91,
    78,
    82,
    13,
    312,
    308,
    317,
    14,
    87,
]


def targets(method='fusion'):
    profiles = portrait_fixture()['profiles']
    data = json.loads((D / 'detections.json').read_text())
    result = []
    for i, rec in enumerate(data['views']):
        fan = np.array(rec['fan'])
        uv = fan[:, :2].copy()
        w = np.ones(68)
        w[:17] = 0.58
        w[17:27] = 0.23
        w[27:30] = 0.3
        w[31:36] = 0.66
        w[60:] = 0.25
        w[[8, 30, 36, 39, 42, 45, 48, 54]] = 1.22
        if rec['mp']:
            mp = np.array(rec['mp'])[mp_ids, :2]
            blend = np.clip(1 - np.linalg.norm(uv - mp, axis=1) / (24 if i == 0 else 12), 0, 1)
            if method == 'mp':
                uv = mp
            elif method == 'fusion':
                uv += 0.48 * blend[:, None] * (mp - uv)
        if i not in FRONT:
            w[:17] = 0
            w[8] = 0.78
        if i in SIDE:
            w[:8] = w[9:17] = 0
            w[22:27] = w[34:36] = w[42:48] = w[52:57] = w[60:] = 0
            w[[30, 33, 48, 51, 57]] = [1.05, 0.65, 0.95, 0.8, 0.86]
            w[36:42] *= 0.76
        elif i > 1:
            w[42:48] *= 0.73
        if i in SIDE:
            # The profile annotation fixes feature elevations. The horizontal coordinate
            # comes directly from the measured skin/background transition.
            heights = profiles[str(i)]
            uv = np.vstack([uv, silhouette(i)[heights]])
            w = np.r_[w, [0.45] * 3 + [0.78] * 4 + [0.83] * 6 + [0.98] * 8]
        else:
            uv = np.vstack([uv, np.zeros((21, 2))])
            w = np.r_[w, np.zeros(21)]
        result.append((uv, w))
    return result


def rot(c):
    return Rotation.from_euler('yxz', c[:3], degrees=True).as_matrix()


def project(p, c):
    a = (p - PIVOT) @ rot(c).T
    return a[:, :2] * [c[3], -c[3]] / (1 - a[:, 2:3] / 135) + c[4:]


def camera(p, i, target):
    uv, w = target
    s = 20.6 if i == 0 else 10.1
    if len(p) == 68:
        s = max(3.0, (uv[8, 1] - (uv[36, 1] + uv[45, 1]) * 0.5) / 11.48)
    yaw = YAW[i]
    init = np.array(
        [yaw, 0.0, 0.0, s, uv[30, 0] - s * 4.4 * np.sin(np.deg2rad(yaw)), uv[30, 1] - 4]
    )
    prior = np.array([4.5 if i in SIDE + FRONT else 8, 6, 4, 0.09 * s])

    def res(c):
        e = (project(p, c) - uv) * w[:, None] / s
        return np.r_[e.ravel(), 0.33 * (c[:4] - init[:4]) / prior]

    return least_squares(res, init, loss='soft_l1', f_scale=0.28, max_nfev=18).x


def energy(p, targets):
    cams = np.stack([camera(p, i, t) for i, t in enumerate(targets)])
    dist = []
    for (uv, w), c in zip(targets, cams):
        d = np.linalg.norm(project(p, c) - uv, axis=1)
        dist.append(float(np.average(d, weights=w**2)))
    norm = np.array(dist) / np.array([2, 1, 1, 1, 1, 1])
    return dict(
        px=dist,
        score=float(norm.mean()),
        test=float(norm[4:].mean()),
        train=float(norm[:4].mean()),
        cameras=cams.tolist(),
    )


def solve(p, basis, t, views, penalty, ng=14):
    # Gauss-Newton in identity coordinates. Eliminate camera nuisance directions
    # in each block before summing over photos. Huber weights retain the chin.
    k = basis.shape[-1]
    alpha = np.zeros(k)
    for it in range(ng):
        a = p + basis @ alpha
        blocks = []
        goals = []
        for i in views:
            uv, w = t[i]
            if w.sum() == 0:
                continue
            c = camera(a, i, t[i])
            r = rot(c)
            xyz = (a - PIVOT) @ r.T
            den = 1 - xyz[:, 2] / 135
            jac = (
                (r[None, :2, :] + xyz[:, :2, None] / (135 * den[:, None, None]) * r[None, 2:, :])
                * np.array([1, -1])[None, :, None]
                / den[:, None, None]
            )
            e = (uv - project(a, c)) / c[3]
            wt = w * np.minimum(1, 0.26 / (np.linalg.norm(e, axis=1) + 0.0001)) ** 0.5
            wt *= [1.32, 1, 0.77, 0.94, 0.77, 0.94][i]
            B = ((jac @ basis) * wt[:, None, None]).reshape(-1, k)
            b = (e * wt[:, None]).ravel()
            C = (
                np.stack(
                    [
                        ((project(a, c + h) - project(a, c)) / c[3] * wt[:, None]).ravel()
                        for h in 0.001 * np.eye(6)
                    ],
                    axis=1,
                )
                * 1000
            )
            prior = np.array([0.032, 0.04, 0.05, 0.22, 0.0001, 0.0001])
            block = np.column_stack([B, b])
            block -= C @ np.linalg.solve(C.T @ C + np.diag(prior**2), C.T @ block)
            blocks.append(block[:, :-1])
            goals.append(block[:, -1])
        A = np.vstack(blocks)
        b = np.hstack(goals)
        da = np.linalg.solve(A.T @ A + np.eye(k) * penalty**2, A.T @ b - penalty**2 * alpha)
        alpha += da * 0.72
        if np.linalg.norm(da) < 0.0008:
            break
    return alpha


def field(points, centers):
    # Radial basis in centimetres, with symmetric and asymmetric components.
    d = cdist(points, centers)
    s = np.where(centers[:, 1] > 7.9, 2.28, np.where(centers[:, 2] > 7.4, 1.17, 2.12))
    return np.exp(-0.5 * (d / s) ** 2)


def kernel(v, p):
    centers = np.array(
        [
            [0, 11, 8.8],
            [0, 8.3, 9],
            [0, 6.4, 9],
            [0, 4.1, 11],
            [0, 2.3, 9.7],
            [0, 0.8, 10],
            [0, -0.8, 9.7],
            [0, -3.5, 9],
        ]
        + [
            [x, y, z]
            for x, y, z in [
                (2.6, 9, 8.4),
                (5.4, 9, 6.9),
                (1.85, 6.8, 8.2),
                (3.3, 7.65, 8.1),
                (3.35, 6.1, 8),
                (4.65, 7, 7.3),
                (6.9, 6, 3.9),
                (5.5, 5, 7),
                (3, 4, 8.6),
                (1.45, 3, 9.4),
                (2.65, 0.2, 8.5),
                (1.35, -1, 9.4),
                (4, 0.9, 7.4),
                (6.4, 2.6, 4),
                (5.8, -0.4, 4.9),
                (4.15, -2, 6.1),
                (2.6, -3.35, 7.6),
                (1.32, -3.54, 8.5),
            ]
        ]
    )

    def f(x):
        L = field(x, centers)
        R = field(x, centers * [-1, 1, 1])
        band = np.clip((x[:, 2] + 2) / 5, 0, 1) * np.clip((x[:, 1] + 8.5) / 4, 0, 1)
        band = band * band * (3 - 2 * band)
        both = np.zeros((len(x), 3, len(centers), 3, 2))
        for j, sign in enumerate([-1, 1, 1]):
            both[:, j, :, j, 0] = (L + sign * R) * 0.5
            both[:, j, :, j, 1] = (L - sign * R) * 0.093
        return both.reshape(len(x), 3, -1) * band[:, None, None]

    return f(p), f


def load():
    meshes = {}
    for name, id in zip(['portrait', 'strip'], OLD):
        for j in range(4):
            meshes[f'{name}-{j}'] = (
                geo.read_obj(Path('state/jobs') / id / str(j) / 'head.obj')[0] - OFFSET
            )
    for j in range(2, 6):
        meshes[f'view-{j}'] = geo.read_obj(Path(f'.candidate/state/p3-{j}/2/head.obj'))[0] - OFFSET
    return meshes


def write_obj(v, out, reference=REF):
    raw = out / 'source.obj'
    out.mkdir(exist_ok=True, parents=True)
    with raw.open('w') as f:
        np.savetxt(f, v + OFFSET, fmt='v %.8f %.8f %.8f')
        for l in reference.read_text().splitlines(True):
            if l.startswith(('vt ', 'f ')):
                f.write(l)
    geo.convert(raw, out)


def main():
    YAW[:] = portrait_fixture()['yaw']
    t0 = time.monotonic()
    v0, n0, _, _, tri, _ = geo.validate(REF)
    v0 -= OFFSET
    anchors = np.vstack([landmarks(v0, tri), contour(v0)])
    get = sample(v0, anchors)
    meshes = load()
    train = [0, 1, 2, 3]
    allviews = range(6)
    t = targets()
    results = {}

    def record(name, p):
        r = results[name] = energy(p, t)
        print(
            f'{name:26} train {r["train"]:.3f} test {r["test"]:.3f}',
            np.round(r['px'], 2),
            flush=True,
        )

    for name, v in meshes.items():
        record(name, anchors + get(v - v0))
    # Independent morphable model, fitted with the same observations and cameras.
    data = np.load(model / 'basis.npz')
    idx = json.loads((model / 'vertex_indices.json').read_text())['idx_to_landmark_verts']
    v = data['mean'].astype(float) + [0, 3.54, -1.56]
    modes = data['modes'].transpose(1, 2, 0)
    c = contour(v[:9409])
    p = np.vstack([v[idx], c])
    modes_p = np.concatenate([modes[idx], sample(v[:9409], c)(modes[:9409])])
    record('ICT neutral', p)
    for views, suffix in [(train, 'cv'), (allviews, 'all')]:
        a = solve(p, modes_p, t, views, 0.118)
        record('ICT PCA ' + suffix, p + modes_p @ a)
        np.savez(D / f'ict-{suffix}.npz', coeff=a, points=p + modes_p @ a)
    # Candidate selection excludes both withheld panels.
    best = sorted(
        [k for k in meshes if k not in ('view-4', 'view-5')], key=lambda k: results[k]['train']
    )[:3]
    print('shortlist', best)
    base = np.mean([meshes[k] for k in best], axis=0)
    # Preserve the fine folds behind the lip corners when averaging different decodes.
    # Blend a locally smoothed displacement here instead of averaging the vertices.
    m = (abs(v0[:, 1]) < 1.6) & (abs(v0[:, 0]) < 3.6) & (v0[:, 2] > 6.8)
    x = v0[m]
    weights = np.exp(-0.5 * (cdist(x, x) / 0.32) ** 2)
    weights /= weights.sum(1, keepdims=True)
    u = (
        np.clip((1.45 - abs(x[:, 1])) / 0.9, 0, 1)
        * np.clip((3.45 - abs(x[:, 0])) / 0.8, 0, 1)
        * np.clip((x[:, 2] - 7) / 0.8, 0, 1)
    )
    base[m] += u[:, None] * (x + weights @ (base[m] - x) - base[m])
    p = anchors + get(base - v0)
    record('TOPOS mean', p)
    basis, apply = kernel(base, p)
    configs = [
        ('mp', [0, 1, 2], 0.235),
        ('fan', train, 0.235),
        ('fusion', train, 0.235),
        ('fusion', train, 0.38),
        ('fusion', train, 0.16),
    ]
    trials = []
    for method, views, r in configs:
        name = f'{method} cv {r}'
        a = solve(p, basis, targets(method), views, r)
        record(name, p + basis @ a)
        trials.append((results[name]['test'], name, r, method))
    # Use a multi-view consensus for the final model. Hyperparameters selected
    # on the two validation panels. They are not an independent test population.
    _, chosen, r, method = min(x for x in trials if x[3] == 'fusion')
    results['selected'] = {'models': best, 'setting': chosen}
    np.savez(D / 'before.npz', v=v0, points=anchors, cams=results['strip-2']['cameras'])
    B = apply(base)
    for name, lam in [('soft', 0.48), ('fitted', r)]:
        a = solve(p, basis, t, allviews, lam)
        d = B @ a
        # Cap large excursions continuously to protect the unseen skull.
        d /= np.sqrt(1 + (np.linalg.norm(d, axis=1, keepdims=True) / 0.82) ** 4) ** 0.5
        v = base + d
        pts = anchors + get(v - v0)
        record(name, pts)
        out = D / name
        write_obj(v, out)
        _, n, _, _, _, _ = geo.validate(out / 'head.obj')

        def area(x):
            l, m, u = x[tri].transpose(1, 0, 2)
            return np.cross(m - l, u - l)

        pre = area(base)
        post = area(v)
        vcheck = np.sum(pre * post, axis=1)
        assert vcheck.min() > 0
        results[name].update(
            max_displacement_cm=np.linalg.norm(d, axis=1).max(),
            min_area_ratio=(vcheck / (pre**2).sum(1)).min(),
            flips=int((vcheck < 0).sum()),
        )
        np.savez(D / f'{name}.npz', v=v, points=pts, cams=results[name]['cameras'])
        print('safety', results[name]['max_displacement_cm'], results[name]['min_area_ratio'])
    results['elapsed'] = time.monotonic() - t0
    (D / 'scores.json').write_text(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
