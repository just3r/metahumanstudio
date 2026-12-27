"""Local DCC preparation for Unreal, never loaded by the network service."""

from pathlib import Path
import tempfile
import json
import subprocess
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from studio import geometry, skin
from tools.phase3.fit import OFFSET
from tools.phase3.live import anchors


def load(root):
    meta = iter((root / 'structure.txt').read_text().splitlines())
    nj, nm, lods, gen, version = map(int, next(meta).split())
    joints = [next(meta).split() for _ in range(nj)]
    parent = np.array([int(p) for p, _ in joints])
    names = [n for _, n in joints]
    meshes = []
    with (root / 'neutral.bin').open('rb') as f:
        bind = np.fromfile(f, '<f4', nj * 10).reshape(nj, 10).astype(float)
        for _ in range(nm):
            n, c, name = next(meta).split()
            pos = np.fromfile(f, '<f4', int(n) * 3).reshape(-1, 3).astype(float)
            norm = np.fromfile(f, '<f4', int(c) * 3).reshape(-1, 3).astype(float)
            k = np.fromfile(f, '<u4', 1)[0]
            idx = np.fromfile(f, '<u4', k).reshape(-1, 3, 2)
            meshes.append((name, pos, norm, idx))
        assert not f.read(1)
    return names, parent, bind, meshes


def world(parent, bind):
    local = Rotation.from_quat(bind[:, 3:7]).as_matrix()
    r = local.copy()
    p = bind[:, :3].copy()
    for i, j in enumerate(parent):
        if i == j:
            continue
        assert j < i
        r[i] = r[j] @ local[i]
        p[i] = p[j] + r[j] @ p[i]
    return p, r


def smooth(t):
    x = np.clip(t, 0, 1)
    return x * x * (3 - 2 * x)


def normals(pos, original, idx):
    a, b, c = pos[idx[:, :, 0]].transpose(1, 0, 2)
    cross = np.cross(b - a, c - a)
    out = np.zeros_like(original)
    for k in range(3):
        np.add.at(out, idx[:, k, 1], cross)
    length = np.linalg.norm(out, axis=1)
    good = length > 1e-10
    out[good] /= length[good, None]
    out[~good] = original[~good]
    if np.median((out * original).sum(1)) < 0:
        out[good] *= -1
    return out


def align_lining(job, raw, report):
    point, uv, tri, _ = skin.layout()
    parts = np.load(job / 'parts.npz')
    doc = dict(
        head=(raw[point] - OFFSET).tolist(),
        uv=uv.tolist(),
        tri=tri.tolist(),
        eyes=[parts['Eye' + s].tolist() for s in ('Left', 'Right')],
    )
    corrections = json.loads(
        subprocess.check_output(['node', 'tools/phase4/lining.mjs'], input=json.dumps(doc).encode())
    )
    fitted = raw.copy()
    for i, delta in corrections:
        assert 0.06 < uv[i, 1] < 0.15 and abs(uv[i, 0] - 0.5) > 0.45
        assert np.count_nonzero(point == point[i]) == 1 and np.linalg.norm(delta) < 0.25
        fitted[point[i]] += delta
    report['lining_points'] = len(corrections)
    report['lining_landmark_shift_mm'] = float(
        np.max(np.linalg.norm(anchors(raw) - anchors(fitted), axis=1)) * 10
    )
    return fitted


def calibrate(root, job, report):
    names, parent, bind, meshes = load(root)
    world_pos, r = world(parent, bind)
    ref = meshes[0][1]
    raw = align_lining(job, geometry.read_obj(job / '0/head.obj')[0], report)
    offset = np.median(anchors(ref) - anchors(raw), axis=0)
    target = raw + offset
    origin = OFFSET + offset
    # Retain this DNA's neck interface and body height. Transition below chin.
    fade = smooth((ref[:, 1] - origin[1] + 13.4) / 7.2)
    idx = meshes[0][3][:, :, 0]
    edges = np.sort(idx[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
    unique, n = np.unique(edges, axis=0, return_counts=True)
    boundary = np.unique(unique[n == 1])
    fade *= smooth(cKDTree(ref[boundary]).query(ref)[0] / 3.8)
    delta = (target - ref) * fade[:, None]
    desired = ref + delta
    assert np.max(abs(desired[boundary] - ref[boundary])) < 1e-8
    fit_error = np.linalg.norm(anchors(target) - anchors(desired), axis=1) * 10
    assert fit_error.max() < 0.05
    tree = cKDTree(ref)

    def warp(x, k=12):
        dist, neighbors = tree.query(x, k=k)
        w = 1 / (0.003 + dist**2) ** 1.4
        w /= w.sum(axis=1, keepdims=True)
        return (
            x
            + np.einsum('ij,ijk->ik', w, delta[neighbors])
            * smooth((5.5 - dist[:, 0]) / 3.7)[:, None]
        )

    nextpos = world_pos.copy()
    facial = np.array([i for i, name in enumerate(names) if name.startswith('FACIAL_')])
    nextpos[facial] = warp(world_pos[facial], 22)
    # Displace eyeballs rigidly to the calibrated optical centres. Maintain
    # the original optical axes, joint orientations, pupil and corneal scale.
    parts = np.load(job / 'parts.npz')
    eyes = {}
    for side in ['Left', 'Right']:
        j = names.index('FACIAL_' + side[0] + '_Eye')
        p = parts['Eye' + side]
        center = (p.min(0) + p.max(0)) / 2 + origin
        move = center - world_pos[j]
        eyes['eye' + side] = move
        for k, name in enumerate(names):
            if name in [names[j], names[j] + 'Parallel', 'FACIAL_' + side[0] + '_Pupil']:
                nextpos[k] = world_pos[k] + move
    dental = np.median(
        delta[
            (abs(ref[:, 0]) < 1.6)
            & (abs(ref[:, 1] - origin[1]) < 0.9)
            & (ref[:, 2] > origin[2] + 8.4)
        ],
        axis=0,
    )
    for i, name in enumerate(names):
        if 'Teeth' in name or 'Tongue' in name:
            nextpos[i] = world_pos[i] + dental
    local = np.einsum('nji,nj->ni', r[parent], nextpos - nextpos[parent])
    local[0] = bind[0, :3]
    assert np.isfinite(local).all()
    with (root / 'calibrated.bin').open('wb') as out:
        local.astype('<f4').tofile(out)
        for i, (name, vertices, norm, tri) in enumerate(meshes):
            kind = name.split('_lod')[0]
            if i == 0:
                x = desired
            elif kind in eyes:
                x = vertices + eyes[kind]
            elif kind in ('teeth', 'saliva'):
                x = vertices + dental
            else:
                x = warp(vertices)
            assert np.isfinite(x).all()
            x.astype('<f4').tofile(out)
            normals(x, norm, tri).astype('<f4').tofile(out)
    report.update(
        job=job.name,
        offset=offset.tolist(),
        boundary=len(boundary),
        joints=len(names),
        meshes=len(meshes),
        head_vertices=len(ref),
        eye_shifts_cm={k: v.tolist() for k, v in eyes.items()},
        anchor_error_mm=float(fit_error.max()),
    )
    return desired


def build(job, src, dest, curve=Path('.candidate/p4/animation.txt')):
    dest.mkdir(exist_ok=True, parents=True, mode=0o700)
    tool = Path('.candidate/p4/dcc')
    report = {}
    with tempfile.TemporaryDirectory(dir='.candidate/p4') as folder:
        root = Path(folder)
        subprocess.run([tool, 'extract', src, root], check=True)
        desired = calibrate(root, job, report)
        tmp = root / 'Studio.dna'
        subprocess.run([tool, 'write', src, root, tmp, 'Studio_' + job.name[:12]], check=True)
        subprocess.run([tool, 'extract', tmp, root], check=True)
        names, parent, bind, meshes = load(root)
        e = np.linalg.norm(meshes[0][1] - desired, axis=1) * 10
        assert e.max() < 0.0002
        report.update(
            readback_mm=float(e.max()), sha256=geometry.sha(tmp), source=geometry.sha(src)
        )
        subprocess.run([tool, 'solve', tmp, root, curve], check=True)
        benchmark(root, job, report, dest)
        tmp.replace(dest / 'Studio.dna')
    (dest / 'fit.json').write_text(json.dumps(report, indent=2))
    print(report)


def benchmark(root, job, report, dest):
    """Independent forward kinematics and LBS following Epic's Advanced.cpp."""
    names, parent, bind, meshes = load(root)
    rest, rot = world(parent, bind)
    nj = len(names)
    parts = [0, 1, 3, 4]
    samples = root / 'samples.bin'
    stride = nj * 10 + sum(3 * len(meshes[i][1]) for i in parts)
    data = np.memmap(samples, dtype='<f4', mode='r').reshape(-1, stride)
    frames = len(data)
    njoints = data[:, : nj * 10].reshape(frames, nj, 10)
    scaled = njoints[:, :, 7:] + bind[:, 7:]
    assert np.isfinite(njoints).all()
    translations = njoints[:, :, :3] + bind[:, :3]
    rotations = Rotation.from_quat(bind[:, 3:7]).as_matrix() @ Rotation.from_quat(
        njoints[:, :, 3:7].reshape(-1, 4)
    ).as_matrix().reshape(frames, nj, 3, 3)
    rotations *= scaled[:, :, None, :]
    for j, k in enumerate(parent):
        if j == k:
            continue
        translations[:, j] = translations[:, k] + np.einsum(
            'tij,tj->ti', rotations[:, k], translations[:, j]
        )
        rotations[:, j] = rotations[:, k] @ rotations[:, j]
    rotations = rotations @ rot.transpose(0, 2, 1)
    translations -= np.einsum('tnij,nj->tni', rotations, rest)
    report['active_joint_count'] = int((np.ptp(njoints, axis=0).max(1) > 1e-5).sum())
    raw = (root / 'weights.bin').read_bytes()
    offset = 0
    source = nj * 10
    marks = []
    origin = OFFSET + report['offset']
    for i in parts:
        name, vertices, _, _ = meshes[i]
        n = len(vertices)
        # Sparse skinning palette for each vertex.
        influences = []
        for _ in range(n):
            num = int.from_bytes(raw[offset : offset + 2], 'little')
            offset += 2
            ids = np.frombuffer(raw, '<u2', num, offset=offset)
            offset += 2 * num
            values = np.frombuffer(raw, '<f4', num, offset=offset)
            offset += 4 * num
            influences.append((ids, values))
        count = max(len(v[0]) for v in influences)
        palette = np.zeros((n, count), np.int32)
        weight = np.zeros((n, count))
        for j, (ids, values) in enumerate(influences):
            palette[j, : len(ids)] = ids
            weight[j, : len(ids)] = values
        assert np.allclose(weight.sum(1), 1, atol=0.0002)
        delta = data[:, source : source + 3 * n].reshape(-1, n, 3)
        source += 3 * n
        used = np.unique(palette)
        changes = []
        for frame in range(frames):
            xyz = vertices + delta[frame]
            v = np.zeros_like(vertices)
            for k in range(count):
                mask = weight[:, k] > 0
                ids = palette[mask, k]
                transformed = translations[frame, ids] + np.einsum(
                    'nij,nj->ni', rotations[frame, ids], xyz[mask]
                )
                v[mask] += weight[mask, k, None] * transformed
            change = np.linalg.norm(v - vertices, axis=1) * 10
            changes.append(change.max())
            assert np.isfinite(change).all()
            if i == 0:
                marks.append(anchors(v - origin))
        report[name] = dict(
            maximum_mm=float(max(changes)), neutral_mm=float(changes[0]), palette=int(len(used))
        )
    assert offset == len(raw)
    marks = np.array(marks)
    report['frames'] = frames
    np.save(dest / 'landmarks.npy', marks)
    print('motion', np.round(np.abs(marks - marks[:1]).max(0)[[8, 19, 44, 46, 51, 54, 57]], 3))


if __name__ == '__main__':
    import sys

    build(*map(Path, sys.argv[1:]))
