"""Preserve original OBJ indices and UV seams. Triangulate only for the viewer."""

import ctypes
import functools
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'vendor/TOPOS/data'


def sha(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def read_obj(path):
    lines = path.read_text().splitlines()
    v = np.array([s.split()[1:] for s in lines if s.startswith('v ')], float)
    uv = np.array([s.split()[1:] for s in lines if s.startswith('vt ')], float)
    idx = (
        np.array(
            [
                [tuple(map(int, x.split('/')[:2])) for x in s.split()[1:]]
                for s in lines
                if s.startswith('f ')
            ],
            np.int32,
        )
        - 1
    )
    if not np.isfinite(v).all() or not np.isfinite(uv).all():
        raise ValueError('OBJ sisältää virheellisiä koordinaatteja')
    return v, uv, idx


@functools.lru_cache(maxsize=1)
def template():
    ref, uv, idx = read_obj(DATA / 'template.obj')
    x = np.load(DATA / 'template_vertices.npz')['vertices']
    if (
        x.shape != ref.shape
        or idx.min() < 0
        or idx[:, :, 0].max() >= len(ref)
        or idx[:, :, 1].max() >= len(uv)
    ):
        raise ValueError('Pohjamallin indeksit virheellisiä')
    # One common scale and translation, measured once on the two reference files.
    a = x - x.mean(0)
    scale = np.sum(a * (ref - ref.mean(0))) / (a * a).sum()
    offset = ref.mean(0) - scale * x.mean(0)
    err = np.abs(x * scale + offset - ref).max()
    if err > 1e-4 or scale <= 0:
        raise ValueError('Pohjamallien kärkijärjestys tai akselit poikkeavat')
    return ref, uv, idx, scale, offset, err


def validate(path):
    raw, uv, idx = read_obj(path)
    ref, ref_uv, expected, scale, offset, err = template()
    if (
        raw.shape != ref.shape
        or not np.array_equal(idx, expected)
        or not np.array_equal(uv, ref_uv)
    ):
        raise ValueError('Topologia, UV tai pintojen järjestys muuttui')
    normalized = np.ptp(raw[:, 1]) < 4
    vertices = raw * scale + offset if normalized else raw.copy()
    size = np.ptp(vertices, axis=0)
    faces = idx[:, :, 0]
    tri = np.ascontiguousarray(faces[:, [0, 1, 2, 0, 2, 3]].reshape(-1, 3))
    p, q, r = vertices[tri].transpose(1, 0, 2)
    cross = np.cross(q - p, r - p)
    normals = np.zeros_like(vertices)
    for k in range(3):
        np.add.at(normals, tri[:, k], cross)
    lens = np.linalg.norm(normals, axis=1)
    if lens.min() < 1e-10 or not np.isfinite(lens).all():
        raise ValueError('Virheellinen normaali')
    normals /= lens[:, None]
    neck = ref[:, 1] < ref[:, 1].min() + 2
    displacement = np.linalg.norm(vertices - ref, axis=1)
    # Check neighborhood continuity without altering an individual prediction.
    edges = vertices[faces] - vertices[np.roll(faces, 1, axis=1)]
    maxedge = np.linalg.norm(edges, axis=2).max()
    front = (ref[:, 2] > 8) & (np.abs(ref[:, 0]) < 4)
    if not (
        20 < size[1] < 55
        and maxedge < 8
        and normals[front, 2].mean() > 0
        and displacement.mean() < 10
        and 140 < vertices[neck, 1].mean() < 170
        and vertices[front, 2].mean() > 2
    ):
        raise ValueError('Pään suunta, mittakaava, kaula tai kärkijärjestys on poikkeava')
    result = dict(
        vertices=len(raw),
        faces=len(idx),
        uv=len(uv),
        normals=len(normals),
        template_sha256=sha(DATA / 'template.obj'),
        raw_sha256=sha(path),
        topology='PASS',
        axes='Y up, +Z front',
        unit='cm',
        restored=bool(normalized),
        template_scale=scale,
        template_offset=offset.tolist(),
        template_max_error_cm=err,
        extent_cm=size.tolist(),
        neck_samples=int(neck.sum()),
        neck_mean_y_cm=vertices[neck, 1].mean(),
        max_edge_cm=maxedge,
        front_normal_z=normals[front, 2].mean(),
        vertex_order='TOPOS decoder index, exact ordered face and UV match, continuity checked',
        neck_seam='Requires UE body check',
    )
    return vertices, normals, uv, idx, tri, result


def raster(pos, tri, n, light=None):
    f = ctypes.CDLL(str(ROOT / 'studio/raster.so')).draw
    f.argtypes = [ctypes.c_int, ctypes.c_int] + [ctypes.c_void_p] * 5
    f.restype = None
    depth = np.full((n, n), -1e4, np.float32)
    pixels = np.zeros_like(depth)
    pos = np.ascontiguousarray(pos, dtype=np.float64)
    if light is not None:
        light = np.ascontiguousarray(light, dtype=np.float64)
    f(
        n,
        len(tri),
        tri.ctypes.data,
        pos.ctypes.data,
        light.ctypes.data if light is not None else None,
        depth.ctypes.data,
        pixels.ctypes.data,
    )
    return depth, pixels


def ambient(x, normals, tri):
    total = np.zeros(len(x))
    exposed = total.copy()
    for i, h in enumerate(np.linspace(-0.98, 0.98, 48)):
        a = i * 2.39996323
        z = np.array([np.sin(a) * np.sqrt(1 - h * h), h, np.cos(a) * np.sqrt(1 - h * h)])
        right = np.array([np.cos(a), 0, -np.sin(a)])
        proj = x @ np.stack([right, np.cross(right, z), z]).T
        proj[:, :2] = proj[:, :2] * 11 + 256
        depth, _ = raster(proj, tri, 512)
        u, v = proj[:, :2].round().astype(int).clip(0, 511).T
        weight = (normals @ z).clip(0)
        exposed += weight * (depth[v, u] < proj[:, 2] + 0.115)
        total += weight
    return (0.09 + 0.91 * exposed / total).clip(0, 1)


def preview(x, normals, tri, ao, angle, path):
    a = np.radians(angle)
    rot = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    pos = x @ rot.T
    normal = normals @ rot.T
    light = (
        0.15
        + 0.7 * (normal @ [-0.55, 0.65, 0.53]).clip(0)
        + 0.23 * (normal @ [0.8, 0.15, 0.45]).clip(0)
        + 0.6 * (normal @ [0.65, 0.4, -0.65]).clip(0)
    ) * ao
    pos[:, :2] = pos[:, :2] * [26, -26] + 512
    depth, gray = raster(pos, tri, 1024, light)
    rgb = np.where(
        (depth > -100)[:, :, None], np.sqrt(gray[:, :, None]) * [228, 232, 240], [35, 39, 47]
    )
    Image.fromarray(rgb.clip(0, 255).astype('uint8')).resize(
        (512, 512), Image.Resampling.LANCZOS
    ).save(path)


def convert(raw, dest):
    import trimesh

    v, n, uv, idx, tri, report = validate(raw)
    dest.mkdir(exist_ok=True, parents=True)
    obj = dest / 'head.obj'
    with obj.open('w') as f:
        f.write('# cm Y-up +Z forward\no head_lod0_mesh\n')
        np.savetxt(f, v, fmt='v %.8f %.8f %.8f')
        np.savetxt(f, uv, fmt='vt %.8f %.8f')
        np.savetxt(f, n, fmt='vn %.8f %.8f %.8f')
        f.write('s 1\n')
        for face in (idx + 1).tolist():
            f.write('f ' + ' '.join(f'{i}/{j}/{i}' for i, j in face) + '\n')
    report['geometry_sha256'] = sha(obj)
    x = v - [0, 171.2, -0.69]
    ao = ambient(x, n, tri)
    color = np.repeat((255 * ao ** (1 / 2.2)).astype('uint8')[:, None], 3, axis=1)
    mesh = trimesh.Trimesh(x * 0.01, tri, vertex_normals=n, vertex_colors=color, process=False)
    mesh.export(dest / 'preview.glb')
    # Explicit quad edges keep the inspector free of triangulation diagonals.
    np.stack([idx[:, :, 0], np.roll(idx[:, :, 0], 1, axis=1)], axis=-1).astype('<u2').tofile(
        dest / 'edges.bin'
    )
    for deg in [0, 45, 90]:
        preview(x, n, tri, ao, -deg, dest / f'view{deg}.png')
    (dest / 'validation.json').write_text(json.dumps(report, indent=2))
    return report
