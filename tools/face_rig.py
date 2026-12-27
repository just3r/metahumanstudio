"""Non-destructive, illustrative local glTF joint rig for the fitted portrait.
Coordinates/weights belong only to this geometry. The Unreal deliverable never consumes it.
"""

import json
import hashlib
from pathlib import Path
import struct
import sys
import numpy as np

source, dest = map(Path, sys.argv[1:])
buf = source.read_bytes()
jslen = struct.unpack_from('<I', buf, 12)[0]
doc = json.loads(buf[20 : 20 + jslen])
phase3 = doc['extras'].get('phase3')
if phase3:
    base = source.parents[2]
    face_meta = json.loads((base / 'face.json').read_text())
    obj = base.parent / 'refined/head.obj'
    expected = {
        'geometry_sha256': hashlib.sha256(obj.read_bytes()).hexdigest(),
        'texture_sha256': face_meta['face_sha256'],
    }
else:
    fixture = Path(__file__).resolve().parents[1] / '.fixtures/rig.json'
    if not fixture.is_file():
        raise ValueError('Vanha testimalli vaatii paikalliset tarkistussummat.')
    expected = json.loads(fixture.read_text())
for key in ('geometry_sha256', 'texture_sha256'):
    digest = expected[key]
    if (
        len(digest) != 64
        or any(c not in '0123456789abcdef' for c in digest)
        or doc['extras'][key] != digest
    ):
        raise ValueError(f'Testimallin tarkistussumma ei täsmää ({key}).')
raw = bytearray(buf[28 + jslen :])
face = doc['meshes'][0]['primitives'][0]
view = doc['bufferViews'][doc['accessors'][face['attributes']['POSITION']]['bufferView']]
xyz = (
    np.frombuffer(raw, '<f4', count=view['byteLength'] // 4, offset=view['byteOffset'])
    .reshape(-1, 3)
    .astype(float)
    * 100
)
x, y, z = xyz.T


def add(array, kind, short=False, bounds=False):
    a = np.asarray(array, dtype='<u2' if short else '<f4')
    assert np.isfinite(a).all()
    item = {
        'bufferView': len(doc['bufferViews']),
        'componentType': 5123 if short else 5126,
        'count': len(a),
        'type': kind,
    }
    if bounds:
        item.update(
            min=np.atleast_1d(a.min(axis=0)).tolist(), max=np.atleast_1d(a.max(axis=0)).tolist()
        )
    doc['bufferViews'].append(dict(buffer=0, byteOffset=len(raw), byteLength=a.nbytes))
    raw.extend(a.tobytes())
    raw.extend(bytes(-len(raw) % 4))
    doc['accessors'].append(item)
    return len(doc['accessors']) - 1


def smooth(a, b, v):
    t = np.clip((v - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def mask(cx, cy, sx, sy):
    return np.exp(-(((x - cx) / sx) ** 2) - ((y - cy) / sy) ** 2) * smooth(3.2, 6.2, z)


bones = []
weights = []
positions = []
tracks = []


def joint(name, point, weight=None):
    pos = np.array(point, dtype=float) * 0.01
    positions.append(pos)
    bones.append(dict(name=name, translation=pos.tolist()))
    weights.append(np.zeros(len(x)) if weight is None else weight)
    return len(bones) - 1


def key(j, times, deltas, axis=None):
    axis = np.array(axis) if axis is not None else None
    if axis is None:
        values = np.array(deltas) * 0.01 + positions[j]
    else:
        half = np.deg2rad(deltas) / 2
        values = np.c_[np.sin(half[:, None]) * axis, np.cos(half)]
    tracks.append((j, 'rotation' if axis is not None else 'translation', times, values))


def pulse(j, times, scale, direction):
    key(j, times, np.asarray(scale)[:, None] * np.asarray(direction))


root = joint('Head', (0, 0, 0))
jawzone = (1 - smooth(-0.52, 0.07, y)) * smooth(-7.3, -4.75, y) * smooth(-0.2, 5.4, z)
jaw = joint('Jaw', (0, 3.8, -1.7), jawzone)
key(
    jaw,
    [0, 5.4, 5.95, 6.28, 6.76, 7.36, 7.95, 8.35, 9.3, 12],
    [0, 0, 1.5, 0.4, 2.4, 0.15, 1.75, 0, 0, 0],
    [1, 0, 0],
)
upper = joint('LipUpper', (0, 0.55, 9), mask(0, 0.64, 2.04, 0.71) * 0.81)
lower = joint('LipLower', (0, -0.52, 9), mask(0, -0.54, 1.91, 0.54) * 0.59)
pulse(
    upper,
    [0, 3.4, 4.35, 5.35, 5.85, 6.3, 6.8, 7.27, 8.1, 8.5, 12],
    [0, 0, 1, 0, 0.33, 0, 0.75, 0.05, 0.35, 0, 0],
    [0, 0.105, 0.021],
)
pulse(
    lower,
    [0, 5.3, 5.95, 6.28, 6.76, 7.36, 7.95, 8.35, 12],
    [0, 0, 0.8, 0.25, 1, 0, 0.8, 0, 0],
    [0, -0.27, 0.063],
)
eyes = []
blink_targets = []
if phase3:
    uvview = doc['bufferViews'][doc['accessors'][face['attributes']['TEXCOORD_0']]['bufferView']]
    uv = (
        np.frombuffer(raw, '<f4', count=uvview['byteLength'] // 4, offset=uvview['byteOffset'])
        .reshape(-1, 2)
        .copy()
    )
    # Tangent normals are recomputed from deformed triangles for each lid.
    index_view = doc['bufferViews'][doc['accessors'][face['indices']]['bufferView']]
    tri = (
        np.frombuffer(
            raw, '<u2', count=index_view['byteLength'] // 2, offset=index_view['byteOffset']
        )
        .reshape(-1, 3)
        .copy()
    )

    def vertex_normals(v):
        a, b, c = v[tri].transpose(1, 0, 2)
        n = np.cross(b - a, c - a)
        result = np.zeros_like(v)
        for k in range(3):
            np.add.at(result, tri[:, k], n)
        return result / np.maximum(np.linalg.norm(result, axis=1, keepdims=True), 1e-8)


for sign, part in [(-1, 'R'), (1, 'L')]:
    if not phase3:
        iris = expected['iris'][part]
        radius = expected['radius']
    else:
        ring = xyz[(uv[:, 1] > 0.078) & (uv[:, 1] < 0.13) & (sign * (uv[:, 0] - 0.5) > 0.458)]
        lo, hi = ring.min(0), ring.max(0)
        radius = (hi[0] - lo[0]) * 0.59
        iris = (lo + hi) * 0.5
        iris[0] -= sign * 0.104
        iris[1] -= 0.034
        iris[2] = hi[2] - 0.872 * radius - 0.49
        # The upper lid travels further than the lower one and follows the cornea.
        u = x - iris[0]
        width = 1 - smooth(0.92, 1.58, abs(u))
        f = width * (1 - smooth(0.65, 1.52, abs(y - 6.86))) * smooth(6.5, 7.26, z)
        line = 6.67 + 0.12 * (u / 1.26) ** 2 + 0.032 * u * sign
        closed = xyz.copy()
        closed[:, 1] += f * (line - y) * 0.993
        front = iris[2] + np.sqrt(
            np.maximum(0, (radius + 0.11) ** 2 - u * u - (closed[:, 1] - iris[1]) ** 2)
        )
        closed[:, 2] += (
            np.maximum(0, front - z)
            * smooth(6.6, 7.01, z)
            * (1 - smooth(1.05, 1.42, abs(u)))
            * (1 - smooth(0.9, 1.38, abs(y - 6.86)))
        )
        change = vertex_normals(closed) - vertex_normals(xyz)
        blink_targets.append(
            dict(
                POSITION=add((closed - xyz) * 0.01, 'VEC3', bounds=True), NORMAL=add(change, 'VEC3')
            )
        )
    eye = joint('Eye_' + part, iris)
    eyes.append((eye, iris, radius))
    key(
        eye,
        [0, 0.6, 0.83, 1.38, 1.68, 2.13, 2.39, 8.4, 8.7, 9.52, 9.84, 12],
        [0, 0, -10, -10, 9, 9, 0, 0, 7, 7, 0, 0],
        [0, 1, 0],
    )
    for n, center in enumerate([2.31, 4.38]):
        brow = joint(
            ('BrowInner_' if not n else 'BrowOuter_') + part,
            (sign * center, 9.1, 8.25),
            mask(sign * center, 9.1, 1.53, 1.32) * 0.88,
        )
        pulse(
            brow,
            [0, 1.85, 2.6, 3.04, 3.54, 8.6, 9.21, 9.72, 10.15, 12],
            [0, 0, 0.94, 1, 0, 0, 1 if sign < 0 else 0.19, 1 if sign < 0 else 0.19, 0, 0],
            [0.023 * sign, 0.38 if not n else 0.43, -0.034],
        )
    cheek = joint(
        'Cheek_' + part, (sign * 4.18, 3.21, 7.8), mask(sign * 4.18, 3.21, 2.37, 2.73) * 0.86
    )
    corner = joint(
        'LipCorner_' + part, (sign * 2.52, 0.07, 8.5), mask(sign * 2.52, 0.07, 1.42, 1.42) * 0.96
    )
    lowerlid = joint(
        'LidLower_' + part, (sign * 3.47, 6.52, 7.6), mask(sign * 3.47, 6.46, 1.18, 0.59) * 0.91
    )
    upperlid = joint(
        'LidUpper_' + part, (sign * 3.47, 7.78, 7.8), mask(sign * 3.47, 7.73, 1.27, 0.54) * 0.96
    )
    smile = [0, 0, 0.6, 1, 1, 0, 0, 1 if sign < 0 else 0.24, 0.58, 0, 0]
    times = [0, 3.18, 3.75, 4.14, 4.77, 5.48, 9.47, 10.18, 10.8, 11.56, 12]
    for j, d in [
        (cheek, [0.07 * sign, 0.23, 0.086]),
        (corner, [0.246 * sign, 0.413, -0.07]),
        (lowerlid, [0, 0.07, 0.029]),
    ]:
        pulse(j, times, smile, d)
    pulse(
        upperlid,
        [0, 0.52, 0.78, 1.12, 1.42, 1.65, 1.86, 3.21, 4.03, 4.93, 5.54, 12],
        [0, 0, 0.63, 0, 0, 1, 0, 0, 0.56, 0.52, 0, 0],
        [0, -0.185, 0.047],
    )

# Normalized, continuous weights in object space. Duplicate UV vertices get identical weights.
w = np.stack(weights, axis=-1)
if phase3:
    # Separate the lip surfaces by graph distance, including the inner folds.
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra

    edges = np.column_stack([tri.ravel(), np.roll(tri, 1, axis=1).ravel()])
    edges = np.unique(np.sort(edges, axis=1), axis=0)
    graph = coo_matrix(
        (np.linalg.norm(xyz[edges[:, 0]] - xyz[edges[:, 1]], axis=1), edges.T),
        shape=(len(x), len(x)),
    ).tocsr()

    def distance(h):
        ids = np.flatnonzero((abs(y - h) < 0.15) & (abs(x) < 1.9) & (z > 9.25))
        return np.minimum(10, dijkstra(graph, indices=ids, directed=False, min_only=True))

    split = smooth(-0.23, 0.23, np.nan_to_num(distance(0.6) - distance(-0.59)))
    f = (1 - smooth(1.38, 2.52, abs(x))) * (1 - smooth(0.45, 1.3, abs(y))) * smooth(6.95, 8.39, z)
    w[:, jaw] = w[:, jaw] * (1 - f) + f * split * 0.72
    w[:, lower] = w[:, lower] * (1 - f) + f * split * 0.26
    w[:, upper] = w[:, upper] * (1 - f) + f * (1 - split) * 0.89
w[:, 0] = np.maximum(0, 1 - w.sum(axis=1))
joints = np.argsort(-w, axis=1)[:, :4]
picked = np.take_along_axis(w, joints, axis=1)
picked /= picked.sum(axis=1, keepdims=True)
assert np.allclose(picked.sum(axis=1), 1)
face['attributes'].update(JOINTS_0=add(joints, 'VEC4', True), WEIGHTS_0=add(picked, 'VEC4'))
doc['nodes'][0].update(skin=0, name='StudioFace')
doc['nodes'].extend(bones)
bones[0]['children'] = list(range(2, len(bones) + 1))
doc['scenes'][0]['nodes'].append(1)
inv = np.tile(np.eye(4), (len(bones), 1, 1))
inv[:, 3, :3] = -np.array(positions)
doc['skins'] = [
    dict(
        name='Studio_Local',
        inverseBindMatrices=add(inv.reshape(-1, 16), 'MAT4'),
        skeleton=1,
        joints=list(range(1, 1 + len(bones))),
    )
]
doc['materials'].append(
    dict(name='Iris', pbrMetallicRoughness=dict(metallicFactor=0, roughnessFactor=0.21))
)
for eye, center, radius in eyes:
    # Separate eye spheres, with vertex-coloured radial irises and a rigid gaze joint.
    sides = 124
    rings = 80
    a, b = np.meshgrid(
        np.linspace(0, np.pi, rings + 1), np.arange(sides) * np.pi * 2 / sides, indexing='ij'
    )
    a = a.ravel()
    b = b.ravel()
    norm = np.stack([np.sin(a) * np.cos(b), np.sin(a) * np.sin(b), np.cos(a)], axis=1)
    pos = (np.array(center) + norm * radius) * 0.01
    r = np.sin(a)
    spokes = np.sin(72 * b + np.sin(145 * b) + r * 7)
    color = np.broadcast_to([0.32, 0.279, 0.26], norm.shape).copy()
    pigment = (
        np.array([0.093, 0.155, 0.16])
        * (0.92 + 0.19 * spokes[:, None])
        * (1 - 0.66 * smooth(0.35, 0.47, r[:, None]))
    )
    lim = 0.455 if phase3 else 0.49
    color[r < lim] = pigment[r < lim]
    color[r < (0.168 if phase3 else 0.195)] = [0.005, 0.006, 0.007]
    color *= 1 - 0.47 * smooth(0.02, 0.4, norm[:, 1, None])
    if phase3:
        color *= 0.81
        color += (
            0.39 * np.exp(-((norm[:, 0] + 0.16) ** 2 + (norm[:, 1] - 0.18) ** 2) / 0.002)[:, None]
        )
    tris = []
    for row in range(rings):
        for col in range(sides):
            i = row * sides + col
            k = row * sides + (col + 1) % sides
            if row != 0:
                tris.extend((i, i + sides, k))
            if row < rings - 1:
                tris.extend((k, i + sides, k + sides))
    attrs = dict(
        POSITION=add(pos, 'VEC3', bounds=True),
        NORMAL=add(norm, 'VEC3'),
        COLOR_0=add(color, 'VEC3'),
        JOINTS_0=add(np.tile([eye, 0, 0, 0], (len(pos), 1)), 'VEC4', True),
        WEIGHTS_0=add(np.tile([1, 0, 0, 0], (len(pos), 1)), 'VEC4'),
    )
    doc['scenes'][0]['nodes'].append(len(doc['nodes']))
    doc['nodes'].append(dict(skin=0, mesh=len(doc['meshes']), name='Globe' + str(eye)))
    doc['meshes'].append(
        dict(primitives=[dict(attributes=attrs, material=1, indices=add(tris, 'SCALAR', True))])
    )
anim = dict(name='Studio_Expressions', channels=[], samplers=[])
for j, path, times, values in tracks:
    assert times[-1] == 12 and np.allclose(values[0], values[-1])
    anim['channels'].append(dict(sampler=len(anim['samplers']), target=dict(node=j + 1, path=path)))
    anim['samplers'].append(
        dict(
            input=add(times, 'SCALAR', bounds=True),
            output=add(values, 'VEC4' if path == 'rotation' else 'VEC3'),
            interpolation='LINEAR',
        )
    )
if phase3:
    face['targets'] = blink_targets
    doc['meshes'][0].update(
        weights=[0.0, 0.0], extras={'targetNames': ['eyeBlinkRight', 'eyeBlinkLeft']}
    )
    times = [
        0.0,
        0.61,
        0.71,
        0.745,
        0.87,
        3.10,
        3.198,
        3.231,
        3.4,
        7.02,
        7.119,
        7.159,
        7.32,
        10.96,
        11.06,
        11.104,
        11.3,
        12.0,
    ]
    blink = np.array([0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0], float)
    anim['channels'].append(
        dict(sampler=len(anim['samplers']), target=dict(node=0, path='weights'))
    )
    anim['samplers'].append(
        dict(
            input=add(times, 'SCALAR', bounds=True),
            output=add(np.repeat(blink, 2), 'SCALAR'),
            interpolation='LINEAR',
        )
    )
    # A recessed mouth cavity and upper dental arch, kept off the export topology.
    import trimesh

    back = trimesh.creation.icosphere(subdivisions=3, radius=1)
    back.vertices = back.vertices * [2.12, 1.05, 0.41] + [0, -0.25, 7.13]
    dent = []
    for j in range(3):
        for side in (-1, 1):
            tooth = trimesh.creation.icosphere(subdivisions=3, radius=1)
            q = tooth.vertices.copy()
            tooth.vertices = np.sign(q) * abs(q) ** 0.57 * [0.36 - 0.04 * j, 0.42, 0.19] + [
                side * (0.357 + 0.648 * j),
                0.28 + 0.07 * j,
                8.35 - 0.26 * j * j,
            ]
            dent.append(tooth)
    for name, obj, pigment in [
        ('Mouth', back, [0.035, 0.007, 0.009, 1]),
        ('UpperTeeth', trimesh.util.concatenate(dent), [0.26, 0.228, 0.2, 1]),
    ]:
        xyz2 = np.asarray(obj.vertices) * 0.01
        attrs = dict(
            POSITION=add(xyz2, 'VEC3', bounds=True),
            NORMAL=add(obj.vertex_normals, 'VEC3'),
            JOINTS_0=add(np.zeros((len(xyz2), 4)), 'VEC4', True),
            WEIGHTS_0=add(np.tile([1, 0, 0, 0], (len(xyz2), 1)), 'VEC4'),
        )
        doc['scenes'][0]['nodes'].append(len(doc['nodes']))
        doc['nodes'].append(dict(skin=0, mesh=len(doc['meshes']), name=name))
        doc['meshes'].append(
            dict(
                primitives=[
                    dict(
                        attributes=attrs,
                        material=len(doc['materials']),
                        indices=add(obj.faces.ravel(), 'SCALAR', True),
                    )
                ]
            )
        )
        doc['materials'].append(
            dict(
                name=name,
                pbrMetallicRoughness=dict(
                    baseColorFactor=pigment, metallicFactor=0, roughnessFactor=0.48
                ),
            )
        )
doc['animations'] = [anim]
doc['buffers'][0]['byteLength'] = len(raw)
doc['extras'].update(local_preview=True, seconds=12, joints=len(bones))
js = json.dumps(doc, separators=(',', ':')).encode()
js += b' ' * (-len(js) % 4)
data = (
    struct.pack('<4sIII4s', b'glTF', 2, 28 + len(js) + len(raw), len(js), b'JSON')
    + js
    + struct.pack('<I4s', len(raw), b'BIN\0')
    + raw
)
dest.write_bytes(data)
print(
    'PASS',
    len(bones),
    'joints',
    len(tracks),
    'channels',
    len(xyz),
    'original positions',
    hashlib.sha256(data).hexdigest(),
)
