"""Measure UV-verified LOD0 OBJ copies in cm. Run with NumPy, outside the Editor."""

from collections import defaultdict
from pathlib import Path
import hashlib
import itertools
import json
import numpy as np


def read(path):
    vertices, uv, faces = [], [], []
    for line in path.read_text(encoding='utf-8-sig').splitlines():
        p = line.split()
        if not p:
            continue
        if p[0] == 'v':
            vertices.append(list(map(float, p[1:4])))
        elif p[0] == 'vt':
            uv.append(list(map(float, p[1:3])))
        elif p[0] == 'f':
            f = [tuple(int(k) - 1 for k in token.split('/')[:2]) for token in p[1:]]
            if len(f) not in (3, 4) or any(
                not (0 <= i < len(vertices) and 0 <= j < len(uv)) for i, j in f
            ):
                raise ValueError('OBJ-kulma tai UV0 puuttuu.')
            faces.append(f)
    if not faces or not np.isfinite(vertices).all() or not np.isfinite(uv).all():
        raise ValueError('Pinta puuttuu tai sisältää virheellisiä arvoja.')
    return np.asarray(vertices), np.asarray(uv), faces


def correspond(source, target):
    """Match face corners, then require each source quad or one of its two triangulations."""
    vertices, uv, quads = source
    points, st, polys = target
    tolerance = 0.000002
    cells = defaultdict(list)
    for k, xy in enumerate(np.floor(uv / tolerance).astype(int)):
        cells[tuple(xy)].append(k)
    lookup = {}
    for k, (x, y) in enumerate(np.floor(st / tolerance).astype(int)):
        hits = [
            j
            for a, b in itertools.product(range(-1, 2), repeat=2)
            for j in cells.get((x + a, y + b), [])
            if max(abs(uv[j] - st[k])) <= tolerance
        ]
        if len(hits) != 1:
            raise ValueError('UV0 puuttuu tai on moniselitteinen.')
        lookup[k] = hits[0]
    corners = {}
    owners = {}
    for q, face in enumerate(quads):
        for i, j in face:
            if corners.setdefault(j, i) != i:
                raise ValueError('UV0 yhdistää eri pisteitä.')
        for subset in itertools.combinations([j for _, j in face], 3):
            owners[frozenset(subset)] = q
    mapped = np.full_like(vertices, np.nan, dtype=float)
    pieces = defaultdict(list)
    for face in polys:
        ids = [lookup[j] for _, j in face]
        q = owners.get(frozenset(ids[:3]))
        if q is None or len(set(ids)) != len(ids):
            raise ValueError('Triangulaatio ei vastaa lähdettä.')
        pieces[q].append(frozenset(ids))
        for (i, _), j in zip(face, ids):
            index = corners[j]
            if (
                np.isfinite(mapped[index]).all()
                and np.linalg.norm(mapped[index] - points[i]) > 1e-4
            ):
                raise ValueError('UV-sauman kopiot eri paikoissa.')
            mapped[index] = points[i]
    for q, face in enumerate(quads):
        a, b, c, d = [j for _, j in face]
        actual = pieces[q]
        valid = (
            [frozenset([a, b, c, d])],
            [frozenset([a, b, c]), frozenset([a, c, d])],
            [frozenset([a, b, d]), frozenset([b, c, d])],
        )
        if not any(len(actual) == len(v) and set(actual) == set(v) for v in valid):
            raise ValueError('Pinnasta puuttuu nelikulmio tai yhteinen lävistäjä.')
    if not np.isfinite(mapped).all():
        raise ValueError('Vastaavuus vajaa.')
    return mapped


def distances(reference, a, b):
    x, y, z = (reference - [0, 171.2, -0.69]).T
    masks = dict(
        face=(abs(x) < 6) & (y > -4) & (y < 11) & (z > 4),
        ears=(abs(x) > 6.8) & (y > 0) & (y < 9) & (abs(z) < 3),
        neck=y < -6,
    )
    face = masks['face']
    if not all(mask.sum() >= 30 for mask in masks.values()):
        raise ValueError('Epäselvät anatomiset alueet.')
    ca, cb = a[face].mean(0), b[face].mean(0)
    u, _, v = np.linalg.svd((a[face] - ca).T @ (b[face] - cb))
    if np.linalg.det(u @ v) < 0:
        raise ValueError('Tarkista akselien kätisyys.')
    diff = np.linalg.norm((a - ca) @ (u @ v) + cb - b, axis=1) * 10
    result = {
        name: dict(
            n=int(mask.sum()),
            median_mm=float(np.median(diff[mask])),
            p95_mm=float(np.percentile(diff[mask], 95)),
        )
        for name, mask in masks.items()
    }
    f = result['face']
    result['goal'] = 'PASS' if f['median_mm'] < 1 and f['p95_mm'] < 3 else 'FAIL'
    return result


def measure(root, manifest):
    result = dict(export_id=manifest['export_id'], units='mm', scale=1, inputs={})
    source = read(root / 'head.obj')
    if (
        hashlib.sha256((root / 'head.obj').read_bytes()).hexdigest()
        != manifest['geometry_sha256']
    ):
        raise ValueError('Lähde muuttunut.')
    meshes = {'source': source[0]}
    for name in ('A', 'B'):
        try:
            path = root / 'evidence' / (name + '.obj')
            result['inputs'][name] = hashlib.sha256(path.read_bytes()).hexdigest()
            meshes[name] = correspond(source, read(path))
        except (OSError, ValueError, KeyError, IndexError) as exc:
            result[name] = 'unknown · ' + str(exc)
    for left, right in [('source', 'A'), ('A', 'B')]:
        try:
            info = distances(source[0], meshes[left], meshes[right])
        except (KeyError, ValueError, np.linalg.LinAlgError) as exc:
            info = dict(goal='unknown', reason=str(exc))
        result[left + '_' + right] = info
    return result


if __name__ == '__main__':
    root = Path(__file__).resolve().parent
    result = measure(root, json.loads((root / 'manifest.json').read_text()))
    (root / 'measurements.json').write_text(json.dumps(result, indent=2))
    print(result)
