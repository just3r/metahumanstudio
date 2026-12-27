"""Non-destructive transverse correction on the fixed TOPOS topology (centimetres)."""

import json
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.csgraph import dijkstra

from studio import geometry
from tools.heads.ears import RIM
from tools.phase3 import fit, live


def ease(lo, hi, values):
    t = np.clip((values - lo) / (hi - lo), 0, 1)
    return t * t * (3 - 2 * t)


def influence(vertices, tri):
    x, y, z = vertices.T
    # Surface distance protects the free edge of the ear without freezing
    # the nearby skull behind it. Use the template for stable correspondence.
    ref = geometry.template()[0] - fit.OFFSET
    edges = tri[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    i, j = np.unique(np.sort(edges, axis=1), axis=0).T
    dist = np.linalg.norm(ref[i] - ref[j], axis=1)
    graph = coo_matrix((dist, (i, j)), shape=(len(x), len(x))).tocsr()
    rim = RIM[-1] + RIM[1]
    gap = dijkstra(graph, directed=False, indices=rim, min_only=True, limit=4)
    weight = ease(4.5, 8.35, y) * (1 - 0.18 * ease(13, 20, y))
    weight *= ease(2.4, 7.8, abs(x)) * ease(6.1, 0.95, z)
    weight *= 1 - ease(0.1, 2.4, z) * ease(9.8, 7.35, y)
    # A sharp falloff around individual rim points leaves a ridge on the
    # skull behind the helix. Diffuse the *influence* along the surface,
    # keeping the measured ear contour fixed and preserving the skin detail.
    links = graph.copy()
    links.data = 1 / links.data
    links += links.T
    average = diags(1 / np.asarray(links.sum(axis=1)).ravel()) @ links
    initial = ease(0.65, 2.3, gap)
    attachment = initial.copy()
    for _ in range(40):
        attachment = 0.3 * attachment + 0.7 * (average @ attachment)
        attachment[rim] = 0
    weight *= attachment + (initial - attachment) * ease(1.7, 4, gap)
    # Pin every measured facial landmark, including the outer jaw points.
    ids = json.loads(Path(live.__file__).with_name('anchors.json').read_text())['vertices']
    gap = dijkstra(graph, directed=False, indices=np.unique(ids), min_only=True, limit=1.2)
    weight *= ease(0, 1.1, gap)
    return weight


def neutral(folder, fallback):
    report = json.loads((folder / 'compare/summary.json').read_text()).get('temples')
    if not report:
        return fallback
    path = folder / 'temple-base.npy'
    if geometry.sha(path) != report['base_sha']:
        raise ValueError('Ohimosäädön pohjapinta on muuttunut.')
    return np.load(path, allow_pickle=False)


def apply(folder, vertices, tri, percent, crown_mm=0):
    from tools.heads.solve import areas

    if not 0 <= crown_mm <= 10 or not -10 <= percent <= 6 or not np.isfinite(vertices).all():
        raise ValueError('Tarkista ohimoleveys ja pään geometria.')
    weight = influence(vertices, tri)
    changed = vertices.copy()
    changed[:, 0] *= 1 + weight * (percent / 100)
    if crown_mm:
        top = vertices[:, 1].max()
        start = max(top * 0.55, live.anchors(vertices)[:, 1].max() + 0.6)
        if top - start < 4:
            raise ValueError('Tarkista päälaen korkeus.')
        changed[:, 1] -= 0.1 * crown_mm * ease(start, top, vertices[:, 1])
    a, b = areas(vertices, tri), areas(changed, tri)
    ratio = (a * b).sum(1) / np.maximum((a * a).sum(1), 1e-20)
    if ratio.min() <= 0.36 or not np.array_equal(live.anchors(vertices), live.anchors(changed)):
        raise ValueError('Ohimoiden muutos on tälle päälle liian suuri. Valitse pienempi arvo.')
    path = folder / 'temple-base.npy'
    np.save(path, vertices, allow_pickle=False)
    band = (vertices[:, 1] > 8) & (vertices[:, 1] < 13)
    return changed, {
        'percent': percent,
        'crown_mm': crown_mm,
        'base_sha': geometry.sha(path),
        'before_mm': float(np.ptp(vertices[band, 0]) * 10),
        'after_mm': float(np.ptp(changed[band, 0]) * 10),
        'min_area_ratio': float(ratio.min()),
    }
