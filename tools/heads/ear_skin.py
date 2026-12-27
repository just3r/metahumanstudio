"""Photo sampling coordinates for visible ear skin. The original UV layout stays fixed."""

import numpy as np
from scipy.spatial.distance import cdist
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from tools.heads.ears import RIM
from tools.heads.jaw import smooth


def ear_surface(v, tri):
    """Keep projected ear shadows off the skin immediately behind the free edge."""
    i, j = np.unique(np.sort(tri[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1), axis=0).T
    graph = coo_matrix(
        (np.linalg.norm(v[i] - v[j], axis=1), (i, j)), shape=(len(v), len(v))
    ).tocsr()
    dist = dijkstra(graph, directed=False, indices=RIM[-1] + RIM[1], min_only=True, limit=3.0)
    return smooth((2.3 - dist) / 0.95)


def registration(observations):
    """Build a bounded residual field in the same 384px frame as the solver."""
    field = np.zeros((512, 512, 3), 'f')
    for obs in observations:
        source, target = np.array(obs['model']), np.array(obs['photo'])
        conf = np.clip(np.array(obs['weight']), 0, 1)
        if (conf > 0.2).sum() < 32:
            continue
        box = np.array(obs['box'])
        h = box[3] - box[1]
        radius = h * 0.105
        lo = np.floor((box[:2] - 0.28 * h) * 512 / 384).astype(int).clip(0, 512)
        hi = np.ceil((box[2:] + 0.28 * h) * 512 / 384).astype(int).clip(0, 512)
        y, x = np.mgrid[lo[1] : hi[1], lo[0] : hi[0]]
        grid = np.column_stack((x.ravel(), y.ravel())) * 384 / 512
        diff = (target - source).astype(float)
        diff /= np.maximum(1, np.linalg.norm(diff, axis=1, keepdims=True) / (0.093 * h))
        weights = np.exp(-0.5 * cdist(grid, source, 'sqeuclidean') / radius**2) * conf
        density = weights.sum(1, keepdims=True)
        shift = weights @ diff / np.maximum(0.8, density)
        patch = np.hstack([shift * 0.53, np.minimum(density / 0.8, 1)])
        field[y, x] = patch.reshape(*x.shape, 3)
    return field
