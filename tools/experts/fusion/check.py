"""CPU-only consistency checks on the worker outputs, independent of TOPOS."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
import trimesh


def check(folder):
    with np.load(folder / 'fusion.npz', allow_pickle=False) as archive:
        data = {key: archive[key] for key in archive.files}
    n = len(data['xyz'])
    grid = (n, 384, 384)
    expected = {
        'xyz': (*grid, 3), 'conf': grid, 'uv': (*grid, 2),
        'normals': (*grid, 3), 'pvalid': grid, 'fused_xyz': (*grid, 3),
        'fused_valid': grid, 'intrins': (n, 3, 3), 'extrins': (n, 3, 4),
        'vertices': (6986, 3), 'faces': (13632, 3), 'vertex_uv': (6986, 2),
        'atlas_xyz': (512, 512, 3), 'atlas_valid': (512, 512), 'atlas_views': (512, 512),
    }
    for key, shape in expected.items():
        array = data[key]
        if array.shape != shape or not np.isfinite(array).all():
            raise ValueError(f'Invalid {key}')
    mesh = trimesh.load(folder / 'fusion.ply', process=False)
    np.testing.assert_array_equal(mesh.faces, data['faces'])
    np.testing.assert_allclose(mesh.vertices, data['vertices'], atol=1e-6)
    if np.any(data['fused_valid'] & ~data['pvalid']) or not data['fused_valid'].any():
        raise ValueError('Invalid surface mask')
    if np.min(data['uv']) < 0 or np.max(data['uv']) > 1:
        raise ValueError('UVs outside [0, 1]')
    if np.max(data['atlas_views']) > n or np.any(data['atlas_views'][~data['atlas_valid']]):
        raise ValueError('Invalid atlas coverage')
    np.testing.assert_allclose(np.linalg.norm(data['normals'], axis=-1), 1, atol=1e-4)
    tree = cKDTree(data['vertex_uv'])
    pixels = np.mgrid[:384, :384][::-1].transpose(1, 2, 0)
    diagnostics = []
    for i, world in enumerate(data['xyz']):
        camera = data['extrins'][i]
        homogeneous = (world @ camera[:, :3].T + camera[:, 3]) @ data['intrins'][i].T
        if homogeneous[..., 2].min() <= 0:
            raise ValueError(f'Behind-camera prediction in view {i}')
        projected = homogeneous[..., :2] / homogeneous[..., 2:]
        errors = np.linalg.norm(projected - pixels, axis=-1)
        if np.percentile(errors, 99) > .25:
            raise ValueError(f'Point/camera misalignment in view {i}')
        mask = data['fused_valid'][i]
        angle = None
        if mask.any():
            _, indices = tree.query(data['uv'][i][mask])
            cosine = (data['normals'][i][mask] * mesh.vertex_normals[indices]).sum(1)
            angle = round(float(np.degrees(np.median(np.arccos(cosine.clip(-1, 1))))), 3)
        diagnostics.append(dict(view=i, points=int(mask.sum()),
                                reprojection_max_px=round(float(errors.max()), 5),
                                median_normal_difference_deg=angle))
    return diagnostics


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    print(json.dumps(check(parser.parse_args().out), indent=2))
