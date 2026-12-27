"""Read-only depth and eye rig checks on a completed, measured job."""

import json
from pathlib import Path
import sys
import numpy as np
from studio import geometry
from tools.phase3.fit import PIVOT, rot, OFFSET
from tools.heads.solve import project


def depth(xyz, tri, camera, point):
    # At eight times the 384-pixel capture resolution, keep a local 60 px viewing window.
    screen = (project(xyz, camera) - point) * 8 + 240
    pos = np.c_[screen, (xyz - PIVOT) @ rot(camera)[2]]
    return geometry.raster(pos, tri, 480)[0]


def check(d):
    summary = json.loads((d / 'experts/eye-fit.json').read_text())
    if not summary:
        raise ValueError('Työssä ei ole hyväksyttyä silmien 3D-sovitusta')
    xyz, _, _, _, tri, _ = geometry.validate(d / '0/head.obj')
    xyz -= OFFSET
    tri = np.ascontiguousarray(tri, dtype=np.int32)
    with np.load(d / 'solution.npz', allow_pickle=False) as data:
        cams = data['cams']
    result = []
    with np.load(d / 'parts.npz', allow_pickle=False) as parts:
        names = parts['names'].tolist()
        assert len(names) == 51
        head = parts['HeadDelta']
        assert np.isfinite(head).all()
        for side in ('Right', 'Left'):
            fit = summary['Eye_' + side[0]]
            center = np.array(fit['center'])
            for part in ('Eye', 'Cornea'):
                key = part + side
                points = parts[key]
                movement = parts[key + 'Delta']
                uv = parts[key + 'UV']
                assert np.all((0 <= uv) & (uv <= 1))
                radius = fit['radius'] + (0.013 if part == 'Cornea' else 0)
                for tag in ('In', 'Out', 'Up', 'Down'):
                    shift = movement[names.index('eyeLook' + tag + side)]
                    np.testing.assert_allclose(
                        np.linalg.norm(points + shift - center, axis=1), radius, atol=1.0e-6
                    )
            blink = head[names.index('eyeBlink' + side)]
            faces = parts['Cornea' + side + 'Faces']
            triangles = np.ascontiguousarray(
                faces[:, [0, 1, 2, 0, 2, 3]].reshape(-1, 3), dtype=np.int32
            )
            for i in fit['views']:
                camera = cams[i]
                coord = project(center[None, :], camera)[0]
                z = depth(parts['Cornea' + side], triangles, camera, coord)
                for tag in ('rest', 'mouthSmile' + side, 'jawOpen'):
                    v = xyz if tag == 'rest' else xyz + head[names.index(tag)]
                    counts = []
                    for strength in (0.0, 0.5, 1.0):
                        visible = z > depth(v + blink * strength, tri, camera, coord) + 0.001
                        counts.append(int(visible.sum()))
                    assert counts[0] > counts[1] > counts[2] == 0, (side, i, tag, counts)
                    result.append(dict(side=side, view=i, expression=tag, visible_cornea=counts))
    return result


if __name__ == '__main__':
    print(json.dumps(check(Path(sys.argv[1]))))
