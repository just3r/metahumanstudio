"""Small deterministic tests in the phase3 worker. Uses the real UV topology."""

from pathlib import Path
import numpy as np
from studio import geometry, skin
from tools.heads import nostrils, lid_skin
from tools.phase3.fit import OFFSET


def fitted(obj, size):
    p = geometry.validate(obj)[0] - OFFSET
    index, uv, faces, _ = skin.layout()
    triangles = faces.copy()
    a, b, c = uv[triangles].transpose(1, 0, 2)
    flip = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) > (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    triangles[flip] = triangles[flip, ::-1]
    atlas = np.c_[uv * size - 0.5, np.ones(len(index))]
    xyz = [geometry.raster(atlas, triangles, size, k[index])[1] for k in p.T]
    return xyz, p, index, uv


def check(obj):
    s = 1024
    args = fitted(obj, s)
    xyz, v, index, uv = args
    m = np.unique(index, return_index=True)[1]
    y, x = np.mgrid[:s, :s]

    def distance(k):
        a, b = uv[m[k]] * s
        return np.hypot(x - a + 0.5, y - b + 0.5)

    for value in (45, 108, 186, 225):
        tex = np.full((s, s, 3), [value * 1.1, value, value * 0.93], dtype='f')
        # A small dark spot, plus a real pigmented nostril wall.
        tex[distance(4747) < 1.1] *= 0.29
        tex[distance(5609) < 4] *= 0.38
        old = tex.copy()
        for func in (nostrils.repair, lid_skin.repair):
            func(tex, *args)
            assert np.array_equal(old, tex)
        # One displaced shadow must never mark the opposite ala, eye or mouth.
        shadow = distance(4747) < 9
        tex[shadow] *= 0.37
        res = nostrils.repair(tex, *args)
        assert res[0]['pixels'] and not res[1]['pixels'], res
        assert np.mean(tex[shadow]) > 0.65 * value
        assert np.array_equal(tex[distance(5609) < 4], old[distance(5609) < 4])
        assert np.array_equal(tex[distance(4747) > 58], old[distance(4747) > 58])
        old = tex.copy()
        a, b = uv[lid_skin.RIMS['Left'][2][15]] * s
        ref = (abs(x - a) < 31) & (abs(y - b + 18) < 7)
        tex[ref] *= 0.35
        info = lid_skin.repair(tex, *args)
        assert info['Left']['pixels'] and not info['Right']['pixels'], info
        assert np.mean(tex[ref]) > 0.66 * value
        assert np.array_equal(tex[:, : s // 2], old[:, : s // 2])
        assert np.isfinite(tex).all()
    for rows in lid_skin.RIMS.values():
        assert len(set(sum(rows, []))) == 300
        ring = v[index[rows[2]]]
        lengths = np.linalg.norm(ring - np.roll(ring, 1, axis=0), axis=1) * 10
        print('Rim spacing (mm), median / max', np.round([np.median(lengths), max(lengths)], 3))
    print('PASS', obj, '4 tones, clean + freckle + true cavity, unilateral lid and nose')


if __name__ == '__main__':
    import sys

    for name in sys.argv[1:]:
        check(Path(name))
