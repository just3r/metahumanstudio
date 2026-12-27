"""Use the same OpenCV and rasterizer as the head generation worker."""

import subprocess
from pathlib import Path


def test_local_nose():
    subprocess.run(['.phase3-venv/bin/python', '-B', str(Path(__file__).resolve())], check=True)


if __name__ == '__main__':
    import sys
    import tempfile

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import numpy as np
    from PIL import Image

    from studio import geometry as geo
    from tools.heads import nose
    from tools.heads.solve import areas
    from tools.heads.solve import project
    from tools.phase3.fit import OFFSET

    v, _, idx = geo.template()[:3]
    v = v - OFFSET
    tri = np.ascontiguousarray(idx[:, [0, 1, 2, 0, 2, 3], 0].reshape(-1, 3))
    c = np.array([0.0, 4.0, 0.0, 16.0, 192.0, 204.0, 1800.0, 192.0, 192.0])
    modes = nose.basis()
    assert not modes[v[:, 1] < 1.38].any()
    assert not modes[557, :, :][..., 15:30].any()
    assert not modes[3628, :, :][..., :15].any()
    with tempfile.TemporaryDirectory() as path:
        root = Path(path)
        im = root / 'image0.png'
        photo = np.full((768, 768), 160, dtype='uint8')
        Image.fromarray(photo).save(im)
        assert not nose.apertures(root, v, [c])
        y, x = np.indices(photo.shape)
        for rim, outer in ((557, 17272), (3628, 11237)):
            assert not nose.apertures(root, v, [c])
            u, w = 2 * project((0.64 * v[rim] + 0.36 * v[outer])[None], c)[0]
            photo[((x - u) / 12) ** 2 + ((y - w) / 5) ** 2 < 1] = 28
            Image.fromarray(photo).save(im)
        assert nose.apertures(root, v, [c])
        q, detail = nose.refine(root, v, [c], tri, {}, lambda q: np.array([True]))
        assert not detail['scale']
        np.testing.assert_array_equal(q, v)
        q, detail = nose.refine(root, v, [c], tri, {}, lambda q: np.array([False]))
        assert detail['scale'] and detail['shiftMm'] <= 2.10001
        np.testing.assert_array_equal(q[:, 2], v[:, 2])
        np.testing.assert_array_equal(q[~modes.any((1, 2))], v[~modes.any((1, 2))])
        assert sum(detail['after']) < sum(detail['before'])

        from tools.heads import aperture_fit

        def run(block=False, accept=True):
            return aperture_fit.refine(
                root,
                v,
                [c],
                tri,
                [],
                lambda q: np.array([block]),
                lambda q: accept,
                areas(v, tri),
                areas(v, tri),
            )

        q, report = run()
        assert report['scale'] and report['shiftMm'] <= 4.8
        assert np.all(np.array(report['afterMm']) < report['beforeMm'])
        assert sum(report['afterShape']) < sum(report['beforeShape'])
        np.testing.assert_array_equal(q[:, 2], v[:, 2])
        fixed = (abs(v[:, 0]) >= 2.1) | (v[:, 1] <= 1.45) | (v[:, 1] >= 4.2)
        np.testing.assert_array_equal(q[fixed], v[fixed])
        for proposal, result in (run(block=True), run(accept=False)):
            assert not result['scale']
            np.testing.assert_array_equal(proposal, v)
        Image.fromarray(np.full_like(photo, 160)).save(im)
        np.testing.assert_array_equal(run()[0], v)
