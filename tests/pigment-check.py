"""Run in the phase3 worker against any fitted TOPOS OBJ."""

import runpy
import sys
import tempfile
from pathlib import Path

import numpy as np

from tools.heads.pigment import Evidence, upper_lids, RIMS
from tools.heads.poses import select


def test_reorder():
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp)
        for i in range(3):
            (path / f'image{i}.png').write_bytes(bytes([i]))
        (path / 'neck2.png').write_bytes(b'neck')
        (path / 'neck2.json').write_bytes(b'coords')
        views = [0, 1, 2]
        cfg = dict(photos=['A', 'B', 'C'], focal_length=[29, 57, 91])
        select(path, views, cfg, 2)
        assert cfg['photos'] == ['C', 'A', 'B'] and cfg['focal_length'] == [91, 29, 57]
        assert views == cfg['input_order'] == [2, 0, 1]
        assert (path / 'image1.png').read_bytes() == bytes([0])
        assert (path / 'neck0.png').read_bytes() == b'neck'
        assert (path / 'neck0.json').read_bytes() == b'coords'
        assert not (path / 'neck2.png').exists()


def test_light():
    n = 256
    y, x = np.mgrid[:n, :n].astype('f')
    uv = (x * 0.01, y * 0.01)
    weights = np.ones_like(y)
    tint = np.array([1.13, 1, 0.91], 'f')
    for tone in [44, 80, 146, 200]:
        rgb = np.ones((n, n, 3), 'f') * tint * tone
        rgb[92, 123] *= 0.58
        samples = []
        for gain in [0.63, 0.89, 1.0]:
            observation = rgb.copy()
            observation[:, 107:145] *= gain
            samples.append(observation)
        layer = np.mean(samples, axis=0)
        state = Evidence(n)
        region = np.ones((512, 512), 'f')
        for sample in samples:
            state.add(slice(None), region, weights / 3, sample, *uv)
        state.finish(layer, weights)
        state.skin[:48] = 0
        old = layer.copy()
        summary = state.correct(layer, None)
        assert summary['changed'] > 0
        assert np.array_equal(old[:48], layer[:48])
        assert layer[101:165, 110:142].mean() > old[101:165, 110:142].mean()
        assert abs(layer[92, 123, 1] / layer[93, 123, 1] - 0.58) < 0.01
        assert np.allclose(layer[:, :, 0] / layer[:, :, 1], tint[0], atol=1.0e-5)
        assert np.isfinite(layer).all()


def test_lids(path):
    fit = runpy.run_path(str(Path(__file__).with_name('phase4-skin.py')))['fitted']
    n = 1024
    args = fit(path, n)
    (x, y, z), v, point, uv = args
    ids = np.asarray(RIMS['Left'][-1])
    ring = v[point[ids]]
    u, h, _ = ring[3:28].T
    span = np.ptp(ring[:, 0])
    t = (y - np.interp(x, u, h)) / span
    false_fold = (x > u[5]) & (x < u[-4]) & (z > 5) & (t > 0.157) & (t < 0.2)
    assert false_fold.sum() > 15
    for tone in [44, 80, 146, 200]:
        rgb = np.full((n, n, 3), tone, 'f')
        assert not upper_lids(rgb, *args)
        assert (rgb == tone).all()
        rgb[false_fold] *= 0.74
        check = upper_lids(rgb, *args)
        assert set(check) == {'Left'} and rgb[false_fold].mean() > 0.78 * tone, check
        assert (rgb[:, : n // 2] == tone).all()
    print('PASS unilateral upper lid and clean opposite eye', path)


if __name__ == '__main__':
    test_reorder()
    test_light()
    print('PASS focal lengths, optional neck, cast shadow, hue, freckle, non-skin, four tones')
    for path in sys.argv[1:]:
        test_lids(Path(path))
