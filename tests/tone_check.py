"""Run inside the separate surface-worker environment."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from tools.heads.skin_tone import fold_contrast, residual, match


def verify():
    wt = np.ones((80, 80), 'f')
    for tone in ([64, 43, 33], [149, 106, 81], [208, 170, 151]):
        target = np.broadcast_to(np.array(tone, 'f'), (80, 80, 3)).copy()
        for bias in ([-8, 2, 7], [10, 9, 13], [0, 0, 0]):
            before = target + np.array(bias, 'f')
            change, trust = residual(target, before, wt, 4, 18)
            assert np.isfinite(change).all()
            assert np.mean(abs(target - before - change)) <= np.mean(abs(target - before))
            assert trust.min() > 0.99
            zero, weight = residual(target, before, wt * 0, 4, 18)
            assert not zero.any() and not weight.any()
    c = np.zeros(9)
    original = target.copy()
    assert match(target, None, None, None, None, None, c, None, np.zeros((512, 512))) is None
    assert np.array_equal(original, target)
    original = np.full((80, 80, 3), 110, 'f')
    photo = original.copy()
    photo[:, 38:41] -= 18
    valid = wt.copy()
    valid[:, :20] = 0
    fold = fold_contrast(photo, original, valid)
    assert -14 <= fold.min() < -6 and fold.max() > 0
    assert not fold_contrast(photo, original, valid * 0).any()
    photo[:, :20] = 145
    assert np.allclose(fold, fold_contrast(photo, original, valid))
    assert abs(fold_contrast(original + 10, original, valid)).max() < 1e-4


if __name__ == '__main__':
    verify()
