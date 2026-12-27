"""Measure CIE76 on the two full-resolution RGB canvases from the Studio comparison."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np


def evaluate(job, folder):
    report = {}
    groups = {'skin': [1], 'ears': [7, 8], 'brows': [2, 3], 'lips': [12, 13], 'nose': [10]}
    for i, name in enumerate(['front', 'front2', 'angle', 'side', 'angle2', 'side2']):
        shot = cv.imread(str(folder / (name + '-full.png')))
        assert shot.shape == (1384, 2584, 3)
        a, b = [np.ascontiguousarray(shot[96:1376, k : k + 1280, ::-1]) for k in (8, 1296)]
        mask = cv.imread(str(job / f'mask{i}.png'), cv.IMREAD_GRAYSCALE)

        def lab(img):
            return cv.cvtColor(img.astype('f') / 255, cv.COLOR_RGB2LAB)

        A, B = lab(a), lab(b)
        row = {}
        for label, classes in groups.items():
            support = np.isin(mask, classes).astype('uint8')
            distance = cv.distanceTransform(support, cv.DIST_L2, 5)
            ok = cv.resize(distance, (1280, 1280)) > (12 if label == 'skin' else 3.5)
            if ok.sum() < 500:
                continue
            err = np.linalg.norm(A[ok] - B[ok], axis=1)
            row[label] = dict(
                mean=float(err.mean()),
                median=float(np.median(err)),
                pixels=int(ok.sum()),
                offset=(B[ok] - A[ok]).mean(0).tolist(),
                rgb=(b[ok].astype('f') - a[ok]).mean(0).tolist(),
            )
        report[name] = row
    report['average'] = {
        label: float(np.mean([r[label]['mean'] for r in report.values() if label in r]))
        for label in groups
        if any(label in r for r in report.values())
    }
    return report


if __name__ == '__main__':
    data = evaluate(Path(sys.argv[1]), Path(sys.argv[2]))
    Path(sys.argv[2], 'metrics.json').write_text(json.dumps(data, indent=2))
    print(data['average'])
    for k, r in data.items():
        if k != 'average':
            print(
                k,
                'RGB mean difference from reference',
                {l: np.round(t['rgb'], 1).tolist() for l, t in r.items()},
            )
