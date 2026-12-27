"""Separate research check. No dependency of the Studio service or redistribution of weights."""

import json
import sys
import time
from pathlib import Path

import cv2 as cv
import numpy as np
import onnxruntime as rt

from tools.heads.solve import calibrate, project
from tools.phase3 import fit, live
from tools.phase3.detect import LIB, sha


def main(d):
    weight = LIB / 'shared/comfyui/insightface/models/buffalo_l/1k3d68.onnx'
    assert sha(weight) == 'df5c06b8a0c12e422b2ed8947b8869faa4105387f199c477af038aa01f9a45cc'
    t = time.monotonic()
    opt = rt.SessionOptions()
    opt.intra_op_num_threads = 3
    model = rt.InferenceSession(str(weight), sess_options=opt, providers=['CPUExecutionProvider'])
    records = json.loads((d / 'measured.json').read_text())['views']
    obs = live.inputs(records)
    results = []
    for i, r in enumerate(records):
        rgb = cv.cvtColor(cv.imread(str(d / f'image{i}.png')), cv.COLOR_BGR2RGB)
        points = np.array(r['mp'])[:468, :2] if r['mp'] else np.array(r['fan'])[:, :2]
        lo, hi = points.min(0), points.max(0)
        cx, cy = (lo + hi) * 0.5
        pred = []
        for scale in [1.32, 1.43, 1.53]:
            s = 192 / (scale * max(hi - lo))
            M = np.array(
                [[s * 384 / len(rgb), 0, 96 - s * cx], [0, s * 384 / len(rgb), 96 - s * cy]]
            )
            crop = cv.warpAffine(rgb, M, (192, 192), borderMode=cv.BORDER_REFLECT_101)
            xyz = model.run(None, {'data': crop.transpose(2, 0, 1)[None].astype('f')})[0].reshape(
                -1, 3
            )[-68:]
            xyz[:, :2] = (xyz[:, :2] * 96 + 96 - M[:, 2]) / s
            xyz[:, 2] *= 96 / s
            pred.append(xyz)
        uv = np.median(pred, axis=0)[:, :2]
        results.append(uv)
    report = dict(seconds=time.monotonic() - t)
    for name, file in [
        ('prior', d / 'source.obj'),
        ('candidate', d / 'pool0/0/head.obj'),
        ('fitted', d / '0/head.obj'),
    ]:
        p = live.anchors(fit.geo.read_obj(file)[0] - fit.OFFSET)
        errors = []
        for i, uv in enumerate(results):
            w = obs[i][1]
            c = calibrate(p, i, (uv, w), records[i])
            errors.append(
                float(np.average(np.linalg.norm(project(p, c) - uv, axis=1), weights=w * w))
            )
        report[name] = dict(errors=errors, mean=float(np.mean(errors)))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main(Path(sys.argv[1]))
