"""Measure ears within the parser's visible regions, in the same 384px frame as the face."""

import cv2 as cv
import numpy as np
import onnxruntime as rt
from tools.phase3.detect import LIB, sha
from tools.heads.ears import components


MODEL = LIB / 'images/metahuman-studio/phase3/ear-landmarker/EarLandmarker_web.onnx'
DIGEST = 'd179219a4a3bc7fc3fca962287504999ca3e4fa914b081c749851f53a4bb8a72'


def session(options):
    if not MODEL.is_file():
        return None
    if sha(MODEL) != DIGEST:
        raise ValueError('Korvien tunnistusmallin tarkistussumma ei täsmää.')
    return rt.InferenceSession(str(MODEL), sess_options=options, providers=['CPUExecutionProvider'])


def estimate(net, photo, box):
    center = (box[:2] + box[2:]) * 0.5
    h = max(box[2:] - box[:2])
    if h * len(photo) / 384 < 28:
        return
    points, scores = [], []
    for size in (1.24 * h, 1.36 * h, 1.51 * h):
        scale = (len(photo) / 384) * size / 192
        origin = (center - size / 2) * (len(photo) / 384) + scale * 0.5 - 0.5
        rect = np.array([[scale, 0, origin[0]], [0, scale, origin[1]]])
        patch = cv.warpAffine(
            photo,
            rect,
            (192, 192),
            flags=cv.INTER_CUBIC | cv.WARP_INVERSE_MAP,
            borderMode=cv.BORDER_REFLECT_101,
        )
        for flip in (False, True):
            b = patch[:, ::-1] if flip else patch
            data = (b.astype('f') / 127.5 - 1).transpose(2, 0, 1)[None]
            xy, score = net.run(None, {'image': data})
            if flip:
                xy[0, :, 0] = 1 - xy[0, :, 0]
            points.append((xy[0] - 0.5) * size + center)
            scores.append(score[0])
    xy = np.median(points, axis=0)
    error = np.median(np.linalg.norm(points - xy, axis=2), axis=0) / h
    return dict(
        xy=xy.tolist(),
        confidence=np.mean(scores, axis=0).tolist(),
        spread=error.tolist(),
        box=box.tolist(),
    )


def measure(net, photo, mask):
    if net is None:
        return []
    boxes = sorted(components(mask), key=lambda b: (b[3] - b[1]) * (b[2] - b[0]), reverse=True)
    return [result for box in boxes[:2] if (result := estimate(net, photo, box)) is not None]
