"""High-density 2D cues in the existing 384 px camera frame. No online model lookup."""

import json
import sys
import time
from pathlib import Path

import cv2 as cv
import numpy as np
import onnxruntime as rt

from . import checked, save_npz


def landmarks(net, rgb, fan):
    # The LivePortrait regressor expects an upright crop with forehead margin.
    eyes = fan[[36, 39, 42, 45]].mean(0)
    axis = fan[[48, 54]].mean(0) - eyes
    axis /= max(np.linalg.norm(axis), 1e-6)
    if axis[1] < 0.35:
        axis = np.array([0.0, 1.0])
    rot = np.array([[axis[1], -axis[0]], axis])
    up = fan @ rot.T
    size = np.ptp(up, axis=0).max()
    center = (up.min(0) + up.max(0)) * 0.5
    output = []
    for z, dx, dy in [
        (1.5, 0, -0.10),
        (1.42, -0.02, -0.09),
        (1.58, 0.02, -0.11),
        (1.5, -0.03, -0.12),
        (1.49, 0.03, -0.08),
    ]:
        side = max(48, z * size)
        left = center + side * np.array([dx - 0.5, dy - 0.5])
        matrix = np.column_stack((rot * (384 / len(rgb)), -left)) * (224 / side)
        patch = cv.warpAffine(rgb, matrix, (224, 224), flags=cv.INTER_LINEAR)
        t = patch.transpose(2, 0, 1)[None].astype('f') / 255.0
        pred = net.run(['856'], {'input': t})[0].reshape(203, 2)
        output.append((pred * side + left) @ rot)
    points = np.median(output, axis=0)
    scatter = np.median(np.linalg.norm(output - points, axis=-1), axis=0)
    return points, scatter


def segment(net, rgb):
    image = cv.resize(rgb, (512, 512), interpolation=cv.INTER_LINEAR).astype('f') / 255.0
    image -= np.array([0.485, 0.456, 0.406], 'f')
    image /= np.array([0.229, 0.224, 0.225], 'f')
    logits = net.run(['output'], {'input': image.transpose(2, 0, 1)[None]})[0][0]
    seg = logits.argmax(0).astype(np.uint8)
    logits -= logits.max(0)
    np.exp(logits, out=logits)
    return seg, 1.0 / logits.sum(0)


def run(directory, out):
    start = time.monotonic()
    cv.setNumThreads(2)
    opt = rt.SessionOptions()
    opt.intra_op_num_threads = 4
    opt.inter_op_num_threads = 1

    def load(name):
        return rt.InferenceSession(
            str(checked(name)), sess_options=opt, providers=['CPUExecutionProvider']
        )

    detector, parser = load('landmark.onnx'), load('segformer_b2.onnx')
    landmarks_by_view, scatter, masks, confidence = [], [], [], []
    for i, record in enumerate(json.loads((directory / 'measured.json').read_text())['views']):
        rgb = cv.cvtColor(cv.imread(str(directory / f'image{i}.png')), cv.COLOR_BGR2RGB)
        if rgb.shape[0] != rgb.shape[1]:
            raise ValueError('Kasvorajaus ei ole neliö.')
        fan = np.array(record['fan'], dtype=float)[:, :2]
        t0 = time.monotonic()
        xy, jitter = landmarks(detector, rgb, fan)
        t1 = time.monotonic()
        mask, certainty = segment(parser, rgb)
        print(f'Kuva {i + 1}: LP {t1 - t0:.3f}s, SF {time.monotonic() - t1:.3f}s', flush=True)
        landmarks_by_view.append(xy)
        scatter.append(jitter)
        masks.append(mask)
        confidence.append(certainty)
    save_npz(
        out / 'mid.npz',
        lp=np.array(landmarks_by_view, 'f'),
        lp_spread=np.array(scatter, 'f'),
        seg=np.array(masks),
        seg_conf=np.array(confidence, 'f'),
    )
    print(f'Kokonaisaika {time.monotonic() - start:.2f}s', flush=True)


if __name__ == '__main__':
    run(Path(sys.argv[1]), Path(sys.argv[2]))
