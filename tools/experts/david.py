"""Relative depth, surface normals and foreground in square camera crops."""

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from studio.geometry import sha

MODEL = Path('models/multifit/david.onnx')
DIGEST = 'cf993e33ac7d6acac642c59b1512bdf97cd576975e93fe5c9697f3425023b6c1'


def run(d, out):
    start = time.monotonic()
    if sha(MODEL) != DIGEST:
        raise ValueError('DAViD-mallin tarkistussumma ei täsmää.')
    cfg = ort.SessionOptions()
    cfg.intra_op_num_threads = 6
    cfg.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(MODEL), cfg, providers=['CPUExecutionProvider'])
    inp = sess.get_inputs()[0]
    depth, normals, alpha = [], [], []
    for i, _ in enumerate(json.loads((d / 'measured.json').read_text())['views']):
        src = cv2.imread(str(d / f'image{i}.png'))
        image = cv2.resize(src, (512, 512), interpolation=cv2.INTER_CUBIC)
        x = np.ascontiguousarray(image.transpose(2, 0, 1)[None], np.float32) / 255.0
        z, n, fg = sess.run(None, {inp.name: x})
        n = n[0].transpose(1, 2, 0)
        depth.append(z.reshape(512, 512))
        normals.append(n / np.maximum(np.linalg.norm(n, axis=2, keepdims=True), 1e-6))
        alpha.append(fg.reshape(512, 512).clip(0, 1))
        print('DAViD', i + 1, round(time.monotonic() - start, 2), flush=True)
    out.mkdir(exist_ok=True)
    np.savez(out / 'david.tmp.npz', depth=depth, normals=normals, alpha=alpha)
    (out / 'david.tmp.npz').replace(out / 'david.npz')


if __name__ == '__main__':
    run(*map(Path, sys.argv[1:]))
