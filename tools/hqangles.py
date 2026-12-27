"""Measure draft images without importing them into the project."""

import json
import sys
import tempfile
from pathlib import Path

from tools.heads import observe


def measure(d):
    poses = {}
    for i in (1, 2, 3, 4, 5, 11, 12, 13, 14, 15):
        with tempfile.TemporaryDirectory(dir=d) as tmp:
            work = Path(tmp)
            (work / 'capture.json').write_text(
                json.dumps({'photos': [{'image': str(i)}]})
            )
            try:
                result = observe.main(work, preview=True, drafts=d / 'high')
            except ValueError:
                continue
            if abs(result['pitch'][0]) <= 20:
                poses[i] = result['angles'][0]
    (d / 'poses.json').write_text(json.dumps(poses, allow_nan=False))


def prepare(d):
    # Reuse Studio's verified CPU parser instead of loading remote segmentation code.
    import cv2
    import onnxruntime as ort

    opt = ort.SessionOptions()
    opt.intra_op_num_threads = 3
    im = cv2.imread(str(d / 'front.png'))
    labels = observe.segment(
        observe.load_parser(opt), cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
    )
    mask = ((labels != 0) & (labels != 16)).astype('uint8') * 255
    if mask.mean() < 12:
        raise ValueError('Kasvoja ei löytynyt.')
    alpha = cv2.GaussianBlur(mask, (7, 7), 1.2)[:, :, None].astype('f') / 255
    if not cv2.imwrite(
        str(d / 'front.png'), (im * alpha + 255 * (1 - alpha)).astype('uint8')
    ):
        raise OSError('Kuvan tallennus epäonnistui.')


if __name__ == '__main__':
    folder = Path(sys.argv[1])
    if sys.argv[2:] == ['prepare']:
        prepare(folder)
    else:
        measure(folder)
