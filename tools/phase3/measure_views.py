"""CPU-only landmark worker for new projects. No user filenames are evaluated as paths."""

from pathlib import Path
import cv2 as cv
import sys, json
import numpy as np
import mediapipe as mp
import onnxruntime as ort
from tools.phase3.detect import MP, FAN, sha, verify

cv.setNumThreads(3)


def estimate(net, rgb, cx, cy, dim):
    vals = []
    for a, b, scale in [(0, 0, 1), (0.025, -0.03, 1.08), (-0.035, 0.035, 0.97)]:
        s = 195 / (dim * scale)
        mat = np.array([[s, 0, 128 - s * (cx + a * dim)], [0, s, 128 - s * (cy + b * dim)]])
        crop = cv.warpAffine(rgb, mat, (256, 256), borderMode=cv.BORDER_REFLECT_101)
        p, h = net.run(
            None, {net.get_inputs()[0].name: (crop.transpose(2, 0, 1)[None].astype('f') / 255)}
        )
        vals.append(np.c_[(p[0, :, :2] * 4 - mat[:, 2]) / s, h[0].max((1, 2))])
    return np.median(vals, axis=0)


def measure(d):
    verify()
    files = json.loads((d / 'refine.json').read_text())['views']
    vision = mp.tasks.vision
    detector = vision.FaceLandmarker.create_from_options(
        vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(MP)),
            num_faces=1,
            min_face_detection_confidence=0.28,
            min_face_presence_confidence=0.28,
        )
    )
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = 4
    net = ort.InferenceSession(str(FAN), sess_options=opt, providers=['CPUExecutionProvider'])
    from tools.heads.observe import MASK, load_parser, neck_window, segment

    parser = load_parser(opt) if MASK.is_file() else None
    out = []
    for k, file in enumerate(files):
        (d / 'progress.json').write_text(
            json.dumps(dict(stage=f'Mitataan kasvonpiirteitä {k + 1}/{len(files)}'))
        )
        im = cv.imread(str(d / file))
        rgb = cv.cvtColor(cv.resize(im, (384, 384), interpolation=cv.INTER_AREA), cv.COLOR_BGR2RGB)
        found = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
        land = []
        if found.face_landmarks:
            pts = np.array([[p.x * 384, p.y * 384] for p in found.face_landmarks[0]])
            land = pts.tolist()
            l, h = pts.min(0), pts.max(0)
            cx, cy = (l + h) * 0.5
            dim = max(h - l)
            fan = estimate(net, rgb, cx, cy, dim * 1.04)
        else:
            if k == 0:
                raise ValueError('Etukuvasta ei löytynyt kasvoja. Rajaa kuva lähemmäksi.')
            candidates = [estimate(net, rgb, cx, 212, 267) for cx in (192, 264, 120)]
            fan = max(candidates, key=lambda a: a[:, 2].mean())
        if (
            fan[:, 2].mean() < 0.58
            or np.ptp(fan[:, 1]) < 56
            or np.any((fan[30, :2] < 0) | (fan[30, :2] > 384))
        ):
            raise ValueError(
                f'Kuvan {k + 1} maamerkit jäivät epävarmoiksi. Tarkista rajaus ja kuva.'
            )
        cv.imwrite(str(d / f'view{k}.png'), cv.cvtColor(rgb, cv.COLOR_RGB2BGR))
        if parser is not None:
            mask = segment(parser, cv.cvtColor(im, cv.COLOR_BGR2RGB))
            cv.imwrite(str(d / f'mask{k}.png'), mask)
            if im.shape[0] == im.shape[1]:
                neck_window(d, k, parser, cv.cvtColor(im, cv.COLOR_BGR2RGB), 0, 0, im.shape[0])
        out.append(dict(fan=fan.tolist(), mp=land))
    detector.close()
    (d / 'measured.json').write_text(json.dumps(dict(views=out, models=[sha(MP), sha(FAN)])))


if __name__ == '__main__':
    measure(Path(sys.argv[1]))
