"""Measure the two local originals, keeping each panel in its own pixel frame."""

from pathlib import Path
import hashlib, json, os, time
import cv2 as cv
import mediapipe as mp
import numpy as np
import onnxruntime as ort

from tools.phase3.fixture import portrait_fixture

D = Path('reports/phase3')
LIB = Path('/mnt/data/ai-models')
MODELS = LIB / 'images/metahuman-studio/phase3'
MP = MODELS / 'face_landmarker.task'
FAN = MODELS / '2dfan4.onnx'


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def verify():
    for p, expected in [
        (MP, '64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff'),
        (FAN, '678c6fa539d52335a31c980feefdf4a6e02d781d83dce00af8a894f114557285'),
    ]:
        if not p.is_file() or sha(p) != expected:
            raise ValueError(f'Tarkista ADATA-kirjaston malli {p.name}')


def detect():
    verify()
    t = time.perf_counter()
    fixture = portrait_fixture()
    sources = [Path(os.environ['PHASE3_' + k]) for k in ('PORTRAIT', 'STRIP')]
    if list(map(sha, sources)) != [os.environ['PHASE3_' + k + '_SHA256'] for k in ('PORTRAIT','STRIP')]:
        raise ValueError('Tarkista vertailukuvien tarkistussummat.')
    vision = mp.tasks.vision
    detector = vision.FaceLandmarker.create_from_options(
        vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(MP)),
            num_faces=1,
            min_face_detection_confidence=0.2,
            min_face_presence_confidence=0.2,
        )
    )
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = 4
    net = ort.InferenceSession(str(FAN), sess_options=opt, providers=['CPUExecutionProvider'])
    out = {
        'models': {str(p): sha(p) for p in (MP, FAN)},
        'sources': list(map(sha, sources)),
        'views': [],
    }
    for k, (x, y, n, cx, cy, dim) in enumerate(fixture['panels']):
        source = cv.imread(str(sources[int(k > 0)]))
        if source is None or x + n > source.shape[1] or y + n > source.shape[0]:
            raise ValueError(f'Rajaus {k} ei vastaa lähdekuvaa.')
        img = source[y : y + n, x : x + n].copy()
        cv.imwrite(str(D / f'source{k}.png'), img)
        rgb = cv.cvtColor(img, cv.COLOR_BGR2RGB)
        found = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
        land = (
            np.array([[p.x * n, p.y * n, p.z * n] for p in found.face_landmarks[0]])
            if found.face_landmarks
            else np.empty((0, 3))
        )
        preds = []
        for a, b, ratio in (
            (0, 0, 1),
            (-0.025, 0.03, 1.08),
            (0.03, -0.02, 0.97),
            (0, -0.045, 1.04),
        ):
            s = 195 / (dim * ratio)
            mat = np.array([[s, 0, 128 - s * (cx + dim * a)], [0, s, 128 - s * (cy + dim * b)]])
            crop = cv.warpAffine(rgb, mat, (256, 256), borderMode=cv.BORDER_REFLECT_101)
            p, h = net.run(
                None, {net.get_inputs()[0].name: (crop.transpose(2, 0, 1)[None].astype('f') / 255)}
            )
            xy = p[0, :, :2] * 4
            q = (xy - mat[:, 2]) / s
            preds.append(np.c_[q, h[0].max((1, 2))])
        fan = np.median(preds, axis=0)
        print(
            k, len(land), land[[1, 152], :2] if len(land) else '-', fan[[8, 30, 36, 45]], flush=True
        )
        out['views'].append(dict(crop=[x, y, n], mp=land.tolist(), fan=fan.tolist()))
        for j, pts in enumerate([land, fan]):
            for u, v in np.rint(pts[:, :2]).astype(int):
                cv.circle(img, (u, v), 1, [(60, 220, 140), (20, 30, 255)][j], -1)
        cv.imwrite(str(D / f'detected{k}.png'), img)
    detector.close()
    out['elapsed'] = time.perf_counter() - t
    (D / 'detections.json').write_text(json.dumps(out))


if __name__ == '__main__':
    detect()
