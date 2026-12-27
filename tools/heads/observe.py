"""Per-photo, CPU-only landmark ensembles and semantic segmentation."""

import json
import sys
from pathlib import Path

import cv2 as cv
import mediapipe as mp
import numpy as np
import onnxruntime as rt

from tools.phase3.detect import FAN, MODELS, MP, sha, verify

MASK = MODELS / 'bisenet_resnet_34.onnx'
cv.setNumThreads(3)


def progress(d, s):
    p = d / 'stage.tmp'
    p.write_text(json.dumps(dict(stage=s)))
    p.replace(d / 'progress.json')


def segment(parser, source):
    a = cv.resize(source, (512, 512)).astype('f') / 255
    data = (
        ((a - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]).transpose(2, 0, 1)[None].astype('f')
    )
    mask = parser.run(['output'], {'input': data})[0][0].argmax(0).astype('uint8')
    return mask


def load_parser(opt):
    if sha(MASK) != '4a0b8c958a3c938913bd06a8365dbb3c8761afba6ecbf0d14b3b1f77eb230c96':
        raise ValueError('Tarkista ihomallin tarkistussumma.')
    return rt.InferenceSession(str(MASK), sess_options=opt, providers=['CPUExecutionProvider'])


def neck_window(d, i, parser, im, x, y, n):
    """Keep intrinsics and panel boundaries. Use a second window lower in the source."""
    h, w = im.shape[:2]
    shift = min(round(n * 0.42), h - y - n)
    if shift < 0 or x < 0 or x + n > w:
        return
    window = im[y + shift : y + shift + n, x : x + n]
    if n > 1024:
        window = cv.resize(window, (1024, 1024), interpolation=cv.INTER_AREA)
    labels = segment(parser, window)
    if np.count_nonzero(labels == 14) < 500:
        return
    if not cv.imwrite(
        str(d / f'neck{i}.png'), cv.cvtColor(window, cv.COLOR_RGB2BGR)
    ) or not cv.imwrite(str(d / f'neckmask{i}.png'), labels):
        raise OSError('Kaulan vertailualuetta ei voitu tallentaa.')
    (d / f'neck{i}.json').write_text(json.dumps(shift * 384 / n))


def main(d, preview=False, drafts=None, measurements=None):
    verify()
    cfg = json.loads((d / 'capture.json').read_text())
    opt = rt.SessionOptions()
    opt.intra_op_num_threads = 4
    net = rt.InferenceSession(str(FAN), sess_options=opt, providers=['CPUExecutionProvider'])
    parser = load_parser(opt)
    vision = mp.tasks.vision
    detector = vision.FaceLandmarker.create_from_options(
        vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(MP)),
            num_faces=1,
            min_face_detection_confidence=0.25,
            min_face_presence_confidence=0.25,
        )
    )

    def landmarks(im):
        a = detector.detect(
            mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(im))
        )
        if not a.face_landmarks:
            return np.empty((0, 3))
        return np.array(
            [[p.x * im.shape[1], p.y * im.shape[0], p.z * im.shape[1]] for p in a.face_landmarks[0]]
        )

    records = []
    for i, photo in enumerate(cfg['photos']):
        progress(d, f'Mitataan kasvot ja ihon rajat {i + 1}/{len(cfg["photos"])}')
        folder = Path('state/images') / photo['image']
        path = drafts / (photo['image'] + '.png') if drafts else folder / 'source.png'
        im = cv.cvtColor(cv.imread(str(path)), cv.COLOR_BGR2RGB)
        h, w = im.shape[:2]
        crop = photo.get('crop')
        auto = not crop
        if not crop:
            size = min(w, h)
            x, y = (w - size) // 2, (h - size) // 2
            scale = min(1.0, 1200 / max(w, h))
            points = (
                landmarks(cv.resize(im, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA))
                / scale
            )
            points = points[:, :2]
            if len(points):
                cx, cy = points.mean(0)
                size = int(np.clip(max(np.ptp(points, axis=0)) * 1.56, 96, min(h, w)))
                x = int(np.clip(cx - size * 0.5, 0, w - size))
                y = int(np.clip(cy - size * 0.57, 0, h - size))
            crop = dict(x=x, y=y, size=size)
        x, y, n = [crop[k] for k in ('x', 'y', 'size')]
        source = im[y : y + n, max(0, x) : x + n]
        source = cv.copyMakeBorder(source, 0, 0, max(-x, 0), max(0, x + n - w), cv.BORDER_REPLICATE)
        if source.shape[:2] != (n, n):
            raise ValueError('Virheellinen rajaus')
        cv.imwrite(str(d / f'image{i}.png'), cv.cvtColor(source, cv.COLOR_RGB2BGR))
        sq = cv.resize(source, (384, 384), interpolation=cv.INTER_AREA)
        cv.imwrite(str(d / f'view{i}.png'), cv.cvtColor(sq, cv.COLOR_RGB2BGR))
        pts = landmarks(source) * 384 / n
        if len(pts) == 0:
            pts = landmarks(sq)
        relative = pts[:, 2].tolist()
        pts = pts[:, :2]
        if len(pts):
            l, u = pts.min(0), pts.max(0)
            centers = [(*(l + u) * 0.5, max(u - l) * 1.04)]
        else:
            centers = [(cx, 218, 266) for cx in (192, 270, 114)]

        def estimate(cx, cy, dim):
            values = []
            for dx, dy, z in [
                (0, 0, 1),
                (-0.025, 0.03, 1.08),
                (0.03, -0.02, 0.97),
                (0, -0.045, 1.04),
                (0, 0.03, 0.95),
                (-0.04, -0.01, 1.02),
                (0.045, 0, 1.07),
            ]:
                s = 195 / max(dim * z, 30)
                mat = np.array(
                    [[s, 0, 128 - s * (cx + dx * dim)], [0, s, 128 - s * (cy + dy * dim)]]
                )
                mat[:, :2] *= 384 / n
                patch = cv.warpAffine(source, mat, (256, 256), borderMode=cv.BORDER_REFLECT_101)
                p, m = net.run(
                    None,
                    {net.get_inputs()[0].name: patch.transpose(2, 0, 1)[None].astype('f') / 255},
                )
                values.append(np.c_[(p[0, :, :2] * 4 - mat[:, 2]) / s, m[0].max((1, 2))])
            return np.median(values, axis=0)

        fan = max((estimate(*center) for center in centers), key=lambda p: p[:, 2].mean())
        if (
            fan[:, 2].mean() < 0.58
            or np.ptp(fan[:, 1]) < 56
            or np.any((fan[30, :2] < 0) | (fan[30, :2] > 384))
        ):
            raise ValueError(f'Kuvan {i + 1} tunnistus jäi epävarmaksi. Rajaa kasvot lähemmäksi.')
        mask = segment(parser, source)
        cv.imwrite(str(d / f'mask{i}.png'), mask)
        if not preview:
            neck_window(d, i, parser, im, x, y, n)
        # An explicit panel is an independent photo. Auto crops retain the original intrinsics.
        size = [w, h] if auto else [n, n]
        center = [(w / 2 - x) * 384 / n, (h / 2 - y) * 384 / n] if auto else [192, 192]
        records.append(
            dict(
                synthetic=bool(photo.get('hqhead')),
                relative_z=relative,
                crop=crop,
                mp=pts.tolist(),
                fan=fan.tolist(),
                size=size,
                center=center,
                exif=photo.get('exif') if auto else None,
            )
        )
        print(i, round(fan[:, 2].mean(), 3), len(pts), np.unique(mask), flush=True)
    detector.close()
    from tools.heads.poses import estimate, select

    progress(d, 'Arvioidaan kuvien suunnat, tarkkuus ja yhteinen pääkuva')
    report = estimate(d, records, cfg)
    if preview:
        if measurements is not None:
            measurements.extend(records)
        report['regions'] = [r['crop'] for r in records]
        return report
    select(d, records, cfg, report['primary'])
    (d / 'measured.tmp').write_text(
        json.dumps(dict(views=records, models=[sha(p) for p in [MP, FAN, MASK]]))
    )
    (d / 'measured.tmp').replace(d / 'measured.json')


if __name__ == '__main__':
    main(Path(sys.argv[1]))
