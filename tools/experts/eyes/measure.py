"""Calibrated eye contours in image order. Profile views with a hidden eye are deliberately skipped."""

import json
import numpy as np
from PIL import Image
from scipy import ndimage
import torch

from .models import IRIS, EyeMesh, crop, predict_gaze, segmenter

SHAPES = dict(
    iris=(2,),
    radius=(),
    confidence=(),
    lid=(32, 2),
    lid_confidence=(),
    corners=(2, 2),
    gaze=(3,),
    gaze_iris=(2,),
    gaze_radius=(),
    segmentation_iris=(2,),
    segmentation_radius=(),
    brow=(16, 2),
    brow_confidence=(),
)


def windows(fan, mp):
    # Base the first pass on the MP ROI used in training. Local passes tolerate slight roll.
    midpoints = np.array([fan[36:42].mean(0), fan[42:48].mean(0)])
    dist = np.linalg.norm(midpoints[1] - midpoints[0])
    if len(mp) >= 468:
        x1, x2 = mp[[139, 383], 0]
        y1, y2 = mp[[104, 345], 1]
        if 0.6 * dist < (x2 - x1) / 2 < 1.6 * dist and 0.36 * dist < (y2 - y1) < 1.12 * dist:
            yield [(x1 + k * (x2 - x1) / 2, y1, (x2 - x1) / 2, y2 - y1) for k in range(2)]
    for scale in (0.94, 1.08, 1.18):
        w = dist * scale
        yield [(x - w * 0.50, y - w * 0.52, w, w * 0.72) for x, y in midpoints]


def largest(mask):
    ids, n = ndimage.label(mask)
    if n == 0:
        return None
    return ids == np.argmax(np.bincount(ids.ravel())[1:]) + 1


def analyze(logits, box, fan_eye):
    # Select one connected aperture even when the temporal crop catches a neighbouring eye.
    labels = logits.argmax(0)
    aperture = largest(np.isin(labels, (2, 3, 4)))
    if aperture is None or aperture.sum() < 410:
        return None
    l, t, w, h = box
    ys, xs = np.where(aperture)
    if min(xs.min(), ys.min(), 255 - xs.max(), 255 - ys.max()) < 4:
        return None
    lo, hi = np.percentile(xs, [0.2, 99.8])
    if hi - lo < 45 or np.ptp(ys) < 12:
        return None

    def photo(x, y):
        return np.stack([l + (x + 0.5) * w / 256, t + (y + 0.5) * h / 256], axis=-1)

    def boundary(mask):
        top = ndimage.gaussian_filter1d(mask.argmax(0).astype(float), 1.3) - 0.5
        bottom = 255.5 - ndimage.gaussian_filter1d(mask[::-1].argmax(0).astype(float), 1.3)
        return top, bottom

    # Replace empty columns outside the shape by nearest samples to avoid spurious rolloff.
    cols = np.flatnonzero(aperture.any(0))
    upper, lower = boundary(aperture[:, cols])
    v = np.linspace(lo, hi, 16)
    lid = photo(np.tile(v, 2), np.r_[np.interp(v, cols, upper), np.interp(v, cols, lower)])
    corners = (lid[[0, 15]] + lid[[16, 31]]) * 0.5
    width = np.ptp(corners[:, 0])
    estimated = np.linalg.norm(fan_eye[0] - fan_eye[3])
    if not 0.65 * estimated < width < 1.48 * estimated:
        return None
    if np.max(np.linalg.norm(corners - fan_eye[[0, 3]], axis=1)) > 0.35 * estimated:
        return None
    iris = aperture & (labels == 3)
    if iris.sum() < 150 or np.ptp(xs) < 0.1 * 256:
        return None
    iy, ix = np.where(iris)
    ir = photo(ix, iy)
    center = ir.mean(0)
    radius = (np.percentile(ir[:, 0], 99.5) - np.percentile(ir[:, 0], 0.5)) * 0.5
    if not 0.12 * width < radius < 0.39 * width or np.ptp(ir[:, 1]) < 0.4 * radius:
        return None
    conf = float(np.mean(logits.max(0)[aperture]))
    brow = largest(labels == 1)
    brow_points = None
    if brow is not None and brow.sum() > 400 and not brow[0].any():
        x = np.flatnonzero(brow.any(0))
        if np.ptp(x) > 0.75 * (hi - lo):
            y = (brow[:, x] * np.arange(256)[:, None]).sum(0) / brow[:, x].sum(0)
            q = np.linspace(x.min(), x.max(), 16)
            brow_points = photo(q, np.interp(q, x, y))
    return dict(lid=lid, corners=corners, radius=radius, center=center, conf=conf, brow=brow_points)


def segment(net, photo, fan, mp):
    views = list(windows(fan, mp))
    samples = [[crop(photo, b, 256) for b in boxes] for boxes in views]
    values = np.asarray(samples, dtype='f').reshape(-1, 256, 256, 3).transpose(0, 3, 1, 2)
    result = []
    device = next(net.parameters()).device
    for start in range(0, len(values), 2):
        x = torch.as_tensor(values[start : start + 2], device=device)
        result.extend(net(2 * x - 1)['out'].softmax(1).cpu().numpy())
    for k in range(2):
        eye = fan[36 + 6 * k : 42 + 6 * k]
        rows = [analyze(result[2 * j + k], boxes[k], eye) for j, boxes in enumerate(views)]
        yield k, [r for r in rows if r is not None]


def fuse(out, i, k, mesh, rows, mp):
    if len(rows) < 2 or not np.isfinite(mesh).all():
        return

    def aggregate(key):
        return np.median([r[key] for r in rows], axis=0)

    lid = aggregate('lid')
    corners = aggregate('corners')
    lid_jitter = np.mean([np.linalg.norm(r['lid'] - lid, axis=1).mean() for r in rows])
    width = np.linalg.norm(corners[1] - corners[0])
    if width < 12 or lid_jitter > 0.095 * width:
        return
    front = mesh[IRIS].mean(0)
    # Network coordinates have image Y down and positive Z into the scene.
    axis = (front - mesh[:32].mean(0)) * [1.0, -1.0, -1.0]
    axis /= max(1e-6, np.linalg.norm(axis))
    r_mesh = np.linalg.norm(mesh[IRIS] - front, axis=1).mean()
    seg_center = aggregate('center')
    r_seg = aggregate('radius')
    if axis[2] < 0.50 or np.linalg.norm(front[:2] - seg_center) > 0.18 * width:
        return
    if not 0.65 < r_mesh / r_seg < 1.65:
        return
    # A segmented iris is cut off by the lids. Prefer 3D and MP for centre Y.
    centers = [front[:2], seg_center]
    importance = [[0.42, 0.66], [0.58, 0.34]]
    radii = [r_mesh, r_seg]
    idx = 468 + 5 * k
    if len(mp) >= idx + 5:
        centre = mp[idx, :2]
        rad = 0.5 * np.linalg.norm(mp[idx + 1, :2] - mp[idx + 3, :2])
        if np.linalg.norm(centre - front[:2]) < 0.16 * width and 0.65 < rad / r_seg < 1.45:
            centers.append(centre)
            radii.append(rad)
            importance.append([0.9, 1.4])
    point = (np.array(centers) * importance).sum(0) / np.sum(importance, axis=0)
    scatter = np.mean(np.linalg.norm(np.array(centers) - point, axis=1))
    conf = np.clip((aggregate('conf') - 0.45) / 0.45, 0, 1) * min(1, len(rows) / 3)
    lid_conf = conf * np.clip(1.25 - lid_jitter / (0.09 * width), 0, 1)
    conf *= np.clip(1.35 - scatter / (0.08 * width), 0, 1)
    if conf < 0.30 or lid_conf < 0.25:
        return
    values = dict(
        iris=point,
        radius=np.median(radii),
        confidence=conf,
        lid=lid,
        lid_confidence=lid_conf,
        corners=corners,
        gaze=axis,
        gaze_iris=front[:2],
        gaze_radius=r_mesh,
        segmentation_iris=seg_center,
        segmentation_radius=r_seg,
    )
    brows = [r['brow'] for r in rows if r['brow'] is not None]
    if len(brows) > 1:
        values.update(brow=np.median(brows, axis=0), brow_confidence=lid_conf)
    for key, value in values.items():
        out[key][i, k] = value


@torch.inference_mode()
def measure(folder, device):
    views = json.loads((folder / 'measured.json').read_text())['views']
    out = {key: np.zeros((len(views), 2, *shape), 'f') for key, shape in SHAPES.items()}
    gaze_net = EyeMesh().to(device)
    seg_net = segmenter().to(device)
    for i, rec in enumerate(views):
        with Image.open(folder / f'image{i}.png') as im:
            photo = im.convert('RGB')
        fan = np.asarray(rec['fan'])[:, :2]
        mp = np.asarray(rec.get('mp', []))
        pair = predict_gaze(gaze_net, photo, fan)
        if pair is None:
            continue
        mesh, axis = pair
        gap = np.linalg.norm(fan[36:42].mean(0) - fan[42:48].mean(0))
        width = np.linalg.norm(fan[0] - fan[16])
        # A profile with a hidden eye cannot provide a reliable binocular pair.
        if gap < 0.26 * width or axis[2] < 0.47:
            continue
        for k, rows in segment(seg_net, photo, fan, mp):
            fuse(out, i, k, mesh[k], rows, mp)
    return out
