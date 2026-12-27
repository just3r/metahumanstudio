"""Reproject visible skin and estimate diffuse illumination in each camera.

Positions are in cm. Landmark coordinates stay in the shared 384-wide camera
frame. Image derivatives and occlusion are evaluated on a separate fine grid.
"""

import json

import cv2 as cv
import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates

from studio import geometry as geo
from studio.search import measured
from tools.heads.pinna import normals
from tools.heads.solve import project
from tools.phase3.fit import PIVOT, rot


def features(n):
    x, y, z = n.T
    return np.column_stack(
        (np.ones(len(n)), x, y, z, x * y, x * z, y * z, x * x - y * y, 3 * z * z - 1)
    )


def illumination(n, value, weight):
    # Fit low-order spherical harmonics with a diffuse prior. Bright glints and
    # deep cast shadows must not turn into either wrinkles or negative albedo.
    X = features(n)
    use = np.flatnonzero(weight > 0.06)
    if len(use) < 75:
        return np.zeros(len(n)), np.zeros(9)
    A = X[use]
    b = value[use]
    w = weight[use]
    ridge = np.diag([0.01, 18, 18, 18, 65, 65, 65, 65, 65])
    for _ in range(4):
        xt = A.T * w
        beta = np.linalg.solve(xt @ A + ridge, xt @ b)
        diff = b - A @ beta
        w = weight[use] / np.sqrt(1 + (diff / 0.093) ** 2)
    return X @ beta, beta


class Reprojection:
    def __init__(self, d, count, size):
        self.size = size
        self.records = json.loads((d / 'measured.json').read_text())['views']
        self.images = []
        self.native = []
        cv.setNumThreads(3)
        for i in range(count):
            with Image.open(d / f'image{i}.png') as src:
                self.native.append(src.width)
                gray = np.asarray(src.convert('L'))
            # A larger grid helps subpixel alignment, never creates observations.
            field = cv.resize(
                gray,
                (size, size),
                interpolation=cv.INTER_AREA if len(gray) > size else cv.INTER_CUBIC,
            )
            gray = cv.GaussianBlur(field.astype('f'), (0, 0), max(1, size / 460))
            gray = np.log((gray + 12) / 170)
            region = cv.imread(str(d / f'mask{i}.png'), cv.IMREAD_GRAYSCALE)
            skin = np.isin(region, [1, 7, 8, 10, 14]).astype('uint8')
            skin = cv.erode(skin, np.ones((5, 5), 'uint8'))
            self.images.append((gray, skin))

    def measure(self, v, cams, tri):
        n = normals(v, tri)
        uv_maps = []
        lighting = []
        brightness = []
        weights = []
        size = self.size
        for c, (gray, mask) in zip(cams, self.images, strict=True):
            R = rot(c)
            z = (v - PIVOT) @ R[2]
            uv = project(v, c)
            pos = uv * (size / 384) - 0.5
            dep = geo.raster(np.column_stack((pos, z)), tri, size)[0]
            xy = pos[:, ::-1].T
            visible = np.abs(map_coordinates(dep, xy, order=0, cval=-100) - z) < 0.092
            visible &= map_coordinates(mask, (uv[:, ::-1].T * len(mask) / 384) - 0.5, order=0) > 0
            eye = n @ R.T
            w = visible * np.clip((eye[:, 2] - 0.22) / 0.78, 0, 1) ** 1.5
            value = map_coordinates(gray, xy, order=1)
            shade, beta = illumination(eye, value, w)
            brightness.append(value - shade)
            weights.append(w)
            uv_maps.append((xy, R, c))
            lighting.append(beta)
        balance = measured(self.records, primary=0, cameras=cams)['weights']
        w = np.array(weights) * np.asarray(balance)[:, None]
        intensity = np.array(brightness)
        total = w.sum(0)
        albedo = (w * intensity).sum(0) / np.maximum(total, 1e-5)
        for _ in range(2):
            robust = w / np.sqrt(1 + ((intensity - albedo) / 0.105) ** 2)
            albedo = (robust * intensity).sum(0) / np.maximum(robust.sum(0), 1e-6)
        diff = intensity - albedo
        weight = robust * np.clip((total - w) * 3, 0, 1)
        error = float((weight * np.abs(diff)).sum() / max(weight.sum(), 1))
        return dict(
            balance=balance,
            error=error,
            support=int(np.sum(weight.sum(0) > 0.12)),
            lamps=np.array(lighting),
            weights=weight,
            diff=diff,
            uv=uv_maps,
        )

    def gradient(self, v, measurement):
        delta = np.zeros_like(v)
        denom = np.zeros(len(v))
        for (gray, _), (xy, R, c), res, wt in zip(
            self.images, measurement['uv'], measurement['diff'], measurement['weights'], strict=True
        ):
            if not np.any(wt):
                continue
            # Estimate an optical-flow correction at the projected vertex.
            # Only the component supported by image gradients is observable.
            g = np.column_stack(
                [
                    map_coordinates(gray, xy + shift[:, None], order=1)
                    - map_coordinates(gray, xy - shift[:, None], order=1)
                    for shift in np.eye(2)[::-1]
                ]
            ) * (self.size / 768)
            offset = -res[:, None] * g / (0.0012 + np.sum(g * g, 1)[:, None])
            world = (offset[:, :1] * R[0] - offset[:, 1:] * R[1]) / c[3]
            delta += world * wt[:, None]
            denom += wt
        return delta / np.maximum(0.7, denom[:, None])


def correct_photo(photo, v, n, c, tri, beta, region):
    """Project a bounded, low frequency lighting correction back to the photo."""
    R = rot(c)
    slope = features(n @ R.T) @ beta - beta[0]
    z = (v - PIVOT) @ R[2]
    size = len(photo)
    pos = np.c_[project(v, c) * (size / 384) - 0.5, z]
    dep, light = geo.raster(pos, tri, size, slope)
    mask = np.isin(region, [1, 7, 8, 10, 14]).astype('f')
    w = cv.resize(mask, (size, size)) * (dep > -50)
    # Back faces are excluded by z-buffer and normal orientation.
    w *= geo.raster(pos, tri, size, n @ R[2])[1] > 0.22
    smooth = lambda a: cv.GaussianBlur(a, (0, 0), max(1, size / 160))
    w = w.astype('f')
    light -= float((light * w).sum() / max(w.sum(), 1))
    gain = np.exp(np.clip(-0.36 * smooth(light * w), -0.065, 0.065))
    return np.clip(photo * gain[:, :, None], 0, 255)


def overlap_fields(d, v, cams, tri):
    """Fit bounded RGB gains only where at least two cameras resolve the same skin."""
    from studio.skin import linear

    measurement = Reprojection(d, len(cams), 512).measure(v, cams, tri)
    rgb, weights, coords = [], [], []
    for i, (xy, _, _) in enumerate(measurement['uv']):
        with Image.open(d / f'image{i}.png') as im:
            light = linear(np.asarray(im.convert('RGB'), dtype='f') / 255)
        with Image.open(d / f'mask{i}.png') as im:
            skin = cv.erode((np.asarray(im) == 1).astype('uint8'), np.ones((9, 9), 'uint8'))
        sample = np.stack(
            [
                map_coordinates(ch, (xy + 0.5) * len(light) / 512 - 0.5, order=1)
                for ch in light.transpose(2, 0, 1)
            ],
            axis=-1,
        )
        w = measurement['weights'][i]
        valid = (w > 0.08) & (map_coordinates(skin, xy, order=0) > 0)
        valid &= (sample.min(1) > 0.035) & (sample.max(1) < 0.88)
        rgb.append(np.log(sample.clip(0.01, 1)))
        weights.append(w * valid)
        coords.append(xy)
    weights = np.array(weights)
    weights[:, (weights > 0).sum(0) < 2] = 0
    target = np.einsum('ij,ijk->jk', weights, rgb) / weights.sum(0).clip(1e-8)[:, None]
    fields, counts = [], []
    for color, w, xy in zip(rgb, weights, coords, strict=True):
        use = w > 0
        counts.append(int(use.sum()))
        grid = np.zeros((128, 128, 4), 'f')
        if use.sum() >= 80:
            diff = (target[use] - color[use]).clip(-0.15, 0.15)
            y, x = ((xy[:, use] + 0.5) / 4).astype(int).clip(0, 127)
            np.add.at(grid, (y, x), np.c_[diff, np.ones(len(x))] * w[use, None])
            grid = cv.GaussianBlur(grid, (0, 0), 9)
        fields.append((grid[:, :, :3] / (grid[:, :, 3:] + 0.012)).clip(-0.09, 0.09))
    return fields, counts
