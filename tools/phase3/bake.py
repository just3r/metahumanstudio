"""Bake visible, de-lit photo bands to the original UVs. Detail is synthetic, not a scan."""

import os
import time, resource, shutil
import cv2 as cv
import numpy as np
from tools.phase3.fit import D, Path, geo, json, rot, PIVOT
from studio import skin
from PIL import Image

cv.setNumThreads(5)
S = 4096
OUT = D / 'skin'
OLD = Path('state/textures') / os.environ['PHASE3_STRIP_TEXTURE']
PORTRAIT = Path('state/textures') / os.environ['PHASE3_PORTRAIT_TEXTURE']


def smooth(a, b, x):
    t = ((x - a) / (b - a)).clip(0, 1)
    return t * t * (3 - 2 * t)


def gauss(a, s):
    return cv.GaussianBlur(a, (0, 0), s)


def rgb(p):
    return np.asarray(Image.open(p).convert('RGB')).astype('f')


def save(p, a):
    a = np.rint(a).clip(0, 255).astype('uint8')
    if a.ndim == 3:
        a = cv.cvtColor(a, cv.COLOR_RGB2BGR)
    assert cv.imwrite(str(OUT / (p + '.png')), a, [cv.IMWRITE_PNG_COMPRESSION, 4])


def main():
    t = time.monotonic()
    OUT.mkdir(exist_ok=True)
    for filename in ['raw.png', 'base.png', 'color.json', 'metrics.json', 'input.png']:
        shutil.copy2(OLD / filename, OUT / filename)
    v, n, _, _, tri, _ = geo.validate(D / 'refined/head.obj')
    v -= np.array([0, 171.2, -0.69])
    cams = np.load(D / 'refined.npz')['cams']
    point, st, fts, edges = skin.layout()
    # The rasterizer shades back faces. Normalize orientation for UV attribute interpolation.
    fts = fts.copy()
    a, b, c = st[fts].transpose(1, 0, 2)
    flip = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) > (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    fts[flip] = fts[flip, ::-1]
    atlas = np.c_[st * S - 0.5, np.ones(len(point))]

    def uvmap(values):
        return geo.raster(atlas, fts, S, values[point])[1]

    x, y, z = [uvmap(coord) for coord in v.T]
    X = abs(x)
    face = (
        smooth(2.5, 6.6, z)
        * smooth(-5.3, -3.3, y)
        * (1 - smooth(11.25, 13.3, y))
        * (1 - smooth(5.1, 7.3, X))
    )
    eye = 1 - smooth(0.73, 1.35, ((X - 3.32) / 1.57) ** 2 + ((y - 6.79) / 0.93) ** 2)
    lips = 1 - smooth(0.73, 1.4, (x / 2.54) ** 2 + ((y + 0.03) / 1.12) ** 2)
    nose = np.exp(-0.5 * ((x / 1.49) ** 2 + ((y - 3.55) / 2.69) ** 2))
    base0 = rgb(OLD / 'face.png')
    first = rgb(PORTRAIT / 'base.png')
    # Original large portrait supplies cleaner skin. Protect the lip seam and socket islands.
    broad = cv.resize(first, (S, S), interpolation=cv.INTER_CUBIC)
    base = cv.resize(base0, (S, S), interpolation=cv.INTER_CUBIC)
    base += (broad - base) * (0.59 * face * (1 - eye) * (1 - lips))[:, :, None]
    del broad
    total = np.zeros((S, S), np.float32)
    band = np.zeros((S, S, 3), np.float32)
    for i, c in enumerate(cams):
        photo = rgb(D / f'source{i}.png')
        s = c[3]
        # Retain actual freckles and local colour. Suppress incident lighting and baked shadows.
        med = gauss(photo, 0.23 * s)
        detail = (photo - med) * 0.83 + (med - gauss(photo, 0.84 * s)) * 0.30
        if i == 0:
            detail += (photo - gauss(photo, 0.87)) * 0.17
        detail = detail.clip(-32, 27)
        R = rot(c).astype('f')
        vv = (v - PIVOT) @ R.T
        pos = np.c_[(vv[:, :2] * [s, -s] / (1 - vv[:, 2:] / 135) + c[4:]) * 3, vv[:, 2]]
        dep, _ = geo.raster(pos, tri, len(photo) * 3)
        nz = uvmap(n @ R[2])
        count = 0
        for start in range(0, S, 256):
            r = slice(start, start + 256)

            def axis(j):
                return R[j, 0] * x[r] + R[j, 1] * (y[r] - 4) + R[j, 2] * (z[r] - 7)

            depth = axis(2)
            scale = np.float32(s) / (1 - depth / 135)
            u = axis(0) * scale + np.float32(c[4])
            h = -axis(1) * scale + np.float32(c[5])
            occ = cv.remap(dep, u * 3, h * 3, cv.INTER_NEAREST, borderValue=1e3)
            w = (
                smooth(0.19, 0.8, nz[r])
                * smooth(-0.23, -0.025, depth - occ)
                * face[r]
                * (1 - eye[r])
            )
            w *= (
                smooth(0, 7, u)
                * smooth(0, 7, len(photo) - u)
                * smooth(0, 7, h)
                * smooth(0, 7, len(photo) - h)
            )
            # Do not project teeth, nostril cavities, or the partly open lip gap.
            w *= 1 - np.exp(-(((y[r] + 0.04) / 0.28) ** 2)) * lips[r]
            w *= 1 - 0.8 * np.exp(-(((y[r] - 2.59) / 0.55) ** 2)) * nose[r]
            if i in (3, 5):
                w *= smooth(1.6, 3.8, X[r]) * (1 - smooth(6, 7.2, y[r]))
            w *= [1, 0.23, 0.39, 0.2, 0.39, 0.2][i]
            total[r] += w
            band[r] += cv.remap(detail, u, h, cv.INTER_CUBIC) * w[:, :, None]
            count += int((w > 0.05).sum())
        print('view', i, 'contributing texels', count, flush=True)
        assert count > 15000
    # Dampen the old atlas where the image carries more reliable features.
    strength = smooth(0.01, 0.86, total)
    s0 = cv.resize(gauss(base0, 3.6), (S, S), interpolation=cv.INTER_LINEAR)
    base += (s0 - base) * (0.44 * strength * (1 - lips) * (0.96 - 0.62 * nose))[:, :, None]
    base += band * (0.79 / np.maximum(0.56, total))[:, :, None]
    del s0, total, band, nz
    # Correlated, deterministic pores and fine lines, attenuated around mucosa.
    rng = np.random.default_rng(1286)

    def noise(scale):
        return cv.resize(
            rng.standard_normal((S // scale, S // scale), dtype=np.float32),
            (S, S),
            interpolation=cv.INTER_CUBIC,
        )

    pores = gauss(np.minimum(noise(4) + 0.48 * noise(2) - 0.5, 0), 0.88)
    relief = 0.56 * (pores - gauss(pores, 2.7)) + 0.13 * noise(2) + 0.18 * noise(9)
    amount = (0.54 + 0.46 * face) * (1 - 0.55 * eye) * (1 - 0.7 * lips)
    relief *= amount
    rough = (
        134
        + 4 * noise(15)
        + 9 * relief
        - 20 * nose
        - 33 * lips
        - 12 * eye
        - 9 * face * smooth(7, 11, y)
    )
    sss = 107 + face * 34 + 21 * nose + 45 * lips + 36 * smooth(7.5, 9, X) * smooth(1, 4, y)
    save('roughness', rough)
    save('scatter', sss)
    dy, dx = np.gradient(gauss(relief, 0.81))
    normal = np.stack([-dx * 0.48, dy * 0.48, np.ones_like(dx)], axis=-1)
    normal /= np.linalg.norm(normal, axis=2, keepdims=True)
    save('normal', 127.5 + 127.5 * normal)
    base += relief[:, :, None] * 3.7
    save('face', base)
    mask, a, b, edges = skin.seams(S)

    def err(im):
        left, right = [skin.linear(skin.sample_map(im, u) / 255) for u in (a, b)]
        return float(abs(left - right).mean())

    result = rgb(OUT / 'face.png')
    meta = json.loads((OLD / 'face.json').read_text())
    meta.update(
        resolution=[S, S],
        correction='multiview',
        edge_padding_px=48,
        seam_edges=edges,
        seam_pairs=len(a),
        seam_linear_mae_base=err(result),
        rgb_mean=(result[mask].mean(0, dtype=np.float64) / 255).tolist(),
        clipped_fraction=float((result[mask] >= 255).mean()),
        face_sha256=geo.sha(OUT / 'face.png'),
        maps={name: geo.sha(OUT / (name + '.png')) for name in ['normal', 'roughness', 'scatter']},
        source_photos=2,
        views=6,
        native=1024,
        portrait_base=geo.sha(PORTRAIT / 'base.png'),
        elapsed=time.monotonic() - t,
        peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
    )
    assert meta['seam_linear_mae_base'] < 0.012
    (OUT / 'face.json').write_text(json.dumps(meta, indent=2))
    print(meta)


if __name__ == '__main__':
    main()
