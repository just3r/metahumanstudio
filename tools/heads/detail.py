"""Re-normalise tangent normals after resampling. Use colour detail conservatively."""

import numpy as np
from PIL import Image, ImageFilter

from studio import geometry as geo
from studio import skin


def derive(d, source):
    from scipy.ndimage import gaussian_filter

    from studio.enhance import progress, save

    maps = {}
    # Fade the learned residual near UV borders. Keep original cut colours at both ends.
    mask, left, right, _ = skin.seams(2048)
    feather = (
        Image.fromarray(mask.astype('uint8') * 255)
        .filter(ImageFilter.MinFilter(7))
        .filter(ImageFilter.GaussianBlur(2))
    )
    img = Image.open(d / 'face.png').convert('RGB')
    size = img.size
    original = Image.open(source / 'face.png').convert('RGB').resize(size, Image.Resampling.LANCZOS)

    def seam(im):
        rgb = np.asarray(im)

        def sample(x):
            return skin.sample_map(rgb, (x + 0.5) * 4 - 0.5).astype('f')

        return float(np.mean(abs(sample(left) - sample(right))) / 255)

    before = seam(original)
    img = Image.composite(img, original, feather.resize(size, Image.Resampling.BILINEAR))
    after = seam(img)
    save(img, d / 'face.png')
    luma = np.array(img.convert('L'))
    base = np.array(original.convert('L'))
    del img, original

    def channel(key, fallback):
        path = source / (key + '.png')
        if not path.is_file():
            return Image.new('L', size, fallback)
        return Image.open(path).convert('L').resize(size, Image.Resampling.BICUBIC)

    def write(key, im):
        path = d / (key + '.png')
        save(im, path)
        maps[key] = geo.sha(path)

    if (source / 'normal.png').is_file():
        normals = np.array(
            Image.open(source / 'normal.png').convert('RGB').resize(size, Image.Resampling.BICUBIC)
        )
    else:
        normals = np.full((*size, 3), [128, 128, 255], dtype='uint8')
    rough = np.array(channel('roughness', 139))
    height_path = source / 'displacement.png'
    relief = None
    if height_path.is_file():
        with Image.open(height_path) as h:
            relief = np.array(h.resize(size, Image.Resampling.BICUBIC), dtype=np.uint16)
        confidence = np.array(feather.resize(size, Image.Resampling.BILINEAR))
    # Halo outside the working band prevents derivative discontinuities.
    for y in range(0, size[1], 256):
        r = slice(y, y + 256)
        r0 = slice(max(0, y - 10), y + 266)
        sl = slice(y - r0.start, y - r0.start + 256)
        detail = luma[r0].astype('f') - base[r0]
        height = gaussian_filter(detail, 0.9) - gaussian_filter(detail, 2.4)
        if relief is not None:
            relief[r] = (
                np.clip(
                    relief[r].astype('f')
                    + np.clip(height[sl] * 360, -1310, 1310) * (confidence[r] / 255.0),
                    0,
                    65535,
                )
                .round()
                .astype('uint16')
            )
        dy, dx = np.gradient(height)
        nn = normals[r].astype('f') / 127.5 - 1
        nn[:, :, 0] -= np.clip(dx[sl] * 0.022, -0.085, 0.085)
        nn[:, :, 1] += np.clip(dy[sl] * 0.022, -0.085, 0.085)
        nn /= np.maximum(np.linalg.norm(nn, axis=2, keepdims=True), 0.001)
        normals[r] = (nn * 127.5 + 127.5).round().clip(0, 255).astype('uint8')
        rough[r] = np.clip(rough[r] + height[sl] * 0.65, 0, 255).round().astype('uint8')
    progress(d, 'Pakkaus · 8K-normaalit')
    write('normal', Image.fromarray(normals))
    del normals
    if relief is not None:
        write('displacement', Image.fromarray(relief))
        del relief, confidence
    write('roughness', Image.fromarray(rough))
    for k, fallback in [('scatter', 123), ('specular', 100), ('fuzz', 27)]:
        progress(d, 'Pakkaus · ' + k)
        write(k, channel(k, fallback))
    return dict(maps=maps, seam_srgb_mae_before=before, seam_srgb_mae_after=after)
