"""Tiled Real-ESRGAN x2 inference. Preserve the original atlas, geometry and UVs."""

import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

from . import geometry as geo
from . import skin

MODEL = Path('/mnt/data/ai-models/shared/comfyui/upscale_models/RealESRGAN_x2.pth')
HASH = 'c830d067d54fc767b9543a8432f36d91bc2de313584e8bbfe4ac26a47339e899'


class Upscale:
    def __init__(self):
        if not MODEL.is_file() or geo.sha(MODEL) != HASH:
            raise ValueError('Tarkista Real-ESRGAN x2 ADATA-levyllä.')
        weights = torch.load(MODEL, map_location='cpu', weights_only=True)
        self.w = {
            k: t.to(device='cuda', dtype=torch.float16).contiguous(
                memory_format=torch.channels_last
            )
            if t.ndim == 4
            else t.to('cuda', torch.float16)
            for k, t in weights.items()
        }
        assert len(self.w) == 702

    def conv(self, x, name, activation=False):
        y = F.conv2d(x, self.w[name + '.weight'], self.w[name + '.bias'], padding=1)
        return F.leaky_relu(y, 0.2, inplace=True) if activation else y

    def forward(self, x):
        start = self.conv(F.pixel_unshuffle(x, 2), 'conv_first')
        x = start
        for i in range(23):
            skip = x
            for j in range(1, 4):
                layers = [x]
                for k in range(1, 6):
                    layers.append(
                        self.conv(torch.cat(layers, 1), f'body.{i}.rdb{j}.conv{k}', k < 5)
                    )
                x = x + 0.2 * layers[-1]
            x = skip + 0.2 * x
        x = start + self.conv(x, 'conv_body')
        for k in [1, 2]:
            x = self.conv(F.interpolate(x, scale_factor=2, mode='nearest'), f'conv_up{k}', True)
        return self.conv(self.conv(x, 'conv_hr', True), 'conv_last')

    @torch.inference_mode()
    def run(self, image, on_tile, tile):
        x = np.asarray(image)
        h, w = x.shape[:2]
        pad = 48
        data = np.pad(x, ((pad, pad + h % 2), (pad, pad + w % 2), (0, 0)), mode='reflect')
        out = np.zeros((h * 2, w * 2, 3), 'uint8')
        count = 0
        total = ((h + tile - 1) // tile) * ((w + tile - 1) // tile)
        for y in range(0, h, tile):
            for u in range(0, w, tile):
                a = min(h - y, tile)
                b = min(w - u, tile)
                patch = data[y : y + tile + pad * 2, u : u + tile + pad * 2]
                z = (
                    torch.from_numpy(patch)
                    .to(device='cuda', dtype=torch.float16)
                    .permute(2, 0, 1)[None]
                    / 255
                )
                high = self.forward(z)[:, :, pad * 2 : 2 * (pad + a), pad * 2 : 2 * (pad + b)]
                if not torch.isfinite(high).all():
                    raise ValueError('Tarkennus tuotti epäkelpoja pikseleitä.')
                out[2 * y : 2 * (y + a), 2 * u : 2 * (u + b)] = (
                    (high.clamp(0, 1) * 255).round().byte()[0].permute(1, 2, 0).cpu().numpy()
                )
                count += 1
                on_tile(count, total)
        return Image.fromarray(out)


def progress(d, stage, step=0, steps=1):
    p = d / 'progress.tmp'
    p.write_text(
        json.dumps(
            dict(
                stage=stage,
                step=step,
                steps=steps,
                reserved=round(torch.cuda.max_memory_reserved() / 2**20),
            )
        )
    )
    p.replace(d / 'progress.json')


def save(image, path):
    temp = path.with_suffix('.tmp')
    image.save(temp, format='PNG', compress_level=2)
    temp.replace(path)


def enhance(d, tex):
    original = Image.open(tex / 'face.png').convert('RGB')
    if original.width not in [1024, 2048, 4096] or original.width != original.height:
        raise ValueError('Lähtökartan koko ei sovellu tarkennukseen.')
    sr = Upscale()
    tile = 512
    # Feed the learned filter at two spatial scales. Most high-frequency photo
    # information is below 2K in a single-view TOPOS texture.
    low = original.resize((min(2048, original.width),) * 2, Image.Resampling.LANCZOS)
    while low.width < 8192:
        size = low.width * 2
        path = d / f'sr{size}.png'
        if path.exists():
            low = Image.open(path).convert('RGB')
            if low.size != (size, size):
                raise ValueError('Tarkennuksen välikuva on virheellinen.')
            continue

        def step(i, n):
            progress(d, f'Real-ESRGAN · {size} px · alue {i}/{n}', i, n)

        while True:
            try:
                step(0, 1)
                high = sr.run(low, step, tile)
                break
            except torch.cuda.OutOfMemoryError:
                if tile <= 128:
                    raise
                tile //= 2
                torch.cuda.empty_cache()
        # Protect hue, eye rims, pores and seam colours. Apply bounded residuals only.
        baseline = original.resize((size, size), Image.Resampling.LANCZOS)
        raw = np.array(high)
        base = np.asarray(baseline)
        for start in range(0, size, 256):
            r = slice(start, start + 256)
            delta = raw[r].astype('f') - base[r]
            lum = delta.mean(2, keepdims=True)
            # Retain the source freckles where the model would smooth fine contrast.
            boost = (lum * 0.76 + delta * 0.14) * (0.49 + 0.38 * np.clip(abs(lum) / 14, 0, 1))
            raw[r] = np.clip(base[r] + np.clip(boost, -20, 20), 0, 255).round().astype('uint8')
        low = Image.fromarray(raw)
        if size < 8192:
            save(low, path)
        del high, base, baseline
    save(low, d / 'face.png')
    return tile


def main(d):
    t = time.monotonic()
    spec = json.loads((d / 'spec.json').read_text())
    tex = d.parent / spec['source_texture']
    obj = d.parents[1] / 'jobs' / spec['job'] / str(spec['mesh']) / 'head.obj'
    if (
        geo.sha(obj) != spec['geometry_sha256']
        or geo.sha(tex / 'face.png') != spec['source_sha256']
    ):
        raise ValueError('Alkuperäinen geometria tai ihokartta on muuttunut.')
    tile = enhance(d, tex)
    print(
        'SR',
        round(time.monotonic() - t, 3),
        'tile',
        tile,
        'reserved',
        torch.cuda.max_memory_reserved() / 2**20,
        flush=True,
    )
    progress(d, 'Johdetaan 8K-pintakartat')
    from tools.heads.detail import derive

    info = derive(d, tex)
    for k in ('raw', 'base'):
        shutil.copyfile(tex / (k + '.png'), d / (k + '.png'))
    if (tex / 'coverage.png').exists():
        shutil.copyfile(tex / 'coverage.png', d / 'coverage.png')
    parent = json.loads((tex / 'result.json').read_text())
    spec['fill'] = parent.get('fill')
    summary = dict(
        **skin.atlas_metrics(d, projected='contributions' in parent['colors']),
        uv_sha256=skin.topology(),
        resolution=[8192, 8192],
        views=spec['views'],
        source_texture=tex.name,
        model_sha256=HASH,
        tile=tile,
        **info,
        **{k + '_sha256': geo.sha(d / (k + '.png')) for k in ('face', 'base', 'raw')},
    )
    (d / 'face.json').write_text(json.dumps(summary))
    progress(d, 'Sidotaan tarkennettu kartta 3D-päähän')
    skin.make_glb(obj, d / 'face.png', d / str(spec['mesh']) / 'face', spec['geometry_sha256'])
    (d / 'result.json').write_text(
        json.dumps(dict(**spec, colors=summary, seconds=time.monotonic() - t))
    )
    print('done', time.monotonic() - t, flush=True)


if __name__ == '__main__':
    main(Path(sys.argv[1]))
