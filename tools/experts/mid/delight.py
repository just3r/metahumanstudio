"""Estimate a bounded, achromatic illumination correction from each source frame."""

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.ndimage import distance_transform_edt, gaussian_filter

from . import save_npz
from .network import base_model, enhance, load_weights, position


def alignment(fan, device):
    # FAN coordinates are in the 384px camera frame. FFHQ crop, border factor 0.85.
    left, right = fan[36:42].mean(0), fan[42:48].mean(0)
    eyes = (left + right) * 0.5
    across = right - left
    down = fan[[48, 54]].mean(0) - eyes
    a = across + np.array([down[1], -down[0]])
    radius = 0.85 * max(np.linalg.norm(across) * 2, np.linalg.norm(down) * 1.8)
    if radius < 20 or np.linalg.norm(a) < 1:
        raise ValueError('Kasvorajaus puuttuu.')
    a *= radius / np.linalg.norm(a)
    center = eyes + down * 0.1
    matrix = np.eye(3)
    matrix[:2] = np.column_stack((a, [-a[1], a[0]], center - 192)) / 192

    def grid(affine):
        theta = torch.tensor(affine[:2], dtype=torch.float32, device=device)[None]
        return F.affine_grid(theta, (1, 3, 512, 512), align_corners=False)

    # Steep profiles offer less reliable evidence for removing shadows.
    ratio = np.linalg.norm(across) / max(np.linalg.norm(down), 1)
    return grid(matrix), grid(np.linalg.inv(matrix)), np.clip((ratio - 0.25) / 0.55, 0.15, 1)


def lighting(rgb, pred, valid, strength):
    # Depend only on broad luminance differences on confirmed skin. Preserve the
    # source exposure, skin colour and fine texture, including freckles.
    coeff = np.array([0.2126, 0.7152, 0.0722], 'f')
    src, dst = rgb @ coeff, pred @ coeff
    valid = valid & (src > 0.12) & (src < 0.96) & (dst > 0.10) & (dst < 0.96)
    if valid.sum() < 2048:
        return np.zeros_like(src)
    delta = np.log((dst + 0.03) / (src + 0.03))
    delta -= np.median(delta[valid])
    valid &= np.abs(delta) < 0.35
    coverage = gaussian_filter(valid.astype('f'), 13)
    smooth = gaussian_filter(np.where(valid, delta, 0), 13) / coverage.clip(0.05)
    usable = valid & (coverage > 0.6)
    if usable.sum() < 1024:
        return np.zeros_like(src)
    smooth -= np.median(smooth[usable])
    edge = np.clip((distance_transform_edt(valid) - 2) / 12, 0, 1)
    fade = edge * np.clip((coverage - 0.30) / 0.50, 0, 1)
    return (np.clip(0.18 * smooth, -0.025, 0.025) * strength * fade).astype('f')


@torch.inference_mode()
def run(directory, out):
    start = time.monotonic()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    with np.load(out / 'mid.npz', allow_pickle=False) as data:
        regions, confidence = data['seg'], data['seg_conf']
    base = load_weights('base_delight_network.pth', device)
    enhancer = load_weights('unet_enhancer.pth', device)
    pos = position(device)
    corrections = []
    image_hashes = []
    views = json.loads((directory / 'measured.json').read_text())['views']
    for i, record in enumerate(views):
        t0 = time.monotonic()
        fan = np.array(record['fan'], dtype=float)[:, :2]
        crop, restore, strength = alignment(fan, device)
        image_path = directory / f'image{i}.png'
        with image_path.open('rb') as stream:
            image_hashes.append(hashlib.file_digest(stream, 'sha256').hexdigest())
        with Image.open(image_path) as photo:
            rgb = (
                np.array(photo.convert('RGB').resize((512, 512), Image.Resampling.BICUBIC), 'f')
                / 255
            )
        with Image.open(directory / f'mask{i}.png') as m:
            prior = np.array(m)
        seg = regions[i]
        face = np.isin(seg, [1, 2, 3, 4, 5, 10, 11, 12, 13]) & (prior != 17)
        image = torch.tensor(rgb, device=device).permute(2, 0, 1)[None]
        mask = torch.tensor(face, dtype=torch.float32, device=device)[None, None]
        aligned = F.grid_sample(image, crop, mode='bicubic', align_corners=False).clamp_(0, 1)
        aligned_mask = F.grid_sample(mask, crop, align_corners=False)
        aligned *= aligned_mask
        diffuse = base_model(aligned, base, pos)
        result = enhance(aligned, diffuse, enhancer)
        restored = F.grid_sample(torch.cat([result, aligned_mask], 1), restore, align_corners=False)
        values = restored[0].permute(1, 2, 0).cpu().numpy()
        skin = (seg == 1) & (prior == 1) & (confidence[i] > 0.8) & (values[..., 3] > 0.995)
        correction = lighting(rgb, values[..., :3], skin, strength)
        corrections.append(correction)
        absolute = np.abs(correction[skin])
        mean = float(absolute.mean()) if absolute.size else 0
        print(
            f'Kuva {i + 1} {time.monotonic() - t0:.3f}s, iho {skin.sum()} px, '
            f'muutos keskimäärin {mean:.3%}, suurin {absolute.max(initial=0):.3%}',
            flush=True,
        )
    save_npz(out / 'delight.npz', gain=np.stack(corrections), sha256=np.array(image_hashes))
    print(f'OpenDelight {device} yhteensä {time.monotonic() - start:.2f}s')
    if device == 'cuda':
        print(
            f'VRAM käytössä enintään {torch.cuda.max_memory_allocated() / 2**20:.1f} MiB, '
            f'varaus {torch.cuda.max_memory_reserved() / 2**20:.1f} MiB'
        )


if __name__ == '__main__':
    run(Path(sys.argv[1]), Path(sys.argv[2]))
