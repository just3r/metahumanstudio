"""Run with the project's .venv interpreter while holding runtime/gpu.lock."""
import argparse
import gc
import json
from pathlib import Path
import resource
import time

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
import trimesh

from . import atlas, multiview, pixel

WEIGHTS = Path('/mnt/data/ai-models/images/metahuman-studio/multifit/fusion')
SIZE = 384


def _read_inputs(job, device):
    paths = sorted((p for p in job.glob('image*.png') if p.stem[5:].isdigit()),
                   key=lambda p: int(p.stem[5:]))
    if not paths or any(p.name != f'image{i}.png' for i, p in enumerate(paths)):
        raise ValueError('Expected consecutive image0.png, image1.png, ...')
    images, masks = [], []
    for i, path in enumerate(paths):
        with Image.open(path) as image:
            images.append(np.asarray(image.convert('RGB').resize((512, 512), Image.Resampling.BICUBIC)))
        with Image.open(job / f'mask{i}.png') as mask:
            labels = np.asarray(mask.convert('L').resize((512, 512), Image.Resampling.NEAREST))
            masks.append(np.isin(labels, (1, 2, 3, 10, 12, 13)))
    rgb = torch.as_tensor(np.stack(images), device=device).permute(0, 3, 1, 2).float() / 255.
    return rgb, torch.as_tensor(np.stack(masks), device=device)


def _resize(tensor, size=SIZE):
    return F.interpolate(tensor.permute(0, 3, 1, 2), size=(size, size),
                         mode='bilinear', align_corners=False).permute(0, 2, 3, 1)


def _move(value, device):
    if isinstance(value, tuple):
        return tuple(_move(item, device) for item in value)
    if isinstance(value, torch.Tensor):
        return value.to(device)
    return value


@torch.inference_mode()
def _infer(job, out, stats, device):
    cuda = device == 'cuda'

    def stage(name, function, *args):
        t = time.monotonic()
        backend = device
        if cuda:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            try:
                result = function(*args)
                torch.cuda.synchronize()
            except torch.cuda.OutOfMemoryError:
                backend = 'cpu_after_cuda_oom'
            # Retry outside the exception to release references to the failed
            # model. Preserve joint attention across all views and full inputs.
            if backend != 'cuda':
                gc.collect()
                torch.cuda.empty_cache()
                result = _move(function(*_move(args, 'cpu')), 'cuda')
        else:
            result = function(*args)
        stats['stages'][name] = {
            'backend': backend,
            'seconds': round(time.monotonic() - t, 3),
            'peak_allocated_MiB': int(torch.cuda.max_memory_allocated() / 2**20) if cuda else 0,
            'peak_reserved_MiB': int(torch.cuda.max_memory_reserved() / 2**20) if cuda else 0,
        }
        return result

    rgb, pvalid = _read_inputs(job, device)
    uv = stage('pixel_uv', pixel.predict, rgb, WEIGHTS, 'uv')
    normals = stage('pixel_normals', pixel.predict, rgb, WEIGHTS, 'normals')
    xyz, conf, intr, extr = stage('vggt', multiview.predict, rgb, WEIGHTS)
    mesh = stage('uvfacefusion', atlas.fuse, uv, _resize(xyz, 512), pvalid, WEIGHTS)
    uv = _resize(uv)
    normals = F.normalize(_resize(normals), dim=-1)
    pvalid = _resize(pvalid[..., None].float())[..., 0] > .75
    fused_xyz, fused_valid = atlas.lookup(mesh, uv, pvalid)
    # Adjust principal point for align_corners=False (pixel centres at integers).
    factor = SIZE / xyz.shape[1]
    intr[:, :2, :] *= factor
    intr[:, :2, 2] += (factor - 1) / 2
    arrays = dict(xyz=_resize(xyz), conf=_resize(conf[..., None])[..., 0],
                  uv=uv, normals=normals, pvalid=pvalid, fused_xyz=fused_xyz,
                  fused_valid=fused_valid, intrins=intr, extrins=extr)
    arrays = {key: value.cpu().numpy() for key, value in arrays.items()}
    if not all(np.isfinite(arr).all() for arr in arrays.values()):
        raise ValueError('Prediction contains non-finite values')
    stats['valid_points'] = arrays['fused_valid'].sum(axis=(1, 2)).tolist()
    stats['atlas_coverage'] = float((mesh['atlas_views'] > 0).sum() / mesh['atlas_valid'].sum())
    trimesh.Trimesh(mesh['vertices'], mesh['faces'], process=False).export(out / 'fusion.ply')
    np.savez(out / '.fusion.npz', **arrays, **mesh)
    (out / '.fusion.npz').replace(out / 'fusion.npz')


def run(job, out, cpu=False):
    start = time.monotonic()
    out.mkdir(exist_ok=True, parents=True)
    cuda = not cpu and torch.cuda.is_available()
    stats = {'gpu': torch.cuda.get_device_name() if cuda else None, 'stages': {}}
    if cuda:
        try:
            _infer(job, out, stats, 'cuda')
        except torch.cuda.OutOfMemoryError:
            # Even small intermediate buffers or final image maps do not fit.
            stats['retry'] = 'cpu_after_cuda_oom'
            stats['stages']['incomplete_cuda'] = {
                'backend': 'cuda',
                'seconds': round(time.monotonic() - start, 3),
                'peak_allocated_MiB': int(torch.cuda.max_memory_allocated() / 2**20),
                'peak_reserved_MiB': int(torch.cuda.max_memory_reserved() / 2**20),
            }
            stats['stages'] = {'attempt_' + k: v for k, v in stats['stages'].items()}
    if not cuda or 'retry' in stats:
        if cuda:
            gc.collect()
            torch.cuda.empty_cache()
        _infer(job, out, stats, 'cpu')
    stats['seconds'] = round(time.monotonic() - start, 3)
    stats['peak_RSS_MiB'] = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
    (out / 'fusion.json').write_text(json.dumps(stats, indent=2) + '\n')
    return stats


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('job', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--cpu', action='store_true')
    args = parser.parse_args()
    print(json.dumps(run(args.job, args.out, args.cpu)))
