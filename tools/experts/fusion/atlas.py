"""UVFaceFusion inference. Use the existing CPU rasterizer for atlas coverage."""
import numpy as np
import torch
import torch.nn.functional as F
import trimesh

from studio.geometry import raster
from .fusion_net import MultiViewFusionCompletionNet


def _splat(uv, points, valid):
    xy = uv[valid].clip(1e-7, 1 - 1e-7) * 511
    points = points[valid]
    base = xy.astype(np.int32)
    frac = xy - base
    total = np.zeros(512 * 512, np.float64)
    values = np.zeros((512 * 512, 3), np.float64)
    for dx, dy in [(0, 0), (1, 0), (0, 1), (1, 1)]:
        index = (base[:, 1] + dy) * 512 + base[:, 0] + dx
        w = (1 - abs(frac[:, 0] - dx)) * (1 - abs(frac[:, 1] - dy))
        total += np.bincount(index, w, minlength=len(total))
        for c in range(3):
            values[:, c] += np.bincount(index, w * points[:, c], minlength=len(total))
    values /= total[:, None] + 1e-8
    return values.reshape(512, 512, 3), total.reshape(512, 512) > .1


def _vertices(atlas, valid, uv):
    xy = uv * 511
    offsets = np.mgrid[-1:2, -1:2].reshape(2, 9).T
    grid = (np.rint(xy).astype(np.int32)[:, None] + offsets).clip(0, 511)
    x, y = grid.transpose(2, 0, 1)
    dist2 = ((grid - xy[:, None]) ** 2).sum(-1)
    w = np.exp(-dist2 / (2 * .8 ** 2)) * valid[y, x]
    total = w.sum(1)
    output = (atlas[y, x] * w[..., None]).sum(1) / (total[:, None] + 1e-8)
    return output.astype(np.float32), total


def _align(atlas, valid, canonical, vertex_uv, coverage):
    p, score = _vertices(atlas, valid, vertex_uv)
    usable = score > 1.
    if usable.sum() < 10:
        return np.zeros_like(atlas, dtype=np.float32), np.zeros_like(valid)
    a, b = p[usable].astype(np.float64), canonical[usable]
    ca, cb = a.mean(0), b.mean(0)
    u, s, vt = np.linalg.svd((a - ca).T @ (b - cb))
    if np.linalg.det(u @ vt) < 0:
        u[:, -1] *= -1
        s[-1] *= -1
    scale = s.sum() / max(((a - ca) ** 2).sum(), 1e-12)
    valid = valid & coverage
    result = np.zeros_like(atlas, dtype=np.float32)
    result[valid] = ((atlas[valid] - ca) @ (u @ vt) * scale + cb).clip(-1, 1)
    return result, valid


@torch.inference_mode()
def fuse(uv, xyz, pvalid, root):
    device = uv.device
    template = trimesh.load(root / 'canonical_mesh_flame.ply', process=False)
    vertex_uv = np.load(root / 'canonical_mesh_flame_uvs.npy', allow_pickle=False).astype(np.float32)
    faces = np.ascontiguousarray(template.faces, dtype=np.int32)
    coords = np.c_[vertex_uv * 512 - .5, np.zeros(len(vertex_uv))]
    coverage = raster(coords, faces, 512)[0] > -1
    aligned = [_align(*_splat(u, points, mask), template.vertices, vertex_uv, coverage)
               for u, points, mask in zip(uv.cpu().numpy(), xyz.cpu().numpy(), pvalid.cpu().numpy())]
    maps, valid = [np.stack(items) for items in zip(*aligned)]
    if not valid.any():
        raise ValueError('Insufficient mask or UV support for fusion')
    model = MultiViewFusionCompletionNet(in_channels=3, out_channels=3, base_channels=48,
                                         use_mask=False, norm_type='gn', num_groups=8,
                                         use_output_residual=True)
    state = torch.load(root / 'fusion_net.pth', weights_only=True, map_location='cpu', mmap=True)
    model.load_state_dict(state['model'], strict=True, assign=True)
    model = model.to(device).eval()
    masks = torch.as_tensor(valid, device=device, dtype=torch.float32)
    data = torch.as_tensor(maps, device=device).permute(0, 3, 1, 2)
    result = model(data[None], masks[None, :, None])

    # Normalized 3x3 Gaussian convolution, without pulling the seam toward zero.
    support = torch.as_tensor(coverage, device=device, dtype=torch.float32)[None, None]
    k = result.new_tensor([.25, .5, .25])
    kernel = torch.outer(k, k)[None, None]
    num = F.conv2d((result * support).transpose(0, 1), kernel, padding=1).transpose(0, 1)
    den = F.conv2d(support, kernel, padding=1)
    atlas = ((num / den.clamp_min(1e-8)) * support)[0].permute(1, 2, 0).cpu().numpy()
    vertices, weights = _vertices(atlas, coverage, vertex_uv)
    if np.any(weights == 0) or not np.isfinite(vertices).all():
        raise ValueError('Missing or non-finite fused vertex')
    return dict(vertices=vertices, faces=faces, vertex_uv=vertex_uv, atlas_xyz=atlas,
                atlas_valid=coverage, atlas_views=valid.sum(0, dtype=np.uint8))


def lookup(atlas, uv, pvalid):
    fields = np.concatenate((atlas['atlas_xyz'], atlas['atlas_valid'][..., None]), axis=-1)
    texture = torch.as_tensor(fields, device=uv.device).permute(2, 0, 1)[None]
    sampled = F.grid_sample(texture.expand(len(uv), -1, -1, -1), uv * 2 - 1,
                            mode='bilinear', align_corners=True).permute(0, 2, 3, 1)
    valid = pvalid & (sampled[..., 3] > .75)
    xyz = sampled[..., :3] / sampled[..., 3:].clamp_min(.75)
    return torch.where(valid[..., None], xyz, 0.), valid
