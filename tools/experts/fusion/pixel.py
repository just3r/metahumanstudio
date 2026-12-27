"""Pixel3DMM DINO-B/16 inference, no Lightning, timm or external checkpoint loaders."""
from collections import defaultdict

import torch
import torch.nn.functional as F


class _Metadata:
    """Inert receiver for unused experiment configuration in Lightning archives."""


def _load_state(path, device):
    names = ['omegaconf.dictconfig.DictConfig', 'omegaconf.base.ContainerMetadata',
             'omegaconf.listconfig.ListConfig', 'omegaconf.nodes.AnyNode',
             'omegaconf.base.Metadata', 'typing.Any']
    with torch.serialization.safe_globals([(_Metadata, name) for name in names] +
                                          [dict, list, defaultdict, int]):
        ckpt = torch.load(path, map_location='cpu', mmap=True, weights_only=True)
    return {k.removeprefix('net.'): v.to(device) for k, v in ckpt['state_dict'].items()
            if k.startswith('net.')}


def _attention(qkv, heads):
    n, seq, dim = qkv.shape
    q, k, v = qkv.reshape(n, seq, 3, heads, dim // (3 * heads)).permute(2, 0, 3, 1, 4)
    out = F.scaled_dot_product_attention(q, k, v)
    return out.transpose(1, 2).reshape(n, seq, dim // 3)


def _predict(images, weights):
    def linear(x, layer):
        return F.linear(x, weights[layer + '.weight'], weights.get(layer + '.bias'))

    def norm(x, layer, eps=1e-6):
        return F.layer_norm(x, (768,), weights[layer + '.weight'], weights[layer + '.bias'], eps)

    mean = images.new_tensor([.485, .456, .406])[None, :, None, None]
    std = images.new_tensor([.229, .224, .225])[None, :, None, None]
    batch = len(images)
    prefix = 'img_encoder.model.'
    patch = prefix + 'patch_embed.proj'
    x = F.conv2d((images - mean) / std, weights[patch + '.weight'],
                 weights[patch + '.bias'], stride=16).flatten(2).transpose(1, 2)
    pos = weights[prefix + 'pos_embed']
    patch_pos = F.interpolate(pos[:, 1:].transpose(1, 2).reshape(1, 768, 14, 14),
                              (32, 32), mode='bicubic', align_corners=False, antialias=True)
    cls = weights[prefix + 'cls_token'] + pos[:, :1]
    x = torch.cat((cls.expand(batch, -1, -1), x + patch_pos.flatten(2).transpose(1, 2)), dim=1)
    for i in range(12):
        p = prefix + f'blocks.{i}.'
        qkv = linear(norm(x, p + 'norm1'), p + 'attn.qkv')
        x = x + linear(_attention(qkv, 12), p + 'attn.proj')
        x = x + linear(F.gelu(linear(norm(x, p + 'norm2'), p + 'mlp.fc1')), p + 'mlp.fc2')
    x = linear(norm(x, prefix + 'norm')[:, 1:], 'vol_decoder.down_proj')
    # Both released checkpoints use six pairs of normalized attention layers.
    for i in range(6):
        p = f'vol_decoder.layers.{i}.'
        for j, suffix in ((1, ''), (3, '2')):
            attn = p + 'self_attn' + suffix + '.'
            mlp = p + 'mlp' + suffix + '.'
            x = norm(x, p + f'norm{j}', 1e-5)
            qkv = F.linear(x, weights[attn + 'in_proj_weight'])
            x = x + linear(_attention(qkv, 8), attn + 'out_proj')
            h = norm(x, p + f'norm{j + 1}', 1e-5)
            x = x + linear(F.gelu(linear(h, mlp + '0')), mlp + '3')
    x = x.transpose(1, 2).reshape(batch, 768, 32, 32)
    for i in (1, 2, 3):
        p = f't_conv{i}'
        x = F.gelu(F.conv_transpose2d(x, weights[p + '.weight'], weights[p + '.bias'], stride=2))
    x = linear(x.permute(0, 2, 3, 1), 'token_2_patch_content')
    return x.reshape(batch, 256, 256, 2, 2, -1).permute(0, 1, 3, 2, 4, 5).reshape(batch, 512, 512, -1)


@torch.inference_mode()
def predict(images, root, kind):
    """RGB NCHW [0,1] 512 px -> NHWC [0,1] UV or unit-length normals."""
    assert kind in ('uv', 'normals')
    weights = _load_state(root / (kind + '.ckpt'), images.device)
    results = []
    for image in images:
        a, b = _predict(torch.stack([image, image.flip(2)]), weights)
        b = b.flip(1)
        b[..., 0] = -b[..., 0] + (.015 if kind == 'uv' else 0.)
        if kind == 'uv':
            out = ((a + b) * .25 + .5).clamp(0, 1)
        else:
            x, y, z = F.normalize(a + b, dim=-1).unbind(-1)
            out = torch.stack([x, -z, -y], dim=-1)
        results.append(out)
    return torch.stack(results)
