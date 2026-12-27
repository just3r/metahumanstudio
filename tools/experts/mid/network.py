"""OpenDelight inference for the pinned MAE-mix and enhancement checkpoints.

Architecture from yxuhan/OpenDelight (GPL-3.0). See README.md for provenance.
Use native PyTorch ops, one aligned 512 px frame, and the published test domain (0).
"""

import torch
import torch.nn.functional as F

from . import checked


def load_weights(name, device):
    tensors = torch.load(checked(name), map_location='cpu', weights_only=True)
    return {key: value.to(device) for key, value in tensors.items()}


def params(weights, name):
    return weights[name + '.weight'], weights.get(name + '.bias')


def position(device):
    # The checkpoint omits the fixed 32x32 sinusoidal embedding.
    y, x = torch.meshgrid(torch.arange(32), torch.arange(32), indexing='ij')
    frequencies = 10000.0 ** (-torch.arange(192, dtype=torch.float64) / 192)
    angles = [axis.flatten()[:, None] * frequencies for axis in (x, y)]
    return torch.cat([f(a) for a in angles for f in (torch.sin, torch.cos)], -1).float().to(device)


def base_model(rgb, w, grid):
    mean = rgb.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
    std = rgb.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
    patches = F.conv2d((rgb - mean) / std, *params(w, 'encoder.patch_embed.proj'), stride=16)
    tokens = patches.flatten(2).transpose(1, 2) + grid
    x = torch.cat([w['encoder.cls_token'], w['encoder.reg_token'][:1], tokens], 1)
    for i in range(12):
        layer = f'encoder.blocks.{i}.'
        z = F.layer_norm(x, (768,), *params(w, layer + 'norm1'), eps=1e-6)
        qkv = F.linear(z, *params(w, layer + 'attn.qkv')).view(1, -1, 3, 12, 64)
        heads = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        z = F.scaled_dot_product_attention(*heads).transpose(1, 2).reshape(1, -1, 768)
        x = x + F.linear(z, *params(w, layer + 'attn.proj'))
        z = F.layer_norm(x, (768,), *params(w, layer + 'norm2'), eps=1e-6)
        z = F.gelu(F.linear(z, *params(w, layer + 'mlp.fc1')))
        x = x + F.linear(z, *params(w, layer + 'mlp.fc2'))
    x = F.layer_norm(x, (768,), *params(w, 'encoder.norm'), eps=1e-6)
    x = x[:, 5:].transpose(1, 2).reshape(1, 768, 32, 32)
    for i in range(0, 12, 3):
        x = F.conv_transpose2d(x, *params(w, f'decoder.deconv_layers.{i}'), stride=2, padding=1)
        x = F.silu(F.instance_norm(x), inplace=True)
    for i in range(0, 12, 3):
        x = F.conv2d(x, *params(w, f'decoder.conv_layers.{i}'))
        x = F.silu(F.instance_norm(x), inplace=True)
    return torch.sigmoid(F.conv2d(x, *params(w, 'decoder.cls_conv')))


def enhance(rgb, diffuse, w):
    def residual(x, name):
        projection = name + '.addtion_layer'
        skip = F.conv2d(x, *params(w, projection)) if projection + '.weight' in w else x
        stem = name + '.res_conv.'
        for i in (0, 3):
            first = name == 'inc_1'
            if first:
                x = F.conv2d(x, *params(w, stem + str(i)), padding=1)
            key = stem + str(i + int(first))
            x = F.batch_norm(x, w[key + '.running_mean'], w[key + '.running_var'], *params(w, key))
            x = F.leaky_relu(x, 0.02, inplace=True)
            if not first:
                x = F.conv2d(x, *params(w, stem + str(i + 2)), padding=1)
        return x + skip

    x = residual(torch.cat([diffuse, rgb], 1), 'inc_1')
    levels = []
    for i in range(1, 5):
        levels.append(x)
        x = residual(F.max_pool2d(x, 2), f'down{i}_1.resdown_conv.1')
    for i in range(1, 5):
        up = F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=True)
        x = residual(torch.cat([levels.pop(), up], 1), f'up{i}_1.conv')
    return torch.sigmoid(F.conv2d(x, *params(w, 'outc_1.conv')))
