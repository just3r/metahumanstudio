"""VGGT camera/depth inference on one jointly-attended sequence."""
import torch
import torch.nn.functional as F

from .vggt.heads.camera_head import CameraHead
from .vggt.heads.dpt_head import DPTHead
from .vggt.models.aggregator import Aggregator
from .vggt.utils.pose_enc import pose_encoding_to_extri_intri


@torch.inference_mode()
def predict(images, root):
    device = images.device
    params = torch.load(root / 'vggt.pt', mmap=True, weights_only=True, map_location='cpu')

    def init(module, prefix, mixed=False):
        state = {k.removeprefix(prefix): v for k, v in params.items() if k.startswith(prefix)}
        module.load_state_dict(state, strict=True, assign=True)
        # Move only AMP-eligible layers to BF16. LayerNorm and embeddings stay FP32.
        if mixed:
            for layer in module.modules():
                if isinstance(layer, (torch.nn.Linear, torch.nn.Conv2d)):
                    layer.to(device=device, dtype=torch.bfloat16)
        return module.eval().to(device)

    rgb = F.interpolate(images, (518, 518), mode='bilinear', align_corners=False)[None]
    # Avoid allocating and randomly initializing a second copy of the backbone.
    with torch.device('meta'):
        skeleton = Aggregator(img_size=518, patch_size=14, embed_dim=1024)
    net = init(skeleton, 'aggregator.', mixed=device.type == 'cuda')
    del skeleton
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
        tokens, start = net(rgb)
    del net
    torch.cuda.empty_cache()
    camera = init(CameraHead(dim_in=2048), 'camera_head.')
    pose = camera(tokens)[-1]
    ext, intr = pose_encoding_to_extri_intri(pose, rgb.shape[-2:])
    del camera
    head = init(DPTHead(dim_in=2048, output_dim=2, activation='exp',
                        conf_activation='expp1'), 'depth_head.')
    depth, conf = head(tokens, rgb, start)
    ext, intr = ext[0], intr[0]
    axis = torch.arange(518, device=device, dtype=torch.float32)
    y, x = torch.meshgrid(axis, axis, indexing='ij')
    xy1 = torch.stack([x, y, torch.ones_like(x)], dim=-1).reshape(1, -1, 3)
    rays = xy1 @ torch.linalg.inv(intr).transpose(1, 2)
    camera_space = rays * depth.reshape(len(images), -1, 1)
    world = (camera_space - ext[:, None, :, 3]) @ ext[:, :, :3]
    return world.reshape(len(images), 518, 518, 3), conf[0], intr, ext
