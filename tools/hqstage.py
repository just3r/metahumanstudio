"""One isolated HQ-Head multiview pass. Only the explicit GPU runner invokes main."""

import json
import os
import resource
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / 'hqhead'


def main(stage, folder, seed):
    import hashlib

    for line in (ROOT / 'tools/hqhead.sha256').read_text().splitlines():
        expected, name = line.split()
        if name in ('low_stage.pt', 'high_stage.pt') and name != f'{stage}_stage.pt':
            continue
        with (UPSTREAM / 'ckpts' / name).open('rb') as f:
            if hashlib.file_digest(f, 'sha256').hexdigest() != expected:
                raise RuntimeError(f'Unexpected weight digest: {name}')
    import numpy as np
    import torch
    from omegaconf import OmegaConf
    from PIL import Image

    os.chdir(UPSTREAM)
    sys.path.insert(0, str(UPSTREAM))
    from sgm.util import instantiate_from_config
    from vtdm.util import tensor2vid

    if stage not in ('low', 'high'):
        raise ValueError('unknown stage')
    if torch.cuda.mem_get_info()[0] < 20 * 2**30:
        raise RuntimeError('Less than 20 GiB VRAM free')
    torch.manual_seed(seed)
    size = 256 if stage == 'low' else 512
    config = 'inference_low.yaml' if stage == 'low' else 'inference-high.yaml'
    text = (UPSTREAM / 'configs/multiview' / config).read_text()
    cfg = OmegaConf.create(
        text.replace('softmax-xformers', 'softmax').replace(
            'vanilla-xformers', 'vanilla'
        )
    )
    cfg.model.params.sampler_config.params.num_steps = 40
    cfg.model.params.en_and_decode_n_samples_a_time = 1
    cfg.model.params.network_config.params.use_checkpoint = False
    model = instantiate_from_config(cfg.model)
    model.init_from_ckpt(f'ckpts/{stage}_stage.pt')
    model.eval().half().cuda()

    def frame(path):
        with Image.open(path) as im:
            data = np.array(
                im.convert('RGB').resize((size, size), Image.Resampling.BILINEAR)
            )
        return torch.from_numpy(data).permute(2, 0, 1).float() / 127.5 - 1

    with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
        video = frame(folder / 'front.png')[:, None].repeat(1, 16, 1, 1)[None].cuda()
        batch = {
            'video': video,
            'num_video_frames': 16,
            'elevation': torch.tensor([0], device='cuda'),
            'fps_id': torch.tensor([7], device='cuda'),
            'motion_bucket_id': torch.tensor([127], device='cuda'),
        }
        if stage == 'high':
            batch['video_stage1'] = torch.stack(
                [frame(folder / 'low' / f'{i}.png') for i in range(16)], 1
            )[None].cuda()
        batch = model.add_custom_cond(batch, infer=True)
        c, uc = model.conditioner.get_unconditional_conditioning(
            batch, force_uc_zero_embeddings=['cond_frames', 'cond_frames_without_noise']
        )
        model.conditioner.cpu()
        torch.cuda.empty_cache()

        def denoise(x, sigma, cond):
            # Preserve temporal attention over all 16 views, split only the CFG pair.
            assert len(x) == 32
            values = []
            for part in (0, 1):
                section = slice(16 * part, 16 * (part + 1))
                sub = {
                    k: v.chunk(2)[part] if k in ('vector', 'crossattn', 'concat') else v
                    for k, v in cond.items()
                }
                values.append(
                    model.denoiser(
                        model.model,
                        x[section],
                        sigma[section],
                        sub,
                        image_only_indicator=torch.zeros(1, 16, device='cuda'),
                        num_video_frames=16,
                    )
                )
            return torch.cat(values)

        noise = torch.randn(16, 4, size // 8, size // 8, device='cuda')
        if stage == 'high':
            noise = (noise + batch['frames_stage1_embedding']) * 0.5
        samples = model.sampler(denoise, noise, cond=c, uc=uc)
        model.model.cpu()
        torch.cuda.empty_cache()
        frames = model.decode_first_stage(samples.half())
        if not torch.isfinite(frames).all() or frames.shape != (16, 3, size, size):
            raise RuntimeError('Invalid HQ-Head output')
        out = folder / stage
        out.mkdir()
        for i, data in enumerate(tensor2vid(frames.transpose(0, 1)[None])):
            Image.fromarray(data).save(out / f'{i}.png')
    (folder / f'{stage}.json').write_text(
        json.dumps(
            {
                'gpu': torch.cuda.get_device_name(),
                'peak_reserved': torch.cuda.max_memory_reserved(),
                'peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            }
        )
    )


if __name__ == '__main__':
    main(sys.argv[1], Path(sys.argv[2]).resolve(), int(sys.argv[3]))
