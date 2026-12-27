"""One private job per process. All seeds share the loaded weights and encoder output."""

import os
import sys
import time
import json
from pathlib import Path

from .geometry import ROOT, convert

job = Path(sys.argv[1]).resolve()
os.environ['ATTN_BACKEND'] = 'sdpa'
sys.path.insert(0, str(ROOT / 'vendor/TOPOS'))


def status(stage, **data):
    if 'torch' in sys.modules and sys.modules['torch'].cuda.is_initialized():
        data['reserved'] = round(sys.modules['torch'].cuda.max_memory_reserved() / 2**20)
    root = job.parent if job.name.startswith('pool') else job
    if root != job:
        stage = f'Kuva {int(job.name[4:]) + 1} · {stage}'
    tmp = root / 'progress.tmp'
    tmp.write_text(json.dumps(dict(stage=stage, **data)))
    tmp.replace(root / 'progress.json')


def main():
    status('Ladataan malleja')
    import torch
    import numpy as np
    from train_dit import TOPOSDiTSolver, FlowEulerCfgSampler
    from thsolver import get_config

    top = ROOT / 'vendor/TOPOS'
    config = get_config().clone()
    for file in ('dit.yaml', 'dit_test.yaml'):
        config.merge_from_file(str(top / 'configs' / file))
    flags = config.MODEL
    flags.base_mesh = str(top / 'data/template.obj')
    flags.image_cond_model_dir = str(ROOT / 'vendor/dinov2')
    flags.image_cond_model_path = str(ROOT / 'models/dinov2_vitl14_reg4_pretrain.pth')
    flags.vae_ckpt = str(ROOT / 'models/TOPOS-VAE.model.pth')
    config.SOLVER.ckpt = str(ROOT / 'models/TOPOS-DiT.model.pth')
    config.SOLVER.logdir = str(job / 'topos')
    for key in ('edge_file', 'cluster_file', 'template_vertices_path'):
        config.DATA.test[key] = str(top / config.DATA.test[key])
    config.DATA.test.test_image_path = str(job / 'input.png')
    config.DATA.test.seeds = list(map(int, sys.argv[2:]))
    (job / 'config.yaml').write_text(config.dump())
    torch.cuda.set_device(0)
    solver = TOPOSDiTSolver(config)
    solver._prepare_for_inference()
    solver.model.eval()
    status('Analysoidaan kuvaa')
    graph = solver._build_template_hgraph()
    sampler = FlowEulerCfgSampler(solver.SIGMA_MIN)
    with torch.inference_mode():
        image = solver._load_image(str(job / 'input.png'))
        cond, neg = solver.get_inference_cond(image)
        if job.name.startswith('pool') and (job / 'compact').is_file():
            from .pool import search

            return search(
                job, config.DATA.test.seeds, solver, sampler, flags, graph, cond, neg, status
            )
        # Keep encoding, Euler integration and decoding in FP32.
        for seed in config.DATA.test.seeds:
            start = time.monotonic()
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            np.random.seed(seed)
            noise = torch.randn(1, solver.num_latents, solver.code_channel, device='cuda')
            calls = 0

            def predict(*args):
                nonlocal calls
                if calls % 10 == 0:
                    status(
                        'Muotoillaan päätä', seed=seed, step=calls // 2, steps=flags.sample_steps
                    )
                calls += 1
                return solver.model(*args)

            with torch.autocast('cuda', dtype=torch.bfloat16):
                latent = sampler.sample(
                    predict,
                    noise,
                    cond,
                    neg,
                    steps=flags.sample_steps,
                    cfg_strength=flags.cfg_strength,
                    verbose=False,
                ).samples
            status('Puretaan geometriaa', seed=seed)
            mesh = solver.vae.decode_code(latent.squeeze(0), graph, graph.depth)
            torch.cuda.synchronize()
            compute = time.monotonic() - start
            solver._save_pred(f'input_seed{seed}', mesh)
            status('Tarkistetaan geometriaa', seed=seed)
            dest = job / str(seed)
            report = convert(job / f'topos/results/pred_mesh/input_seed{seed}_pred.obj', dest)
            stats = dict(
                seed=seed,
                compute=round(compute, 3),
                seconds=round(time.monotonic() - start, 3),
                allocated=round(torch.cuda.max_memory_allocated() / 2**20),
                sha=report['geometry_sha256'],
            )
            (dest / 'done.tmp').write_text(json.dumps(stats))
            (dest / 'done.tmp').replace(dest / 'done.json')
            print(stats, flush=True)


if __name__ == '__main__':
    os.chdir(job)
    try:
        main()
    except Exception as e:
        status('Virhe', error=str(e)[:500])
        raise
