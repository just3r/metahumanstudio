"""Batched DiT sampling and compact, resumable intermediate candidates."""

import json
import time

import numpy as np
import torch

from . import geometry


def search(job, seeds, solver, sampler, flags, graph, cond, neg, status):
    reference, _, _, scale, offset, _ = geometry.template()
    size = 6
    seeds = list(seeds)
    reductions = []
    while seeds:
        group = seeds[:size]
        start = time.monotonic()
        noise = torch.cat(
            [
                torch.randn(
                    1,
                    solver.num_latents,
                    solver.code_channel,
                    device='cuda',
                    generator=torch.Generator(device='cuda').manual_seed(i),
                )
                for i in group
            ]
        )
        calls = 0

        def predict(*args, group=group):
            nonlocal calls
            if calls % 20 == 0:
                status(
                    f'Pääehdokkaat {group[0] + 1}–{group[-1] + 1}',
                    step=calls // 2,
                    steps=flags.sample_steps,
                )
            calls += 1
            return solver.model(*args)

        try:
            with torch.autocast('cuda', dtype=torch.bfloat16):
                batch = sampler.sample(
                    predict,
                    noise,
                    cond,
                    neg,
                    steps=flags.sample_steps,
                    cfg_strength=flags.cfg_strength,
                    verbose=False,
                ).samples
            points = []
            for latent in batch:
                mesh = solver.vae.decode_code(latent.contiguous(), graph, graph.depth)
                points.append(mesh[:, :3].detach().cpu().double().numpy() * scale + offset)
        except torch.cuda.OutOfMemoryError:
            if size == 1:
                raise
            reductions.append(size)
            size = max(1, size // 2)
            status(f'Muistiraja · eräkoko {size}')
            torch.cuda.empty_cache()
            continue
        elapsed = time.monotonic() - start
        for seed, vertices in zip(group, points, strict=True):
            if (
                vertices.shape != reference.shape
                or not np.isfinite(vertices).all()
                or not 20 < np.ptp(vertices[:, 1]) < 55
                or np.linalg.norm(vertices - reference, axis=1).mean() >= 10
            ):
                raise ValueError('TOPOS-ehdokkaan geometria ei kelpaa.')
            folder = job / str(seed)
            folder.mkdir(exist_ok=True)
            np.save(folder / 'vertices.npy', vertices, allow_pickle=False)
            stats = dict(
                seed=seed,
                seconds=round(elapsed / len(group), 3),
                batch=len(group),
                oom_batches=reductions.copy(),
                allocated=round(torch.cuda.max_memory_allocated() / 2**20),
                sha=geometry.sha(folder / 'vertices.npy'),
            )
            (folder / 'done.tmp').write_text(json.dumps(stats))
            (folder / 'done.tmp').replace(folder / 'done.json')
        seeds = seeds[len(group) :]
        print('TOPOS', group, round(elapsed, 2), stats['allocated'], flush=True)
