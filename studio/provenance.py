"""Lineage for frozen user selections and computed multiview inputs."""

import hashlib
import json
from . import jobs, artifacts
from .geometry import ROOT, sha


def identity():
    lock = jobs.load_json(ROOT / 'texture.lock.json')
    return dict(
        model=lock['repo'],
        revision=lock['revision'],
        adapter=lock['hashes']['TOPOS-Texture/adapter_model.safetensors'],
        lock=sha(ROOT / 'texture.lock.json'),
        prompt=lock['script_sha256'],
        worker=sha(ROOT / 'studio/texture_infer.py'),
        stream=sha(ROOT / 'studio/block_stream.py'),
        cfg=1.2,
        seed=2,
        mode='BF16-stream',
    )


def fingerprint(info):
    return hashlib.sha256(json.dumps(info, sort_keys=True).encode()).hexdigest()


def fill_key(d, cfg):
    return fingerprint(
        dict(**identity(), steps=cfg.get('fill_steps', 50), crop=sha(d / 'input.png'))
    )


def pool_key(path):
    return fingerprint(
        dict(
            crop=sha(path / 'input.png'),
            models=sha(ROOT / 'models.sha256'),
            revisions=sha(ROOT / 'sources.lock'),
            base_config=sha(ROOT / 'vendor/TOPOS/configs/dit.yaml'),
            geometry=sha(ROOT / 'studio/geometry.py'),
            sources=sha(ROOT / 'vendor/TOPOS/configs/dit_test.yaml'),
            infer=sha(ROOT / 'studio/infer.py'),
            batch=sha(ROOT / 'studio/pool.py'),
            template=sha(ROOT / 'vendor/TOPOS/data/template.obj')
            if (ROOT / 'vendor/TOPOS/data/template.obj').is_file()
            else None,
        )
    )


def describe_fill(d, cfg):
    if cfg.get('fill'):
        return cfg['fill']
    # Frozen legacy priors have no cryptographic model receipt. Recover only
    # what their saved run and crop actually establish.
    path = d / 'prior.png'
    if not path.exists():
        return {}
    origin = d
    visited = set()
    while origin.name not in visited:
        visited.add(origin.name)
        meta = jobs.load_json(origin / 'capture.json', {})
        if meta.get('fill'):
            return dict(meta['fill'], new_steps=0)
        if (origin / 'metrics.json').exists() or not meta.get('rebuilt_from'):
            break
        origin = d.parent / meta['rebuilt_from']
    metrics = jobs.load_json(origin / 'metrics.json', {})
    known = bool(
        metrics and (origin / 'raw.png').is_file() and sha(origin / 'raw.png') == sha(path)
    )
    return dict(
        origin=origin.name if known else cfg.get('parent'),
        color=sha(path),
        resolution=artifacts.dimensions(path),
        legacy=True,
        input_size=artifacts.dimensions(origin / 'input.png')
        if (origin / 'input.png').exists()
        else None,
        model='Qwen-Image-Edit-2511 (vanha ajo)' if known else 'Sidottu väri',
        seed=metrics.get('seed'),
        steps=metrics.get('steps'),
        new_steps=metrics.get('steps', 0) if known and d == origin else 0,
    )


def pinned_fill(parent, binding, source, path):
    # A user-selected map is frozen explicitly. Keep the provenance of the
    # prediction separate from any later projection or super-resolution.
    root = jobs.STATE / 'jobs' / parent
    original = source
    if source.get('source_texture'):
        original = jobs.load_json(
            jobs.STATE / 'textures' / source['source_texture'] / 'result.json', source
        )
    prediction = source.get('fill') or original.get('fill')
    if not prediction and 'contributions' in original.get('colors', {}):
        prediction = describe_fill(root, jobs.load_json(root / 'capture.json', {}))
    if not prediction:
        image = jobs.STATE / 'textures' / original['id'] / 'input.png'
        prediction = dict(
            origin=original['job'],
            model=original['model'],
            revision=original['revision'],
            adapter=original.get('lora_sha256'),
            seed=original['seed'],
            steps=original['steps'],
            input_size=artifacts.dimensions(image) if image.is_file() else None,
        )
    return dict(
        prediction,
        new_steps=0,
        pinned=True,
        selected_job=parent,
        texture=binding['texture'],
        variant=binding['variant'],
        color=sha(path),
        resolution=artifacts.dimensions(path),
    )


def record_fill(d, cfg):
    m = jobs.load_json(d / 'metrics.json')
    if (
        m['steps'] != cfg.get('fill_steps', 50)
        or m['seed'] != 2
        or m['cfg'] != 1.2
        or m['mode'] != 'BF16-stream'
        or m['adapter_delta']['mean'] <= 1e-6
        or m['timeline'][-1]['step'] != m['steps']
    ):
        raise ValueError('Täyttö ei vastaa valittua aikataulua.')
    return dict(
        **identity(),
        origin=d.name,
        steps=m['steps'],
        new_steps=m['steps'],
        input_size=artifacts.dimensions(d / 'input.png'),
        resolution=artifacts.dimensions(d / 'prior.png'),
        key=fill_key(d, cfg),
        color=sha(d / 'prior.png'),
    )


def realized(d, cfg, fit, detail):
    return dict(
        profile=cfg['quality'],
        inherited=cfg.get('rebuilt_from'),
        selected=fit.get('selected'),
        pool=fit.get('seed_views'),
        reused_fit=bool(cfg.get('width_only')),
        internal=fit.get('held_out'),
        fill=describe_fill(d, cfg),
        detail=cfg.get('skin_detail', 'classic') if detail.get('skin_detail') else 'classic',
        requested_detail=cfg.get('skin_detail', 'classic'),
        budget=sum(n for i, n in fit.get('seed_views', []) if isinstance(n, int)),
        conservative=cfg.get('conservative_ears', False),
        batch_reductions=cfg.get('batch_reductions', []),
        tone=bool(detail.get('tone_match')),
        lids=bool(fit.get('eyelid_fit')),
        ears=bool(fit.get('ear_outline')),
        experts=bool(fit.get('experts')),
        overlap=detail.get('overlap'),
        fallback=bool((d / 'upscale-error.txt').is_file()),
        coverage=detail.get('coverage'),
        shares=detail.get('sample_share'),
        weights=detail.get('view_weights'),
        fill_fraction=detail.get('fill_fraction'),
        per_view=detail.get('view_coverage'),
        seams=detail.get('png_seams'),
    )
