"""One isolated TOPOS run. The original code controls prompts, latents, CFG and sampling."""

import gc
import os

os.environ['PYTORCH_ALLOC_CONF'] = 'expandable_segments:True'
import importlib.util
import json
import resource
import sys
import time
from pathlib import Path
from types import SimpleNamespace

start = time.monotonic()
root = Path(__file__).resolve().parents[1]
folder = Path(sys.argv[1])
seed, steps = map(int, sys.argv[2:4])
# Reproducible ablation only. The application always uses BF16.
quantized = sys.argv[4:] == ['--benchmark-nf4']
models = root / 'models/texture'
base = models / 'Qwen-Image-Edit-2511'
spec = importlib.util.spec_from_file_location('upstream', root / 'vendor/TOPOS/TOPOS-Texture.py')
up = importlib.util.module_from_spec(spec)
spec.loader.exec_module(up)
import numpy as np
import psutil
import torch
from PIL import Image
from transformers import Qwen2_5_VLForConditionalGeneration, Qwen2VLProcessor
from diffusers import (
    AutoencoderKLQwenImage,
    FlowMatchEulerDiscreteScheduler,
    QwenImageTransformer2DModel,
)

device = torch.device('cuda:0')
dtype = torch.bfloat16
metrics = dict(
    seed=seed,
    steps=steps,
    cfg=1.2,
    timeline=[],
    mode='NF4-BF16' if quantized else 'BF16-stream',
    min_free_ram_mib=2**20,
)


def progress(stage, step=0):
    torch.cuda.synchronize()
    metrics['min_free_ram_mib'] = min(
        metrics['min_free_ram_mib'], psutil.virtual_memory().available // 2**20
    )
    data = dict(
        stage=stage,
        step=step,
        seconds=round(time.monotonic() - start, 3),
        reserved=torch.cuda.max_memory_reserved() // 2**20,
        allocated=torch.cuda.max_memory_allocated() // 2**20,
        active=torch.cuda.memory_allocated() // 2**20,
        current=torch.cuda.memory_reserved() // 2**20,
        free=torch.cuda.mem_get_info()[0] // 2**20,
        rss=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024),
    )
    metrics['timeline'].append(data)
    print(data, flush=True)
    (folder / 'progress.tmp').write_text(json.dumps(data))
    (folder / 'progress.tmp').replace(folder / 'progress.json')


def release():
    torch.cuda.synchronize()
    gc.collect()
    torch.cuda.empty_cache()


class Denoiser:
    def __init__(self, pipe):
        self.pipe = pipe
        self.model = None
        self.stream = None
        self.calls = 0
        self.config = SimpleNamespace(**json.loads((base / 'transformer/config.json').read_text()))

    @torch.inference_mode(False)
    def load(self):
        self.pipe.vae = None
        release()
        options = {}
        if quantized:
            from diffusers import BitsAndBytesConfig

            options['quantization_config'] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type='nf4',
                bnb_4bit_compute_dtype=dtype,
            )
            options['device_map'] = {'': 0}
        progress('Transformer · ' + metrics['mode'])
        model = QwenImageTransformer2DModel.from_pretrained(
            base / 'transformer',
            torch_dtype=dtype,
            low_cpu_mem_usage=True,
            local_files_only=True,
            **options,
        )
        progress('TOPOS · LoRA')
        assert model.config.num_layers == 60
        self.model = up.PeftModel.from_pretrained(
            model,
            str(models / 'TOPOS-Texture'),
            is_trainable=False,
            autocast_adapter_dtype=False,
            local_files_only=True,
        ).eval()
        params = [p for name, p in self.model.named_parameters() if 'lora_' in name]
        assert len(params) == 60 * 12 * 2
        for p in params:
            p.data = p.data.to(dtype)
        if quantized:
            assert model.is_loaded_in_4bit and all(p.device == device for p in params)
        else:
            from .block_stream import BlockStream

            progress('Kerrossiirto · BF16')
            self.stream = BlockStream(model, device)
            metrics['gpu_blocks'] = self.stream.resident
        metrics['adapter_parameters'] = sum(p.numel() for p in params)
        progress('Sovittimen tarkistus')

    def cache_context(self, name):
        if self.model is None:
            self.load()
        return self.model.cache_context(name)

    def __call__(self, **kwargs):
        result = self.model(**kwargs)
        if self.calls == 0:
            with self.model.disable_adapter():
                off = self.model(**kwargs)[0]
            delta = (result[0].float() - off.float()).abs()
            metrics['adapter_delta'] = dict(mean=delta.mean().item(), maximum=delta.max().item())
            print(metrics['adapter_delta'], flush=True)
            if not torch.isfinite(delta).all() or delta.mean() < 1e-6:
                raise RuntimeError('TOPOS-sovitin ei vaikuta ennusteeseen')
            progress('Diffuusio')
        self.calls += 1
        if not self.calls % 2:
            progress('Diffuusio', self.calls // 2)
        return result


class Staged:
    _execution_device = device

    def __init__(self):
        progress('Kuva- ja tekstiehdollistus')
        if (
            torch.cuda.mem_get_info()[0] < 18 * 2**30
            or psutil.virtual_memory().available < 12 * 2**30
        ):
            raise RuntimeError(
                'Tarvitaan 18 GiB vapaata GPU-muistia ja 12 GiB vapaata keskusmuistia.'
            )
        self.pipe = up.QwenImageEditPlusPipeline(
            scheduler=FlowMatchEulerDiscreteScheduler.from_pretrained(
                base / 'scheduler', local_files_only=True
            ),
            processor=Qwen2VLProcessor.from_pretrained(base / 'processor', local_files_only=True),
            tokenizer=None,
            transformer=None,
            vae=None,
            text_encoder=Qwen2_5_VLForConditionalGeneration.from_pretrained(
                base / 'text_encoder',
                dtype=dtype,
                device_map={'': 0},
                low_cpu_mem_usage=True,
                local_files_only=True,
            ).eval(),
        )
        self.transformer = Denoiser(self.pipe)
        progress('Positiivinen ja negatiivinen ehto')

    def __getattr__(self, key):
        return getattr(self.pipe, key)

    @property
    def vae(self):
        if self.pipe.vae is None:
            decoding = self.transformer.model is not None
            self.pipe.text_encoder = None
            if self.transformer.stream:
                self.transformer.stream.close()
                self.transformer.stream = None
            self.transformer.model = None
            release()
            progress('VAE · purku' if decoding else 'VAE · koodaus', steps if decoding else 0)
            with torch.inference_mode(False):
                self.pipe.vae = (
                    AutoencoderKLQwenImage.from_pretrained(
                        base / 'vae', torch_dtype=torch.float32, local_files_only=True
                    )
                    .to(device)
                    .eval()
                )
        return self.pipe.vae


inputs = up.default_inputs(str(folder / 'input.png'))
inputs.update(generator=torch.Generator(device=device).manual_seed(seed), num_inference_steps=steps)
pipeline = Staged()
prediction = up.run_edit_plus(pipeline, inputs)[0]
if (
    prediction.shape != (1024, 1024, 3)
    or not np.isfinite(prediction).all()
    or not (0 <= prediction.min() < prediction.max() <= 1)
):
    raise ValueError('Virheellinen RGB-ennuste')
metrics['range'] = [float(prediction.min()), float(prediction.max())]
Image.fromarray((prediction * 255).astype(np.uint8)).save(folder / 'raw.png')
del pipeline
release()
progress('Värikartan tarkistus', steps)
(folder / 'metrics.json').write_text(json.dumps(metrics, indent=2))
