"""Isolated offline FA inference. One anchor and at most two other views per forward pass."""

from pathlib import Path
import sys, json, hashlib, os
import numpy as np

root = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(root / '.fa-eval' / part) for part in ('src', 'deps')]
os.environ['XDG_CACHE_HOME'] = str(Path(os.environ['TORCH_HOME']).parent / 'faceanything')
Path(os.environ['XDG_CACHE_HOME'], 'torch', 'kernels').mkdir(parents=True, exist_ok=True)
import torch
from faceanything.predict import run_inference

# Raw in-memory outputs only. Do not initialize optional GUI and video exporters.
import types

exporter = types.ModuleType('depth_anything_3.utils.export')
exporter.export = None
sys.modules[exporter.__name__] = exporter
from depth_anything_3.api import DepthAnything3
from depth_anything_3.model import dpt


d = Path(sys.argv[1])
count = len(json.loads((d / 'capture.json').read_text())['photos'])


def progress(stage):
    (d / 'stage.tmp').write_text(
        json.dumps(
            dict(
                stage='Face Anything · ' + stage,
                reserved=torch.cuda.max_memory_reserved() // 1048576,
            )
        )
    )
    (d / 'stage.tmp').replace(d / 'progress.json')


progress('Tarkistetaan mallipainot')
checkpoint = root / 'models/faceanything/checkpoint.pt'
with checkpoint.open('rb') as f:
    digest = hashlib.file_digest(f, 'sha256').hexdigest()
if digest != 'b563aec09dc8401d8270ed41c89e69e4c765f3806255607cae420af6d80efb1a':
    raise ValueError('Face Anything -painojen tarkistus epäonnistui.')
progress('Ladataan malli näytönohjaimelle')
with torch.device('cpu'):
    model = DepthAnything3(model_name='da3-giant')
    model.model.deformation_head = dpt.DPT(
        3072, output_dim=4, head_name='deformation', use_sky_head=False, activation='linear'
    )
ck = torch.load(checkpoint, map_location='cpu', weights_only=True, mmap=True)
state = ck.get('model', ck)
print('keys', len(state), list(state)[:3], flush=True)
print(model.load_state_dict(state, strict=True, assign=True))
model = model.eval().to('cuda')
del state, ck

# Stabilize the ray solver's RANSAC samples across identical jobs.
torch.manual_seed(0)
depth = []
confidence = []
intrinsics = []
for start in range(1, max(count, 2), 2):
    ix = [0] + list(range(start, min(count, start + 2)))
    progress(f'Arvioidaan syvyys kuvista {ix[-1] + 1}/{count}')
    paths = [str(d / f'image{i}.png') for i in ix]
    pred = run_inference(model, paths, process_res=504, monocular=False)
    if (
        pred.conf is None
        or pred.depth.shape != (len(ix), 504, 504)
        or not np.isfinite(pred.conf).all()
    ):
        raise ValueError('Face Anything ei palauttanut luotettavaa syvyyskarttaa.')
    for j in range(int(start > 1), len(ix)):
        depth.append(np.where(pred.valid[j], pred.depth[j], 0))
        confidence.append(pred.conf[j])
        intrinsics.append(pred.intrinsics[j])
with (d / 'depth.tmp').open('wb') as f:
    np.savez(f, depth=depth, conf=confidence, intrinsics=intrinsics, sha=digest)
progress('Syvyyskartat valmiit')
(d / 'depth.tmp').replace(d / 'face-depth.npz')
