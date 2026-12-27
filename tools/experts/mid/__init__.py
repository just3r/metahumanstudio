"""Shared file checks and immutable model locations for the mid-face worker."""

import hashlib
from pathlib import Path

DIRECTORY = Path('/mnt/data/ai-models/images/metahuman-studio/multifit/mid')
MODELS = {
    'base_delight_network.pth': '68becd19611a9d989df1199f6c02ad3914aae718f16f4e6df2140548ea9a8437',
    'unet_enhancer.pth': '199770ed7c1335bdf00c02640d5ff0857d19c5ea719731101e51cc8a0e0ccf31',
    'landmark.onnx': '31d22a5041326c31f19b78886939a634a5aedcaa5ab8b9b951a1167595d147db',
    'segformer_b2.onnx': '4df095146219eea64b344ac0fe1820dcaf8cc80a544d2b0e74ba09d3bd31af44',
}


def checked(name):
    path = DIRECTORY / name
    with path.open('rb') as f:
        if hashlib.file_digest(f, 'sha256').hexdigest() != MODELS[name]:
            raise ValueError(f'Tarkistussummavirhe tiedostossa {name}')
    return path


def save_npz(path, **entries):
    import numpy as np

    # Interrupted runs cannot produce a partial cache.
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    with tmp.open('wb') as stream:
        np.savez(stream, **entries)
    tmp.replace(path)
