"""Usage: .venv/bin/python -m tools.experts.eyes JOB OUTPUT"""

from pathlib import Path
import json
import sys
import time
import numpy as np
import torch
from .measure import measure


def run(d, out):
    start = time.monotonic()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    try:
        data = measure(d, device)
    except torch.cuda.OutOfMemoryError:
        device = 'cpu'
        data = None
    if data is None:
        torch.cuda.empty_cache()
        data = measure(d, device)
    out.mkdir(exist_ok=True, parents=True)
    file = out / 'eyes.tmp'
    with file.open('wb') as stream:
        np.savez_compressed(stream, **data)
    file.replace(out / 'eyes.npz')
    meta = dict(
        device=device,
        views=len(data['iris']),
        accepted=int((data['confidence'] > 0).sum()),
        seconds=round(time.monotonic() - start, 3),
        reserved_mib=round(torch.cuda.max_memory_reserved() / 2**20, 2),
    )
    print(json.dumps(meta))
    (out / 'eyes.json').write_text(json.dumps(meta))


if __name__ == '__main__':
    run(Path(sys.argv[1]), Path(sys.argv[2]))
