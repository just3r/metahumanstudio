"""Measure the actual Studio worker over HTTP, using the synthetic test asset."""

import json
import os
import subprocess
import threading
import time
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
import pynvml as nv

url = os.getenv('STUDIO_URL', 'http://127.0.0.1:7876')
job = Path('reports/phase4/final/final-id').read_text().strip()
headers = {'Content-Type': 'application/octet-stream', 'Origin': url, 'X-Studio': '1'}
pcm = subprocess.check_output(
    [
        'ffmpeg',
        '-v',
        'error',
        '-i',
        'tools/a2f/bridge.wav',
        '-ar',
        '16000',
        '-ac',
        '1',
        '-f',
        's16le',
        'pipe:1',
    ]
)
nv.nvmlInit()
handle = nv.nvmlDeviceGetHandleByIndex(0)
measurements = []


def usage():
    return round(nv.nvmlDeviceGetMemoryInfo(handle).used / 2**20, 1)


def run(data, profile='Claire', mood='auto'):
    stop = threading.Event()
    usage_mib = [usage()]

    def sample():
        while not stop.wait(0.03):
            usage_mib.append(usage())

    observer = threading.Thread(target=sample)
    observer.start()
    t = time.monotonic()
    try:
        req = Request(
            f'{url}/api/heads/{job}/speech?profile={profile}&mood={mood}', data, headers
        )
        with urlopen(req, timeout=180) as res:
            doc = json.load(res)
    finally:
        stop.set()
        observer.join()
    frames = doc.pop('frames')
    assert doc['device'] == 'CUDA' and len(frames) == int(
        np.ceil(len(data) * 60 / 32000)
    )
    doc.update(
        baselineMiB=usage_mib[0],
        gpuPeakMiB=max(usage_mib),
        gpuAfterMiB=usage(),
        wallSeconds=round(time.monotonic() - t, 3),
        samples=len(usage_mib),
        frameCount=len(frames),
    )
    print(doc, flush=True)
    measurements.append(doc)
    return np.array([f.get('jawOpen', 0) for f in frames])


original = run(pcm)
delayed = run(bytes(16000) + pcm)
corr = [
    float(np.corrcoef(original, delayed[k : k + len(original)])[0, 1])
    for k in range(31)
]
best = int(np.argmax(corr))
print('delay test', best, corr[best], corr[0], flush=True)
assert best == 30 and corr[best] > 0.85
for profile, mood in [
    ('James', 'auto'),
    ('Mark', 'auto'),
    ('Claire', 'neutral'),
    ('Claire', 'warm'),
]:
    run(pcm, profile, mood)
run((pcm * 6)[: 36 * 32000])
nv.nvmlShutdown()
Path('reports/a2f/memory.json').write_text(
    json.dumps(
        {
            'gpu': measurements,
            'delayFrames': best,
            'correlation': corr[best],
            'unshifted': corr[0],
        },
        indent=2,
    )
)
