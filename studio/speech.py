"""Transient audio jobs. Only mono 16 kHz PCM crosses the browser boundary."""

import fcntl
import json
import logging
import os
import subprocess
import time
from pathlib import Path

from fastapi import HTTPException

from . import jobs
from .geometry import ROOT

WEIGHTS = Path('/mnt/data/ai-models/audio/metahuman-studio')
PYTHON = ROOT / '.a2f-venv/bin/python'
MAX_BYTES = 36 * 16000 * 2
LOG = logging.getLogger(__name__)


def generate(pcm, profile, mood):
    if not 8000 <= len(pcm) <= MAX_BYTES or len(pcm) % 2:
        raise ValueError('Valitse 0,25–36 sekuntia pitkä äänite.')
    if not (
        PYTHON.exists() and (WEIGHTS / 'Audio2Face-3D-v3.0/network.onnx').is_file()
    ):
        raise HTTPException(503, 'Audio2Face ei ole asennettu.')
    if mood == 'auto' and not (WEIGHTS / 'Audio2Emotion-v2.2/network.onnx').is_file():
        raise HTTPException(503, 'Audio2Emotion puuttuu. Valitse neutraali ilme.')
    libs = sorted((ROOT / '.venv/lib').glob('python*/site-packages/nvidia/*/lib'))
    env = dict(os.environ, LD_LIBRARY_PATH=os.pathsep.join(map(str, libs)))
    start = time.monotonic()
    with Path(os.getenv('STUDIO_GPU_LOCK', jobs.STATE / 'gpu.lock')).open('a') as gate:
        try:
            fcntl.flock(gate, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise HTTPException(
                409, 'Studio käsittelee toista työtä. Yritä hetken päästä uudelleen.'
            ) from None
        for device in ('CUDA', 'CPU'):
            try:
                worker = subprocess.run(
                    [str(PYTHON), '-B', '-m', 'tools.a2f.infer', profile, mood, device],
                    cwd=ROOT,
                    check=False,
                    env=env,
                    input=pcm,
                    capture_output=True,
                    timeout=155,
                )
            except subprocess.TimeoutExpired:
                raise HTTPException(504, 'Audio2Face ylitti aikarajan.') from None
            if worker.returncode == 3:
                raise ValueError(
                    'Äänite on liian hiljainen. Valitse puhetta sisältävä äänite.'
                )
            if worker.returncode == 0:
                value = json.loads(worker.stdout)
                value['elapsed'] = round(time.monotonic() - start, 3)
                return value
            LOG.error(
                'Audio2Face %s exit %s %s',
                device,
                worker.returncode,
                worker.stderr[-700:].decode('utf-8', 'replace'),
            )
    raise HTTPException(503, 'Audio2Facen suoritus epäonnistui.')
