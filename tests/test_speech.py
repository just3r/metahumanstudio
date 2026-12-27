"""The temporary speech endpoint shares Studio's origin checks and GPU lock."""

import fcntl

import pytest
from fastapi.testclient import TestClient

from studio import jobs, pictures, speech
from studio.app import app
from studio.geometry import ROOT


@pytest.fixture
def api(tmp_path, monkeypatch):
    monkeypatch.setattr(jobs, 'STATE', tmp_path)
    monkeypatch.delenv('STUDIO_PORT', raising=False)
    monkeypatch.delenv('STUDIO_GPU_LOCK', raising=False)
    jobs.init()
    source = ROOT / 'vendor/TOPOS/examples/face.png'
    upload = pictures.upload(source.read_bytes(), tmp_path / 'images')
    jid = jobs.queue(upload['id'], {'front': upload['crop']}, 1)
    url = 'http://127.0.0.1:7865'
    client = TestClient(app, base_url=url)
    headers = {
        'origin': url,
        'x-studio': '1',
        'content-type': 'application/octet-stream',
    }

    def send(data=b'0' * 8000, query='', **extra):
        return client.post(
            f'/api/heads/{jid}/speech{query}', content=data, headers=headers | extra
        )

    return jid, send


def test_speech_policy(api):
    jid, send = api
    assert send(origin='http://localhost:7865').status_code == 403
    assert send(**{'x-studio': '0'}).status_code == 403
    assert send(**{'content-type': 'application/json'}).status_code == 415
    assert send(query='?profile=other').status_code == 422
    assert send(query='?mood=other').status_code == 422
    assert send(b'0' * (speech.MAX_BYTES + 2)).status_code == 413
    assert send(b'0' * speech.MAX_BYTES).status_code == 409
    assert jobs.row(jid)['status'] == 'queued'


def test_speech_validation_and_lock(api):
    jid, send = api
    with jobs.db() as db:
        db.execute("UPDATE jobs SET status='done' WHERE id=?", (jid,))
    assert send().status_code == 409
    folder = jobs.STATE / 'jobs' / jid
    folder.mkdir(exist_ok=True, parents=True)
    (folder / 'parts.npz').touch()
    for size in (2, 7998, 8001):
        assert send(b'0' * size).status_code == 400
    if (
        speech.PYTHON.exists()
        and (speech.WEIGHTS / 'Audio2Face-3D-v3.0/network.onnx').exists()
    ):
        with (jobs.STATE / 'gpu.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            assert send(query='?mood=warm').status_code == 409
        assert send(bytes(8000), '?mood=neutral').status_code == 400
    assert jobs.row(jid)['status'] == 'done'
