import io

import numpy as np
from PIL import Image
import pytest
from fastapi.testclient import TestClient

from studio import jobs, pictures, geometry, export
from studio.app import app

ROOT = geometry.ROOT
FACE = ROOT / 'vendor/TOPOS/examples/face.png'
TEMPLATE = geometry.DATA / 'template.obj'


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(jobs, 'STATE', tmp_path)
    monkeypatch.delenv('STUDIO_PORT', raising=False)
    jobs.init()
    return tmp_path


@pytest.mark.parametrize('fmt', ['PNG', 'JPEG', 'WEBP'])
def test_upload(isolated, fmt):
    img = Image.new('RGB', (140, 200), 'white')
    exif = img.getexif()
    exif[274] = 6
    f = io.BytesIO()
    img.save(f, format=fmt, exif=exif.tobytes())
    data = f.getvalue()
    m = pictures.upload(data, isolated / 'images')
    assert (m['w'], m['h']) == (200, 140)
    assert (isolated / 'images' / m['id'] / 'original').read_bytes() == data
    assert m['crop'] == dict(x=30, y=0, size=140)


def test_invalid_and_limits():
    for data in [b'', b'not an image', FACE.read_bytes()[:130], b'x' * (pictures.LIMIT + 1)]:
        with pytest.raises(ValueError):
            pictures.decode(data)
    f = io.BytesIO()
    Image.new('RGB', (36, 150)).save(f, format='PNG')
    with pytest.raises(ValueError):
        pictures.decode(f.getvalue())


def test_collage_and_margin(isolated):
    assert (
        pictures.suggestion(2560, 512) == pictures.suggestion(512, 2560) == dict(x=0, y=0, size=512)
    )
    im = Image.new('RGB', (100, 260), 'red')
    im.save(isolated / 'source.png')
    pictures.render_crops(isolated, {'front': dict(x=-12, y=10, size=100)}, isolated)
    assert Image.open(isolated / 'input.png').getpixel((0, 0)) == (255, 0, 0)
    for x, y, s in [(-17, 10, 100), (0, 200, 100), (0, 0, 32), (200, 0, 100)]:
        with pytest.raises(ValueError):
            pictures.render_crops(isolated, {'front': dict(x=x, y=y, size=s)}, isolated)


def test_jobs(isolated):
    m = pictures.upload(FACE.read_bytes(), isolated / 'images')
    ids = [jobs.queue(m['id'], {'front': m['crop']}, 1) for _ in range(3)]
    assert len(set(ids)) == 3
    jobs.cancel(ids[1])
    with jobs.db() as db:
        db.execute("UPDATE jobs SET status='running' WHERE id=?", (ids[0],))
        db.execute("UPDATE jobs SET status='stopping' WHERE id=?", (ids[2],))
    jobs.init()
    assert [jobs.row(i)['status'] for i in ids] == ['queued', 'cancelled', 'cancelled']
    assert jobs.row(ids[0])['resumed'] == 1
    (isolated / 'jobs' / ids[0] / 'input.png').unlink()
    assert (isolated / 'jobs' / ids[1] / 'input.png').is_file()


def test_models(isolated):
    assert all(jobs.model_status(full=True).values())
    assert not any(jobs.model_status(isolated).values())
    (isolated / 'TOPOS-DiT.model.pth').write_bytes(b'<html>failed</html>')
    assert not any(jobs.model_status(isolated).values())


def test_delete_project(isolated):
    base = 'http://127.0.0.1:7865'
    client = TestClient(app, base_url=base)
    headers = {'origin': base, 'x-studio': '1'}
    m = pictures.upload(FACE.read_bytes(), isolated / 'images')
    jid, keep = [jobs.queue(m['id'], {'front': m['crop']}, 1) for _ in range(2)]
    path = f'/api/jobs/{jid}/delete'
    assert client.post(path, json={}).status_code == 403
    assert client.post('/api/jobs/bad/delete', headers=headers, json={}).status_code == 404
    assert client.post(path, headers=headers, json={}).status_code == 409
    jobs.cancel(jid)
    tid = 'c' * 32
    tex = isolated / 'textures' / tid
    tex.mkdir()
    with jobs.db() as c:
        c.execute("INSERT INTO textures(id,job,status) VALUES(?,?,'stopping')", (tid, jid))
        c.execute("INSERT INTO bindings VALUES(?,0,?,'face')", (jid, tid))
        c.execute("INSERT INTO exports VALUES('a',?,0,'h',NULL)", (jid,))
        c.execute("INSERT INTO skin_exports VALUES('a',?,'face','s')", (tid,))
    assert client.post(path, headers=headers, json={}).status_code == 409
    assert tex.is_dir()
    with jobs.db() as c:
        c.execute("UPDATE textures SET status='done'")
    assert client.post(path, headers=headers, json={}).json() == {'ok': True}
    assert client.post(path, headers=headers, json={}).status_code == 404
    assert [j['id'] for j in client.get('/api/state').json()['jobs']] == [keep]
    assert not (isolated / 'jobs' / jid).exists() and not tex.exists()
    assert (isolated / 'jobs' / keep / 'input.png').exists()
    assert (isolated / 'images' / m['id'] / 'original').exists()
    with jobs.db() as c:
        for table in ('exports', 'skin_exports', 'textures', 'bindings'):
            assert not c.execute(f'SELECT 1 FROM {table}').fetchone()


def test_delete_rollback(isolated):
    import sqlite3
    m = pictures.upload(FACE.read_bytes(), isolated / 'images')
    jid = jobs.queue(m['id'], {'front': m['crop']}, 1)
    jobs.cancel(jid)
    with jobs.db() as c:
        c.execute("CREATE TRIGGER fail BEFORE DELETE ON jobs BEGIN SELECT RAISE(ABORT,'fail'); END")
    with pytest.raises(sqlite3.IntegrityError):
        jobs.delete(jid)
    assert jobs.row(jid)['status'] == 'cancelled'
    assert (isolated / 'jobs' / jid / 'input.png').is_file()
    assert not list(isolated.glob('.deleting-*'))


def test_delete_recovery_and_dependent_job(isolated):
    import json
    m = pictures.upload(FACE.read_bytes(), isolated / 'images')
    jid, copy = [jobs.queue(m['id'], {'front': m['crop']}, 1) for _ in range(2)]
    jobs.cancel(jid)
    original = isolated / 'jobs' / jid
    staged = isolated / ('.deleting-' + jid)
    (staged / 'jobs').mkdir(parents=True)
    original.rename(staged / 'jobs' / jid)
    jobs.init()
    assert (original / 'input.png').exists() and not staged.exists()
    sibling = isolated / 'jobs' / copy
    (sibling / 'capture.json').write_text(json.dumps({'rebuilt_from': jid}))
    with pytest.raises(jobs.JobInUse):
        jobs.delete(jid)
    jobs.cancel(copy)
    jobs.delete(jid)
    assert (sibling / 'input.png').is_file()
    staged.mkdir()
    jobs.init()
    assert not staged.exists()


def test_delete_forbidden_from_lan(isolated, monkeypatch):
    base = 'http://192.168.0.10:7865'
    monkeypatch.setenv('STUDIO_LAN', '192.168.0.10')
    monkeypatch.setenv('STUDIO_PORT', '7865')
    client = TestClient(app, base_url=base, client=('192.168.0.20', 12345))
    headers = {'origin': base, 'x-studio': '1'}
    assert client.get('/api/state').status_code == 200
    response = client.post('/api/jobs/' + 'a' * 32 + '/delete', headers=headers, json={})
    assert response.status_code == 403
    assert 'SSH' in response.json()['detail']


def test_worker_failures(isolated, monkeypatch):
    m = pictures.upload(FACE.read_bytes(), isolated / 'images')
    jid = jobs.queue(m['id'], {'front': m['crop']}, 1)
    monkeypatch.setattr(jobs, 'model_status', lambda full: jobs_missing(isolated))
    status, error = jobs.Worker().run(jobs.row(jid))
    assert status == 'failed' and 'TOPOS' in error
    assert 'muisti loppui' in jobs.error_text('torch.OutOfMemoryError: CUDA out of memory.')
    assert 'Levytila' in jobs.error_text('No space left on device')


def jobs_missing(folder):
    return {f: (folder / f).is_file() for f in jobs.WEIGHTS}


def test_reference_transform():
    ref, uv, idx, scale, translation, err = geometry.template()
    assert len(ref) == 24049 and len(idx) == 24002 and len(uv) == 24408
    assert err < 1e-5
    x = np.load(geometry.DATA / 'template_vertices.npz')['vertices']
    np.testing.assert_allclose(x * scale + translation, ref, atol=1e-5)
    assert not geometry.validate(TEMPLATE)[-1]['restored']


def test_invalid_mesh(tmp_path):
    p = tmp_path / 'invalid.obj'
    for old, new in [
        ('f 3/3', 'f 4/3'),
        ('f 3/3', 'f 3/6'),
        ('v -1.534178', 'v nan'),
        ('v -1.534178', 'v -999'),
    ]:
        p.write_text(TEMPLATE.read_text().replace(old, new, 1))
        with pytest.raises(ValueError):
            geometry.validate(p)


def test_preview_and_export(tmp_path):
    raw = ROOT / 'reports/first/results/pred_mesh/face_seed0_pred.obj'
    if not raw.exists():
        # Exercise the same normalized input format without a previous GPU job.
        raw = tmp_path / 'normalized.obj'
        vertices = np.load(geometry.DATA / 'template_vertices.npz')['vertices']
        with raw.open('w') as stream:
            np.savetxt(stream, vertices, fmt='v %.10f %.10f %.10f')
            for line in TEMPLATE.read_text().splitlines(keepends=True):
                if line.startswith(('vt ', 'f ')):
                    stream.write(line)
    r = geometry.convert(raw, tmp_path)
    assert r['restored']
    v, n, uv, idx, tri, info = geometry.validate(tmp_path / 'head.obj')
    np.testing.assert_allclose(v, geometry.validate(raw)[0], atol=1e-6)
    assert (tmp_path / 'preview.glb').read_bytes()[:4] == b'glTF'
    assert len(tri) == 48004


def test_reports(isolated):
    h = '2' * 64
    report = dict(
        export_id='1' * 32, geometry_sha256=h, imported=False, rig=False, animation=False, assets={}
    )
    with jobs.db() as db:
        db.execute(
            'INSERT INTO exports VALUES (?,?,?,?,NULL)', (report['export_id'], '3' * 32, 1, h)
        )
    assert export.accept_report(report)['seed'] == 1
    for changes in [
        dict(export_id='4' * 32),
        dict(geometry_sha256='5' * 64),
        dict(rig=True),
        dict(imported=True),
    ]:
        with pytest.raises(ValueError):
            export.accept_report(report | changes)


def test_api(isolated):
    url = 'http://127.0.0.1:7865'
    client = TestClient(app, base_url=url)
    headers = {'origin': url, 'x-studio': '1'}
    assert client.get('/api/state', headers={'host': 'other'}).status_code == 403
    assert client.post('/api/images', content=b'no').status_code == 403
    assert client.post('/api/images', content=b'no', headers=headers).status_code == 400
    assert client.get('/api/images/bad/small.png').status_code == 404
    assert client.post('/api/jobs', json={'count': 42}, headers=headers).status_code == 422
    assert client.post('/api/jobs/bad/export', json={}, headers=headers).status_code == 404
    assert client.post('/api/report', json={}, headers=headers).status_code == 422


def test_hair_downloads(isolated):
    from studio import jobs

    url = 'http://127.0.0.1:7865'
    c = TestClient(app, base_url=url)
    jid = 'd' * 32
    d = jobs.STATE / 'jobs' / jid / 'hair'
    d.mkdir(parents=True)
    prefix = '/api/jobs/' + jid + '/hair/'
    assert c.get(prefix + 'groom.zip').status_code == 404
    for name in ('locks.png', 'groom.zip'):
        sample = b'file-' + name.encode()
        (d / name).write_bytes(sample)
        assert c.get(prefix + name).content == sample
    assert c.get(prefix + 'manifest.json').status_code == 422
    assert c.get(prefix + 'original').status_code == 422
    assert c.get('/api/jobs/bad/hair/groom.zip').status_code == 404
