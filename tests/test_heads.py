import io

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from studio import jobs, pictures
from studio.app import app
from tools.heads.solve import calibrate, project, save_cameras
from tools.phase3 import fit, live


@pytest.fixture
def site(tmp_path, monkeypatch):
    monkeypatch.setattr(jobs, 'STATE', tmp_path)
    monkeypatch.delenv('STUDIO_PORT', raising=False)
    monkeypatch.delenv('STUDIO_LAN', raising=False)
    jobs.init()
    url = 'http://127.0.0.1:7876'
    client = TestClient(app, base_url=url, headers={'origin': url, 'x-studio': '1'})
    blob = io.BytesIO()
    Image.new('RGB', (800, 480)).save(blob, 'PNG')
    meta = pictures.upload(blob.getvalue(), tmp_path / 'images')
    return client, meta['id']


def test_local_queue(site):
    client, iid = site
    p = dict(image=iid)
    assert client.post('/api/heads', json={'photos': [p] * 16}).status_code == 422
    for args in [
        dict(photos=[p, p]),
        dict(photos=[p], mode='scan'),
        dict(photos=[p], texture='raw'),
        dict(photos=[p], focal_length=2001),
        dict(photos=[p], focal_length=[25, 30]),
        dict(photos=[dict(image=iid, crop=dict(x=-60, y=0, size=400))]),
    ]:
        assert client.post('/api/heads', json=args).status_code == 400
    assert client.post('/api/heads', json={'photos': [{'image': '../bad'}]}).status_code == 422
    panels = [dict(image=iid, crop=dict(x=i * 10, y=0, size=240)) for i in range(15)]
    r = client.post(
        '/api/heads',
        json=dict(photos=panels, mode='scan', focal_length='auto_common', texture='raw'),
    )
    assert r.status_code == 202
    jid = r.json()['id']
    assert len(client.get('/api/heads/' + jid).json()['capture']['photos']) == 15
    assert client.get('/api/heads/' + jid + '/model').status_code == 400
    assert client.get('/api/heads/' + jid + '/model?format=other').status_code == 422
    jobs.cancel(jid)
    assert jobs.row(jid)['status'] == 'cancelled'


def test_camera_projection(tmp_path):
    p = live.anchors(fit.geo.template()[0] - fit.OFFSET)
    for yaw in [-44.0, 22.0]:
        c = np.array([yaw, 3.0, 1.0, 14.0, 195.0, 183.0, 1250.0, 194.0, 199.0])
        rec = dict(center=c[7:].tolist(), crop={'size': 384}, size=[700, 560])
        expected = project(p, c)
        save_cameras(tmp_path, [rec], [c], ['manual'])
        info = jobs.load_json(tmp_path / 'cameras.json')['items'][0]
        pose = np.array(info['camera_to_world'])
        q = (p * 0.01 - pose[:3, 3]) @ pose[:3, :3]
        uv = q[:, :2] * [1250, -1250] / -q[:, 2:] + c[7:]
        np.testing.assert_allclose(uv, expected)
        est = calibrate(p, 0, (uv, np.ones(len(p))), rec, info['focal_length_mm'])
        np.testing.assert_allclose(est[6], c[6])


def test_ears_require_visible_components(tmp_path):
    from tools.heads.ears import adjust, components

    m = np.zeros((512, 512), 'uint8')
    m[:90, 12:70] = 8
    m[40:42, 170:172] = 7
    m[140:240, 40:95] = 17
    assert list(components(m)) == []
    Image.fromarray(m).save(tmp_path / 'mask0.png')
    v = fit.geo.template()[0] - fit.OFFSET
    camera = np.array([88.0, 0, 0, 12, 192, 192, 1500, 192, 192])
    same, stats = adjust(tmp_path, v, [camera], project)
    assert not stats['views']
    np.testing.assert_array_equal(v, same)


@pytest.mark.parametrize('sign', [-1, 1])
def test_ear_profile_keeps_face_and_topology(tmp_path, sign):
    from tools.heads.ears import adjust, bounds, RIM
    from tools.heads.solve import safe

    v, _, idx = fit.geo.template()[:3]
    v = v - fit.OFFSET
    camera = np.array([-87.0 * sign, 0, 0, 12, 192, 192, 1500, 192, 192])
    rim = v[RIM[sign]].copy()
    rim[:, 2] += 0.81
    x, y, a, b = np.rint(bounds(project(rim, camera)) * (512 / 384)).astype(int)
    mask = np.zeros((512, 512), 'uint8')
    mask[y:b, x:a] = 7
    Image.fromarray(mask).save(tmp_path / 'mask0.png')
    updated, stats = adjust(tmp_path, v, [camera], project)
    assert stats['profiles'] == [0] and stats['target_px'] < stats['before_px']
    assert np.mean((updated - v)[RIM[sign], 2]) > 0.38
    np.testing.assert_array_equal(live.anchors(v), live.anchors(updated))
    tri = idx[:, [0, 1, 2, 0, 2, 3], 0].reshape(-1, 3)
    checked, ratio = safe(v, updated, tri)
    assert ratio > 0.36
    np.testing.assert_allclose(checked, updated)


def test_rebuild_keeps_previous_job(site):
    client, iid = site
    original = client.post('/api/heads', json=dict(photos=[dict(image=iid)])).json()['id']
    url = '/api/heads/' + original + '/rebuild'
    assert client.post(url, json={}).status_code == 400
    d = jobs.STATE / 'jobs' / original
    prior = d / 'prior.png'
    Image.new('RGB', (16, 16), (135, 85, 54)).save(prior)
    with jobs.db() as c:
        c.execute("UPDATE jobs SET status='done' WHERE id=?", (original,))
    response = client.post(url, json={})
    assert response.status_code == 202
    new = jobs.STATE / 'jobs' / response.json()['id']
    assert d != new and (new / 'request.json').read_bytes() == (d / 'request.json').read_bytes()
    assert (new / 'prior.png').read_bytes() == prior.read_bytes()
    assert not (new / 'prior.png').samefile(prior)
    a = jobs.load_json(d / 'capture.json')
    b = jobs.load_json(new / 'capture.json')
    assert a['texture_id'] != b['texture_id']
    assert 'rebuilt_from' not in a and b['rebuilt_from'] == original
    assert b['prior_sha'] == jobs.sha(prior)


def test_front_ear_estimate_has_no_depth(tmp_path):
    from tools.heads.ears import adjust, bounds, RIM

    v = fit.geo.template()[0] - fit.OFFSET
    camera = np.array([0.0, 0.0, 0.0, 12.0, 192.0, 192.0, 1500.0, 192.0, 192.0])
    x, y, a, b = np.rint(bounds(project(v[RIM[-1]], camera)) * 512 / 384).astype(int)
    mask = np.zeros((512, 512), 'uint8')
    mask[y + 5 : b, x + 4 : a + 4] = 8
    Image.fromarray(mask).save(tmp_path / 'mask0.png')
    result, stats = adjust(tmp_path, v, [camera], project)
    assert stats['views'] == [0] and stats['profiles'] == []
    np.testing.assert_array_equal(result[:, 2], v[:, 2])
    np.testing.assert_array_equal(result[v[:, 0] > 0, 0], v[v[:, 0] > 0, 0])


@pytest.mark.parametrize('yaw', [-83.0, 83.0])
@pytest.mark.parametrize('up', [-1.0, 1.0])
def test_submental_profile(tmp_path, yaw, up):
    from tools.heads.jaw import fit_jaw, surface, basis
    from tools.heads.solve import safe

    v, _, idx = fit.geo.template()[:3]
    v = v - fit.OFFSET
    tri = idx[:, [0, 1, 2, 0, 2, 3], 0].reshape(-1, 3)
    cam = np.array([yaw, 0.0, 0.0, 12.5, 192.0, 200.0, 1730.0, 192.0, 192.0])
    # Make a profile with a known local lift or drop and identical chin tip and seam.
    target = v.copy()
    target[:, 1] += up * basis(v) @ np.array([0.04, 0.18, 0.26, 0.18, 0.06, 0, 0, 0])
    _, y, valid = surface(target, tri, cam, project)
    inside = np.arange(768)[:, None] <= y
    Image.fromarray(inside.astype('uint8')).save(tmp_path / 'mask0.png')
    Image.fromarray(
        np.repeat(np.where(inside, 120, 204)[:, :, None], 3, axis=2).astype('uint8')
    ).save(tmp_path / 'image0.png')

    def solve(c):
        return fit_jaw(tmp_path, v, tri, [c], [0], project, lambda q: safe(v, q, tri)[0])

    q, info = solve(cam)
    assert info['views'] == [0] and info['after'][0] < info['before'][0] * 0.5
    assert 0 < info['max_shift_mm'] <= 10.2
    protected = (v[:, 2] >= 7.65) | (v[:, 1] <= -10) | (v[:, 1] >= -1.4)
    np.testing.assert_array_equal(q[protected], v[protected])
    np.testing.assert_array_equal(q[:, [0, 2]], v[:, [0, 2]])
    # No profile, covered neckline or no contrast must not create guessed anatomy.
    front = cam.copy()
    front[0] = 0
    np.testing.assert_array_equal(solve(front)[0], v)
    Image.fromarray(np.where(inside, 1, 17).astype('uint8')).save(tmp_path / 'mask0.png')
    np.testing.assert_array_equal(solve(cam)[0], v)
    Image.fromarray(inside.astype('uint8')).save(tmp_path / 'mask0.png')
    Image.new('RGB', (768, 768), (128, 128, 128)).save(tmp_path / 'image0.png')
    np.testing.assert_array_equal(solve(cam)[0], v)


@pytest.mark.parametrize('oblique', [-30, 30])
def test_three_angles(oblique):
    from studio.search import directions

    result = directions([0, oblique, -3 * oblique])
    assert result['complete'] and result['order'] == [0, 1, 2]
    assert directions([0, oblique, 3 * oblique])['missing'] == ['kuva vastakkaiselta puolelta']
    assert not directions([0, 2, 4])['complete']
    assert not directions([0, oblique])['complete']
    assert directions([0, 25, -30, 81])['order'] == [0, 2, 3]


@pytest.mark.parametrize('quality,budget', [('quick', 2), ('high', 8), ('ultra', 64), ('max', 128)])
def test_quality_limits(site, quality, budget):
    from studio.search import plan

    client, iid = site
    front = np.zeros((68, 3))
    front[16, 0], front[30, 0], front[45, 0] = 100, 50, 45
    view = {'fan': front.tolist()}
    assert plan(quality, [view]) == [(0, budget)]
    if quality in ('max', 'ultra'):
        for count in (2, 3, 15):
            assert sum(n for _, n in plan(quality, [view] * count)) == 2 * budget
    r = client.post('/api/heads', json=dict(photos=[dict(image=iid)], quality=quality))
    assert r.status_code == 202
    jid = r.json()['id']
    with jobs.db() as c:
        c.execute("UPDATE jobs SET status='done' WHERE id=?", (jid,))
    a = jobs.STATE / 'jobs' / jid / 'request.json'
    original = a.read_bytes()
    path = f'/api/heads/{jid}/rebuild'
    assert client.post(path + '?quality=bad', json={}).status_code == 422
    new = client.post(path + '?quality=ultra', json={})
    assert new.status_code == 202
    assert a.read_bytes() == original
    assert (
        jobs.load_json(jobs.STATE / 'jobs' / new.json()['id'] / 'capture.json')['quality']
        == 'ultra'
    )
    assert (
        client.post('/api/heads/angles', json=dict(photos=[dict(image=iid)] * 2)).status_code == 400
    )


def test_compact_pool_view_order():
    from studio.search import plan

    def photo(t):
        f = np.zeros((68, 3))
        f[16, 0], f[30, 0], f[45, 0] = 100, 50 + t, 45
        return dict(fan=f.tolist())

    views = [photo(d) for d in [0, 2, 35, -70]]
    assert plan('max', views) == [(0, 128), (2, 64), (3, 64)]


def test_width_edit_reuses_cameras_and_search(site):
    client, iid = site
    request = dict(photos=[dict(image=iid)])
    for value in [-11, 7, 0.25]:
        assert client.post('/api/heads', json={**request, 'temple_width': value}).status_code == 422
    original = client.post('/api/heads', json=request).json()['id']
    folder = jobs.STATE / 'jobs' / original
    np.savez(folder / 'solution.npz', cams=np.eye(3))
    current = original
    for value in (-8, 0, 0):
        with jobs.db() as c:
            c.execute("UPDATE jobs SET status='done' WHERE id=?", (current,))
        url = '/api/heads/' + current + '/rebuild?temple_width='
        assert client.post(url + '7', json={}).status_code == 422
        new = client.post(url + str(value), json={}).json()['id']
        d = jobs.STATE / 'jobs' / new
        cfg = jobs.load_json(d / 'capture.json')
        assert cfg['rebuilt_from'] == current and cfg['temple_width'] == value
        if current != original:
            assert cfg['pool_source'] == original
        if cfg.get('width_only'):
            assert (d / 'solution.npz').read_bytes() == (folder / 'solution.npz').read_bytes()
        current = new
    assert 'width_only' not in cfg


def test_detail_controls(site):
    client, iid = site
    req = dict(photos=[dict(image=iid)], quality='max')
    for args in (
        dict(crown_mm=-1),
        dict(crown_mm=11),
        dict(skin_detail='bad'),
        dict(refine_ears=1),
        dict(refine_lids='yes'),
        dict(match_tone=0),
    ):
        assert client.post('/api/heads', json={**req, **args}).status_code == 422
    assert client.post('/api/heads', json={**req, 'skin_detail': 'guide'}).status_code == 400
    jid = client.post('/api/heads', json=req).json()['id']
    d = jobs.STATE / 'jobs' / jid
    np.savez(d / 'solution.npz', cams=np.eye(3))
    with jobs.db() as c:
        c.execute("UPDATE jobs SET status='done' WHERE id=?", (jid,))
    url = f'/api/heads/{jid}/rebuild?quality=max&skin_detail=photo&crown_mm=5&refine_ears=true'
    job = client.post(url, json={}).json()['id']
    cfg = jobs.load_json(jobs.STATE / 'jobs' / job / 'capture.json')
    assert cfg['width_only'] and cfg['refine_ears'] and cfg['crown_mm'] == 5
    assert cfg['skin_detail'] == 'photo' and 'guide_sha' not in cfg


def test_lid_setting_on_new_and_rebuilt_jobs(site):
    client, iid = site
    jid = client.post('/api/heads', json=dict(photos=[dict(image=iid)])).json()['id']
    d = jobs.STATE / 'jobs' / jid
    assert jobs.load_json(d / 'capture.json')['refine_lids'] is True
    with jobs.db() as c:
        c.execute("UPDATE jobs SET status='done' WHERE id=?", (jid,))
    refresh = f'/api/heads/{jid}/rebuild?refresh_lids=true'
    assert client.post(refresh, json={}).status_code == 400
    np.savez(d / 'solution.npz', cams=np.ones((1, 9)))
    (d / 'experts').mkdir()
    np.savez(d / 'experts/eyes.npz', iris=np.zeros((1, 2, 2)))
    url = f'/api/heads/{jid}/rebuild?refine_lids=false'
    job = client.post(url, json={}).json()['id']
    out = jobs.STATE / 'jobs' / job
    cfg = jobs.load_json(out / 'capture.json')
    assert cfg['width_only'] and not cfg['refine_lids']
    assert (out / 'experts/eyes.npz').read_bytes() == (d / 'experts/eyes.npz').read_bytes()
    assert jobs.load_json(d / 'request.json')['refine_lids'] is True
    copied = client.post(refresh, json={}).json()['id']
    updated = jobs.load_json(jobs.STATE / 'jobs' / copied / 'capture.json')
    assert updated['refine_lids'] and updated['width_only'] and updated['rebuilt_from'] == jid
    assert client.post(refresh + '&quality=max', json={}).status_code == 400


def test_continuous_camera_choices():
    from studio.search import directions

    assert directions([17, -23, 0])['complete']
    assert directions([72, 19, -28, 3])['primary'] == 3
    assert directions([72, 19, -28, 3], primary=0)['primary'] == 0
    vertical = directions([1, 1, 1], [-17, 0, 9])
    assert vertical['primary'] == 1 and vertical['spread'] == 26
    burst = directions([1, 1, 1, 1, 47])['weights']
    assert 0 < min(burst) and sum(burst[:4]) < 1.15 * burst[-1]
    assert directions([9, 10], quality=[0.4, 0.95])['primary'] == 1


def test_tone_switch_and_legacy_copy(site):
    client, iid = site
    req = dict(photos=[dict(image=iid)])
    jid = client.post('/api/heads', json=req).json()['id']
    d = jobs.STATE / 'jobs' / jid
    cfg = jobs.load_json(d / 'capture.json')
    assert all(cfg[x] for x in ('refine_ears', 'refine_lids', 'match_tone'))
    with jobs.db() as c:
        c.execute("UPDATE jobs SET status='done' WHERE id=?", (jid,))
    np.savez(d / 'solution.npz', cams=np.ones((1, 9)))
    url = f'/api/heads/{jid}/rebuild'
    new = client.post(url + '?match_tone=false', json={}).json()['id']
    update = jobs.load_json(jobs.STATE / 'jobs' / new / 'capture.json')
    assert update['width_only'] and not update['match_tone']
    assert cfg == jobs.load_json(d / 'capture.json')
    import json

    (d / 'request.json').write_text(json.dumps(req))
    new = client.post(url, json={}).json()['id']
    legacy = jobs.load_json(jobs.STATE / 'jobs' / new / 'capture.json')
    assert not any(legacy[x] for x in ('refine_ears', 'refine_lids', 'match_tone'))


def test_face_anything_default_and_explicit_rebuild(site):
    client, iid = site
    req = dict(photos=[dict(image=iid)], quality='max')
    assert client.post('/api/heads', json=dict(req, engine='invalid')).status_code == 422
    jid = client.post('/api/heads', json=req).json()['id']

    def config(j):
        return jobs.load_json(jobs.STATE / 'jobs' / j / 'capture.json')

    assert config(jid)['engine'] == 'faceanything'
    with jobs.db() as c:
        c.execute("UPDATE jobs SET status='done' WHERE id=?", (jid,))
    np.savez(jobs.STATE / 'jobs' / jid / 'solution.npz', cams=np.eye(3))
    path = f'/api/heads/{jid}/rebuild'
    assert client.post(path + '?engine=other', json={}).status_code == 422
    new = client.post(path + '?engine=topos&temple_width=1', json={}).json()['id']
    assert config(new)['engine'] == 'topos'
    assert not config(new).get('width_only')
    assert config(jid)['engine'] == 'faceanything'
