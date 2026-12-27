import json

import numpy as np
import pytest
from PIL import Image
from fastapi.testclient import TestClient
from studio import jobs, geometry
from studio.app import app
from tools.phase3 import fit, live
from tools.phase3.fixture import portrait_fixture


def test_offline_profiles_use_local_rows(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(fit, 'D', tmp_path)
    monkeypatch.setattr(fit, 'SIDE', [3, 5])
    with pytest.raises(FileNotFoundError, match='portrait.json'):
        portrait_fixture()
    path = tmp_path / '.fixtures/portrait.json'
    path.parent.mkdir()
    data = dict(
        panels=[[0, 0, 64, 32, 32, 40]] * 6,
        reference=[[40, 40]] * 68,
        earAnchors=np.zeros((4, 3)).tolist(),
        earMarks=np.zeros((6, 4, 2)).tolist(),
        yaw=[0] * 6,
        profiles={'3': list(range(21)), '5': list(range(20, 41))},
        refinement=[10, 30],
        comparison=[5, 35],
    )
    path.write_text(json.dumps(data))
    view = dict(fan=np.zeros((68, 3)).tolist(), mp=[])
    (tmp_path / 'detections.json').write_text(json.dumps(dict(views=[view] * 6)))
    frame = np.zeros((64, 64, 3), dtype=np.uint8)
    frame[:, :, 0] = np.tri(64, dtype=np.uint8) * 255
    for i in fit.SIDE:
        Image.fromarray(frame).save(tmp_path / f'source{i}.png')
    targets = fit.targets()
    for i in fit.SIDE:
        rows = data['profiles'][str(i)]
        np.testing.assert_array_equal(targets[i][0][-21:], np.column_stack((rows, rows)))
    data['profiles']['5'][-1] = 64
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match='profile heights'):
        fit.targets()


def test_cameras_reproject_known_geometry():
    vertices = geometry.template()[0] - fit.OFFSET
    marks = live.anchors(vertices)
    assert marks.shape == (68, 3)
    for i, yaw in enumerate(fit.YAW):
        camera = np.array([yaw, 0.0, 0.0, 12.0, 205.0, 198.0])
        xy = fit.project(marks, camera)
        fitted = fit.camera(marks, i, (xy, np.ones(len(xy))))
        assert np.mean(np.linalg.norm(fit.project(marks, fitted) - xy, axis=1)) < 0.2


def test_deformation_freezes_neck():
    v = geometry.template()[0] - fit.OFFSET
    p = live.anchors(v)
    basis, field = fit.kernel(v, p)
    assert np.isfinite(basis).all()
    assert np.max(abs(field(v[v[:, 1] < -11]))) == 0


def test_overlay_access(tmp_path, monkeypatch):
    monkeypatch.setattr(jobs, 'STATE', tmp_path)
    monkeypatch.delenv('STUDIO_PORT', raising=False)
    jobs.init()
    url = 'http://127.0.0.1:7876'
    client = TestClient(app, base_url=url)
    headers = {'origin': url, 'x-studio': '1'}
    folder = tmp_path / 'jobs' / ('a' * 32) / 'compare'
    folder.mkdir(parents=True)
    (folder / 'before-0.webp').write_bytes(b'validated')
    route = '/api/jobs/' + 'a' * 32
    assert client.get(route + '/comparison/before/0').content == b'validated'
    assert client.get(route + '/comparison/before/6').status_code == 404
    assert client.get(route + '/comparison/summary/0').status_code == 422
    assert client.post(route + '/refine', json={'seed': 2, 'extras': []}).status_code == 403
    assert (
        client.post(
            route + '/refine', json={'seed': 0, 'extras': ['bad-id']}, headers=headers
        ).status_code
        == 404
    )
    assert (
        client.post(
            route + '/refine', json={'seed': 0, 'extras': ['c' * 32] * 6}, headers=headers
        ).status_code
        == 400
    )


def test_two_profile_orientations(monkeypatch):
    monkeypatch.setattr(fit, 'YAW', fit.YAW.copy())
    monkeypatch.setattr(fit, 'FRONT', [])
    monkeypatch.setattr(fit, 'SIDE', [])
    p = live.anchors(geometry.template()[0] - fit.OFFSET)
    views = []
    for yaw in [0, -90, 90]:
        xy = fit.project(p, np.array([yaw, 0.0, 0.0, 11.0, 192.0, 192.0]))
        views.append(dict(fan=np.c_[xy, np.ones(68)], mp=[]))
    t = live.inputs(views)
    assert fit.SIDE == [1, 2]
    assert t[1][1][36] == 0 and t[2][1][45] == 0
    assert t[1][1][45] > 0 and t[2][1][36] > 0
