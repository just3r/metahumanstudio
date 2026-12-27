"""Validate actual generated head exports against the job's immutable source files."""

import io
import json
import os
import struct
import sys
import time
import zipfile
from pathlib import Path

import httpx
import numpy as np
from PIL import Image

from studio import geometry as geo
from tools.heads.solve import project
from tools.phase3.fit import OFFSET
from tools.phase3.live import anchors

SIZE = int(os.getenv('SIZE', 4096))


def glb(content, pbr, fmt, arkit):
    magic, v, total, n, chunk = struct.unpack_from('<4sIII4s', content)
    assert (magic, v, total, chunk) == (b'glTF', 2, len(content), b'JSON')
    model = json.loads(content[20 : 20 + n])
    base = 28 + n
    assert len(model['nodes']) == len(model['meshes']) == 1
    mesh = model['meshes'][0]
    assert len(mesh['primitives']) == (6 if pbr else 4)
    if arkit:
        names = mesh['extras']['targetNames']
        assert len(set(names)) == 51 and 'tongueOut' not in names
        for primitive in mesh['primitives']:
            assert len(primitive['targets']) == 51
            for target in primitive['targets']:
                acc = model['accessors'][target['POSITION']]
                view = model['bufferViews'][acc['bufferView']]
                delta = np.frombuffer(
                    content, '<f4', count=acc['count'] * 3, offset=base + view['byteOffset']
                )
                assert np.isfinite(delta).all() and abs(delta).max() < 0.09
                if primitive is mesh['primitives'][0]:
                    assert abs(delta).max() > 1.0e-7
    else:
        assert 'targets' not in mesh['primitives'][0]
    if fmt == 'none':
        assert not model.get('images')
    else:
        for i, img in enumerate(model['images']):
            view = model['bufferViews'][img['bufferView']]
            off = base + view['byteOffset']
            im = Image.open(io.BytesIO(content[off : off + view['byteLength']]))
            if not i:
                assert im.size == (SIZE, SIZE)
            im.verify()
    if pbr:
        assert model['materials'][-1]['alphaMode'] == 'BLEND'


def validate(url, jid, state, short=False):
    c = httpx.Client(base_url=url, timeout=140, trust_env=False)
    info = c.get('/api/heads/' + jid).raise_for_status().json()
    assert info['status'] == 'done'
    d = state / 'jobs' / jid
    tid = json.loads((d / 'capture.json').read_text())['texture_id']
    if SIZE == 8192:
        tid = next(t['id'] for t in info['textures'] if t.get('enhancedFrom') == tid)
    tex = state / 'textures' / tid
    pbr = info['capture']['texture'] == 'pbr'

    def download(fmt, tex='png', arkit=False):
        t = time.monotonic()
        r = c.get(
            '/api/heads/' + jid + '/model',
            params=dict(
                format=fmt, texture=tex, resolution=SIZE, blendshapes='arkit' if arkit else 'none'
            ),
        ).raise_for_status()
        print(jid[:6], fmt, tex, arkit, len(r.content), round(time.monotonic() - t, 3), flush=True)
        return r.content

    cams = json.loads(download('cameras'))['items']
    assert len(cams) == len(info['capture']['photos'])
    points = anchors(geo.validate(d / '0/head.obj')[0] - OFFSET)
    for a, b, rec in zip(
        cams,
        np.load(d / 'solution.npz')['cams'],
        json.loads((d / 'measured.json').read_text())['views'],
    ):
        pose = np.array(a['camera_to_world'])
        assert abs(np.linalg.det(pose) - 1) < 1.0e-7
        xyz = (points / 100 - pose[:3, 3]) @ pose[:3, :3]
        f = a['intrinsics']['fx'] * 384 / rec['crop']['size']
        uv = xyz[:, :2] * [f, -f] / -xyz[:, 2:] + rec['center']
        assert np.max(abs(uv - project(points, b))) < 0.0001
    assert download('fbx').startswith(b'Kaydara FBX Binary')
    for fmt, morph in [('jpg', True)] if short else [('png', True), ('jpg', True), ('none', False)]:
        glb(download('glb', fmt, morph), pbr, fmt, morph)
    for fmt in ['none'] if short else ['png', 'none']:
        with zipfile.ZipFile(io.BytesIO(download('obj', fmt))) as f:
            assert f.testzip() is None
            obj = f.read('neutral.obj').decode()
            assert ('\n' + obj).count('\ng ') == (6 if pbr else 4)
            assert ('\n' + obj).count('\nf ') > 24002
            assert ('neutral.mtl' in f.namelist()) == (fmt != 'none')
    if not short:
        with zipfile.ZipFile(io.BytesIO(download('metahuman'))) as f:
            assert f.testzip() is None
            assert f.read('head.fbx').startswith(b'Kaydara FBX Binary')
            assert f.read('texture/Head_Color.png') == (
                tex / 'face.png'
            ).read_bytes() or np.array_equal(
                Image.open(io.BytesIO(f.read('texture/Head_Color.png'))),
                Image.open(tex / 'face.png'),
            )
            if pbr:

                def array(k):
                    return np.array(Image.open(io.BytesIO(f.read('texture/' + k + '.png'))))

                packed = array('Head_SRMF')
                for i, key in enumerate(['specular', 'roughness', None, 'fuzz']):
                    if key:
                        assert np.array_equal(packed[:, :, i], Image.open(tex / (key + '.png')))
                    else:
                        assert packed[:, :, i].max() == 0
                assert np.array_equal(
                    array('Head_Normal')[:, :, 1],
                    255 - np.array(Image.open(tex / 'normal.png'))[:, :, 1],
                )
                if (tex / 'displacement.png').is_file():
                    height = array('Head_Displacement')
                    assert height.dtype == np.uint16 and height.shape == (SIZE, SIZE)
                    assert height.min() < 32768 < height.max()
                    assert np.array_equal(height, Image.open(tex / 'displacement.png'))
    print('PASS', jid, flush=True)


if __name__ == '__main__':
    url = os.getenv('STUDIO_URL', 'http://127.0.0.1:7876')
    state = Path(os.getenv('CHECK_STATE', '.candidate/state'))
    for i, jid in enumerate(sys.argv[1:]):
        validate(url, jid, state, i > 0)
