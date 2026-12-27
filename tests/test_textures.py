"""UV landmarks are defined in the native TOPOS atlas, with PNG origin at the top left."""

import io
import json
from pathlib import Path
import struct
import numpy as np
from PIL import Image, ImageDraw
import pytest
from studio import jobs, skin, textures, geometry, export


def pattern(folder, obj):
    img = Image.new('RGB', (1024, 1024), (152, 152, 152))
    draw = ImageDraw.Draw(img)
    for i in range(0, 1024, 32):
        draw.line((i, 0, i, 1024), (72, 72, 72), 2)
        draw.line((0, i, 1024, i), (72, 72, 72), 2)
    draw.ellipse((358, 430, 409, 481), 'red')
    draw.rectangle((623, 434, 666, 468), 'blue')
    draw.polygon([(512, 193), (472, 279), (552, 279)], 'lime')
    draw.ellipse((495, 474, 529, 508), 'yellow')
    draw.rectangle((490, 676, 534, 699), 'cyan')
    img.save(folder / 'raw.png')
    skin.make_glb(obj, folder / 'raw.png', folder, geometry.sha(obj))


def glb(path):
    stream = io.BytesIO(path.read_bytes())
    magic, version, length, n, kind = struct.unpack('<4sIII4s', stream.read(20))
    assert magic == b'glTF' and version == 2 and length == path.stat().st_size and kind == b'JSON'
    doc = json.loads(stream.read(n))
    count, chunk = struct.unpack('<I4s', stream.read(8))
    assert count == doc['buffers'][0]['byteLength'] and chunk == b'BIN\0'
    buf = stream.read()
    assert len(buf) == count

    def read(i):
        view = doc['bufferViews'][i]
        offset = view['byteOffset']
        return buf[offset : offset + view['byteLength']]

    def field(name, num):
        attr = doc['meshes'][0]['primitives'][0]['attributes'][name]
        return np.frombuffer(read(doc['accessors'][attr]['bufferView']), dtype='<f4').reshape(
            -1, num
        )

    return field('POSITION', 3), field('TEXCOORD_0', 2), read(doc['images'][0]['bufferView'])


def test_asymmetric(tmp_path):
    obj = geometry.DATA / 'template.obj'
    pattern(tmp_path, obj)
    pos, uv, png = glb(tmp_path / 'preview.glb')
    idx, st, tri, edges = skin.layout()
    v, orig, _, *_ = geometry.template()
    np.testing.assert_allclose(pos, (v[idx] - [0, 171.2, -0.69]) / 100, atol=1e-7)
    np.testing.assert_allclose(uv[:, 0], orig[:, 0], atol=1e-7)
    np.testing.assert_allclose(uv[:, 1], 1 - orig[:, 1], atol=1e-7)
    assert png == (tmp_path / 'raw.png').read_bytes()
    markers = np.stack(
        [
            pos[np.linalg.norm(uv * 1024 - xy, axis=1).argmin()]
            for xy in [(382, 455), (645, 451), (512, 240), (512, 491), (512, 687)]
        ]
    )
    assert markers[0, 0] < -0.02 and markers[1, 0] > 0.02
    assert markers[2, 1] > markers[3, 1] > markers[4, 1]
    assert markers[3, 2] > 0.09
    assert edges.max() < len(pos)
    result = skin.finish(tmp_path)
    assert (
        result['seam_edges'] == 358
        and result['seam_linear_mae_base'] <= result['seam_linear_mae_raw']
    )
    assert png == (tmp_path / 'raw.png').read_bytes()


def test_reject_texture(tmp_path):
    Image.new('RGB', (2048, 1024)).save(tmp_path / 'raw.png')
    with pytest.raises(ValueError):
        skin.finish(tmp_path)
    obj = geometry.DATA / 'template.obj'
    with pytest.raises(ValueError):
        skin.make_glb(obj, tmp_path / 'raw.png', tmp_path, '0' * 64)


def test_recovery(tmp_path, monkeypatch):
    monkeypatch.setattr(jobs, 'STATE', tmp_path)
    jobs.init()
    with jobs.db() as c:
        for i, s in enumerate(['stopping', 'running', 'done', 'failed']):
            c.execute('INSERT INTO textures(id,status) VALUES(?,?)', (str(i), s))
    jobs.init()
    assert [textures.row(str(i))['status'] for i in range(4)] == [
        'cancelled',
        'queued',
        'done',
        'failed',
    ]
    assert textures.row('1')['resumed'] == 1
    with pytest.raises(ValueError):
        textures.bind('0', 2, '2', 'base')


def test_report(tmp_path, monkeypatch):
    monkeypatch.setattr(jobs, 'STATE', tmp_path)
    jobs.init()
    with jobs.db() as c:
        c.execute("INSERT INTO exports VALUES('a','j',0,'h',NULL)")
        c.execute("INSERT INTO skin_exports VALUES('a','t','base','tsha')")
    r = dict(
        export_id='a',
        geometry_sha256='h',
        imported=True,
        rig=True,
        animation=False,
        skin=True,
        tests={},
        assets=dict(character='/Game/c', rigged='/Game/r', skin='/Game/t'),
    )
    with pytest.raises(ValueError):
        export.accept_report(r)
    r['texture_sha256'] = 'tsha'
    with pytest.raises(ValueError):
        export.accept_report(r)
    r['tests'] = dict.fromkeys(('color', 'lod', 'neck', 'reopen'), 'PASS')
    assert export.accept_report(r)['id'] == 'j'


if __name__ == '__main__':
    dest = Path('reports/texture/diagnostic')
    dest.mkdir(exist_ok=True)
    pattern(dest, next(Path('.candidate/state/jobs').glob('e6*/2/head.obj')))


def test_lan_scope():
    from studio.app import allowed_lan

    assert allowed_lan('192.168.0.2')
    assert allowed_lan('192.168.0.254')
    assert not any(
        allowed_lan(ip)
        for ip in [
            '192.168.0.0',
            '192.168.0.255',
            '192.168.1.1',
            '10.0.0.1',
            '::1',
            '127.0.0.1',
            'bad',
        ]
    )


def test_seam_preserves_lips(tmp_path):
    img = Image.new('RGB', (1024, 1024), (182, 137, 123))
    draw = ImageDraw.Draw(img)
    draw.rectangle((0, 0, 110, 142), (128, 128, 128))
    draw.rectangle((914, 0, 1023, 142), (128, 128, 128))
    draw.rectangle((410, 540, 613, 648), (140, 45, 65))
    img.save(tmp_path / 'raw.png')
    summary = skin.finish(tmp_path, 'face')
    assert summary['seam_linear_mae_base'] < summary['seam_linear_mae_raw']
    a = np.asarray(Image.open(tmp_path / 'face.png'))
    np.testing.assert_array_equal(a[567:635, 430:590], np.asarray(img)[567:635, 430:590])
    assert summary['face_sha256'] == geometry.sha(tmp_path / 'face.png')
