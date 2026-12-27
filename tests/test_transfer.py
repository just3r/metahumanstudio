"""Small offline regressions. None of these synthetic reports represents an Editor run."""

import io
import json
import struct
import zipfile
import numpy as np
from PIL import Image
import pytest
from studio import jobs, export, artifacts, provenance, skin, search
from unreal import measure_fit, verify_transfer


def png(value, size=6):
    buffer = io.BytesIO()
    Image.new('RGB', (size, size), (value, 0, 0)).save(buffer, 'PNG')
    return buffer.getvalue()


def glb(main, source=1):
    other = png(0, 4)
    content = other + main
    doc = dict(
        meshes=[dict(primitives=[dict(material=0, attributes=dict(TEXCOORD_0=1))])],
        materials=[dict(name='Skin', pbrMetallicRoughness=dict(baseColorTexture=dict(index=0)))],
        textures=[dict(source=source)],
        images=[dict(mimeType='image/png', bufferView=i) for i in range(2)],
        bufferViews=[
            dict(buffer=0, byteLength=len(other)),
            dict(buffer=0, byteOffset=len(other), byteLength=len(main)),
        ],
    )
    data = json.dumps(doc).encode()
    data += b' ' * (-len(data) % 4)
    content += b'\0' * (-len(content) % 4)
    return (
        struct.pack('<4sIII4s', b'glTF', 2, 28 + len(data) + len(content), len(data), b'JSON')
        + data
        + struct.pack('<I4s', len(content), b'BIN\0')
        + content
    )


@pytest.mark.parametrize('bad', ['ok', 'binding', 'truncated', 'size', 'negative', 'digest'])
def test_final_archive(tmp_path, bad):
    image = png(128)
    model = glb(image, {'binding': 0, 'negative': -1}.get(bad, 1))
    if bad == 'truncated':
        model = model[:-1]
    files = {'skin.png': image, 'preview.glb': model, 'head.obj': b'OBJ'}
    hashes = {k: artifacts.digest(v) for k, v in files.items()}
    if bad == 'digest':
        hashes['preview.glb'] = '4' * 64
    info = artifacts.image_record(image)
    manifest = dict(
        sha256=hashes,
        geometry_sha256=hashes['head.obj'],
        texture=dict(
            resolution=[8192, 8192] if bad == 'size' else [6, 6],
            sha256=info['sha256'],
            preview=dict(downscaled=False, color=info),
        ),
    )
    path = tmp_path / 'data.zip'
    with zipfile.ZipFile(path, 'w') as archive:
        for name, value in files.items():
            archive.writestr(name, value)
        archive.writestr('manifest.json', json.dumps(manifest))
    if bad == 'ok':
        assert artifacts.check_package(path) == manifest
    else:
        with pytest.raises(ValueError):
            artifacts.check_package(path)
    if bad == 'size':
        assert artifacts.legacy_notice(path, 1, 1) == dict(mismatch=True, resolution=[6, 6])


def test_pair_space():
    image = np.zeros((3, 6, 3), np.uint8)
    image[:, 1] = 255
    image[:, 3:] = 128
    valid = np.ones((3, 6), bool)

    def score():
        return skin.paired_errors(image, np.array([[0.5, 0.5]]), np.array([[3.0, 0.0]]), valid)

    s = score()
    assert s['pairs'] == 1 and s['srgb']['mae'] == pytest.approx(0.5 / 255)
    assert s['linear']['p95'] == pytest.approx(0.5 - ((128 / 255 + 0.055) / 1.055) ** 2.4)
    valid[0, 0] = False
    assert score()['pairs'] == 0 and score()['srgb']['p95'] is None
    valid[0, 0] = True
    valid[1, 4] = False
    assert score()['pairs'] == 0


def test_cache_inputs(tmp_path, monkeypatch):
    cfg = dict(fill_steps=50)
    source = tmp_path / 'input.png'
    source.write_bytes(png(0))
    key = provenance.fill_key(tmp_path, cfg)
    seeds = provenance.pool_key(tmp_path)
    assert key != provenance.fill_key(tmp_path, dict(fill_steps=32))
    assert key == provenance.fill_key(tmp_path, dict(fill_steps=50, color_4k=True))
    source.write_bytes(png(1))
    assert key != provenance.fill_key(tmp_path, cfg) and seeds != provenance.pool_key(tmp_path)
    source.write_bytes(png(0))
    identity = provenance.identity()
    monkeypatch.setattr(provenance, 'identity', lambda: dict(identity, adapter='different'))
    assert key != provenance.fill_key(tmp_path, cfg)
    assert search.candidate_profile(dict(quality='ultra', compact_search=True)) == 'high'
    assert search.directions([0, 31, 34])['repeated'] == [[2, 1]]


def test_uv_split():
    points = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], float)
    uv = points[:, :2]
    base = (points, uv, [[(i, i) for i in range(4)]])
    faces = [[(0, 0), (1, 1), (2, 2)], [(4, 0), (2, 2), (3, 3)]]
    split = np.vstack([points, points[0]])
    assert np.array_equal(points, measure_fit.correspond(base, (split, uv, faces)))
    for v, st, f in [
        (split, uv, faces[:1]),
        (split, np.zeros_like(uv), faces),
        (split, uv, faces * 2),
    ]:
        with pytest.raises(ValueError):
            measure_fit.correspond(base, (v, st, f))
    split[4, 0] = 0.1
    with pytest.raises(ValueError):
        measure_fit.correspond(base, (split, uv, faces))


def test_external_report(tmp_path, monkeypatch):
    monkeypatch.setattr(jobs, 'STATE', tmp_path / 'data')
    monkeypatch.setattr(export, 'ROOT', tmp_path)
    jobs.init()
    (tmp_path / 'unreal').mkdir()
    path = tmp_path / 'unreal/reference.json'
    m = dict(
        export_id='f' * 32,
        geometry_sha256='1' * 64,
        sha256={'fit.fbx': '5' * 64},
        texture={'sha256': '2' * 64},
    )
    path.write_text(json.dumps(m))
    attrs = dict(
        report_version=3,
        engine='mock',
        manifest_sha256=artifacts.digest(path.read_bytes()),
        export_id=m['export_id'],
        geometry_sha256=m['geometry_sha256'],
        texture_sha256='2' * 64,
        imported=False,
        rig=False,
        animation=False,
        skin=False,
        assets={},
        manual={},
        evidence={},
        content=m['sha256'],
        machine=dict(engine='mock', features={}, plugins={}, core_data={}),
    )
    for invalid in [
        dict(export_id='e' * 32),
        dict(geometry_sha256='0' * 64),
        dict(content={}),
        dict(manifest_sha256='9' * 64),
        dict(manual={'blink': 'PASS'}),
        dict(imported=True),
        dict(geometry_sha256='9' * 64),
        dict(animation=True),
        dict(texture_sha256=None),
        dict(rig=True),
        dict(skin=True),
    ]:
        with pytest.raises(ValueError):
            export.accept_report(attrs | invalid)
        assert not export.reference_transfer()['report']
    assert export.accept_report(attrs)['transfer'] == m['export_id']
    assert export.reference_transfer()['report'] == attrs
    for field in verify_transfer.FLAGS:
        assert field not in attrs['machine']


def test_mirrored_photo(tmp_path, monkeypatch):
    from studio import heads, pictures

    monkeypatch.setattr(jobs, 'STATE', tmp_path)
    jobs.init()
    image = Image.new('RGB', (140, 200), 'white')
    image.putpixel((10, 20), (200, 20, 0))
    photos = []
    for source in (image, image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)):
        stream = io.BytesIO()
        source.save(stream, 'PNG')
        meta = pictures.upload(stream.getvalue(), jobs.STATE / 'images')
        photos.append(dict(image=meta['id']))
    cfg = heads.Capture(photos=photos)
    with pytest.raises(ValueError, match='peilikuva'):
        heads.validated(cfg)
    assert heads.validated(cfg, existing=True)


def test_complete_simulated_report():
    """Exercise all positive branches before removing one item at a time."""
    import copy

    manifest = dict(
        export_id='f' * 32,
        geometry_sha256='1' * 64,
        texture={'sha256': '2' * 64},
        sha256={'fit.fbx': '3' * 64, 'skin.png': '2' * 64},
    )
    digest = artifacts.digest(json.dumps(manifest).encode())
    names = 'preset source isolated character rigged actor blueprint sequence skin'.split()
    assets = {k: '/Game/Test/' + k for k in names}
    machine = dict(
        engine='simulation',
        plugins={},
        features={},
        core_data={'value': 'unknown'},
        rig_asset=assets['rigged'],
        fit={},
        sequence=dict(
            path=assets['sequence'],
            keyed=['jaw'],
            missing=[],
            fps=30,
            frames=900,
            actor=assets['actor'],
            blueprint=assets['blueprint'],
        ),
        material=dict(
            channel='color',
            texture=assets['skin'],
            srgb=True,
            verified=True,
            slots={'0': 'BaseColor'},
        ),
    )
    for k in verify_transfer.FLAGS:
        machine[k] = {'value': True, 'reason': 'simulated'}
    for t, name in [('A', 'isolated'), ('B', 'character')]:
        machine['fit'][t] = dict(
            source=assets['source'],
            asset=assets[name],
            preset=assets['preset'],
            ok=True,
            reopened=True,
            code='SUCCESS',
            units='cm',
            route='fit.fbx / SkeletalMesh',
            sha256=manifest['sha256']['fit.fbx'],
            options=dict(
                use_eye_meshes=False,
                use_teeth_mesh=False,
                match_vertices_by_u_vs=True,
                isolate_head_from_body=t == 'A',
            ),
        )
    manual = dict.fromkeys(
        verify_transfer.RIG + verify_transfer.MAPS + verify_transfer.MOTION, 'PASS'
    )
    evidence = {k: {'file': f'evidence/{k}.mp4', 'bytes': 1, 'sha256': 'a' * 64} for k in manual}
    report = dict(
        report_version=3,
        engine='simulation',
        manifest_sha256=digest,
        export_id=manifest['export_id'],
        geometry_sha256=manifest['geometry_sha256'],
        texture_sha256=manifest['texture']['sha256'],
        content=manifest['sha256'],
        assets=assets,
        manual=manual,
        evidence=evidence,
        machine=machine,
        imported=True,
        rig=True,
        animation=True,
        skin=True,
    )
    export.validate_evidence(report, manifest, digest)
    broken = [
        ('manual.movement', 'unknown'),
        ('machine.sequence.frames', 899),
        ('machine.sequence.missing', ['brow']),
        ('machine.has_face_dna_blendshapes.value', False),
        ('machine.material.srgb', False),
        ('machine.fit.A.options.isolate_head_from_body', False),
        ('evidence.blink.bytes', 0),
        ('evidence.lod.file', 'evidence/smile.mp4'),
        ('assets.character', assets['isolated']),
        ('machine.fit.B.reopened', False),
        ('machine.fit.B.options.match_vertices_by_u_vs', False),
        ('machine.fit.A.sha256', 'a' * 64),
    ]
    for key, value in broken:
        candidate = copy.deepcopy(report)
        obj = candidate
        *keys, last = key.split('.')
        for k in keys:
            obj = obj[k]
        obj[last] = value
        with pytest.raises(ValueError):
            export.validate_evidence(candidate, manifest, digest)


def test_pinned_job_keeps_fill_receipt(tmp_path):
    source = {
        'id': 'f',
        'job': 'a',
        'fill': dict(
            origin='earlier',
            seed=2,
            steps=50,
            model='Qwen',
            adapter='checksum',
            input_size=[263, 263],
        ),
    }
    path = tmp_path / 'skin.png'
    path.write_bytes(png(200))
    actual = provenance.pinned_fill('a', {'texture': 'f', 'variant': 'face'}, source, path)
    assert actual['pinned'] and actual['origin'] == 'earlier' and actual['new_steps'] == 0
    assert (
        actual['steps'] == 50 and actual['resolution'] == [6, 6] and actual['adapter'] == 'checksum'
    )
