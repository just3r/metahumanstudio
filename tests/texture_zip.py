"""Validate the actual downloaded file and independently re-import FBXs and GLB in Blender."""

import json, sys, hashlib, subprocess, zipfile, tempfile, io
import os
from pathlib import Path
import numpy as np
from PIL import Image
from test_textures import glb
from studio import geometry, skin


def sha(b):
    return hashlib.sha256(b).hexdigest()


def check():
    state = Path(sys.argv[1] if len(sys.argv) > 1 else 'state')
    root = Path('reports/texture')
    texture_key = 'full-id'
    if '--portrait' in sys.argv[2:]:
        root = root / 'collage'
        job = (root / 'job-id').read_text().strip()
        texture_key = 'skin-id'
        with zipfile.ZipFile(root / 'Groom.zip') as groom:
            assert set(groom.namelist()) == {
                'manifest.json',
                'Studio.abc',
                'locks.png',
                'HIUKSET.md',
            }
            hair = json.loads(groom.read('manifest.json'))
            assert hair['geometry_sha256'] == geometry.sha(state / 'jobs' / job / '2/head.obj')
            assert sha(groom.read('Studio.abc')) == hair['alembic_sha256']
            assert sha(groom.read('locks.png')) == hair['atlas_sha256']
            assert hair['max_root_distance_cm'] < 0.001 and hair['strands'] == 65000
            print('PASS groom', hair['strands'])
    else:
        job = os.environ['JOB']
    path = root / 'MetaHuman-Skin.zip'
    with zipfile.ZipFile(path) as z, tempfile.TemporaryDirectory(dir=root) as tmp:
        m = json.loads(z.read('manifest.json'))
        d = state / 'jobs' / m['job']
        tex = m['texture']
        tid = tex['id']
        source = state / 'textures' / tid
        info = json.loads((source / 'result.json').read_text())
        obj = d / str(m['seed']) / 'head.obj'
        assert geometry.sha(obj) == m['geometry_sha256'] == sha(z.read('head.obj'))
        assert m['seed'] == 2 and m['job'] == job
        assert tid == (root / texture_key).read_text().strip()
        assert tex['variant'] == 'face' and tex['steps'] == 50 and tex['seed'] == 42
        assert tex['sha256'] == sha(z.read('skin.png')) == geometry.sha(source / 'face.png')
        assert (root / 'Skin.png').read_bytes() == z.read('skin.png')
        assert geometry.sha(source / 'raw.png') == info['colors']['raw_sha256']
        assert (
            geometry.sha(d / 'input.png')
            == geometry.sha(source / 'input.png')
            == info['crop_sha256']
        )
        assert geometry.sha(state / 'images' / info['image'] / 'original') == info['input_sha256']
        assert tex['uv_sha256'] == skin.topology()
        allowed = {
            'head.obj',
            'head.fbx',
            'fit.fbx',
            'preview.glb',
            'skin.png',
            'validation.json',
            'roundtrip.json',
            'view0.png',
            'view45.png',
            'view90.png',
            '01_import.py',
            '02_epic_cloud.py',
            '03_sequencer.py',
            '04_verify.py',
            '05_skin.py',
            '06_restore.py',
            'studio_ue.py',
            'OHJE.md',
            'TOPOS-LICENSE.txt',
        }
        if '07_compare.py' in z.namelist():
            allowed.add('07_compare.py')
        assert set(z.namelist()) == allowed | {'manifest.json'} and set(m['sha256']) == allowed
        assert len(z.namelist()) == len(allowed) + 1
        for name in z.namelist():
            data = z.read(name)
            assert all(
                x not in data
                for x in (
                    b'/opt/',
                    b'/mnt/data',
                    b'/home/',
                    b'original.jpg',
                    b'input.png',
                    b'source.png',
                )
            )
            if name != 'manifest.json':
                assert sha(data) == m['sha256'][name]
            assert sha(data) not in [
                info['input_sha256'],
                info['crop_sha256'],
                info['colors']['raw_sha256'],
            ]
            if name.endswith('.py'):
                compile(data, name, 'exec')
        img = Image.open(io.BytesIO(z.read('skin.png')))
        assert img.mode == 'RGB' and img.size == (1024, 1024)
        assert not img.info
        for f in ('fit.fbx', 'head.fbx'):
            result = json.loads(z.read('roundtrip.json'))[f]
            assert result['passed'] and result['max_uv_error'] < 1e-6
        z.extractall(tmp)
        unpack = Path(tmp).resolve()
        xyz, uv, png = glb(unpack / 'preview.glb')
        assert png == z.read('skin.png')
        idx, st, *_ = skin.layout()
        vertices = geometry.validate(obj)[0]
        np.testing.assert_allclose(xyz, (vertices[idx] - [0, 171.2, -0.69]) / 100, atol=1e-7)
        np.testing.assert_allclose(uv, st, atol=1e-7)
        blender = [
            'vendor/blender/blender',
            '-b',
            '--factory-startup',
            '--disable-autoexec',
            '--python-exit-code',
            '1',
        ]
        subprocess.run(
            blender + ['--python', 'tools/fbx.py', '--', str(unpack), '--verify-only'], check=True
        )
        subprocess.run(
            blender
            + [
                '--python-expr',
                """
import bpy
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath="""
                + repr(str(unpack / 'preview.glb'))
                + """)
m,=bpy.data.meshes
assert len(m.vertices)==24408 and len(m.polygons)==48004 and m.uv_layers.active
material=m.materials[0]
img,=[n.image for n in material.node_tree.nodes if n.type=='TEX_IMAGE']
assert tuple(img.size)==(1024,1024) and img.colorspace_settings.name=='sRGB'
print('Blender GLB PASS',len(m.vertices),len(m.polygons),tuple(img.size),img.colorspace_settings.name)
""",
            ],
            check=True,
        )
        print(
            'PASS OBJ UV GLB FBX PNG ZIP', m['geometry_sha256'], tex['sha256'], geometry.sha(path)
        )
        (root / 'manifest.json').write_text(json.dumps(m, indent=2))


if __name__ == '__main__':
    check()
