"""Compare the three files downloaded by tests/basic.mjs in the isolated trial."""

import json
import struct
import sys
import zipfile
from pathlib import Path

import numpy as np

from studio import artifacts, skin
from tools.phase3.fit import OFFSET


def vertices(obj):
    return np.array([line.split()[1:4] for line in obj.splitlines() if line.startswith(b'v ')], float)


def verify(folder):
    with zipfile.ZipFile(folder / 'basicObj') as plain:
        assert plain.namelist() == ['neutral.obj']
        obj = plain.read('neutral.obj')
        assert b'mtllib' not in obj
        points = vertices(obj.split(b'g EyeLeft')[0])

    with zipfile.ZipFile(folder / 'basicUE') as unreal:
        manifest = json.loads(unreal.read('manifest.json'))
        assert manifest['validated'] and manifest['seed'] == 0
        assert {'01_import.py', 'fit.fbx', 'OHJE.md'} <= set(unreal.namelist())
        assert artifacts.digest(unreal.read('head.obj')) == manifest['geometry_sha256']
        np.testing.assert_allclose(points * 100 + OFFSET, vertices(unreal.read('head.obj')), atol=1e-6)
        color = artifacts.image_record(unreal.read('skin.png'))
        assert color['sha256'] == manifest['texture']['sha256']
        assert color['resolution'] == manifest['texture']['resolution']

    glb = (folder / 'basicGlb').read_bytes()
    assert artifacts.glb_skin(glb) == color
    length = struct.unpack_from('<I', glb, 12)[0]
    doc = json.loads(glb[20 : 20 + length])
    primitive = doc['meshes'][0]['primitives'][0]
    material = doc['materials'][primitive['material']]
    assert 'normalTexture' in material
    assert 'metallicRoughnessTexture' in material['pbrMetallicRoughness']
    accessor = doc['accessors'][primitive['attributes']['POSITION']]
    view = doc['bufferViews'][accessor['bufferView']]
    start = 28 + length + view.get('byteOffset', 0) + accessor.get('byteOffset', 0)
    coords = np.frombuffer(glb, '<f4', count=accessor['count'] * 3, offset=start).reshape(-1, 3)
    point, _, _, _ = skin.layout()
    np.testing.assert_allclose(coords, points[point], atol=1e-7)
    print(f"Matched {len(points)} vertices, {color['resolution']} PNG and Unreal package")


if __name__ == '__main__':
    verify(Path(sys.argv[1]))
