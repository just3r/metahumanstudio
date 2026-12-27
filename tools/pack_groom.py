"""Package the Blender-verified supplemental groom, separately from the face ZIP."""

import struct

import json
import hashlib
from pathlib import Path
import zipfile
import sys
import shutil

folder = Path(sys.argv[1])
dest = Path(sys.argv[2])
manifest = json.loads((folder / 'manifest.json').read_text())


rig = (folder / 'expressions.glb').read_bytes()
meta = json.loads(rig[20 : 20 + struct.unpack_from('<I', rig, 12)[0]])['extras']
assert meta['geometry_sha256'] == manifest['geometry_sha256'] and meta['local_preview']
manifest.update(skin_sha256=meta['texture_sha256'])
(folder / 'manifest.json').write_text(json.dumps(manifest, indent=2))
assert hashlib.sha256((dest / '2/head.obj').read_bytes()).hexdigest() == manifest['geometry_sha256']
files = {'HIUKSET.md': Path('unreal/HIUKSET.md'), 'manifest.json': folder / 'manifest.json'}
for name, key in [('Studio.abc', 'alembic_sha256'), ('locks.png', 'atlas_sha256')]:
    p = folder / name
    assert hashlib.sha256(p.read_bytes()).hexdigest() == manifest[key]
    files[name] = p
target = dest / 'hair'
target.mkdir(exist_ok=True, mode=0o700)
with zipfile.ZipFile(target / 'groom.tmp', 'w', zipfile.ZIP_DEFLATED) as z:
    for name, p in files.items():
        b = p.read_bytes()
        assert all(x not in b for x in [b'/home/', b'/opt/', b'/mnt/data/'])
        z.writestr(name, b)
with zipfile.ZipFile(target / 'groom.tmp') as z:
    assert z.testzip() is None
    assert set(z.namelist()) == set(files)
(target / 'groom.tmp').replace(target / 'groom.zip')
for angle in (0, 32, 90, -45, 180):
    name = f'portrait-{angle}.png'
    shutil.copyfile(folder / name, target / name)
for name in ['locks.png', 'expressions.glb', 'manifest.json']:
    shutil.copyfile(folder / name, target / name)
print('PASS', manifest['strands'], hashlib.sha256((target / 'groom.zip').read_bytes()).hexdigest())
