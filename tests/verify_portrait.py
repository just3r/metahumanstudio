"""Read-only, post-release validation of model, source files, state and browser artifacts."""

from pathlib import Path
import hashlib
import json
import sqlite3
import struct
import httpx
import subprocess
from studio import geometry

root = Path('reports/texture')
folder = root / 'collage'
url = 'http://' + Path('state/lan').read_text() + ':' + Path('state/port').read_text().strip()
c = httpx.Client(base_url=url, trust_env=False)
state = c.get('/api/state').json()
assert all(state['models'].values()) and state['textureModels']
subprocess.run(['sha256sum', '-c', '--quiet', str(root / 'preserved.sha256')], check=True)
old = json.loads((root / 'before.json').read_text())
for original in old['jobs']:
    record = next(j for j in state['jobs'] if j['id'] == original['id'])
    assert all(original[k] == record[k] for k in ('id', 'image', 'crops', 'count', 'status'))
    assert [v['sha'] for v in original['versions']] == [v['sha'] for v in record['versions']]
db = sqlite3.connect('file:state/studio.db?mode=ro', uri=True)
assert db.execute('pragma integrity_check').fetchone() == ('ok',)
for job, expected in db.execute('select id,selected from jobs'):
    assert next(j['selected'] for j in state['jobs'] if j['id'] == job) == expected
print(
    'PASS old jobs',
    len(old['jobs']),
    'preserved files',
    len((root / 'preserved.sha256').read_text().splitlines()),
)
j = (folder / 'job-id').read_text().strip()
tid = (folder / 'skin-id').read_text().strip()
portrait = next(job for job in state['jobs'] if job['id'] == j)
assert portrait['hasGroom'] and portrait['hasHair'] and portrait['hairSeed'] == 2
assert portrait['selected'] == 2 and portrait['bindings']['2']['texture'] == tid
assert portrait['bindings']['2']['variant'] == 'face'


def same(path, file):
    r = c.get(path)
    r.raise_for_status()
    assert file.read_bytes() == r.content
    print('PASS', file.name, hashlib.sha256(r.content).hexdigest())


same('/api/exports/' + portrait['versions'][2]['export'], folder / 'MetaHuman-Skin.zip')
same('/api/textures/' + tid + '/face.png', folder / 'Skin.png')
same('/api/jobs/' + j + '/hair/groom.zip', folder / 'Groom.zip')
same('/api/jobs/' + j + '/hair/expressions.glb', folder / 'Studio-Ilmeet.glb')
for angle in (0, 32, 90, -45, 180):
    name = f'portrait-{angle}.png'
    same('/api/jobs/' + j + '/hair/' + name, folder / 'hair' / name)
rig = (folder / 'Studio-Ilmeet.glb').read_bytes()
meta = json.loads(rig[20 : 20 + struct.unpack_from('<I', rig, 12)[0]])
assert len(meta['skins'][0]['joints']) == 18 and len(meta['animations'][0]['channels']) == 17
assert (
    meta['extras']['texture_sha256'] == portrait['performance'] == geometry.sha(folder / 'Skin.png')
)
assert meta['extras']['geometry_sha256'] == portrait['versions'][2]['sha']
assert b'/home/' not in rig and b'/opt/' not in rig
print('PASS', url, portrait['versions'][2]['export'])
