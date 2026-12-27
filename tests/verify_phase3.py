"""Verify the downloadable files, GLB and measured improvement, both before and after release."""

import hashlib, io, json, sqlite3, sys, struct, zipfile, subprocess
from pathlib import Path
import httpx
from PIL import Image
from studio import geometry as geo, skin

D = Path('reports/phase3')
candidate = '--candidate' in sys.argv
S = Path('.candidate/state' if candidate else 'state')
base = (
    'http://127.0.0.1:7876'
    if candidate
    else 'http://' + (S / 'lan').read_text() + ':' + (S / 'port').read_text().strip()
)
j = (D / 'job-id').read_text().strip()
tid = (D / 'skin-id').read_text().strip()
client = httpx.Client(base_url=base, trust_env=False, timeout=60)
state = client.get('/api/state').raise_for_status().json()
assert state['textureModels'] and all(state['models'].values())
job = next(x for x in state['jobs'] if x['id'] == j)
assert (
    job['hasHair']
    and job['hasGroom']
    and job['hairSeed'] == job['selected'] == 2
    and job['canRefine']
)
assert job['bindings']['2']['texture'] == tid and job['bindings']['2']['variant'] == 'face'
assert len(job['versions']) == 4 and len(job['fit']['views']) == 6
for v in job['fit']['views']:
    assert v['refined']['px'] < v['before']['px']
    if 'profile' in v['before']:
        assert v['refined']['profile'] < 1.0
sha = lambda b: hashlib.sha256(b).hexdigest()


def compare(api, path):
    p = client.get('/api/' + api).raise_for_status()
    assert sha(p.content) == geo.sha(path)


for i in range(6):
    for k in ('before', 'source', 'refined', 'refined-points', 'before-points'):
        compare(f'jobs/{j}/comparison/{k}/{i}', D / 'compare' / f'{k}-{i}.webp')
for name in [
    'expressions.glb',
    'groom.zip',
    'locks.png',
    *(f'portrait-{a}.png' for a in [0, 32, 90, -45, 180]),
]:
    compare(f'jobs/{j}/hair/{name}', D / 'Groom.zip' if name == 'groom.zip' else D / 'hair' / name)
compare('exports/' + job['versions'][2]['export'], D / 'MetaHuman-Skin.zip')
compare('textures/' + tid + '/face.png', D / 'Skin.png')
compare(f'textures/{tid}/2/face/preview.glb', D / 'skin/2/face/preview.glb')
assert geo.sha(D / 'Studio-Ilmeet.glb') == geo.sha(D / 'hair/expressions.glb')


def glb(data):
    n = struct.unpack_from('<I', data, 12)[0]
    assert data[:4] == b'glTF' and struct.unpack_from('<I', data, 8)[0] == len(data)
    return json.loads(data[20 : 20 + n])


rig = glb((D / 'Studio-Ilmeet.glb').read_bytes())
assert len(rig['skins'][0]['joints']) == 18 and len(rig['animations'][0]['channels']) == 18
assert len(rig['meshes']) == 5 and len(rig['meshes'][0]['primitives'][0]['targets']) == 2
for v in job['versions']:
    path = S / 'jobs' / j / str(v['seed']) / 'head.obj'
    assert geo.sha(path) == v['sha'] and geo.validate(path)[-1]['topology'] == 'PASS'
with zipfile.ZipFile(D / 'MetaHuman-Skin.zip') as z:
    assert z.testzip() is None
    m = json.loads(z.read('manifest.json'))
    assert m['geometry_sha256'] == job['versions'][2]['sha'] == rig['extras']['geometry_sha256']
    assert m['texture']['sha256'] == geo.sha(D / 'Skin.png') == rig['extras']['texture_sha256']
    assert (
        m['texture']['resolution'] == [4096, 4096] and m['texture']['uv_sha256'] == skin.topology()
    )
    assert m['texture']['native_resolution'] == 1024
    for filename, h in m['sha256'].items():
        assert sha(z.read(filename)) == h
    r = json.loads(z.read('roundtrip.json'))
    assert r['fit.fbx']['passed'] and r['head.fbx']['passed']
    for filename in ['skin.png', 'Detail/normal.png', 'Detail/roughness.png', 'Detail/scatter.png']:
        assert Image.open(io.BytesIO(z.read(filename))).size == (4096, 4096)
    assert len(glb(z.read('preview.glb'))['images']) == 3
    assert not any('source' in f or 'input' in f for f in z.namelist())
    assert not any(
        sha(z.read(f)) in json.loads((D / 'detections.json').read_text())['sources']
        for f in z.namelist()
    )
with zipfile.ZipFile(D / 'Groom.zip') as z:
    h = json.loads(z.read('manifest.json'))
    assert (
        z.testzip() is None
        and h['strands'] == 65000
        and h['geometry_sha256'] == m['geometry_sha256']
    )
    assert sha(z.read('Studio.abc')) == h['alembic_sha256'] and h['max_root_distance_cm'] < 0.001
assert (D / 'MetaHuman-V03.html').stat().st_size > 10000000
if not candidate:
    subprocess.run(['sha256sum', '-c', '--quiet', str(D / 'base/old.sha256')], check=True)
    db = sqlite3.connect('file:state/studio.db?mode=ro', uri=True)
    assert db.execute('pragma integrity_check').fetchone() == ('ok',)
    db.execute('attach database ? as prior', (str(D / 'base/state.db'),))
    for t in ['jobs', 'textures', 'bindings', 'exports', 'skin_exports']:
        assert db.execute(f'select * from prior.{t} except select * from main.{t}').fetchall() == []
    print(
        'PASS previous records and',
        len((D / 'base/old.sha256').read_text().splitlines()),
        'old files',
    )
print(
    'PASS',
    base,
    job['number'],
    job['versions'][2]['export'],
    '4 geometry versions, 6 views, UV, 4K, 5 portraits, FBX, GLB, Alembic',
)
