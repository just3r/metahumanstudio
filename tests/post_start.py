"""Read-only proof of the deployed app, persisted selection and package. Reject invalid writes."""

import hashlib
import json
from pathlib import Path
import httpx

report = Path('reports')
j = json.loads((report / 'selected.json').read_text())
v = j['versions'][j['selected']]
origin = 'http://127.0.0.1:' + Path('state/port').read_text().strip()
c = httpx.Client(base_url=origin)
assert c.get('/').status_code == 200
assert c.post('/api/images', content=b'test').status_code == 403
assert c.get('/', headers={'Host': 'unauthorized'}).status_code == 403
state = c.get('/api/state').json()
assert all(state['models'].values())
found = next(item for item in state['jobs'] if item['id'] == j['id'])
assert found['selected'] == j['selected']
url = origin + '/api/exports/' + v['export']
response = c.get(url)
assert response.status_code == 200
assert response.content == (report / 'MetaHuman.zip').read_bytes()
invalid = dict(
    export_id=v['export'],
    geometry_sha256='0' * 64,
    engine='test',
    imported=False,
    rig=False,
    animation=False,
    assets={},
    notes=[],
    tests={},
)
assert (
    c.post('/api/report', json=invalid, headers={'origin': origin, 'x-studio': '1'}).status_code
    == 400
)
assert c.get('/api/exports/' + '0' * 32).status_code == 404
print(
    'PASS',
    origin,
    found['id'],
    found['selected'],
    url,
    hashlib.sha256(response.content).hexdigest(),
)
