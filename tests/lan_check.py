"""Non-destructive checks of our two listeners and the allowed origin."""

from pathlib import Path
import httpx

port = Path('state/port').read_text().strip()
ip = Path('state/lan').read_text()
assert ip.startswith('192.168.0.')
for host in ('127.0.0.1', 'localhost', ip):
    url = f'http://{host}:{port}'
    c = httpx.Client(base_url=url, trust_env=False)
    assert c.get('/').status_code == 200
    assert c.get('/api/state').status_code == 200
    assert c.get('/', headers={'Host': 'unexpected.test'}).status_code == 403
    assert c.post('/api/jobs', json={}).status_code == 403
    assert (
        c.post(
            '/api/jobs', json={}, headers={'origin': 'https://example.com', 'x-studio': '1'}
        ).status_code
        == 403
    )
    assert c.post('/api/jobs', json={}, headers={'origin': url, 'x-studio': '1'}).status_code == 422
    if host == ip:
        assert c.get('/', headers={'Host': '127.0.0.1:' + port}).status_code == 403
    print('PASS', url)
