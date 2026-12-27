"""Integration with the running user service. Run only on a test instance."""

import json
from pathlib import Path
import subprocess
import time
import httpx
from PIL import Image

url = 'http://127.0.0.1:' + Path('state/port').read_text().strip()
c = httpx.Client(base_url=url, headers={'origin': url, 'x-studio': '1'}, timeout=30)


def post(path, **kwargs):
    r = c.post('/api/' + path, **kwargs)
    r.raise_for_status()
    return r.json()


def get(jid):
    return next(x for x in c.get('/api/state').json()['jobs'] if x['id'] == jid)


def wait_for(jid, states):
    for i in range(240):
        r = get(jid)
        if r['status'] in states:
            return r
        if r['status'] == 'failed':
            raise RuntimeError(r)
        time.sleep(0.5)
    raise TimeoutError()


if __name__ == '__main__':
    assert httpx.post(url + '/api/images', content=b'test').status_code == 403
    assert c.post('/api/images', content=b'test').status_code == 400
    face = Path('vendor/TOPOS/examples/face.png')
    im = Image.open(face)
    collage = Image.new('RGB', (5 * im.width, im.height))
    for i in range(5):
        collage.paste(im, (im.width * i, 0))
    collage.save('reports/collage.png')
    m = post('images', content=Path('reports/collage.png').read_bytes())
    assert m['crop'] == dict(x=0, y=0, size=512)
    data = dict(
        image=m['id'], crops={'front': m['crop'], 'side': dict(x=2048, y=0, size=512)}, count=1
    )
    first = post('jobs', json=data)['id']
    second = post('jobs', json=data)['id']
    post('jobs/' + second + '/cancel')
    assert get(second)['status'] == 'cancelled'
    wait_for(first, ['running'])
    time.sleep(4)
    post('jobs/' + first + '/cancel')
    wait_for(first, ['cancelled'])
    jid = post('jobs/' + first + '/retry')['id']
    wait_for(jid, ['running'])
    time.sleep(4)
    subprocess.run(['./studio.sh', 'restart'], check=True)
    job = wait_for(jid, ['done'])
    assert job['resumed'] == 1
    assert Image.open('state/jobs/' + jid + '/input.png').tobytes() == im.tobytes()
    print('PASS', job)
    Path('reports/live.json').write_text(json.dumps(job, indent=2))
