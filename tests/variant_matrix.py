"""Run only against the isolated Studio trial. Restore every binding after the test."""

import json
import io
import os
import zipfile
import urllib.request
from pathlib import Path
from studio import artifacts, jobs, textures

url = 'http://127.0.0.1:7876'


def post(path, payload):
    req = urllib.request.Request(
        url + '/api/jobs/' + path,
        data=json.dumps(payload).encode(),
        headers={'Origin': url, 'x-studio': '1', 'Content-Type': 'application/json'},
    )
    with urllib.request.urlopen(req, timeout=300) as res:
        return res.read()


def matrix(ids, destination):
    assert (jobs.STATE / '.trial').read_text().strip() == str(Path.cwd())
    rows = []
    for jid in ids:
        mesh = jobs.row(jid)['selected']
        records, bindings = textures.history(jid)
        old = bindings[mesh]
        try:
            for t in records:
                if t['status'] != 'done':
                    continue
                for key in ('raw', 'base', 'face'):
                    spec = dict(mesh=mesh, texture=t['id'], variant=key)
                    post(jid + '/binding', spec)
                    data = post(jid + '/export', spec)
                    doc = artifacts.check_package(io.BytesIO(data))
                    tex = doc['texture']
                    assert tex['variant'] == key and tex['id'] == t['id']
                    assert tex['resolution'] == t['sizes'][key] and tex['sha256'] == jobs.sha(
                        textures.folder(t['id']) / (key + '.png')
                    )
                    with zipfile.ZipFile(io.BytesIO(data)) as z:
                        checks = json.loads(z.read('roundtrip.json'))
                        assert all(checks[k]['passed'] for k in ('fit.fbx', 'head.fbx'))
                    rows.append(
                        dict(
                            job=jid,
                            mesh=mesh,
                            texture=t['id'],
                            variant=key,
                            size=tex['resolution'],
                            id=doc['export_id'],
                            sha=artifacts.digest(data),
                            skin=tex['sha256'],
                            glb=tex['preview'],
                            fbx=True,
                        )
                    )
                    destination.write_text(json.dumps(rows, indent=2))
                    print(len(rows), jid, key, tex['resolution'], flush=True)
        finally:
            post(jid + '/binding', {k: old[k] for k in ('mesh', 'texture', 'variant')})


if __name__ == '__main__':
    matrix(os.sys.argv[2:], Path(os.sys.argv[1]))
