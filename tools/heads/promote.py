"""Copy only verified head jobs from the development service while both stores are stopped."""

import contextlib
import json
import re
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

from studio.geometry import sha, validate

src = Path('.candidate/state')
dest = Path('state')


def promote(ids):
    for unit in ('metahuman-studio-candidate', 'metahuman-studio.service'):
        assert subprocess.run(['systemctl', '--user', 'is-active', '--quiet', unit]).returncode in (
            3,
            4,
        )
    with (
        contextlib.closing(sqlite3.connect(f'file:{src}/studio.db?mode=ro', uri=True)) as a,
        contextlib.closing(sqlite3.connect(dest / 'studio.db')) as b,
    ):
        with b:
            b.execute('begin immediate')
            for conn in [a, b]:
                assert conn.execute('pragma integrity_check').fetchone() == ('ok',)
                for table in ('jobs', 'textures'):
                    assert not conn.execute(
                        f"select 1 from {table} where status in ('running','stopping','queued')"
                    ).fetchone()
            for jid in ids:
                assert re.fullmatch('[a-f0-9]{32}', jid)
                d = src / 'jobs' / jid
                cfg = json.loads((d / 'capture.json').read_text())
                tid = cfg['texture_id']
                assert re.fullmatch('[a-f0-9]{32}', tid)
                tex = src / 'textures' / tid
                for photo in cfg['photos']:
                    path = Path('images') / photo['image'] / 'source.png'
                    assert sha(src / path) == sha(dest / path)
                if cfg.get('parent'):
                    assert (
                        sha(dest / 'jobs' / cfg['parent'] / str(cfg['seed']) / 'head.obj')
                        == cfg['parent_sha']
                    )
                meta = json.loads((tex / 'result.json').read_text())
                obj = d / '0/head.obj'
                validate(obj)
                assert (
                    meta['geometry_sha256']
                    == sha(obj)
                    == json.loads((d / '0/done.json').read_text())['sha']
                )
                for name, h in meta['colors']['maps'].items():
                    assert h == sha(tex / (name + '.png'))
                for name in ['raw', 'base', 'face']:
                    assert sha(tex / (name + '.png')) == meta['colors'][name + '_sha256']
                selected = a.execute(
                    'select texture from bindings where job=? and mesh=0', (jid,)
                ).fetchone()[0]
                tables = [('jobs', 'id', jid), ('textures', 'id', tid), ('bindings', 'job', jid)]
                folders = [d, tex]
                if selected != tid:
                    assert re.fullmatch('[a-f0-9]{32}', selected)
                    extra = src / 'textures' / selected
                    spec = json.loads((extra / 'result.json').read_text())
                    assert spec['source_texture'] == tid and spec['source_sha256'] == sha(
                        tex / 'face.png'
                    )
                    assert spec['colors']['face_sha256'] == sha(extra / 'face.png')
                    for key, digest in spec['colors']['maps'].items():
                        assert digest == sha(extra / (key + '.png'))
                    folders.append(extra)
                    tables.append(('textures', 'id', selected))
                for table, key, identifier in tables:
                    rows = a.execute(
                        f'select * from {table} where {key}=?', (identifier,)
                    ).fetchall()
                    assert len(rows) == 1
                    b.execute(
                        'insert into ' + table + ' values(' + ','.join('?' * len(rows[0])) + ')',
                        rows[0],
                    )
                assert b.execute(
                    'select selected,status from jobs where id=?', (jid,)
                ).fetchone() == (0, 'done')
                assert b.execute(
                    'select texture,variant from bindings where job=?', (jid,)
                ).fetchone() == (selected, 'face')
                for tree in folders:
                    new = dest / tree.relative_to(src)
                    assert not new.exists() and not any(p.is_symlink() for p in tree.rglob('*'))

                    def ignore(folder, contents):
                        return [
                            x
                            for x in contents
                            if x.startswith('downloads-8k-') and x != 'downloads-8k-' + selected
                        ]

                    shutil.copytree(tree, new, ignore=ignore)
                    for p in tree.rglob('*'):
                        if any(
                            name.startswith('downloads-8k-') and name != 'downloads-8k-' + selected
                            for name in p.parts
                        ):
                            continue
                        if p.is_file():
                            assert sha(p) == sha(new / p.relative_to(tree))
                print(
                    'PASS',
                    b.execute('select rowid from jobs where id=?', (jid,)).fetchone()[0],
                    jid,
                )
            assert b.execute('pragma integrity_check').fetchone() == ('ok',)


if __name__ == '__main__':
    promote(sys.argv[1:])
