"""Promote just the selected job and its one derivative, on a stopped Studio."""

from pathlib import Path
import contextlib, subprocess, sqlite3, shutil, json
from studio import geometry as geo

D = Path('reports/phase3')
src = Path('.candidate/state')
dest = Path('state')


def read(p):
    return json.loads(p.read_text())


def main():
    for unit in ('metahuman-studio-candidate', 'metahuman-studio.service'):
        assert subprocess.run(['systemctl', '--user', 'is-active', '--quiet', unit]).returncode in (
            3,
            4,
        )
    j = (D / 'job-id').read_text().strip()
    tid = (D / 'skin-id').read_text().strip()
    export = read(D / 'selection.json')['versions'][2]['export']
    assert all(len(s) == 32 and s.isalnum() for s in (j, tid, export))
    d = src / 'jobs' / j
    tex = src / 'textures' / tid
    manifest = read(d / 'hair/manifest.json')
    assert geo.sha(d / 'hair/expressions.glb') == geo.sha(D / 'Studio-Ilmeet.glb')
    assert geo.sha(d / '2/head.obj') == manifest['geometry_sha256']
    assert geo.sha(tex / 'face.png') == manifest['skin_sha256'] == geo.sha(D / 'Skin.png')
    assert geo.sha(d / '2' / (export + '.zip')) == geo.sha(D / 'MetaHuman-Skin.zip')
    if manifest.get('strands'):
        assert geo.sha(d / 'hair/groom.zip') == geo.sha(D / 'Groom.zip')
    for name, h in read(tex / 'face.json')['maps'].items():
        assert geo.sha(tex / (name + '.png')) == h
    with (
        contextlib.closing(sqlite3.connect(f'file:{src}/studio.db?mode=ro', uri=True)) as a,
        contextlib.closing(sqlite3.connect(dest / 'studio.db')) as b,
    ):
        assert b.execute('pragma integrity_check').fetchone() == ('ok',)
        for t in ['jobs', 'textures']:
            assert b.execute(
                'select count(*) from ' + t + " where status in ('queued','running','stopping')"
            ).fetchone() == (0,)
        with b:
            b.execute('begin immediate')
            for table, key, identifier in [
                ('jobs', 'id', j),
                ('textures', 'id', tid),
                ('bindings', 'job', j),
                ('exports', 'id', export),
                ('skin_exports', 'id', export),
            ]:
                rows = a.execute(f'select * from {table} where {key}=?', (identifier,)).fetchall()
                assert len(rows) == 1
                row = rows[0]
                b.execute('insert into ' + table + ' values(' + ','.join('?' * len(row)) + ')', row)
            assert b.execute('select selected,status from jobs where id=?', (j,)).fetchone() == (
                2,
                'done',
            )
            assert b.execute(
                'select texture,variant from bindings where job=? and mesh=2', (j,)
            ).fetchone() == (tid, 'face')
            assert b.execute('pragma integrity_check').fetchone() == ('ok',)
            for tree in [d, tex]:
                new = dest / tree.relative_to(src)
                assert not new.exists() and not any(p.is_symlink() for p in tree.rglob('*'))
                shutil.copytree(tree, new)
                for p in tree.rglob('*'):
                    if p.is_file():
                        assert geo.sha(p) == geo.sha(new / p.relative_to(tree))
        print('PASS job', b.execute('select rowid from jobs where id=?', (j,)).fetchone()[0], j)


if __name__ == '__main__':
    main()
