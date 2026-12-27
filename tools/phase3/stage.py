"""Assemble a new self-contained portrait in private staging. Never overwrite an existing job."""

import os
import subprocess, sys, time, json, uuid, sqlite3, shutil
from pathlib import Path
from studio import skin, geometry
from tools.phase3.fit import D, OLD
from tools.phase3.fixture import portrait_fixture

SOURCE_TEXTURE = Path('state/textures') / os.environ['PHASE3_STRIP_TEXTURE']


def read(p):
    return json.loads(p.read_text())


def write(p, x):
    p.write_text(json.dumps(x, indent=2))


def stage():
    root = Path('.candidate/state')
    j = uuid.uuid4().hex
    tid = uuid.uuid4().hex
    job = root / 'jobs' / j
    tex = root / 'textures' / tid
    orig = Path('state/jobs') / OLD[1]
    job.mkdir()
    raw = job / 'topos/results/pred_mesh'
    raw.mkdir(parents=True)
    scores = read(D / 'scores.json')
    metrics = [read(D / (k + '.metrics.json')) for k in ('detect', 'fit', 'detail', 'compare')]
    for name in ['input.png', 'angle.png', 'side.png']:
        shutil.copy2(orig / name, job / name)
    folder = job / 'compare'
    folder.mkdir()
    for k in ['source', 'before', 'refined', 'before-points', 'refined-points']:
        for i in range(6):
            file = f'{k}-{i}.webp'
            shutil.copy2(D / 'compare' / file, folder / file)
    regions = read(D / 'regions.json')

    def view(k, i):
        return dict(
            next(x for x in regions if x['name'] == k and x['i'] == i),
            px=round(scores['strip-2' if k == 'before' else k]['px'][i], 3),
        )

    write(
        folder / 'summary.json',
        dict(
            views=[dict(before=view('before', i), refined=view('refined', i)) for i in range(6)],
            validation=[
                dict(name=k, error=round(scores[n]['test'], 3))
                for k, n in [
                    ('TOPOS 03', 'strip-2'),
                    ('ICT PCA', 'ICT PCA cv'),
                    ('MediaPipe', 'mp cv 0.235'),
                    ('2D-FAN', 'fan cv 0.235'),
                    ('Yhdistelmä', scores['selected']['setting']),
                ]
            ],
            seed=2,
        ),
    )
    for k, (src, name) in enumerate(
        [
            (orig / '2', 'Vertailupohja'),
            (D / 'soft', 'Maltillinen'),
            (D / 'refined', 'Tarkennettu'),
            (D / 'fitted', 'Pistesovitus'),
        ]
    ):
        sub = job / str(k)
        sub.mkdir()
        for f in [
            'head.obj',
            'validation.json',
            'edges.bin',
            'preview.glb',
            'view0.png',
            'view45.png',
            'view90.png',
        ]:
            shutil.copy2(src / f, sub / f)
        ref = src / 'source.obj' if k else orig / 'topos/results/pred_mesh/input_seed2_pred.obj'
        shutil.copy2(ref, raw / f'input_seed{k}_pred.obj')
        val = read(sub / 'validation.json')
        assert geometry.sha(ref) == val['raw_sha256']
        elapsed = metrics[1]['seconds'] + (metrics[2]['seconds'] if k == 2 else 0)
        meta = (
            read(src / 'done.json')
            if k == 0
            else dict(
                compute=round(elapsed, 2),
                seconds=round(elapsed, 2),
                allocated=0,
                sha=val['geometry_sha256'],
            )
        )
        meta.update(seed=k, label=name)
        write(sub / 'done.json', meta)
    with_hair = read(Path('frontend/features.json'))['hair']
    rig_dir = (D if with_hair else job) / 'hair'
    rig_dir.mkdir(exist_ok=True)
    chosen = job / '2/head.obj'
    skin.make_glb(chosen, D / 'skin/face.png', D / 'skin/2/face', geometry.sha(chosen))
    subprocess.run(
        [
            sys.executable,
            'tools/face_rig.py',
            D / 'skin/2/face/preview.glb',
            rig_dir / 'expressions.glb',
        ],
        check=True,
    )
    if with_hair:
        subprocess.run([sys.executable, 'tools/pack_groom.py', rig_dir, job], check=True)
    else:
        write(
            rig_dir / 'manifest.json',
            dict(
                geometry_sha256=geometry.sha(chosen),
                skin_sha256=geometry.sha(D / 'skin/face.png'),
                view_angles=dict(zip(('input', 'angle', 'side'), portrait_fixture()['yaw'][1:4])),
            ),
        )
    shutil.copytree(D / 'skin', tex)
    spec = read(SOURCE_TEXTURE / 'spec.json')
    spec.update(
        id=tid,
        job=j,
        mesh=2,
        geometry_sha256=geometry.sha(chosen),
        derived_from=SOURCE_TEXTURE.name,
    )
    write(tex / 'spec.json', spec)
    face = read(tex / 'face.json')
    write(
        tex / 'result.json',
        dict(
            **spec,
            colors=read(tex / 'color.json'),
            metrics_sha256=geometry.sha(tex / 'metrics.json'),
            preview_sha256=geometry.sha(tex / '2/face/preview.glb'),
            multiview=face,
        ),
    )
    source = sqlite3.connect('file:state/studio.db?mode=ro', uri=True)
    image, crops = source.execute('SELECT image,crops FROM jobs WHERE id=?', (OLD[1],)).fetchone()
    with sqlite3.connect(root / 'studio.db') as c:
        t = time.time()
        c.execute(
            "INSERT INTO jobs VALUES(?,?,?,?,4,'done',2,?,?,0,'',0)",
            (
                j,
                t,
                image,
                crops,
                round(sum(m['seconds'] for m in metrics), 2),
                round(max(m['rssMiB'] for m in metrics)),
            ),
        )
        c.execute(
            "INSERT INTO textures VALUES(?,?,?,2,42,50,'done',?,?,0,'',0)",
            (tid, t, j, round(face['elapsed'], 2), round(face['peak_mib'])),
        )
        c.execute("INSERT INTO bindings VALUES(?,2,?,'face')", (j, tid))
    (D / 'job-id').write_text(j)
    (D / 'skin-id').write_text(tid)
    print('PASS stage', j, tid)


if __name__ == '__main__':
    stage()
