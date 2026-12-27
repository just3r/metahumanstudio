import os
import fcntl
import json
import re
import sqlite3
import shutil
import time
import subprocess
import threading
import uuid
import sys
import traceback
from pathlib import Path
from contextlib import contextmanager

import psutil
from .geometry import ROOT, sha

STATE = Path(os.environ.get('STUDIO_STATE', ROOT / 'state')).resolve()
WEIGHTS = {
    name: (int(size), url, license)
    for name, size, url, license in (
        s.split() for s in (ROOT / 'models.tsv').read_text().splitlines()
    )
}


def model_status(folder=ROOT / 'models', full=False):
    hashes = {
        n: h for h, n in (s.split() for s in (ROOT / 'models.sha256').read_text().splitlines())
    }

    def ok(path, size):
        if not path.is_file() or path.stat().st_size != size:
            return False
        return not full or sha(path) == hashes[path.name]

    return {n: ok(folder / n, info[0]) for n, info in WEIGHTS.items()}


def load_json(path, default=None):
    if path.exists():
        return json.loads(path.read_text())
    return default


@contextmanager
def db():
    conn = sqlite3.connect(STATE / 'studio.db', timeout=10)
    conn.row_factory = sqlite3.Row
    try:
        with conn:
            yield conn
    finally:
        conn.close()


def init():
    from . import textures

    for name in ['jobs', 'images', 'logs']:
        (STATE / name).mkdir(parents=True, exist_ok=True)
    with db() as c:
        c.execute("""CREATE TABLE IF NOT EXISTS jobs (
            id TEXT PRIMARY KEY, created REAL, image TEXT, crops TEXT, count INTEGER,
            status TEXT, selected INTEGER, duration REAL DEFAULT 0, ram INTEGER DEFAULT 0,
            vram INTEGER DEFAULT 0, error TEXT DEFAULT '', resumed INTEGER DEFAULT 0)""")
        c.execute("UPDATE jobs SET status='queued',resumed=resumed+1 WHERE status='running'")
        c.execute("UPDATE jobs SET status='cancelled' WHERE status='stopping'")
        c.execute("""CREATE TABLE IF NOT EXISTS exports (
            id TEXT PRIMARY KEY, job TEXT, seed INTEGER, sha TEXT, report TEXT)""")

        textures.install(c)
        # A stop between moving the files and committing SQLite leaves a staging directory.
        for staged in STATE.glob('.deleting-*'):
            jid = staged.name.removeprefix('.deleting-')
            if re.fullmatch('[a-f0-9]{32}', jid) and not staged.is_symlink():
                if c.execute('SELECT 1 FROM jobs WHERE id=?', (jid,)).fetchone():
                    _restore_files(staged)
                else:
                    shutil.rmtree(staged)


def row(jid):
    with db() as c:
        r = c.execute('SELECT rowid AS number,* FROM jobs WHERE id=?', (jid,)).fetchone()
        if r is None:
            raise KeyError('Työtä ei löytynyt')
        return dict(r)


def describe(record):
    from . import textures

    r = dict(record)
    d = STATE / 'jobs' / r['id']
    r['crops'] = json.loads(r['crops'] or '{}') or {}
    r['progress'] = load_json(d / 'progress.json', {}) if r['status'] == 'running' else {}
    r['versions'] = [v for i in range(r['count']) if (v := load_json(d / str(i) / 'done.json'))]
    r['textures'], r['bindings'] = textures.history(r['id'])
    # Older rig reports cannot certify a different texture or an untextured mesh.
    with db() as c:
        for v in r['versions']:
            binding = r['bindings'].get(v['seed'], {})
            matches = c.execute(
                """
                SELECT e.id,e.report FROM exports e LEFT JOIN skin_exports s ON s.id=e.id
                WHERE e.job=? AND e.seed=? AND e.sha=? AND s.texture IS ? AND s.variant IS ?
                ORDER BY e.rowid DESC""",
                (r['id'], v['seed'], v['sha'], binding.get('texture'), binding.get('variant')),
            ).fetchall()
            if matches:
                v['export'] = matches[0][0]
                v['report'] = json.loads(matches[0][1]) if matches[0][1] else None
                from .artifacts import legacy_notice

                path = d / str(v['seed']) / (v['export'] + '.zip')
                if path.exists():
                    st = path.stat()
                    v['archive'] = legacy_notice(path, st.st_mtime_ns, st.st_size)
    hair = load_json(d / 'hair/manifest.json', {})
    r['hairSeed'] = next(
        (v['seed'] for v in r['versions'] if v['sha'] == hair.get('geometry_sha256')), None
    )
    r['hasHair'] = r['hairSeed'] is not None and (d / 'hair/locks.png').is_file()
    r['viewAngles'] = hair.get('view_angles', {})
    r['performance'] = hair.get('skin_sha256') if (d / 'hair/expressions.glb').is_file() else None
    r['hasGroom'] = (d / 'hair/groom.zip').is_file()
    r['canRefine'] = (ROOT / '.phase3-venv/bin/python').exists() and all(
        (ROOT / 'models/phase3' / name).is_file()
        for name in ('face_landmarker.task', '2dfan4.onnx')
    )
    r['captureTexture'] = load_json(d / 'capture.json', {}).get('texture_id')
    r['capture'] = load_json(d / 'request.json', None)
    if r['capture'] and r['status'] == 'done':
        from .head_export import iris_colors

        r['iris'] = dict(iris_colors(d))
        fitted = load_json(d / 'experts/eye-fit.json', {})
        if fitted:
            r['iris']['fit'] = fitted
    r['fit'] = load_json(d / 'compare/summary.json', None)
    if r['fit'] and r['capture']:
        from .provenance import realized

        cfg = load_json(d / 'capture.json')
        detail = load_json(STATE / 'textures' / cfg['texture_id'] / 'face.json', {})
        r['realized'] = realized(d, cfg, r['fit'], detail)
        # Zoom both images around the observed nasal base, including older jobs.
        views = load_json(d / 'measured.json', {}).get('views', [])
        r['fit']['noseRegions'] = [
            [point[:2] for point in view.get('fan', [])[27:36]] for view in views
        ]
    r['hasReference'] = (d / 'input.png').is_file()
    r['hasSource'] = bool(
        (r['crops'] or {}).get('front')
        and r['image']
        and (STATE / 'images' / r['image'] / 'source.png').is_file()
    )
    return r


def queue(image, crops, count):
    from .pictures import render_crops

    jid = uuid.uuid4().hex
    directory = STATE / 'jobs' / jid
    directory.mkdir()
    render_crops(STATE / 'images' / image, crops, directory)
    with db() as c:
        c.execute(
            "INSERT INTO jobs(id,created,image,crops,count,status) VALUES(?,?,?,?,?,'queued')",
            (jid, time.time(), image, json.dumps(crops), count),
        )
    return jid


def refine(jid, seed, extras):
    from PIL import Image, ImageOps
    from . import textures

    r = row(jid)
    src = STATE / 'jobs' / jid
    if r['status'] != 'done' or seed not in range(r['count']):
        raise ValueError('Valitse ensin valmis versio.')
    obj, digest = textures.geometry(jid, seed)
    names = [name for name in ['input.png', 'angle.png', 'side.png'] if (src / name).is_file()]
    if 'input.png' not in names or not 2 <= len(names) + len(extras) <= 6:
        raise ValueError('Valitse 2–6 kasvokuvaa, joista ensimmäinen on etukuva.')
    if len(set(extras)) != len(extras) or any(
        not (STATE / 'images' / e / 'source.png').is_file() for e in extras
    ):
        raise ValueError('Lisäkuvat puuttuvat tai niissä on samoja kuvia.')
    new = uuid.uuid4().hex
    d = STATE / 'jobs' / new
    d.mkdir()
    try:
        for name in names:
            shutil.copyfile(src / name, d / name)
        shutil.copyfile(obj, d / 'source.obj')
        for k, key in enumerate(extras):
            name = f'extra{k}.png'
            with Image.open(STATE / 'images' / key / 'source.png') as im:
                ImageOps.fit(im, (768, 768), Image.Resampling.LANCZOS).save(d / name)
            names.append(name)
        (d / 'refine.json').write_text(
            json.dumps(dict(parent=jid, seed=seed, geometry=digest, views=names))
        )
        with db() as c:
            c.execute(
                "INSERT INTO jobs(id,created,image,crops,count,status) VALUES(?,?,?,?,1,'queued')",
                (new, time.time(), r['image'], r['crops']),
            )
    except Exception:
        shutil.rmtree(d)
        raise
    return new


def cancel(jid):
    with db() as c:
        c.execute(
            """UPDATE jobs SET status=CASE status WHEN 'queued' THEN 'cancelled' ELSE 'stopping' END
                     WHERE id=? AND status in ('queued','running')""",
            (jid,),
        )


class JobInUse(ValueError):
    pass


def _restore_files(staged):
    for group in ('jobs', 'textures'):
        folder = staged / group
        if folder.is_dir():
            for path in folder.iterdir():
                path.rename(STATE / group / path.name)
            folder.rmdir()
    staged.rmdir()


def delete(jid):
    """Remove only this job's outputs. Uploaded originals can be shared by other jobs."""
    if not re.fullmatch('[a-f0-9]{32}', jid):
        raise KeyError()
    finished = ('done', 'cancelled', 'failed')
    staged = STATE / ('.deleting-' + jid)
    moved = False
    try:
        with db() as c:
            c.execute('BEGIN IMMEDIATE')
            job = c.execute('SELECT status FROM jobs WHERE id=?', (jid,)).fetchone()
            if not job:
                raise KeyError()
            textures = dict(c.execute('SELECT id,status FROM textures WHERE job=?', (jid,)))
            if job['status'] not in finished or any(s not in finished for s in textures.values()):
                raise JobInUse('Odota työn ja tekstuurien valmistumista tai peruuta ne ensin.')
            for other in c.execute("SELECT id FROM jobs WHERE status IN ('queued','running','stopping')"):
                cfg = load_json(STATE / 'jobs' / other['id'] / 'capture.json', {})
                if jid in (cfg.get('rebuilt_from'), cfg.get('pool_source'), cfg.get('parent')):
                    raise JobInUse('Toinen keskeneräinen työ käyttää tätä projektia.')

            # A cancelled capture may have created its maps before registering them.
            ids = set(textures)
            capture = load_json(STATE / 'jobs' / jid / 'capture.json', {})
            if capture.get('texture_id'):
                ids.update((capture['texture_id'], uuid.uuid5(uuid.UUID(jid), 'head-8k').hex))
            for tid in ids:
                if not re.fullmatch('[a-f0-9]{32}', tid) or c.execute(
                    'SELECT 1 FROM textures WHERE id=? AND job<>?', (tid, jid)
                ).fetchone():
                    raise ValueError('Tekstuuri ei kuulu projektiin.')
            staged.mkdir(mode=0o700)
            moved = True
            for group, keys in [('jobs', [jid]), ('textures', ids)]:
                (staged / group).mkdir()
                for key in keys:
                    path = STATE / group / key
                    if path.exists():
                        path.rename(staged / group / key)
            c.execute('DELETE FROM skin_exports WHERE id IN (SELECT id FROM exports WHERE job=?)', (jid,))
            c.execute('DELETE FROM exports WHERE job=?', (jid,))
            c.execute('DELETE FROM bindings WHERE job=?', (jid,))
            c.execute('DELETE FROM textures WHERE job=?', (jid,))
            c.execute('DELETE FROM jobs WHERE id=?', (jid,))
    except Exception:
        if moved:
            _restore_files(staged)
        raise
    try:
        shutil.rmtree(staged)
    except OSError:
        # The deletion was committed. Retry cleanup during the next startup.
        traceback.print_exc()


def error_text(text):
    lower = text.lower()
    if 'out of memory' in lower or 'outofmemoryerror' in lower:
        return 'GPU-muisti loppui. Odota muiden GPU-töiden valmistumista ja yritä uudelleen.'
    if 'no space left' in lower:
        return 'Levytila loppui.'
    return 'Generointi epäonnistui. ' + text.strip().split('\n')[-1][:220].replace(str(ROOT), '…')


class Worker:
    def __init__(self):
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.loop, daemon=True)
        self.process = None

    def close(self):
        self.stop.set()
        self.thread.join(12)

    def loop(self):
        from . import textures

        # Both isolated state stores use the same project-owned device lock.
        lock = Path(os.environ.get('STUDIO_GPU_LOCK', STATE / 'gpu.lock'))
        with lock.open('a') as gate:
            while not self.stop.wait(0.25):
                with db() as c:
                    has_work = c.execute(
                        "SELECT 1 FROM jobs WHERE status='queued' UNION ALL SELECT 1 FROM textures WHERE status='queued' LIMIT 1"
                    ).fetchone()
                if not has_work:
                    continue
                try:
                    fcntl.flock(gate, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                try:
                    self.dispatch(textures)
                finally:
                    fcntl.flock(gate, fcntl.LOCK_UN)

    def dispatch(self, textures):
        with db() as c:
            item = c.execute(
                """SELECT id,'jobs',created FROM jobs WHERE status='queued'
                UNION ALL SELECT id,'textures',created FROM textures WHERE status='queued'
                ORDER BY created LIMIT 1"""
            ).fetchone()
            if not item:
                return
            jid, table = item[:2]
            if not c.execute(
                f"UPDATE {table} SET status='running' WHERE id=? AND status='queued'", (jid,)
            ).rowcount:
                return
        try:
            status, error = (
                self.run(row(jid)) if table == 'jobs' else textures.run(self, textures.row(jid))
            )
        except Exception as exc:
            traceback.print_exc()
            status, error = 'failed', error_text(str(exc))
        finally:
            if self.process and self.process.poll() is None:
                self.terminate()
        with db() as c:
            c.execute(
                f"""UPDATE {table} SET status=CASE WHEN status='stopping' THEN 'cancelled' ELSE ? END,
                         error=? WHERE id=?""",
                (status, error, jid),
            )

    def terminate(self):
        self.process.terminate()
        try:
            self.process.wait(4)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()

    def run(self, r):
        d = STATE / 'jobs' / r['id']
        if (d / 'capture.json').exists():
            from . import heads

            return heads.run(self, r, d)
        if (d / 'refine.json').exists():
            args = [
                str(ROOT / '.phase3-venv/bin/python'),
                '-m',
                'tools.phase3.measure_views',
                str(d),
            ]
            state, msg = self.execute(r, d, args, [d / 'measured.json'], 'jobs')
            if state != 'done':
                return state, msg
            args = [str(ROOT / '.phase3-venv/bin/python'), '-m', 'tools.phase3.live', str(d)]
            return self.execute(
                row(r['id']), d, args, [d / '0/done.json', d / 'compare/summary.json'], 'jobs'
            )
        missing = [n for n, ok in model_status(full=True).items() if not ok]
        if missing:
            return 'failed', 'Puuttuva tai viallinen paino: ' + ', '.join(missing)
        seeds = []
        for i in range(r['count']):
            done = load_json(d / str(i) / 'done.json')
            obj = d / str(i) / 'head.obj'
            if not done or not obj.exists() or sha(obj) != done['sha']:
                seeds.append(str(i))
        if not seeds:
            return 'done', ''
        args = [sys.executable, '-m', 'studio.infer', str(d), *seeds]
        return self.execute(r, d, args, [d / s / 'done.json' for s in seeds], 'jobs')

    def execute(self, r, d, args, expected, table):
        from . import textures

        read = row if table == 'jobs' else textures.row
        (d / 'progress.json').unlink(missing_ok=True)
        start = time.monotonic()
        ram, vram = r['ram'], r['vram']
        log = d / 'worker.log'
        with log.open('ab') as out:
            self.process = subprocess.Popen(
                args,
                cwd=ROOT,
                stdout=out,
                stderr=subprocess.STDOUT,
            )
            p = psutil.Process(self.process.pid)
            count = 0
            while self.process.poll() is None:
                if self.stop.is_set():
                    self.terminate()
                    return 'running', ''
                try:
                    ram = max(
                        ram,
                        round((p.memory_info().rss + psutil.Process().memory_info().rss) / 2**20),
                    )
                except psutil.NoSuchProcess:
                    break
                if count % 4 == 0:
                    if read(r['id'])['status'] == 'stopping':
                        self.terminate()
                        return 'cancelled', ''
                    vram = max(vram, load_json(d / 'progress.json', {}).get('reserved', 0))
                    with db() as c:
                        c.execute(
                            f'UPDATE {table} SET duration=?,ram=?,vram=? WHERE id=?',
                            (
                                round(r['duration'] + time.monotonic() - start, 2),
                                ram,
                                vram,
                                r['id'],
                            ),
                        )
                count += 1
                time.sleep(0.05)
            self.process.wait()
            vram = max(vram, load_json(d / 'progress.json', {}).get('reserved', 0))
        with db() as c:
            c.execute(
                f'UPDATE {table} SET duration=?,ram=?,vram=? WHERE id=?',
                (round(r['duration'] + time.monotonic() - start, 2), ram, vram, r['id']),
            )
        if self.process.returncode or not all(path.exists() for path in expected):
            return 'failed', error_text(log.read_text(errors='replace')[-1000:])
        return 'done', ''
