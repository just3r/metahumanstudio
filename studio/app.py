import asyncio
import json
from ipaddress import IPv4Address, IPv4Network
import os
import re
import subprocess
import threading
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, Request, HTTPException, Response, Query
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict
from starlette.concurrency import run_in_threadpool
from . import jobs, pictures, export, textures, heads, speech, hqviews
from .geometry import ROOT


@asynccontextmanager
async def lifespan(app):
    jobs.init()
    worker = jobs.Worker()
    app.state.worker = worker
    worker.thread.start()
    try:
        yield
    finally:
        worker.close()


app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
app.mount('/static', StaticFiles(directory=ROOT / 'static'), name='static')
upload_lock = threading.Lock()
# Both listeners use one event loop. Keep deletion exclusive while allowing
# normal API calls (including polling during exports) to run concurrently.
deletion_lock = asyncio.Lock()
api_users = 0


async def dispatch(request, call_next):
    global api_users
    path = request.url.path
    if not path.startswith('/api/'):
        return await call_next(request)
    if request.method == 'POST' and path.rstrip('/').endswith('/delete'):
        async with deletion_lock:
            if api_users:
                return JSONResponse({'detail': 'Studio on varattu. Yritä hetken kuluttua uudelleen.'}, 409)
            return await call_next(request)
    async with deletion_lock:
        api_users += 1
    try:
        return await call_next(request)
    finally:
        api_users -= 1


def trusted_peer(port, host='127.0.0.1'):
    # Local Linux TCP owner. The service namespace maps only the launching uid.
    ip = IPv4Address(host).packed[::-1].hex().upper()
    addr = f'{ip}:{port:04X}'
    with open('/proc/net/tcp') as f:
        for line in f:
            fields = line.split()
            if (
                fields[1] == addr
                and fields[2] == f'{ip}:{int(os.environ["STUDIO_PORT"]):04X}'
                and fields[3] == '01'
            ):
                return int(fields[7]) == os.getuid()
    return False


def allowed_lan(client):
    try:
        addr = IPv4Address(client)
    except ValueError:
        return False
    subnet = IPv4Network('192.168.0.0/24')
    return addr in subnet and addr not in (subnet.network_address, subnet.broadcast_address)


@app.middleware('http')
async def guard(request: Request, call_next):
    host = request.headers.get('host', '')
    lan = os.environ.get('STUDIO_LAN')
    port = os.environ.get('STUDIO_PORT')
    if lan and port and tuple(request.scope.get('server') or ()) == (lan, int(port)):
        if host != f'{lan}:{port}' or not allowed_lan(request.client.host):
            return Response(status_code=403)
    else:
        if not re.fullmatch(r'(127\.0\.0\.1|localhost)(:\d{1,5})?', host):
            return Response(status_code=403)
        if port and (request.client.host != '127.0.0.1' or not trusted_peer(request.client.port)):
            return Response(status_code=403)
    if request.method != 'GET':
        if (
            request.headers.get('origin') != 'http://' + host
            or request.headers.get('x-studio') != '1'
        ):
            return Response(status_code=403)
        maximum = (
            pictures.LIMIT
            if request.url.path == '/api/images'
            else (524288 if request.url.path == '/api/report' else 65536)
        )
        if re.fullmatch(r'/api/heads/[0-9a-f]{32}/speech', request.url.path):
            maximum = speech.MAX_BYTES
        length = request.headers.get('content-length', '')
        if (
            not length.isdecimal()
            or len(length) > 10
            or int(length) > maximum
            or 'transfer-encoding' in request.headers
        ):
            return Response('Liian suuri pyyntö.', 413)
    res = await dispatch(request, call_next)
    res.headers.update(
        {
            'X-Content-Type-Options': 'nosniff',
            'Cache-Control': 'no-store',
            'Referrer-Policy': 'no-referrer',
            'Cross-Origin-Resource-Policy': 'same-origin',
            'Content-Security-Policy': "default-src 'self'; script-src 'self' 'wasm-unsafe-eval'; connect-src 'self' blob:; img-src 'self' data: blob:; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'; object-src 'none'; base-uri 'none'",
        }
    )
    return res


@app.exception_handler(KeyError)
async def not_found(req, exc):
    return JSONResponse({'detail': 'Tietoa ei löytynyt.'}, 404)


@app.exception_handler(ValueError)
async def invalid(req, exc):
    return JSONResponse({'detail': str(exc)}, 400)


def uid(s):
    if not re.fullmatch('[a-f0-9]{32}', s):
        raise KeyError()
    return s


class Crop(BaseModel):
    model_config = ConfigDict(strict=True, extra='forbid')
    x: int
    y: int
    size: int


class NewJob(BaseModel):
    image: str
    crops: dict[str, Crop]
    count: Literal[1, 4]


class Report(BaseModel):
    model_config = ConfigDict(strict=True, extra='forbid')
    report_version: int | None = None
    manifest_sha256: str | None = None
    content: dict[str, str] | None = None
    machine: dict | None = None
    manual: dict[str, str] | None = None
    evidence: dict | None = None
    export_id: str
    geometry_sha256: str
    texture_sha256: str | None = None
    skin: bool = False
    engine: str
    imported: bool
    rig: bool
    animation: bool
    assets: dict[str, str]
    notes: list[str]
    tests: dict[str, str]


@app.get('/')
def home():
    return FileResponse(ROOT / 'static/index.html')


@app.get('/api/state')
def state():
    with jobs.db() as c:
        history = c.execute('SELECT rowid AS number,* FROM jobs ORDER BY rowid DESC').fetchall()
    return dict(
        textureModels=textures.ready(),
        reference=export.reference_transfer(),
        models=jobs.model_status(),
        jobs=[jobs.describe(r) for r in history],
    )


@app.post('/api/images')
async def upload(request: Request):
    raw = await request.body()

    def save():
        with upload_lock:
            return pictures.upload(raw, jobs.STATE / 'images')

    return await run_in_threadpool(save)


@app.get('/api/images/{iid}/{name}')
def source(iid: str, name: Literal['small.png', 'meta.json']):
    path = jobs.STATE / 'images' / uid(iid) / name
    if not path.is_file():
        raise KeyError()
    return FileResponse(path)


@app.post('/api/jobs')
def new(spec: NewJob):
    iid = uid(spec.image)
    if not (jobs.STATE / 'images' / iid / 'source.png').is_file():
        raise KeyError()
    return dict(id=jobs.queue(iid, spec.model_dump()['crops'], spec.count))


class Refine(BaseModel):
    model_config = ConfigDict(strict=True, extra='forbid')
    seed: int
    extras: list[str]


@app.post('/api/jobs/{jid}/refine')
def refine(jid: str, spec: Refine):
    if len(spec.extras) > 5:
        raise ValueError('Enintään viisi lisäkuvaa.')
    return dict(id=jobs.refine(uid(jid), spec.seed, [uid(x) for x in spec.extras]))


@app.post('/api/jobs/{jid}/cancel')
def cancel(jid: str):
    jobs.cancel(uid(jid))
    return dict(ok=True)


@app.post('/api/jobs/{jid}/delete')
def delete_job(jid: str, request: Request):
    # Loopback requests (including SSH forwards) already passed the owner check.
    # An unauthenticated LAN client must not erase the shared history.
    lan = os.environ.get('STUDIO_LAN')
    if lan and request.scope['server'][0] == lan:
        if request.client.host != lan or not trusted_peer(request.client.port, lan):
            raise HTTPException(403, 'Poista projekti palvelinkoneella tai SSH-tunnelin kautta.')
    try:
        jobs.delete(uid(jid))
    except jobs.JobInUse as e:
        raise HTTPException(409, str(e)) from e
    except OSError as e:
        raise HTTPException(500, 'Projektin poistaminen epäonnistui.') from e
    return dict(ok=True)


@app.post('/api/jobs/{jid}/retry')
def retry(jid: str):
    r = jobs.row(uid(jid))
    request = jobs.STATE / 'jobs' / r['id'] / 'request.json'
    if request.exists():
        return dict(id=heads.queue(heads.Capture.model_validate_json(request.read_text())))
    return dict(id=jobs.queue(r['image'], json.loads(r['crops']), r['count']))


@app.post('/api/jobs/{jid}/select/{seed}')
def select(jid: str, seed: int):
    r = jobs.row(uid(jid))
    if (
        seed not in range(r['count'])
        or not (jobs.STATE / 'jobs' / jid / str(seed) / 'done.json').is_file()
    ):
        raise ValueError('Versio ei ole valmis.')
    with jobs.db() as c:
        c.execute('UPDATE jobs SET selected=? WHERE id=?', (seed, jid))
    return dict(ok=True)


@app.get('/api/jobs/{jid}/files/{seed}/{name}')
def output(
    jid: str,
    seed: int,
    name: Literal[
        'view0.png', 'view45.png', 'view90.png', 'preview.glb', 'edges.bin', 'validation.json'
    ],
):
    if seed not in range(4):
        raise KeyError()
    p = jobs.STATE / 'jobs' / uid(jid) / str(seed) / name
    if not p.is_file():
        raise KeyError()
    return FileResponse(p)


@app.get('/api/jobs/{jid}/comparison/{mode}/{index}')
def fit_view(
    jid: str,
    mode: Literal['source', 'before', 'refined', 'before-points', 'refined-points'],
    index: int,
):
    folder = jobs.STATE / 'jobs' / uid(jid) / 'compare'
    p = folder / f'{mode}-{index}.webp'
    if index not in range(15) or not p.is_file():
        raise KeyError()
    return FileResponse(p, media_type='image/webp')


@app.get('/api/jobs/{jid}/hair/{name}')
def hairstyle(
    jid: str,
    name: Literal[
        'locks.png',
        'groom.zip',
        'portrait-0.png',
        'portrait-32.png',
        'portrait-90.png',
        'portrait--45.png',
        'portrait-180.png',
        'expressions.glb',
    ],
):
    p = jobs.STATE / 'jobs' / uid(jid) / 'hair' / name
    if not p.is_file():
        raise KeyError()
    return FileResponse(p, filename='Studio-Groom.zip' if name == 'groom.zip' else None)


@app.get('/api/jobs/{jid}/reference/{name}')
def reference(jid: str, name: Literal['input', 'angle', 'side']):
    p = jobs.STATE / 'jobs' / uid(jid) / (name + '.png')
    if not p.is_file():
        raise KeyError()
    return FileResponse(p)


@app.post('/api/jobs/{jid}/export')
def package(jid: str, selection: dict | None = None):
    try:
        path = export.package(uid(jid), selection)
    except subprocess.SubprocessError:
        raise HTTPException(500, 'Blender-tarkistus epäonnistui. Katso työn blender.log.')
    return FileResponse(path, filename=f'MetaHuman-{path.stem}.zip')


@app.post('/api/report')
def ingest(report: Report):
    return export.accept_report(report.model_dump())


@app.get('/api/exports/{identifier}')
def download(identifier: str):
    # No creation or state change. Serve only completed, registered packages.
    with jobs.db() as c:
        entry = c.execute('SELECT * FROM exports WHERE id=?', (uid(identifier),)).fetchone()
    if not entry:
        raise KeyError()
    path = jobs.STATE / 'jobs' / entry['job'] / str(entry['seed']) / (entry['id'] + '.zip')
    if not path.is_file():
        raise KeyError()
    return FileResponse(path, filename=f'MetaHuman-{entry["job"][:8]}-V{entry["seed"] + 1:02}.zip')


class TextureSpec(BaseModel):
    model_config = ConfigDict(strict=True, extra='forbid')
    mesh: int
    seed: int
    steps: Literal[20, 50] = 50
    image: str | None = None
    crop: Crop | None = None


class Choice(BaseModel):
    model_config = ConfigDict(strict=True, extra='forbid')
    mesh: int
    texture: str | None = None
    variant: Literal['raw', 'base', 'face'] = 'base'


@app.post('/api/jobs/{jid}/textures')
def make_texture(jid: str, spec: TextureSpec):
    if (spec.image is None) != (spec.crop is None):
        raise ValueError('Anna kuva ja rajaus yhdessä.')
    if spec.image is not None:
        uid(spec.image)
    return dict(id=textures.enqueue(uid(jid), **spec.model_dump()))


@app.post('/api/jobs/{jid}/binding')
def binding(jid: str, spec: Choice):
    if spec.texture is not None:
        uid(spec.texture)
    textures.bind(uid(jid), spec.mesh, spec.texture, spec.variant)
    return dict(ok=True)


@app.post('/api/textures/{tid}/cancel')
def stop_texture(tid: str):
    with jobs.db() as db:
        db.execute(
            """UPDATE textures SET status=CASE status WHEN 'queued' THEN 'cancelled' ELSE 'stopping' END
                     WHERE id=? AND status in ('queued','running')""",
            (uid(tid),),
        )
    return dict(ok=True)


@app.post('/api/textures/{tid}/retry')
def retry_texture(tid: str):
    return dict(id=textures.retry(uid(tid)))


@app.get('/api/textures/{tid}/{variant}.png')
def png(tid: str, variant: Literal['raw', 'base', 'face']):
    if textures.row(uid(tid))['status'] != 'done':
        raise KeyError()
    return FileResponse(textures.color(tid, variant)[0], media_type='image/png')


@app.get('/api/textures/{tid}/{mesh}/{variant}/{name}')
def textured(
    tid: str,
    mesh: int,
    variant: Literal['raw', 'base', 'face'],
    name: Literal['preview.glb', 'edges.bin'],
):
    entry = textures.row(uid(tid))
    _, dest, _ = textures.paths(tid, entry['job'], mesh, variant)
    return FileResponse(dest / name)


@app.post('/api/heads', status_code=202)
def capture(spec: heads.Capture):
    return dict(id=heads.queue(spec))


@app.post('/api/heads/angles')
def check_angles(spec: heads.Capture):
    return heads.check_views(spec)


@app.post('/api/heads/{jid}/rebuild', status_code=202)
def rebuild_head(
    jid: str,
    engine: Literal['faceanything', 'topos'] | None = None,
    quality: Literal['quick', 'high', 'ultra', 'max'] | None = None,
    temple_width: int | None = Query(None, ge=-10, le=6),
    crown_mm: int | None = Query(None, ge=0, le=10),
    skin_detail: Literal['classic', 'photo', 'guide'] | None = None,
    refine_ears: bool | None = None,
    refine_lids: bool | None = None,
    match_tone: bool | None = None,
    refresh_lids: bool = False,
    compact_search: bool | None = None,
    color_4k: bool | None = None,
    fill_steps: Literal['32', '40', '50'] | None = None,
    overlap_tone: bool | None = None,
    conservative_ears: bool | None = None,
):
    return dict(
        id=heads.rebuild(
            uid(jid),
            quality,
            temple_width,
            crown_mm,
            skin_detail,
            refine_ears,
            refine_lids,
            match_tone,
            refresh_lids=refresh_lids,
            experiments=dict(
                engine=engine,
                compact_search=compact_search,
                color_4k=color_4k,
                fill_steps=int(fill_steps) if fill_steps else None,
                overlap_tone=overlap_tone,
                conservative_ears=conservative_ears,
            ),
        )
    )


@app.get('/api/heads')
def captures():
    return [j for j in state()['jobs'] if j['capture']]


@app.get('/api/heads/{jid}')
def head_status(jid: str):
    j = jobs.describe(jobs.row(uid(jid)))
    if not j['capture']:
        raise KeyError()
    return j


@app.get('/api/heads/{jid}/temples')
def temple_mask(jid: str):
    from . import geometry, skin
    from tools.heads import temples
    from tools.phase3.fit import OFFSET

    folder = jobs.STATE / 'jobs' / uid(jid)
    if jobs.row(jid)['status'] != 'done' or not (folder / 'solution.npz').is_file():
        raise KeyError()
    v, _, _, _, tri, _ = geometry.validate(folder / '0/head.obj')
    base = temples.neutral(folder, v - OFFSET)
    weights = temples.influence(base, tri)[skin.layout()[0]]
    return Response(weights.astype('<f4').tobytes(), media_type='application/octet-stream')


@app.get('/api/heads/{jid}/model')
def model_file(
    jid: str,
    format: Literal['glb', 'obj', 'metahuman', 'cameras', 'fbx'] = 'glb',
    resolution: Literal['4096', '8192'] = '4096',
    texture: Literal['png', 'jpg', 'none'] = 'png',
    blendshapes: Literal['arkit', 'none'] = 'none',
):
    from . import head_export

    path = head_export.create(uid(jid), format, texture, blendshapes == 'arkit', int(resolution))
    return FileResponse(path, filename=path.name)


@app.post('/api/jobs/{jid}/enhance/{mesh}/{tid}', status_code=202)
def upscale(jid: str, mesh: int, tid: str):
    return dict(id=textures.enhance(uid(jid), mesh, uid(tid)))


@app.post('/api/heads/{jid}/speech')
async def drive_audio(
    request: Request,
    jid: str,
    profile: Literal['Claire', 'James', 'Mark'] = 'Claire',
    mood: Literal['auto', 'neutral', 'warm'] = 'auto',
):
    if request.headers.get('content-type') != 'application/octet-stream':
        raise HTTPException(415, 'Äänimuodon pitää olla 16 kHz PCM.')
    record = await run_in_threadpool(jobs.row, uid(jid))
    if record['status'] != 'done' or not (jobs.STATE / 'jobs' / jid / 'parts.npz').is_file():
        raise HTTPException(409, 'Avaa valmis Tarkka 3D-pää.')
    data = await request.body()
    return await run_in_threadpool(speech.generate, data, profile, mood)


@app.get('/api/heads/{jid}/expression/{index}')
def expression_reference(jid: str, index: int):
    from .expression import reference

    if jobs.row(uid(jid))['status'] != 'done':
        raise ValueError('Avaa valmis sovitus.')
    return reference(jobs.STATE / 'jobs' / jid, index)


@app.post('/api/hqhead/generate')
def generate_views(spec: hqviews.Request):
    return hqviews.generate(spec)


@app.get('/api/hqhead/{token}/{key}/{index}.png')
def preview_view(token: str, key: hqviews.Key, index: int):
    path = jobs.STATE / 'hq-drafts' / uid(token) / f'{key}-{index}.png'
    if not path.is_file():
        raise KeyError()
    return FileResponse(path, headers={'Cache-Control': 'no-store'})


@app.post('/api/hqhead/{token}/approve')
def approve_views(token: str, spec: hqviews.Approval):
    return hqviews.approve(uid(token), spec.choices)
