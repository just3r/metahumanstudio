"""Portable local assets. A format conversion never calls a generative model."""

import io
from functools import lru_cache
import json
import shutil
import struct
import subprocess
import tempfile
import threading
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from tools.phase3.fit import OFFSET, model

from . import geometry as geo
from . import jobs, skin, textures, artifacts

lock = threading.Lock()
NAMES = ['Head', 'EyeLeft', 'EyeRight', 'Teeth', 'CorneaLeft', 'CorneaRight']
MATS = ['Head_Skin', 'Eye_L', 'Eye_R', 'Teeth', 'Cornea_L', 'Cornea_R']


def encode(im, fmt):
    buf = io.BytesIO()
    if fmt == 'jpg':
        im.convert('RGB').save(buf, 'JPEG', quality=96, subsampling=0)
    else:
        im.save(buf, 'PNG', compress_level=3)
    return buf.getvalue()


def eye_samples(d):
    records = jobs.load_json(d / 'measured.json')['views']
    front = next((i for i, r in enumerate(records) if r['mp']), 0)
    src = Image.open(d / f'image{front}.png').convert('RGB')
    pts = np.array(records[front]['mp']) * src.width / 384
    for i, eye in [(473, 'Eye_L'), (468, 'Eye_R')]:
        if len(pts) > i + 4:
            cx, cy = pts[i, :2]
            rad = max(2, np.linalg.norm(pts[i + 1, :2] - pts[i + 3, :2]) * 0.5)
        else:
            fan = np.array(records[front]['fan']) * src.width / 384
            a = 42 if i == 473 else 36
            cx, cy = fan[a : a + 6, :2].mean(0)
            rad = max(2, np.linalg.norm(fan[a, :2] - fan[a + 3, :2]) * 0.23)
        sample = np.array(
            src.resize(
                (128, 128),
                Image.Resampling.BICUBIC,
                box=(
                    max(0, cx - rad),
                    max(0, cy - rad),
                    min(src.width, cx + rad),
                    min(src.height, cy + rad),
                ),
            )
        )
        sy, sx = np.mgrid[-64:64, -64:64]
        use = (np.hypot(sx, sy) > 29) & (np.hypot(sx, sy) < 51) & (abs(sy) < 28)
        iris = np.median(sample[use], 0)
        iris = np.clip((iris - iris.mean()) * 1.6 + iris.mean(), 27, 159)
        yield eye, iris, sample


@lru_cache(maxsize=256)
def iris_colors(d):
    # Jobs and their original photos are immutable. Never cache the reference image.
    try:
        return {name: rgb.round().astype(int).tolist() for name, rgb, _ in eye_samples(d)}
    except (OSError, ValueError, KeyError, IndexError):
        return {}


def materials(d, tex, clean):
    """Iris colour from the first detected frontal iris, plus synthetic fibres and enamel."""
    if (tex / 'Teeth_Normal.png').is_file():
        return
    y, x = np.mgrid[0:1024, 0:1024].astype('f') / 1024 - 0.5
    x *= np.pi * 2
    y *= np.pi
    r = np.hypot(x, y) / 0.49
    angle = np.arctan2(y, x)
    rng = np.random.default_rng(42)
    fibers = rng.normal(size=1600)[np.floor((angle / np.pi + 1) * 799).astype(int)]
    fibers += np.sin(146 * angle + 0.8 * np.sin(r * 16))

    def save(name, a):
        Image.fromarray(a.clip(0, 255).astype('uint8')).save(tex / (name + '.png'))

    for eye, iris, sample in eye_samples(d):
        pigment = (
            iris
            + (fibers * 8 + 9 * np.sin(15 * r) - 39 * np.clip((r - 0.77) / 0.22, 0, 1))[:, :, None]
        )
        pigment = np.where((r < 0.37)[:, :, None], [14, 12, 10], pigment)
        if not clean:
            pigment = sample[
                np.clip((y * 141 + 64).astype(int), 0, 127),
                np.clip((x * 141 + 64).astype(int), 0, 127),
            ]
        sclera = (
            [169, 162, 154]
            - np.clip((r - 1.08) * 42, 0, 69)[:, :, None]
            + rng.normal(size=r.shape)[:, :, None] * 1.6
        )
        mix = np.clip((r - 0.963) * 20, 0, 1)[:, :, None]
        # A painted upper shadow rotates with the iris instead of tracking the lid.
        color = pigment * (1 - mix) + sclera * mix
        if not clean:
            color *= 1 - 0.29 * np.clip(-y[:, :, None] / 0.39, 0, 1)
        save(eye + '_Color', color)
        if clean:
            grain = fibers * (r < 0.95) * (r > 0.38)
            save(
                eye + '_Normal',
                np.stack(
                    [
                        128 + grain * np.sin(angle),
                        128 + grain * np.cos(angle),
                        np.full_like(x, 255),
                    ],
                    2,
                ),
            )
    t = np.arange(2048, dtype='f')[:, None] / 2048
    grain = rng.normal(size=(2048, 2048)).astype('f')
    save(
        'Teeth_Color',
        np.where((t < 0.5)[:, :, None], [220, 208, 184], [124, 58, 56]) + grain[:, :, None] * 1.15,
    )
    save(
        'Teeth_Normal',
        np.stack([128 + grain[:1024, :1024], 128 - grain[:1024, :1024], np.full_like(x, 255)], 2),
    )


def parts(d, pbr, morph):
    data = np.load(d / 'parts.npz')
    obj = d / '0/head.obj'
    if str(data['sha']) != geo.sha(obj):
        raise ValueError('Ilmeet ja geometria eivät vastaa toisiaan.')
    v, n, uv, idx, tri, _ = geo.validate(obj)
    point, st, _, _ = skin.layout()
    head_delta = None
    if morph:
        from .blink import blink

        head_delta = data['HeadDelta']
        names = data['names'].tolist()
        for side in ('Left', 'Right'):
            globe = data['Eye' + side]
            center = (globe.min(0) + globe.max(0)) / 2
            change = blink(v - OFFSET, tri, point, center, side)
            if change is not None:
                head_delta[names.index('eyeBlink' + side)] = change
    yield (
        'Head',
        v - OFFSET,
        st,
        idx[:, :, 0],
        idx[:, :, 1],
        point,
        head_delta,
    )
    for name in NAMES[1 : 6 if pbr else 4]:
        pos = data[name]
        faces = data[name + 'Faces']
        yield (
            name,
            pos,
            data[name + 'UV'],
            faces,
            faces,
            np.arange(len(pos)),
            data[name + 'Delta'] if morph else None,
        )


def write_obj(file, d, tex, pbr, fmt, clean):
    out = io.StringIO()
    mtl = []
    if fmt != 'none':
        out.write('mtllib neutral.mtl\n')
    a = b = 1
    with zipfile.ZipFile(file, 'w', zipfile.ZIP_DEFLATED, compresslevel=2) as z:
        for i, (name, v, uv, faces, ft, _, _) in enumerate(parts(d, pbr, False)):
            out.write('g ' + name + '\n')
            if fmt != 'none':
                mat = MATS[i]
                out.write('usemtl ' + mat + '\n')
                mtl.append('newmtl ' + mat + '\nKd 1 1 1\n')
                if i >= 4:
                    mtl.append('d 0.06\nNi 1.376\nKs 1 1 1\n')
                else:
                    for code, key in [
                        ('map_Kd', 'Color'),
                        ('norm', 'Normal'),
                        ('map_Pr', 'Roughness'),
                        ('map_Ks', 'Specular'),
                    ]:
                        if key != 'Color' and not pbr:
                            continue
                        if i == 0:
                            src = tex / ('face.png' if key == 'Color' else key.lower() + '.png')
                        else:
                            if i in (1, 2) and key == 'Normal' and not clean:
                                continue
                            src = tex / (mat + '_' + key + '.png')
                        if not src.is_file():
                            continue
                        path = 'texture/' + ('Head' if i == 0 else mat) + '_' + key + '.' + fmt
                        mtl.append(code + ' ' + path + '\n')
                        z.writestr(
                            path, src.read_bytes() if fmt == 'png' else encode(Image.open(src), fmt)
                        )
            np.savetxt(out, v / 100, fmt='v %.9f %.9f %.9f')
            np.savetxt(out, uv * [1, -1] + [0, 1], fmt='vt %.8f %.8f')
            for f, t in zip(faces.tolist(), ft.tolist()):
                out.write(
                    'f ' + ' '.join(f'{u + a}/{s + b}' for u, s in zip(f, t) if u >= 0) + '\n'
                )
            a += len(v)
            b += len(uv)
        z.writestr('neutral.obj', out.getvalue())
        if mtl:
            z.writestr('neutral.mtl', ''.join(mtl))


def triangles(faces):
    q = faces[faces[:, 3] >= 0]
    return np.vstack([faces[:, :3], q[:, [0, 2, 3]]])


def normals(v, tri):
    n = np.zeros_like(v)
    a, b, c = v[tri].transpose(1, 0, 2)
    vec = np.cross(b - a, c - a)
    for k in range(3):
        np.add.at(n, tri[:, k], vec)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-10)


def write_glb(file, d, tex, pbr, fmt, clean, morph):
    buf = bytearray()
    views = []
    attrs = []
    images = []
    maps = []
    mats = []
    prims = []
    mesh = dict(name='Head', primitives=prims)
    names = np.load(d / 'parts.npz')['names'].tolist()
    if morph:
        from tools.phase3.live import anchors

        landmarks = anchors(geo.read_obj(d / '0/head.obj')[0] - OFFSET)
        mesh.update(
            weights=[0.0] * len(names),
            extras=dict(targetNames=names, anchorsCM=landmarks.round(4).tolist()),
        )
    doc = dict(
        asset=dict(
            version='2.0', generator='MetaHuman Studio', copyright=(model / 'LICENSE').read_text()
        ),
        scene=0,
        scenes=[dict(nodes=[0])],
        nodes=[dict(mesh=0, name='Head')],
        meshes=[mesh],
        bufferViews=views,
        accessors=attrs,
    )
    if pbr:
        doc['extensionsUsed'] = ['KHR_materials_ior', 'KHR_materials_clearcoat']
        if fmt != 'none':
            doc['extensionsUsed'].append('KHR_materials_specular')

    def add(data):
        views.append(dict(buffer=0, byteOffset=len(buf), byteLength=len(data)))
        buf.extend(data)
        buf.extend(b'\0' * (-len(buf) % 4))
        return len(views) - 1

    def attr(a, kind='VEC3', bounds=False):
        index = kind == 'SCALAR'
        a = np.asarray(a, dtype='<u2' if index else '<f4')
        item = dict(
            bufferView=add(a.tobytes()),
            type=kind,
            count=len(a),
            componentType=5123 if index else 5126,
        )
        if bounds:
            item.update(min=a.min(0).tolist(), max=a.max(0).tolist())
        attrs.append(item)
        return len(attrs) - 1

    def texture(src, lossless=False):
        ext = 'png' if lossless else fmt
        if isinstance(src, Path):
            blob = src.read_bytes() if ext == 'png' else encode(Image.open(src), ext)
        else:
            blob = encode(src, ext)
        images.append(
            dict(bufferView=add(blob), mimeType='image/png' if ext == 'png' else 'image/jpeg')
        )
        maps.append(dict(source=len(images) - 1))
        return dict(index=len(maps) - 1)

    for i, (name, v, uv, f, ft, point, delta) in enumerate(parts(d, pbr, morph)):
        tri = triangles(f)
        n = normals(v, tri)
        if name.startswith(('Eye', 'Cornea')):
            n = v - (v.max(0) + v.min(0)) / 2
            n /= np.linalg.norm(n, axis=1, keepdims=True)
        a = dict(
            POSITION=attr(v[point] / 100, bounds=True),
            NORMAL=attr(n[point]),
            TEXCOORD_0=attr(uv, 'VEC2'),
        )
        prim = dict(attributes=a, indices=attr(triangles(ft).ravel(), 'SCALAR'))
        mat = MATS[i]
        props = dict(metallicFactor=0, roughnessFactor=0.58 if i == 0 else 0.31)
        if clean and pbr and i in (1, 2):
            props['roughnessFactor'] = 0.115
        material = dict(name=mat, pbrMetallicRoughness=props)
        if i >= 4:
            # Keep the clear coat specular. White diffuse pigment in front of
            # the iris made a second, milky reflection in Blender.
            diffuse = 0.01 if clean else 1.0
            props.update(baseColorFactor=[diffuse] * 3 + [0.065], roughnessFactor=0.075)
            material.update(
                alphaMode='BLEND',
                extensions=dict(
                    KHR_materials_ior=dict(ior=1.376),
                    KHR_materials_clearcoat=dict(clearcoatFactor=1, clearcoatRoughnessFactor=0.04),
                ),
            )
        elif fmt != 'none':
            props['baseColorTexture'] = texture(tex / ('face.png' if not i else mat + '_Color.png'))
            if pbr and (i not in (1, 2) or clean):
                material['normalTexture'] = texture(
                    tex / ('normal.png' if not i else mat + '_Normal.png')
                )
            if i == 0 and pbr:
                rough = Image.open(tex / 'roughness.png')
                zero = Image.new('L', rough.size)
                props.update(
                    metallicRoughnessTexture=texture(Image.merge('RGB', (zero, rough, zero))),
                    roughnessFactor=1,
                )
                specular = Image.merge('RGBA', (zero, zero, zero, Image.open(tex / 'specular.png')))
                material['extensions'] = dict(
                    KHR_materials_specular=dict(specularTexture=texture(specular, True))
                )
        if fmt != 'none' or i >= 4:
            prim['material'] = len(mats)
            mats.append(material)
        if morph:
            targets = []
            zero = None
            for change in delta:
                if not change.any() and zero is not None:
                    targets.append(zero)
                    continue
                target = dict(POSITION=attr(change[point] / 100, bounds=True))
                if i == 0:
                    target['NORMAL'] = attr((normals(v + change, tri) - n)[point])
                if not change.any():
                    zero = target
                targets.append(target)
            prim['targets'] = targets
        prims.append(prim)
    if images:
        doc.update(images=images, textures=maps)
    if mats:
        doc.update(materials=mats)
    doc.update(buffers=[dict(byteLength=len(buf))])
    data = json.dumps(doc, separators=(',', ':')).encode()
    data += b' ' * (-len(data) % 4)
    with file.open('wb') as out:
        out.write(
            struct.pack('<4sIII4s', b'glTF', 2, 28 + len(buf) + len(data), len(data), b'JSON')
        )
        out.write(data)
        out.write(struct.pack('<I4s', len(buf), b'BIN\0'))
        out.write(buf)


def blender(script, d):
    with (d / 'blender.log').open('ab') as log:
        subprocess.run(
            [
                geo.ROOT / 'vendor/blender/blender',
                '-b',
                '--factory-startup',
                '--disable-autoexec',
                '--python-exit-code',
                '1',
                '--python',
                geo.ROOT / 'tools' / script,
                '--',
                d,
            ],
            check=True,
            stdout=log,
            stderr=subprocess.STDOUT,
            timeout=140,
        )


def write_ue(file, d, tex, pbr, fmt):
    with tempfile.TemporaryDirectory(dir=d) as tmp:
        tmp = Path(tmp)
        shutil.copyfile(d / '0/head.obj', tmp / 'head.obj')
        blender('fbx.py', tmp)
        if not jobs.load_json(tmp / 'roundtrip.json')['head.fbx']['passed']:
            raise ValueError('FBX-tarkistus epäonnistui.')
        with zipfile.ZipFile(file, 'w', zipfile.ZIP_DEFLATED, compresslevel=2) as z:
            z.write(tmp / 'head.fbx', 'head.fbx')
            if fmt == 'none':
                return
            z.writestr(
                'texture/Head_Color.' + fmt,
                (tex / 'face.png').read_bytes()
                if fmt == 'png'
                else encode(Image.open(tex / 'face.png'), fmt),
            )
            if pbr:
                r, g, b = Image.open(tex / 'normal.png').split()
                z.writestr(
                    'texture/Head_Normal.' + fmt,
                    encode(Image.merge('RGB', (r, ImageOps.invert(g), b)), fmt),
                )
                srmf = Image.merge(
                    'RGBA',
                    (
                        Image.open(tex / 'specular.png'),
                        Image.open(tex / 'roughness.png'),
                        Image.new('L', r.size),
                        Image.open(tex / 'fuzz.png'),
                    ),
                )
                z.writestr('texture/Head_SRMF.png', encode(srmf, 'png'))
                height = tex / 'displacement.png'
                if height.is_file():
                    z.write(height, 'texture/Head_Displacement.png')
                    z.write(geo.ROOT / 'unreal/KARTAT.md', 'texture/KARTAT.md')


def create(jid, kind, fmt, morph, resolution=4096):
    d = jobs.STATE / 'jobs' / jid
    cfg = jobs.load_json(d / 'capture.json')
    if not cfg or jobs.row(jid)['status'] != 'done':
        raise ValueError('Pää ei ole valmis.')
    if kind == 'cameras':
        return d / 'cameras.json'
    if kind != 'glb' and morph:
        raise ValueError('Ilmeet ovat saatavilla vain GLB-muodossa.')
    ext = {'glb': 'glb', 'obj': 'zip', 'metahuman': 'zip', 'fbx': 'fbx'}[kind]
    pbr = cfg['texture'] == 'pbr'
    tid = cfg['texture_id']
    if resolution == 8192 and fmt != 'none' and kind != 'fbx':
        tid = next(
            (
                x['id']
                for x in textures.history(jid)[0]
                if x.get('enhancedFrom') == tid and x['mesh'] == 0
            ),
            None,
        )
        if not tid:
            raise ValueError('Luo ensin 8K-tekstuuri.')
    tex = textures.folder(tid)
    with lock:
        if kind == 'fbx':
            out = d / 'cameras.fbx'
            if not (d / 'camera-check').exists():
                blender('heads/cameras.py', d)
                (d / 'camera-check').write_text('ok')
            return out
        dest = d / 'downloads' if tid == cfg['texture_id'] else d / ('downloads-8k-' + tid)
        dest.mkdir(exist_ok=True)
        # Keep previous downloads intact. v3 binds blink shapes to both full rims.
        out = dest / f'{kind}-{fmt}{"-arkit-v3" if morph else ""}.{ext}'
        tmp = out.with_suffix('.tmp')
        if fmt != 'none':
            textures.color(tid, 'face')
            if pbr:
                for key, digest in jobs.load_json(tex / 'face.json')['maps'].items():
                    if geo.sha(tex / (key + '.png')) != digest:
                        raise ValueError('PBR-kartta on muuttunut.')
            if kind != 'metahuman':
                materials(d, tex, cfg['cleanup'])
        dependencies = [
            d / '0/head.obj',
            d / 'parts.npz',
            Path(__file__),
            geo.ROOT / 'studio/blink.py',
        ]
        if fmt != 'none':
            dependencies.extend([tex / 'face.png', tex / 'face.json'])
        stamp = out.with_suffix('.sha256')
        key = ':'.join(geo.sha(p) for p in dependencies)
        if out.exists() and stamp.exists() and stamp.read_text() == key + ':' + geo.sha(out):
            return out
        if kind == 'glb':
            write_glb(tmp, d, tex, pbr, fmt, cfg['cleanup'], morph)
        if kind == 'obj':
            write_obj(tmp, d, tex, pbr, fmt, cfg['cleanup'])
        if kind == 'metahuman':
            write_ue(tmp, d, tex, pbr, fmt)
        if fmt != 'none':
            if kind == 'glb':
                record = artifacts.glb_skin(tmp.read_bytes())
            else:
                with zipfile.ZipFile(tmp) as z:
                    record = artifacts.image_record(z.read('texture/Head_Color.' + fmt))
            if (
                record['resolution'] != artifacts.dimensions(tex / 'face.png')
                or record['format'] != ('PNG' if fmt == 'png' else 'JPEG')
                or (fmt == 'png' and record['sha256'] != geo.sha(tex / 'face.png'))
            ):
                raise ValueError('Ladattava väri ei vastaa karttaa.')
        tmp.replace(out)
        stamp.write_text(key + ':' + geo.sha(out))
        return out
