"""Lossless UV binding for TOPOS. Only the GLB renderer splits vertices at UV seams."""

import functools
import hashlib
import json
import struct
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

from .geometry import ambient, raster, sha, template, validate


def uv_hash(uv, idx):
    return hashlib.sha256(uv.astype('<f8').tobytes() + idx.astype('<i4').tobytes()).hexdigest()


def topology():
    _, uv, idx, *_ = template()
    return uv_hash(uv, idx)


@functools.lru_cache(maxsize=1)
def layout():
    v, uv, idx, *_ = template()
    corner = idx.reshape(-1, 2)
    point = np.full(len(uv), -1, dtype=np.int32)
    point[corner[:, 1]] = corner[:, 0]
    if point.min() < 0 or not np.array_equal(point[corner[:, 1]], corner[:, 0]):
        raise ValueError('UV-piste viittaa useaan kärkeen')
    tex = idx[:, :, 1]
    tri = np.ascontiguousarray(tex[:, [0, 1, 2, 0, 2, 3]].reshape(-1, 3))
    edges = np.stack([tex, np.roll(tex, 1, axis=1)], axis=-1).astype('<u2')
    st = uv.copy()
    st[:, 1] = 1 - st[:, 1]
    if not ((st >= 0).all() and (st <= 1).all()):
        raise ValueError('UV ylittää värikartan rajat')
    return point, st, tri, edges


@functools.lru_cache(maxsize=2)
def seams(size):
    """Sample both sides of UV cuts using geometric edge identity, not nearby islands."""
    point, st, tri, edges = layout()
    p = st * size - 0.5
    depth, _ = raster(np.c_[p, np.ones(len(st))], tri, size)
    mask = depth > 0
    table = {}
    pairs = []
    for face, center in zip(edges.tolist(), p[edges[:, :, 0]].mean(1)):
        for u, v in face:
            if point[u] > point[v]:
                u, v = v, u
            key = (point[u], point[v])
            if key in table:
                a, b, c = table.pop(key)
                if (a, b) != (u, v):
                    pairs.append(((a, b, c), (u, v, center)))
            else:
                table[key] = (u, v, center)

    def sample(edge, weights):
        a, b, c = edge
        x, y = p[a], p[b]
        normal = np.array([y[1] - x[1], x[0] - y[0]])
        normal *= np.sign((c - x) @ normal) / max(np.linalg.norm(normal), 1e-8)
        return x + (y - x) * weights + normal * 1.35

    left, right = [], []
    for e1, e2 in pairs:
        n = max(1, int(max(np.linalg.norm(p[b] - p[a]) for a, b, _ in (e1, e2)) * 2))
        w = ((np.arange(n) + 0.5) / n)[:, None]
        left.append(sample(e1, w))
        right.append(sample(e2, w))
    return mask, np.concatenate(left), np.concatenate(right), len(pairs)


def linear(rgb):
    return np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)


def srgb(rgb):
    x = rgb.clip(0, 1)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055)


def sample_map(img, xy):
    return np.stack(
        [
            ndi.map_coordinates(channel, xy[:, ::-1].T, order=1, mode='nearest')
            for channel in img.transpose(2, 0, 1)
        ],
        axis=1,
    )


def finish(folder, variant='base'):
    """Independent derived Base Color. Do not write to the model's raw prediction."""
    folder = Path(folder)
    if variant not in ('base', 'face'):
        raise ValueError('Tuntematon värikäsittely')
    with Image.open(folder / 'raw.png') as im:
        if im.mode != 'RGB' or im.width != im.height or im.width != 1024:
            raise ValueError('Odotettiin natiivia 1024 × 1024 RGB-karttaa.')
        rgb = np.asarray(im, dtype=np.float32) / 255
    n = len(rgb)
    mask, a, b, count = seams(n)
    distance, indices = ndi.distance_transform_edt(~mask, return_indices=True)
    colors = linear(rgb)

    def bleed(x):
        out = x.copy()
        margin = (distance > 0) & (distance <= 12)
        out[margin] = x[tuple(indices[:, margin])]
        return out

    def error(x):
        return float(np.abs(sample_map(x, a) - sample_map(x, b)).mean())

    filled = bleed(colors)
    before = error(filled)
    fix = np.zeros_like(filled)
    weight = np.zeros((n, n), np.float32)
    diff = sample_map(filled, b) - sample_map(filled, a)
    # The inset islands are the inner mouth and eye sockets. Extend the visible
    # lip and lid colour into them, never grey background onto the outer face.
    islands, _ = ndi.label(mask)
    face = 1 + int(np.bincount(islands.ravel())[1:].argmax())

    def main_side(xy):
        x, y = xy.round().astype(int).clip(0, n - 1).T
        return islands[y, x] == face

    gain = (0.48 * (1 + main_side(b).astype(float) - main_side(a).astype(float)))[:, None]
    if variant == 'base':
        gain = 0.48
    for xy, sign in [(a, gain), (b, gain - 0.96)]:
        xx, yy = xy.round().astype(int).clip(0, n - 1).T
        np.add.at(fix, (yy, xx), sign * diff)
        np.add.at(weight, (yy, xx), 1)
    fix = ndi.gaussian_filter(fix, (1.6, 1.6, 0))
    weight = ndi.gaussian_filter(weight, 1.6)
    strength = np.minimum(1, weight / 0.12)
    out = bleed((colors + fix * (strength / np.maximum(weight, 0.00001))[:, :, None]).clip(0, 1))
    after = error(out)
    if after > before:
        out = filled
        after = before
    result = np.rint(srgb(out) * 255).astype('uint8')
    png = folder / (variant + '.png')
    Image.fromarray(result).save(png)

    summary = dict(
        uv_sha256=topology(),
        resolution=[n, n],
        color_space='sRGB',
        edge_padding_px=12,
        correction='preserve-face' if variant == 'face' else 'symmetric',
        seam_edges=count,
        seam_pairs=len(a),
        seam_linear_mae_raw=before,
        seam_linear_mae_base=after,
        rgb_mean=rgb[mask].mean(0).tolist(),
        clipped_fraction=float((rgb[mask] >= 0.999).mean()),
        raw_sha256=sha(folder / 'raw.png'),
        **{variant + '_sha256': sha(png)},
    )
    summary.update(atlas_metrics(folder))
    summary['legacy_seam'] = 'Linear RGB before quantization and padding comparison'
    metadata = folder / ('color.json' if variant == 'base' else 'face.json')
    tmp = metadata.with_suffix('.tmp')
    tmp.write_text(json.dumps(summary, indent=2))
    tmp.replace(metadata)
    return summary


def make_glb(obj, texture, dest, expected):
    """Build glTF by hand to keep the exact PNG bytes, split normals and source UVs."""
    if sha(obj) != expected:
        raise ValueError('Geometria ei vastaa valittua versiota')
    v, n, uv, idx, tri, rep = validate(obj)
    if uv_hash(uv, idx) != topology():
        raise ValueError('UV-asettelu ei vastaa TOPOS-verkon asettelua')
    point, st, faces, edges = layout()
    centered = v - [0, 171.2, -0.69]
    ao = ambient(centered, n, tri)
    payload = bytearray()
    views = []
    attrs = []

    def add(data):
        offset = len(payload)
        payload.extend(data)
        views.append(dict(buffer=0, byteOffset=offset, byteLength=len(data)))
        payload.extend(b'\0' * (-len(payload) % 4))
        return len(views) - 1

    def attr(arr, kind, index=False):
        data = arr.astype('<u2' if index else '<f4')
        item = dict(
            bufferView=add(data.tobytes()),
            componentType=5123 if index else 5126,
            count=len(data),
            type=kind,
        )
        if not attrs:
            item.update(min=data.min(0).tolist(), max=data.max(0).tolist())
        attrs.append(item)
        return len(attrs) - 1

    attributes = {
        'POSITION': attr(centered[point] / 100, 'VEC3'),
        'NORMAL': attr(n[point], 'VEC3'),
        'TEXCOORD_0': attr(st, 'VEC2'),
        '_OCCLUSION': attr(ao[point], 'SCALAR'),
    }
    primitive = dict(
        attributes=attributes, indices=attr(faces.reshape(-1), 'SCALAR', True), material=0
    )
    view = add(texture.read_bytes())
    doc = dict(
        asset=dict(version='2.0', generator='MetaHuman Studio'),
        scene=0,
        scenes=[{'nodes': [0]}],
        nodes=[dict(mesh=0, name='head_lod0_mesh')],
        meshes=[dict(primitives=[primitive])],
        materials=[
            dict(
                name='Skin',
                pbrMetallicRoughness=dict(
                    baseColorTexture=dict(index=0), metallicFactor=0, roughnessFactor=0.65
                ),
            )
        ],
        textures=[dict(source=0)],
        images=[dict(bufferView=view, mimeType='image/png')],
        bufferViews=views,
        accessors=attrs,
        buffers=[dict(byteLength=len(payload))],
        extras=dict(geometry_sha256=expected, uv_sha256=topology(), texture_sha256=sha(texture)),
    )
    # The display copy carries compact tangent normals and a packed material.
    # R contains a scatter mask for Studio, G roughness, B zero metallic.
    if texture.name == 'face.png' and (texture.parent / 'face.json').is_file():
        detail = json.loads((texture.parent / 'face.json').read_text())
        if detail.get('maps'):
            from io import BytesIO

            def compact(name):
                p = texture.parent / (name + '.png')
                if sha(p) != detail['maps'][name]:
                    raise ValueError('Materiaalikartan tarkistussumma ei täsmää.')
                with Image.open(p) as im:
                    return im.resize((1536, 1536), Image.Resampling.LANCZOS)

            normal = compact('normal')
            packed = Image.merge(
                'RGB', (compact('scatter'), compact('roughness'), Image.new('L', normal.size))
            )
            for im in [normal, packed]:
                output = BytesIO()
                im.save(output, format='PNG', compress_level=3)
                doc['textures'].append(dict(source=len(doc['images'])))
                doc['images'].append(dict(bufferView=add(output.getvalue()), mimeType='image/png'))
            mat = doc['materials'][0]
            mat['normalTexture'] = dict(index=1, scale=0.84)
            mat['pbrMetallicRoughness'].update(
                roughnessFactor=1, metallicRoughnessTexture=dict(index=2)
            )
            doc['extras'].update(phase3=True)
            doc['buffers'][0]['byteLength'] = len(payload)
    chunk = json.dumps(doc, separators=(',', ':')).encode()
    chunk += b' ' * (-len(chunk) % 4)
    dest.mkdir(parents=True, exist_ok=True)
    tmp = dest / 'preview.tmp'
    tmp.write_bytes(
        struct.pack('<4sIII4s', b'glTF', 2, 28 + len(chunk) + len(payload), len(chunk), b'JSON')
        + chunk
        + struct.pack('<I4s', len(payload), b'BIN\0')
        + payload
    )
    edges.tofile(dest / 'edges.bin')
    tmp.replace(dest / 'preview.glb')


def paired_errors(rgb, left, right, coverage):
    """Require all four bilinear taps on both sides. A black tap can be valid."""
    valid = np.ones(len(left), bool)
    samples = []
    for xy in (left, right):
        x, y = np.floor(xy).astype(int).T
        w = xy - np.floor(xy)
        encoded = np.zeros((len(left), 3))
        decoded = np.zeros_like(encoded)
        for i, j in ((0, 0), (0, 1), (1, 0), (1, 1)):
            a, b = x + i, y + j
            valid &= (a >= 0) & (b >= 0) & (a < rgb.shape[1]) & (b < len(rgb))
            a, b = a.clip(0, rgb.shape[1] - 1), b.clip(0, len(rgb) - 1)
            valid &= coverage[b, a]
            tap = rgb[b, a, :3].astype(float) / 255
            weight = np.prod(np.where([i, j], w, 1 - w), axis=1)[:, None]
            encoded += tap * weight
            decoded += linear(tap) * weight
        samples.append((encoded, decoded))
    result = dict(total=len(left), pairs=int(valid.sum()), coverage=float(valid.mean()))
    for i, space in enumerate(('srgb', 'linear')):
        diff = np.abs(samples[0][i][valid] - samples[1][i][valid]).mean(1)
        result[space] = dict(
            mae=float(diff.mean()) if len(diff) else None,
            p95=float(np.percentile(diff, 95)) if len(diff) else None,
        )
    return result


def png_seams(path, coverage=None):
    """Fixed UV pairs and inset across resolutions. p95 over per-pair RGB MAE."""
    with Image.open(path) as im:
        size = im.width
        if im.height != size or im.mode != 'RGB':
            raise ValueError('Saumamittaus vaatii neliönmuotoisen RGB-kartan.')
        rgb = np.asarray(im)
    mask, _, _, edges = seams(size)
    _, left, right, _ = seams(4096)
    inset = 1.35 * size / 4096
    scale = size / 4096
    result = paired_errors(
        rgb,
        (left + 0.5) * scale - 0.5,
        (right + 0.5) * scale - 0.5,
        mask if coverage is None else mask & coverage,
    )
    return dict(result, resolution=[size, size], inset_px=inset, edges=edges, sha256=sha(path))


def atlas_metrics(folder, projected=False, cleanup=True):
    from .artifacts import variants

    sizes = variants(folder)
    metrics = {}
    for key in sizes:
        mask = None
        if projected and (not cleanup or key == 'raw'):
            if not (folder / 'coverage.png').exists():
                metrics[key] = dict(reason='Vanhan projektion peittomaski puuttuu.')
                continue
            with Image.open(folder / 'coverage.png') as im:
                mask = np.asarray(im) > 0
        metrics[key] = png_seams(folder / (key + '.png'), mask)
    return dict(variants=sizes, png_seams=metrics)
