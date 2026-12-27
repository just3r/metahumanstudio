"""Read the encoded bytes that will be delivered. Do not infer size from a preset."""

import functools
import hashlib
import io
import json
import struct
import zipfile

from PIL import Image


def dimensions(source):
    with Image.open(source) as im:
        return list(im.size)


@functools.lru_cache(maxsize=512)
def _size(path, mtime_ns, size):
    return dimensions(path)


def variants(folder):
    result = {}
    for key in ('raw', 'base', 'face'):
        path = folder / (key + '.png')
        try:
            st = path.stat()
            result[key] = _size(path, st.st_mtime_ns, st.st_size)
        except OSError:
            continue
    return result


def digest(b):
    return hashlib.sha256(b).hexdigest()


def image_record(data):
    with Image.open(io.BytesIO(data)) as im:
        im.verify()
        return dict(resolution=list(im.size), sha256=digest(data), format=im.format)


def glb_skin(data):
    """Follow the head primitive's texture link even if image order changes."""
    try:
        magic, version, size, offset, tag = struct.unpack_from('<4sIII4s', data)
        if (magic, version, size, tag) != (b'glTF', 2, len(data), b'JSON'):
            raise ValueError('Virheellinen GLB.')
        doc = json.loads(data[20 : 20 + offset])
        length, tag = struct.unpack_from('<I4s', data, 20 + offset)
        start = 28 + offset
        if tag != b'BIN\0' or start + length != size:
            raise ValueError('Virheellinen GLB-puskuri.')

        def entry(field, index):
            if type(index) is not int or index < 0:
                raise ValueError('GLB-viite puuttuu.')
            return doc[field][index]

        primitive = doc['meshes'][0]['primitives'][0]
        material = entry('materials', primitive['material'])
        if material['name'] not in ('Skin', 'Head_Skin'):
            raise ValueError('Ihomateriaali puuttuu.')
        link = material['pbrMetallicRoughness']['baseColorTexture']
        if link.get('texCoord', 0) != 0 or 'TEXCOORD_0' not in primitive['attributes']:
            raise ValueError('UV0 puuttuu.')
        image = entry('images', entry('textures', link['index'])['source'])
        view = entry('bufferViews', image['bufferView'])
        pos = view.get('byteOffset', 0)
        end = pos + view['byteLength']
        if view['buffer'] != 0 or not 0 <= pos < end <= length:
            raise ValueError('Virheellinen GLB-kuva.')
        result = image_record(data[start + pos : start + end])
        if image['mimeType'] != 'image/' + result['format'].lower():
            raise ValueError('GLB-kuvan muoto ei täsmää.')
        return result
    except (IndexError, KeyError, TypeError, struct.error, OSError) as exc:
        raise ValueError('GLB-ihokartan sidonta on virheellinen.') from exc


def check_package(path, expected=None):
    with zipfile.ZipFile(path) as z:
        m = json.loads(z.read('manifest.json'))
        files = m['sha256']
        if expected is not None and m != expected:
            raise ValueError('Vientitiedot muuttuivat.')
        if sorted(z.namelist()) != sorted([*files, 'manifest.json']):
            raise ValueError('Vientipaketin sisältö ei vastaa luetteloa.')
        if files['head.obj'] != m['geometry_sha256']:
            raise ValueError('Väärä geometria.')
        for name, value in files.items():
            with z.open(name) as f:
                if hashlib.file_digest(f, 'sha256').hexdigest() != value:
                    raise ValueError(f'Tiedoston {name} tiiviste ei täsmää.')
        if 'texture' in m:
            t = m['texture']
            image = image_record(z.read('skin.png'))
            preview = glb_skin(z.read('preview.glb'))
            if (
                image != dict(sha256=t['sha256'], resolution=t['resolution'], format='PNG')
                or preview != image
                or preview != t['preview']['color']
                or t['preview']['downscaled']
            ):
                raise ValueError('ZIPin värikartta, koko tai GLB-sidonta ei täsmää.')
        return m


@functools.lru_cache(maxsize=256)
def legacy_notice(path, mtime_ns, size):
    try:
        with zipfile.ZipFile(path) as z:
            m = json.loads(z.read('manifest.json'))
            if 'texture' not in m:
                return None
            with z.open('skin.png') as f:
                actual = dimensions(f)
            return dict(resolution=actual, mismatch=actual != m['texture']['resolution'])
    except (OSError, KeyError, ValueError, zipfile.BadZipFile):
        return dict(unreadable=True)
