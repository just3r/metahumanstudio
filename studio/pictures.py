import io
import json
import uuid
from PIL import Image, ImageOps

LIMIT = 16 * 1024 * 1024
UPLOAD_PIXELS = 32_000_000
# Internal, generated 8K materials are larger than permitted uploads.
Image.MAX_IMAGE_PIXELS = 8192**2


def decode(raw):
    if not raw or len(raw) > LIMIT:
        raise ValueError('Kuvan enimmäiskoko on 16 Mt.')
    try:
        with Image.open(io.BytesIO(raw), formats=('PNG', 'JPEG', 'WEBP')) as im:
            w, h = im.size
            if (
                min(w, h) < 96
                or w * h > UPLOAD_PIXELS
                or max(w, h) > 16384
                or getattr(im, 'is_animated', False)
            ):
                raise ValueError(
                    'Kuvan koon on oltava vähintään 96 × 96 ja enintään 32 megapikseliä.'
                )
            im.load()
            clean = ImageOps.exif_transpose(im)
            clean = clean.convert(
                'RGBA' if 'A' in clean.getbands() or 'transparency' in clean.info else 'RGB'
            )
            clean.info.clear()
            return clean
    except (OSError, SyntaxError, Image.DecompressionBombError) as e:
        raise ValueError('Tiedosto ei ole ehjä PNG-, JPEG- tai WebP-kuva.') from e


def suggestion(w, h):
    size = min(w, h)
    x, y = (w - size) // 2, (h - size) // 2
    if w / h >= 3.5:
        size = min(h, w // 5)
        x, y = (w // 5 - size) // 2, (h - size) // 2
    if h / w >= 3.5:
        size = min(w, h // 5)
        x, y = (w - size) // 2, (h // 5 - size) // 2
    return dict(x=x, y=y, size=size)


def upload(raw, root):
    im = decode(raw)
    iid = uuid.uuid4().hex
    folder = root / iid
    folder.mkdir()
    (folder / 'original').write_bytes(raw)
    im.save(folder / 'source.png')
    w, h = im.size
    meta = dict(id=iid, w=w, h=h, crop=suggestion(w, h))
    im.thumbnail((2400, 2400))
    im.save(folder / 'small.png')
    (folder / 'meta.json').write_text(json.dumps(meta))
    return meta


def render_crops(folder, crops, dest):
    if 'front' not in crops or set(crops) - {'front', 'side', 'angle'}:
        raise ValueError('Valitse etukuva.')
    with Image.open(folder / 'source.png') as im:
        for key, crop in crops.items():
            x, y, s = (crop[k] for k in ('x', 'y', 'size'))
            # Narrow phone captures can place the face close to a vertical edge.
            # Reflect only the missing margin, keeping the real face at original scale.
            pad = int(s * 0.15) if im.height > im.width else 0
            if (
                s > min(im.size)
                or x < -pad
                or y < 0
                or s < 64
                or x + s > im.width + pad
                or y + s > im.height
            ):
                raise ValueError('Rajaus on kuvan ulkopuolella tai liian pieni.')
            name = 'input' if key == 'front' else key
            out = im.crop((x, y, x + s, y + s))
            if x < 0:
                out.paste(
                    ImageOps.mirror(im.crop((0, y, min(8, -x), y + s))).resize((-x, s)), (0, 0)
                )
            if x + s > im.width:
                width = x + s - im.width
                out.paste(
                    ImageOps.mirror(im.crop((im.width - min(8, width), y, im.width, y + s))).resize(
                        (width, s)
                    ),
                    (s - width, 0),
                )
            out.save(dest / f'{name}.png')
