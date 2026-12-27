"""Reproject visible photo texels onto the original, unsplit TOPOS UV layout."""

import json
import shutil
import sys
import time
from pathlib import Path

import cv2 as cv
import numpy as np
from PIL import Image

from studio import geometry as geo
from studio import skin
from studio.search import measured as camera_weights
from tools.heads.observe import progress
from tools.heads.ear_skin import ear_surface, registration
from tools.heads.neck_skin import project_neck
from tools.heads.nostrils import alar_color, repair as repair_nostrils
from tools.heads.lid_skin import repair as repair_lids
from tools.heads.pigment import Evidence, upper_lids
from tools.heads.solve import project
from tools.phase3.fit import OFFSET, PIVOT, rot

S = 4096
cv.setNumThreads(5)


def rgb(path):
    return np.array(Image.open(path).convert('RGB')).astype('f')


def blur(a, s):
    return cv.GaussianBlur(a, (0, 0), s)


def light_fields(d, views):
    # This optional field is in photo coordinates. Reused jobs may have new crops.
    path = d / 'experts' / 'delight.npz'
    if not path.is_file():
        return None
    with np.load(path, allow_pickle=False) as data:
        field = data['gain']
        hashes = data['sha256']
    if field.shape != (views, 512, 512) or not np.isfinite(field).all():
        return None
    if list(hashes) != [geo.sha(d / f'image{i}.png') for i in range(views)]:
        return None
    return field.clip(-0.025, 0.025)


def lid_lining(colors, weights, xyz, mask):
    """Fill unobserved, black eyelid returns on the two small TOPOS UV islands."""
    x, y, z = xyz
    side = len(mask)
    repaired = 0
    for sign in (-1, 1):
        area = (
            np.s_[int(0.075 * side) : int(0.134 * side), : int(0.05 * side)]
            if sign < 0
            else np.s_[int(0.075 * side) : int(0.134 * side), int(0.95 * side) :]
        )
        # UV and 3D checks exclude the face, eyelashes in the photo and brows.
        use = mask[area] & (sign * x[area] > 1.2) & (sign * x[area] < 5.45)
        use &= (abs(y[area] - 6.85) < 1.55) & (z[area] > 5.2)
        use &= weights[area] < 0.035
        if not use.any():
            continue
        samples = (
            (abs(x[::5, ::5] - 3.2 * sign) < 1.3)
            & (abs(y[::5, ::5] - 5.5) < 0.48)
            & (z[::5, ::5] > 7.0)
            & (weights[::5, ::5] > 0.1)
        )
        if samples.sum() < 30:
            continue
        skin_rgb = np.median(colors[::5, ::5][samples], axis=0)
        tone = skin_rgb * [0.68, 0.53, 0.56]
        patch = colors[area][use]
        amount = np.clip(
            (0.46 * skin_rgb.mean() - patch.mean(axis=1)) / (0.32 * skin_rgb.mean() + 0.01), 0, 1
        )
        colors[area][use] = patch + (tone - patch) * amount[:, None]
        repaired += int(np.count_nonzero(amount))
    return repaired


def save(path, a):
    a = np.rint(a).clip(0, 255).astype('uint8')
    if a.ndim == 3:
        a = cv.cvtColor(a, cv.COLOR_RGB2BGR)
    if not cv.imwrite(str(path), a, [cv.IMWRITE_PNG_COMPRESSION, 3]):
        raise OSError(str(path))


def main(d):
    start = time.monotonic()
    cfg = json.loads((d / 'capture.json').read_text())
    out = Path('state/textures') / cfg['texture_id']
    cleanup = cfg['cleanup']
    pbr = cfg['texture'] == 'pbr'
    cams = np.load(d / 'solution.npz')['cams']
    views = json.loads((d / 'measured.json').read_text())['views']
    layout = camera_weights(views, primary=0, cameras=cams)
    adaptive = all('pose' in row for row in views)
    view_weights = np.asarray(layout['weights']) if adaptive else np.ones(len(cams))
    mass = []
    lighting = light_fields(d, len(cams)) if pbr and cleanup else None
    fine = cfg['quality'] in ('max', 'ultra') and pbr and cleanup
    lamps = np.load(d / 'lighting.npy', allow_pickle=False) if fine else None
    detail_report = None
    tone_report = None
    duct_samples = 0
    lining = 0
    nasal = []
    wing = []
    lid_skin = {}
    obj = d / '0/head.obj'
    v, n, _, _, tri, _ = geo.validate(obj)
    v -= OFFSET
    point, st, fts, _ = skin.layout()
    fts = fts.copy()
    a, b, c = st[fts].transpose(1, 0, 2)
    flip = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) > (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    fts[flip] = fts[flip, ::-1]
    atlas = np.c_[st * S - 0.5, np.ones(len(point))]

    def uvmap(values):
        return geo.raster(atlas, fts, S, values[point])[1]

    x, y, z = [uvmap(coord) for coord in v.T]
    mask, left, right, pairs = skin.seams(S)
    colors = np.zeros((S, S, 3), 'f')
    weights = np.zeros((S, S), 'f')
    light_uv = np.zeros_like(weights) if lighting is not None else None
    evidence = Evidence(S) if pbr and cleanup else None
    pigment = None
    stats = []
    # Prefer the highest sampling density where registration differences blur freckles.
    ear_weight = np.zeros_like(weights)
    map_path = d / 'ear-alignment.json'
    alignment = json.loads(map_path.read_text()) if cleanup and map_path.exists() else []
    auricle = uvmap(ear_surface(v, tri)) if alignment else None
    ear_stats = []
    with Image.open(d / 'image0.png') as first:
        first_scale = min(2048, first.width) / 384
    if adaptive:
        first_scale = np.median([min(2048, r['crop']['size']) / 384 for r in views])
    fields, overlap = None, None
    # Keep a geometric mask before appearance filtering. The fill ratio is a
    # separate blend weight over what each camera could geometrically see.
    visible_uv = []
    if cfg.get('overlap_tone') and cleanup and len(cams) > 1:
        from tools.heads.photometry import overlap_fields

        fields, overlap = overlap_fields(d, v, cams, tri)
    for i, c in enumerate(cams):
        progress(d, f'Projisoidaan näkyvä iho {i + 1}/{len(cams)}')
        photo = rgb(d / f'image{i}.png')
        if len(photo) > 2048:
            photo = cv.resize(photo, (2048, 2048), interpolation=cv.INTER_AREA)
        s = len(photo) / 384
        observations = [row for row in alignment if row['view'] == i]
        field = registration(observations) if observations else None
        region = np.array(Image.open(d / f'mask{i}.png'))
        if evidence is not None:
            dermis = np.isin(region, [1, 7, 8, 10, 14]).astype('f')
        ear = np.isin(region, [7, 8]).astype('uint8')
        if cleanup:
            allow = np.isin(region, [1, 2, 3, 7, 8, 10, 12, 13, 14]).astype('uint8')
            valid = blur(cv.erode(allow, np.ones((4, 4), 'uint8')).astype('f'), 3)
            skin_edge = np.isin(region, [1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13, 14]).astype(
                'uint8'
            )
            valid *= np.clip((cv.distanceTransform(skin_edge, cv.DIST_L2, 5) - 5) / 32, 0, 1)
            # A wide generic hair exclusion erased almost the entire auricle.
            ear = blur(np.clip((cv.distanceTransform(ear, cv.DIST_L2, 5) - 1) / 8, 0, 1), 1.5)
            valid = np.maximum(valid, ear * 0.94)
        else:
            valid = np.ones_like(region, dtype='f')
        if fields is not None and np.any(fields[i]):
            gain = cv.resize(fields[i], (len(photo), len(photo)), interpolation=cv.INTER_LINEAR)
            skin_mask = cv.resize(blur((region == 1).astype('f'), 5), (len(photo), len(photo)))
            photo = (
                skin.srgb(
                    skin.linear(photo.clip(0, 255) / 255) * np.exp(gain * skin_mask[:, :, None])
                )
                * 255
            )
        if lamps is not None:
            from tools.heads.photometry import correct_photo

            photo = correct_photo(photo, v, n, c, tri, lamps[i], region)
        if pbr:
            sel = cv.resize((region == 1).astype('uint8'), (len(photo), len(photo))) > 0
            mean = np.median(photo[sel], 0) if sel.any() else np.median(photo, axis=(0, 1))
            if i == 0:
                skin_color = mean
            low = cv.resize(blur(cv.resize(photo, (256, 256)), 13), (len(photo), len(photo)))
            if cleanup:
                # Remove broad illumination gently. Preserve local hue and luminance variation.
                detail = np.clip(photo - blur(photo, max(0.9, s * 1.25)), -18, 18)
                photo += 0.16 * (mean - low) + 0.47 * (skin_color - mean) + 0.32 * detail
            else:
                photo = photo + 0.36 * (mean - low) + 0.72 * (skin_color - mean)
        if observations:
            # Keep the small contrast changes in the concha and the rim. Use
            # original colour only inside a confident ear mask, away from hair.
            wt_photo = cv.resize(ear * field[:, :, 2], (len(photo), len(photo)))
            local = np.clip(photo - blur(photo, max(1.3, s * 3.5)), -22, 22)
            photo += wt_photo[:, :, None] * (0.18 * local - 1.5)
        R = rot(c).astype('f')
        pos = np.c_[project(v, c) * 3, (v - PIVOT) @ R[2]]
        dep = geo.raster(pos, tri, 1152)[0]
        nz = uvmap(n @ R[2])
        total = aligned = 0
        if cleanup:
            visible_uv.append(np.zeros((S, S // 8), dtype='uint8'))
        mass.append(0.0)
        # Primary colour only gets a modest preference on a frontal image.
        # Grazing parts of a cheek still come from the best facing camera.
        photo_weight = view_weights[i]
        if adaptive and i == 0:
            photo_weight *= 1 + 0.65 * np.exp(-0.5 * (np.hypot(c[0], c[1]) / 19) ** 2)
        for line in range(0, S, 128):
            r = slice(line, line + 128)
            w, h, q = [
                R[k, 0] * x[r] + R[k, 1] * (y[r] - 4) + R[k, 2] * (z[r] - 7) for k in range(3)
            ]
            den = np.maximum(0.15, 1 - q * float(c[3] / c[6]))
            u = (w * float(c[3]) + float(c[4] - c[7])) / den + float(c[7])
            t = (-h * float(c[3]) + float(c[5] - c[8])) / den + float(c[8])
            visible = cv.remap(dep, u * 3, t * 3, cv.INTER_NEAREST, borderValue=-999)
            wt = np.clip((nz[r] - 0.12) / 0.88, 0, 1) ** 3 * np.clip(
                1 - abs(q - visible) / 0.22, 0, 1
            )
            if cleanup:
                visible_uv[-1][r] = np.packbits((wt > 0.02) & mask[r], axis=1)
            # Visibility uses the geometric projection. Only change the
            # sampling position for texels physically on a visible ear.
            if field is not None:
                roi = (auricle[r] > 0) & (wt > 0)
                if roi.any():
                    delta = cv.remap(field, u * (512 / 384), t * (512 / 384), cv.INTER_LINEAR)
                    du, dv, strength = delta[roi].T
                    support = auricle[r][roi]
                    u[roi] += du * support
                    t[roi] += dv * support
                    strength *= support
                    aligned += int((strength > 0.4).sum())
                    wt[roi] *= 1 + strength * (1.5 if abs(c[0]) > 60 else 0.9)
            wt *= cv.remap(valid, u * (512 / 384), t * (512 / 384), cv.INTER_LINEAR)
            if cleanup:
                quality = np.clip(s / first_scale, 0.42, 2.2)
                wt *= (
                    mask[r]
                    * quality**1.65
                    * photo_weight
                    * (2.65 if not adaptive and i == 0 else 1)
                )
                ear_weight[r] += wt * cv.remap(
                    ear, u * (512 / 384), t * (512 / 384), cv.INTER_LINEAR
                )
            else:
                wt *= (
                    mask[r]
                    * min(2, s) ** 0.7
                    * photo_weight
                    * (1.55 if not adaptive and i == 0 else 1)
                )
            mass[i] += float(wt.sum(dtype=np.float64))
            sample = cv.remap(photo, u * s, t * s, cv.INTER_CUBIC)
            if evidence is not None:
                evidence.add(r, dermis, wt, sample, u, t)
            colors[r] += sample * wt[:, :, None]
            if lighting is not None:
                # Project the scalar correction with exactly the same visibility and weights.
                gain = cv.remap(lighting[i], u * (512 / 384), t * (512 / 384), cv.INTER_LINEAR)
                light_uv[r] += wt * gain
            weights[r] += wt
            total += int((wt > 0.02).sum())
        stats.append(total)
        ear_stats.append(aligned)
    progress(d, 'Luodaan 4K-kartat ja tarkistetaan UV-saumat')
    colors /= np.maximum(weights, 0.00001)[:, :, None]
    if evidence is not None:
        evidence.finish(colors, weights)
    coverage = (weights > 0.02) & mask
    if not cleanup:
        neck_stats = project_neck(
            d, v, n, tri, cams, mask, (x, y, z), colors, cleanup, view_weights, coverage
        )
    Image.fromarray(coverage).save(out / 'coverage.png')
    fill_fraction = None
    view_fill = []
    save(out / 'raw.png', colors)
    X = abs(x)
    lips = np.exp(-((x / 2.5) ** 4 + (y / 1.03) ** 4)) * np.clip(z - 6, 0, 1)
    eye = np.exp(-(((X - 3.32) / 1.67) ** 4 + ((y - 6.86) / 1.04) ** 4)) * np.clip(z - 5, 0, 1)
    nose = np.exp(-0.5 * ((x / 1.5) ** 2 + ((y - 3.5) / 2.7) ** 2)) * np.clip(z - 6, 0, 1)
    if cleanup:
        if (d / 'prior.png').is_file():
            base = cv.resize(rgb(d / 'prior.png'), (S, S), interpolation=cv.INTER_CUBIC)
        else:
            base = np.broadcast_to(skin_color, (S, S, 3)).copy()
            base += lips[:, :, None] * [4, -27, -21]
        conf = blur(np.clip(weights / 0.24, 0, 1), 3) * np.clip(weights / 0.04, 0, 1)
        ear_conf = np.clip(ear_weight / 0.13, 0, 1) * np.clip((X - 6.25) / 0.95, 0, 1)
        ear_conf *= np.clip((2.3 - z) / 1.5, 0, 1) * np.clip((y - 0.3) / 0.9, 0, 1)
        del ear_weight
        if (d / 'prior.png').is_file():
            # Match the neural fill to the observed skin, without recolouring the photos.
            site = (weights > 0.44) & (X < 5.2) & (y > 1) & (y < 10) & (eye < 0.1) & (z > 5)
            if site.sum() > 900:
                tint = np.median((colors[site][::12] - base[site][::12]), axis=0)
                base += np.clip(tint, -25, 25) * 0.76
            conf *= 0.94 - 0.43 * eye - 0.18 * lips
            # Feather towards the neural atlas before the forehead, neck, and photo edge.
            conf *= np.clip((13.4 - y) / 3.3, 0, 1) * np.clip((y + 5.0) / 2.3, 0, 1)
            conf *= np.clip((7.75 - X) / 1.45, 0, 1)
            if alignment:
                # The outer edge can project onto hair and cast shadows on
                # the scalp. Let the neural prior cover the hidden surface.
                behind = np.clip((X - 5.3) / 0.65, 0, 1) * np.clip((2.05 - z) / 1.5, 0, 1)
                behind *= np.clip((z + 5.5) / 2, 0, 1) * np.clip((y + 0.25) / 1.6, 0, 1)
                behind *= np.clip((9.5 - y) / 2.5, 0, 1)
                conf *= 1 - behind * (1 - auricle)
                ear_conf *= auricle
                del behind
            conf = np.maximum(conf, (0.90 if alignment else 0.82) * ear_conf)
            conf = blur(conf, 5) * np.clip(weights / 0.06, 0, 1)
            conf *= 1 - 0.88 * lips * np.exp(-((y / 0.3) ** 2))
        if light_uv is not None:
            # Keep the raw atlas and fill colour unchanged. Preserve RGB ratios.
            light_uv /= np.maximum(weights, 0.00001)
            colors *= 1 + light_uv[:, :, None]
        fill_fraction = 1.0 - float(conf[mask].mean())
        for packed in visible_uv:
            support = np.unpackbits(packed, axis=1).view(bool)
            view_fill.append(1.0 - float(conf[support].mean()) if support.any() else None)
        visible_uv.clear()
        Image.fromarray(np.rint(conf.clip(0, 1) * 255).astype('uint8')).save(out / 'confidence.png')
        colors = base + (colors - base) * conf[:, :, None]
        del base
        nasal = repair_nostrils(
            colors, (x, y, z), v, point, st, None if (d / 'prior.png').is_file() else weights
        )
        wing = alar_color(colors, v, point, st)
        lid_skin = repair_lids(colors, (x, y, z), v, point, st)
        if (d / 'experts/eye-fit.json').is_file() or (d / 'experts/eyes.npz').is_file():
            lining = lid_lining(colors, weights, (x, y, z), mask)
        progress(d, 'Projisoidaan näkyvä kaulan iho ja solisluiden alue')
        neck_stats = project_neck(
            d, v, n, tri, cams, mask, (x, y, z), colors, cleanup, view_weights
        )
        guide = None
        if fine and cfg.get('skin_detail', 'classic') != 'classic':
            from tools.heads.skin_detail import transfer

            progress(d, 'Siirretään etukuvan ihon yksityiskohdat UV-karttaan')
            guide = None
            if cfg['skin_detail'] == 'guide':
                path = d / 'skin-guide.png'
                if geo.sha(path) != cfg['guide_sha']:
                    raise ValueError('Ihon apukuva on muuttunut.')
                guide = rgb(path)
            primary = rgb(d / 'image0.png')
            if len(primary) > 3072:
                primary = cv.resize(primary, (3072, 3072), interpolation=cv.INTER_AREA)
            detail_report = transfer(
                colors,
                (x, y, z),
                mask,
                v,
                tri,
                uvmap(n @ rot(cams[0])[2]),
                cams[0],
                primary,
                np.asarray(Image.open(d / 'mask0.png')),
                guide,
            )
            if guide is not None and not detail_report['guide']:
                raise ValueError('Apukuvan kohdistus ei onnistunut. Käytä alkuperäistä etukuvaa.')
        if cfg.get('match_tone') and pbr:
            from tools.heads.skin_tone import match, ducts

            progress(d, 'Sovitetaan ihon sävyt etukuvaan')
            primary = rgb(d / 'image0.png')
            labels = np.asarray(Image.open(d / 'mask0.png'))
            tone_report = match(
                colors,
                (x, y, z),
                mask,
                v,
                tri,
                uvmap(n @ rot(cams[0])[2]),
                cams[0],
                primary,
                labels,
                guide,
                auricle,
            )
            if cfg.get('refine_lids') and (d / 'experts/eyes.npz').exists():
                duct_samples = ducts(colors, (x, y, z), mask, v, point, primary, labels)
        if evidence is not None:
            progress(d, 'Erotetaan ihon sävyt valokuvien varjoista')
            pigment = evidence.correct(colors, light_uv)
            pigment['lids'] = upper_lids(colors, (x, y, z), v, point, st)
            if fine:
                from tools.heads.pigment import residual_shadows

                progress(d, 'Tarkistetaan nenän ja silmänalusten varjot UV-värikartasta')
                pigment['residual_shadows'] = residual_shadows(
                    colors, evidence.skin, evidence.moment, mask
                )
            from tools.heads.neck_skin import remove_shadows
            progress(d, 'Poistetaan kaulan väriin jääneet leuan ja hiusten varjot')
            pigment['neck_shadows'] = remove_shadows(colors, (x, y, z), mask)
            del evidence, light_uv
        # Bleed into the unused UV gutter without touching unobserved raw pixels.
        _, labels = cv.distanceTransformWithLabels(
            (~mask).astype('uint8'), cv.DIST_L2, 5, labelType=cv.DIST_LABEL_PIXEL
        )
        colors[~mask] = colors[mask][labels[~mask] - 1]

    def seam(tex):
        return float(np.mean(abs(skin.sample_map(tex, left) - skin.sample_map(tex, right))) / 255)

    before = seam(colors)
    if cleanup:
        # Equalise the two edges by matched geometric position.
        delta = (skin.sample_map(colors, right) - skin.sample_map(colors, left)) * 0.5
        fix = np.zeros_like(colors)
        wt = np.zeros_like(x)
        for pts, sgn in [(left, 1), (right, -1)]:
            ix, iy = np.rint(pts).astype(int).clip(0, S - 1).T
            np.add.at(fix, (iy, ix), delta * sgn)
            np.add.at(wt, (iy, ix), 1)
        colors += blur(fix, 4) / np.maximum(0.05, blur(wt, 4))[:, :, None]
        del fix, wt
    save(out / 'base.png', colors)
    maps = {}
    if pbr:
        rng = np.random.default_rng(1286)

        def noise(scale):
            return cv.resize(
                rng.standard_normal((S // scale, S // scale), dtype=np.float32),
                (S, S),
                interpolation=cv.INTER_CUBIC,
            )

        pores = blur(np.minimum(noise(4) + 0.48 * noise(2) - 0.5, 0), 0.88)
        relief = (
            (0.56 * (pores - blur(pores, 2.7)) + 0.13 * noise(2) + 0.18 * noise(9))
            * (1 - 0.55 * eye)
            * (1 - 0.7 * lips)
        )
        luminance = cv.cvtColor(colors, cv.COLOR_RGB2GRAY)
        relief += np.clip((luminance - blur(luminance, 3.8)) * 0.028, -0.45, 0.45)
        if fine:
            # Combine observed medium bands with a weaker synthetic pore prior.
            # Fade to neutral along UV cuts, cavities and filled-in areas.
            trust = np.clip(weights * 5, 0, 1) * np.clip(
                cv.distanceTransform(mask.astype('uint8'), cv.DIST_L2, 3) / 14, 0, 1
            )
            trust *= np.clip(1 - 0.8 * eye - 0.55 * lips, 0, 1)
            measured = np.tanh((blur(luminance, 1.9) - blur(luminance, 8.0)) / 10)
            relief = (0.58 * relief + 0.41 * measured) * trust
            height = np.rint(32768 + 32767 * np.clip(relief * 0.77, -1, 1)).astype('uint16')
            path = out / 'displacement.png'
            if not cv.imwrite(str(path), height, [cv.IMWRITE_PNG_COMPRESSION, 3]):
                raise OSError(str(path))
            maps['displacement'] = geo.sha(path)
            del height, trust, measured
        dy, dx = np.gradient(blur(relief, 0.81))
        normal = np.stack([-dx * 0.45, dy * 0.45, np.ones_like(dx)], axis=-1)
        normal /= np.linalg.norm(normal, axis=2, keepdims=True)
        for name, value in [
            ('roughness', 138 + 4 * noise(15) + 8 * relief - 22 * nose - 33 * lips - 12 * eye),
            ('scatter', 126 + 21 * nose + 45 * lips),
            ('specular', 100 + 26 * nose + 30 * lips - 6 * relief),
            ('fuzz', 36 * (1 - lips) * (1 - eye) * (1 - nose)),
            ('normal', 127.5 + 127.5 * normal),
        ]:
            path = out / (name + '.png')
            save(path, value)
            maps[name] = geo.sha(path)
        colors += relief[:, :, None] * (
            3.1 if cleanup else np.minimum(3.1, weights * 12)[:, :, None]
        )
    save(out / 'face.png', colors)
    shutil.copyfile(d / 'input.png', out / 'input.png')
    summary = dict(
        uv_sha256=skin.topology(),
        resolution=[S, S],
        color_space='sRGB',
        seam_edges=pairs,
        overlap=overlap,
        **skin.atlas_metrics(out, projected=True, cleanup=cleanup),
        legacy_seam='Multiview intermediate sRGB MAE / 255 before seam correction and after pores',
        coverage=float(coverage.sum() / mask.sum()),
        fill_fraction=fill_fraction,
        view_coverage=[float(n / mask.sum()) for n in stats],
        view_fill=view_fill,
        lid_lining_pixels=lining,
        nostril_shadows=nasal,
        alar_color=wing,
        lid_skin=lid_skin,
        seam_linear_mae_raw=before,
        seam_linear_mae_base=seam(colors),
        views=len(cams),
        contributions=stats,
        ear_contributions=ear_stats,
        neck_contributions=neck_stats,
        maps=maps,
        **{k + '_sha256': geo.sha(out / (k + '.png')) for k in ('raw', 'base', 'face')},
    )
    if tone_report:
        summary['tone_match'] = tone_report
        summary['duct_samples'] = duct_samples
    if pigment is not None:
        summary['pigment'] = pigment
    if adaptive:
        # Store the realized weight after visibility and mask tests. These
        # fractions describe photo samples before neural fill, not UV area.
        summary['view_weights'] = view_weights.tolist()
        summary['sample_share'] = (np.array(mass) / max(sum(mass), 1e-10)).tolist()
        path = d / 'compare/summary.json'
        fit = json.loads(path.read_text())
        from tools.heads.ears import components

        ear_masks = []
        for i in range(len(cams)):
            with Image.open(d / f'mask{i}.png') as im:
                ear_masks.append([box.tolist() for box in components(np.asarray(im))])
        fit['photo_fit'] = dict(
            ear_masks=ear_masks,
            view_fill=view_fill,
            order=cfg.get('input_order', list(range(len(cams)))),
            pose=cams[:, :3].tolist(),
            shares=summary['sample_share'],
            texels=stats,
            neck=neck_stats,
            coverage=summary['coverage'],
            view_coverage=summary['view_coverage'],
            fill_fraction=fill_fraction,
            weights=summary['view_weights'],
            missing=layout['missing'],
            spread=layout['spread'],
            tone=bool(tone_report),
            auto=not (cfg.get('fixed_primary') or cfg.get('guide_sha')),
        )
        path.with_suffix('.tmp').write_text(json.dumps(fit, indent=2, allow_nan=False))
        path.with_suffix('.tmp').replace(path)
    if detail_report:
        summary['skin_detail'] = detail_report
    if lighting is not None:
        summary['opendelight'] = {
            'max_gain': float(np.max(np.abs(lighting))),
            'active_pixels_512': [int(np.count_nonzero(field)) for field in lighting],
        }
    for name in ('face', 'color'):
        (out / (name + '.json')).write_text(json.dumps(summary))
    skin.make_glb(obj, out / 'face.png', out / '0/face', geo.sha(obj))
    data = dict(
        id=cfg['texture_id'],
        job=d.name,
        mesh=0,
        geometry_sha256=geo.sha(obj),
        uv_sha256=skin.topology(),
        colors=summary,
        seed=2,
        steps=cfg.get('fill', {}).get('new_steps', 50 if (d / 'metrics.json').exists() else 0),
        fill=cfg.get('fill'),
        cfg=1.2,
        model='Local multiview ' + cfg['texture'],
        revision='2',
        lora_sha256=None,
        seconds=time.monotonic() - start,
    )
    for name in ('result', 'spec'):
        (out / (name + '.json')).write_text(json.dumps(data))
    print(data, flush=True)


if __name__ == '__main__':
    main(Path(sys.argv[1]))
