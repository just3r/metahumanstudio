import json
import shutil
import tempfile
from pathlib import Path
import subprocess
import threading
import uuid
import zipfile

from . import jobs, textures, artifacts
from .geometry import ROOT, sha, validate

lock = threading.Lock()
FILES = [
    'head.obj',
    'head.fbx',
    'fit.fbx',
    'view0.png',
    'view45.png',
    'view90.png',
    'validation.json',
    'roundtrip.json',
]
SCRIPTS = [
    '01_import.py',
    'verify_transfer.py',
    'measure_fit.py',
    '02_existing.py',
    '02_epic_cloud.py',
    '03_sequencer.py',
    '04_verify.py',
    '07_compare.py',
    'studio_ue.py',
    'OHJE.md',
]


def package(jid, selection=None):
    with lock, tempfile.TemporaryDirectory(dir=jobs.STATE) as tmp:
        work = Path(tmp)
        r = jobs.row(jid)
        seed = r['selected']
        if seed is None:
            raise ValueError('Valitse ensin versio.')
        binding = textures.history(jid)[1].get(seed)
        if selection and (
            seed != selection.get('mesh')
            or (binding or {}).get('texture') != selection.get('texture')
            or (binding and binding['variant'] != selection.get('variant'))
        ):
            raise ValueError('Valinta on muuttunut. Päivitä näkymä ja yritä uudelleen.')
        d = jobs.STATE / 'jobs' / jid
        folder = d / str(seed)
        identifier = uuid.uuid4().hex
        raw = d / f'topos/results/pred_mesh/input_seed{seed}_pred.obj'
        val = jobs.load_json(folder / 'validation.json')
        if (
            validate(raw)[-1]['raw_sha256'] != val['raw_sha256']
            or sha(folder / 'head.obj') != val['geometry_sha256']
        ):
            raise ValueError('Geometria on muuttunut.')
        shutil.copyfile(folder / 'head.obj', work / 'head.obj')
        with (jobs.STATE / 'logs' / f'{identifier}-blender.log').open('wb') as log:
            subprocess.run(
                [
                    ROOT / 'vendor/blender/blender',
                    '-b',
                    '--factory-startup',
                    '--disable-autoexec',
                    '--python-exit-code',
                    '1',
                    '--python',
                    ROOT / 'tools/fbx.py',
                    '--',
                    work,
                ],
                check=True,
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=140,
            )
        result = jobs.load_json(work / 'roundtrip.json')
        if not all(result[f]['passed'] for f in ('fit.fbx', 'head.fbx')):
            raise ValueError('FBX-tarkistus epäonnistui.')
        files = {f: (work if (work / f).exists() else folder) / f for f in FILES}
        if binding:
            tid, variant = binding['texture'], binding['variant']
            png, dest, spec = textures.paths(tid, jid, seed, variant, True)
            files['skin.png'] = png
            details = jobs.load_json(png.with_name('face.json'), {}) if variant == 'face' else {}
            if details.get('maps'):
                detail_names = ['normal', 'roughness', 'scatter']
                if 'displacement' in details['maps']:
                    detail_names.append('displacement')
                for name in detail_names:
                    path = png.with_name(name + '.png')
                    if sha(path) != details['maps'][name]:
                        raise ValueError('Ihon lisäkartta ei vastaa esikatselua.')
                    files['Detail/' + path.name] = path
                if all(k in details['maps'] for k in ('specular', 'fuzz')):
                    from PIL import Image, ImageOps

                    for key in ('specular', 'fuzz'):
                        if sha(png.with_name(key + '.png')) != details['maps'][key]:
                            raise ValueError('SRMF-lähde muuttunut.')
                    r, g, b = Image.open(files['Detail/normal.png']).split()
                    normal = work / 'Head_Normal.png'
                    Image.merge('RGB', (r, ImageOps.invert(g), b)).save(normal, compress_level=2)
                    files['Detail/Head_Normal.png'] = normal
                    packed = work / 'Head_SRMF.png'
                    Image.merge(
                        'RGBA',
                        (
                            Image.open(png.with_name('specular.png')),
                            Image.open(png.with_name('roughness.png')),
                            Image.new('L', r.size),
                            Image.open(png.with_name('fuzz.png')),
                        ),
                    ).save(packed, compress_level=2)
                    files['Detail/Head_SRMF.png'] = packed
                files['Detail/KARTAT.md'] = ROOT / 'unreal/KARTAT.md'

            files['preview.glb'] = dest / 'preview.glb'
            for script in ('05_skin.py', '05_normal.py', '05_srmf.py', '06_restore.py'):
                files[script] = ROOT / 'unreal' / script
        files.update({f: ROOT / 'unreal' / f for f in SCRIPTS})
        files['TOPOS-LICENSE.txt'] = ROOT / 'vendor/TOPOS/LICENSE'
        manifest = dict(
            schema=1,
            report_version=3,
            export_id=identifier,
            job=jid,
            seed=seed,
            geometry_sha256=val['geometry_sha256'],
            units='cm',
            axes='OBJ Y up, Z forward',
            validated=True,
            topos='581ad9e218cc7559072960ea44464014c808cef3',
            sha256={k: sha(p) for k, p in files.items()},
        )
        if binding:
            manifest['schema'] = 2
            manifest['texture'] = dict(
                id=tid,
                variant=variant,
                sha256=sha(png),
                uv_sha256=spec['uv_sha256'],
                seed=spec['seed'],
                steps=spec['steps'],
                cfg=spec['cfg'],
                resolution=artifacts.dimensions(png),
                preview=dict(
                    color=artifacts.glb_skin(files['preview.glb'].read_bytes()),
                    downscaled=False,
                    detail_resolution=[1536, 1536] if details.get('maps') else None,
                ),
                fill=spec.get('fill'),
                color_space='sRGB',
                model=spec['model'],
                revision=spec['revision'],
                lora_sha256=spec['lora_sha256'],
            )
            if (
                binding['variant'] == 'face'
                and not spec.get('fill')
                and (d / 'capture.json').exists()
            ):
                from .provenance import describe_fill

                cfg = jobs.load_json(d / 'capture.json')
                if cfg.get('texture_id') in (tid, spec.get('source_texture')):
                    manifest['texture']['fill'] = describe_fill(d, cfg)
            if 'Detail/Head_Normal.png' in files:
                manifest['texture']['unreal'] = dict(
                    normal='DirectX -Y, linear', srmf='R specular, G roughness, B 0, A fuzz, linear'
                )
            if details.get('maps'):
                manifest['texture'].update(
                    detail={name: details['maps'][name] for name in detail_names},
                    native_resolution=details.get('native', 1024),
                    views=details.get('views', 6),
                )
            if 'contributions' in spec['colors'] or spec.get('source_texture'):
                manifest['texture'].update(
                    views=spec['colors']['views'],
                    native_resolution=1024 if spec['steps'] else None,
                )
        path = folder / (identifier + '.zip')
        temp = work / 'pending.zip'
        with zipfile.ZipFile(temp, 'w', zipfile.ZIP_DEFLATED) as z:
            for name, p in files.items():
                z.write(p, name)
            z.writestr('manifest.json', json.dumps(manifest, indent=2))
        artifacts.check_package(temp, manifest)
        temp.replace(path)
        with jobs.db() as c:
            c.execute(
                'INSERT INTO exports VALUES (?,?,?,?,NULL)',
                (identifier, jid, seed, val['geometry_sha256']),
            )
            if binding:
                c.execute(
                    'INSERT INTO skin_exports VALUES(?,?,?,?)', (identifier, tid, variant, sha(png))
                )
        return path


def validate_evidence(report, manifest, manifest_sha):
    from unreal.verify_transfer import validate_report

    try:
        validate_report(report, manifest, manifest_sha)
    except (KeyError, TypeError, IndexError, AttributeError) as exc:
        raise ValueError('Vientiraportin näyttö tai kenttä puuttuu.') from exc


def reference_transfer():
    # An external test export has no job row in the user's database. Only the
    # installed manifest can register such a transfer, never an uploaded report.
    path = ROOT / 'unreal/reference.json'
    if not path.is_file():
        return None
    raw = path.read_bytes()
    m = json.loads(raw)
    saved = jobs.STATE / ('transfer-' + m['export_id'] + '.json')
    record = jobs.load_json(saved, None)
    if record:
        validate_evidence(record, m, artifacts.digest(raw))
    return dict(export=m['export_id'], report=record)


def accept_report(report):
    with jobs.db() as c:
        item = c.execute(
            'SELECT * FROM exports WHERE id=? AND sha=?',
            (report['export_id'], report['geometry_sha256']),
        ).fetchone()
        if not item:
            path = ROOT / 'unreal/reference.json'
            if not path.is_file():
                raise ValueError('Tuntematon vienti tai väärä geometrian tiiviste.')
            raw = path.read_bytes()
            manifest = json.loads(raw)
            validate_evidence(report, manifest, artifacts.digest(raw))
            dest = jobs.STATE / ('transfer-' + manifest['export_id'] + '.json')
            with lock:
                temp = dest.with_suffix('.tmp')
                temp.write_text(json.dumps(report))
                temp.replace(dest)
            return dict(transfer=manifest['export_id'])
        archive = jobs.STATE / 'jobs' / item['job'] / str(item['seed']) / (item['id'] + '.zip')
        if archive.exists():
            with zipfile.ZipFile(archive) as z:
                raw = z.read('manifest.json')
            manifest = json.loads(raw)
            if manifest.get('report_version') == 3:
                validate_evidence(report, manifest, artifacts.digest(raw))
        elif report.get('report_version') or len(item['id']) == 32 and report.get('imported'):
            raise ValueError('Alkuperäinen vientipaketti puuttuu.')
        skin = c.execute('SELECT sha FROM skin_exports WHERE id=?', (item['id'],)).fetchone()
        if (skin[0] if skin else None) != report.get('texture_sha256'):
            raise ValueError('Raportin värikartta ei vastaa vientiä.')
        if report.get('skin') and (
            not skin
            or not report['rig']
            or not report['assets'].get('skin', '').startswith('/Game/')
            or not all(report['tests'].get(k) == 'PASS' for k in ('color', 'lod', 'neck', 'reopen'))
        ):
            raise ValueError('Materiaalin tarkistukset puuttuvat.')
        if report['rig'] and not report['imported'] or report['animation'] and not report['rig']:
            raise ValueError('Raportin vaiheet ovat ristiriidassa.')
        for key, proof in [('imported', 'character'), ('rig', 'rigged'), ('animation', 'sequence')]:
            if report[key] and not report['assets'].get(proof, '').startswith('/Game/'):
                raise ValueError('Raportista puuttuu assetin polku.')
        c.execute('UPDATE exports SET report=? WHERE id=?', (json.dumps(report), item['id']))
        return dict(id=item['job'], seed=item['seed'])
