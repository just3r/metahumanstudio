"""Portable report rules shared by the Editor and Studio. No network access."""

import hashlib
import re

RIG = ['bones', 'blendshapes', 'textures', 'cine', 'blueprint', 'movement']
MOTION = [
    'neck_shoulders',
    'gaze',
    'blink',
    'brows',
    'smile_asymmetry',
    'jaw_teeth_lips',
    'neutral',
    'stock',
    'lod0',
    'lod_up_down',
    'reopen_edit',
]
MAPS = ['color', 'lod', 'neck', 'reopen', 'deltas', 'same_light']
FLAGS = ['has_face_dna_blendshapes', 'has_high_resolution_textures']


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1048576), b''):
            h.update(chunk)
    return h.hexdigest()


def validate_report(r, manifest, manifest_sha):
    def require(ok):
        if not ok:
            raise ValueError('Raportin vientisidos tai näyttö puuttuu.')

    require(r.get('report_version') == 3 and r.get('manifest_sha256') == manifest_sha)
    require(
        r['export_id'] == manifest['export_id']
        and r['geometry_sha256'] == manifest['geometry_sha256']
        and r.get('texture_sha256') == manifest.get('texture', {}).get('sha256')
    )
    require(r['content'] == manifest['sha256'])
    m, a, manual, files = r['machine'], r['assets'], r['manual'], r['evidence']
    require(
        m['engine'] == r['engine']
        and bool(r['engine'])
        and isinstance(m['features'], dict)
        and isinstance(m['plugins'], dict)
        and 'core_data' in m
    )
    if m.get('measurements'):
        data = m['measurements']
        require(
            data['export_id'] == manifest['export_id']
            and data['scale'] == 1
            and data['units'] == 'mm'
        )
        for key in ('source_A', 'A_B'):
            if data[key]['goal'] == 'PASS':
                f = data[key]['face']
                require(0 <= f['median_mm'] < 1 and f['median_mm'] <= f['p95_mm'] < 3)
                for mesh in key.split('_'):
                    if mesh != 'source':
                        require(re.fullmatch(r'[0-9a-f]{64}', data['inputs'][mesh]))
    for k, value in manual.items():
        require(value in ('PASS', 'FAIL', 'unknown'))
        if value == 'PASS':
            item = files[k]
            require(
                re.fullmatch(r'[0-9a-f]{64}', item['sha256'])
                and item['bytes'] > 0
                and k in RIG + MOTION + MAPS + ['core', 'reopen_ab', 'audio']
                and re.fullmatch(
                    'evidence/' + re.escape(k) + r'\.(png|jpg|mov|mp4|webm)',
                    item['file'],
                    re.I,
                )
            )

    def passed(keys):
        return all(manual.get(k) == 'PASS' for k in keys)

    def assets(keys):
        return all(a.get(k, '').startswith('/Game/') for k in keys)

    if r['imported']:
        require(
            assets(['preset', 'source', 'isolated', 'character'])
            and len({a[k] for k in ('preset', 'isolated', 'character')}) == 3
        )
        for tag, asset in [('A', 'isolated'), ('B', 'character')]:
            row = m['fit'][tag]
            require(
                row['ok'] is True
                and row['reopened'] is True
                and row['asset'] == a[asset]
                and row['code'] != 'unknown'
                and row['units'] == 'cm'
                and row['route'] == 'fit.fbx / SkeletalMesh'
                and row['code']
                and row['source'] == a['source']
                and row['preset'] == a['preset']
                and row['sha256'] == manifest['sha256']['fit.fbx']
                and row['options']
                == dict(
                    match_vertices_by_u_vs=True,
                    use_eye_meshes=False,
                    use_teeth_mesh=False,
                    isolate_head_from_body=tag == 'A',
                )
            )
    if r['rig']:
        require(
            r['imported'] and assets(['rigged', 'blueprint', 'actor']) and passed(RIG)
        )
        require(m['rig_asset'] == a['rigged'] and a['rigged'] != a['character'])
        for key in FLAGS:
            entry = m[key]
            require(
                entry['value'] is True
                or (entry['value'] == 'unknown' and entry.get('reason'))
            )
    if r['animation']:
        require(r['rig'] and passed(MOTION) and assets(['sequence']))
        seq = m['sequence']
        require(
            seq['path'] == a['sequence']
            and seq['frames'] == 900
            and seq['fps'] == 30
            and seq['keyed']
            and not seq['missing']
            and seq['actor'] == a['actor']
            and seq['blueprint'] == a['blueprint']
        )
    if r['skin']:
        mat = m['material']
        source = {
            'color': 'skin.png',
            'normal': 'Detail/Head_Normal.png',
            'srmf': 'Detail/Head_SRMF.png',
        }
        require(
            source[mat['channel']] in manifest['sha256']
            and mat['srgb'] == (mat['channel'] == 'color')
        )
        require(
            r['rig']
            and passed(MAPS)
            and assets(['skin'])
            and m['material']['slots']
            and m['material']['texture'] == a['skin']
            and m['material']['verified'] is True
        )
