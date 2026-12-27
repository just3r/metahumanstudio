"""Portable Editor helpers. The ZIP is trusted local code. Review it before execution."""

import json
from pathlib import Path
import re
import uuid
import runpy

import unreal as u

ROOT = Path(__file__).resolve().parent
M = json.loads((ROOT / 'manifest.json').read_text(encoding='utf-8'))
RESULT = ROOT / 'unreal-report.json'
E = u.EditorAssetLibrary
AT = u.AssetToolsHelpers.get_asset_tools()
rules = runpy.run_path(str(ROOT / 'verify_transfer.py'))
digest = rules['digest']
R = {}
A = {}
T = {}


def ask(text):
    return (
        u.EditorDialog.show_message('MetaHuman Studio', text, u.AppMsgType.YES_NO)
        == u.AppReturnType.YES
    )


def save():
    temp = RESULT.with_suffix('.tmp')
    temp.write_text(json.dumps(R, indent=2, ensure_ascii=False), encoding='utf-8')
    temp.replace(RESULT)


def unique():
    return '/Game/MHStudio/MH_' + M['export_id'][:10] + '_' + uuid.uuid4().hex[:8]


def duplicate(asset, path):
    if E.does_asset_exist(path):
        raise RuntimeError('Kohde on jo olemassa')
    copy = E.duplicate_asset(asset.get_path_name(), path)
    if not copy:
        raise RuntimeError('Kopiointi epäonnistui')
    return copy


def edit(mh):
    sub = u.get_editor_subsystem(u.MetaHumanCharacterEditorSubsystem)
    if not sub.is_object_added_for_editing(mh) and not sub.try_add_object_to_edit(mh):
        raise RuntimeError(
            'Tarkista MetaHuman Creator Core Data ja hahmon muokattavuus.'
        )
    return sub


def persist(asset):
    if not E.save_loaded_asset(asset, only_if_is_dirty=False):
        raise RuntimeError('Tallennus epäonnistui: ' + asset.get_path_name())
    return asset.get_path_name()


def property_state(asset, key):
    try:
        value = asset.get_editor_property(key)
        if isinstance(value, bool):
            return dict(value=value, reason='Character.get_editor_property')
        return dict(value='unknown', reason='Kenttä ei ollut totuusarvo.')
    except Exception as exc:
        return dict(value='unknown', reason=str(exc)[:180] or 'Kenttä ei saatavilla.')


def environment(version):
    features = {
        key: hasattr(u, key)
        for key in (
            'MetaHumanCharacterEditorSubsystem',
            'ImportFromTemplateParams',
            'ControlRigSequencerLibrary',
            'LevelSequenceEditorBlueprintLibrary',
            'EditorAssetLibrary',
            'MaterialEditingLibrary',
        )
    }
    plugins = {}
    try:
        enabled = set(map(str, u.PluginBlueprintLibrary.get_enabled_plugin_names()))
    except Exception:
        enabled = None
    for name in (
        'MetaHumanCharacter',
        'PythonScriptPlugin',
        'EditorScriptingUtilities',
        'ControlRig',
        'SequencerScripting',
        'MetaHumanAnimator',
    ):
        try:
            status = (
                name in enabled
                if enabled is not None
                else bool(u.PluginBlueprintLibrary.is_plugin_enabled(name))
            )
            plugins[name] = dict(enabled=status, version='unknown')
            try:
                plugins[name]['version'] = str(
                    u.PluginBlueprintLibrary.get_plugin_version_name(name)
                )
            except Exception:
                plugins[name]['reason'] = 'Versionumero ei saatavilla.'
        except Exception as exc:
            plugins[name] = dict(enabled='unknown', reason=str(exc)[:140])
    return dict(
        engine=version,
        features=features,
        plugins=plugins,
        core_data=dict(value='unknown', reason='Tarkista Launcher ja muokattavuus.'),
    )


def import_head():
    folder = unique()
    selected = [
        a
        for a in u.EditorUtilityLibrary.get_selected_assets()
        if isinstance(a, u.MetaHumanCharacter)
    ]
    if len(selected) != 1:
        raise RuntimeError(
            'Valitse yksi riggaamaton MetaHuman Character Epicin materiaaleilla Content Browserissa.'
        )
    if property_state(selected[0], 'has_face_dna_blendshapes')['value'] is True:
        raise RuntimeError('Valitse uusi riggaamaton esiasetus.')
    if not ask(
        'Onko valittu sama tallennettu, riggaamaton esiasetus molempiin sovituksiin?'
    ):
        return
    A['preset'] = selected[0].get_path_name()
    R['machine']['preset_blendshapes'] = property_state(
        selected[0], 'has_face_dna_blendshapes'
    )
    machine = R['machine']
    machine['fit'] = {}
    # Feature-probe the reflected properties before importing anything.
    probe = u.ImportFromTemplateParams()
    for key in [
        'match_vertices_by_u_vs',
        'use_eye_meshes',
        'use_teeth_mesh',
        'isolate_head_from_body',
    ]:
        try:
            probe.get_editor_property(key)
            machine['features'][key] = True
        except Exception:
            machine['features'][key] = False
            raise RuntimeError('A/B estyi. Versiosta puuttuu ' + key)
    copies = [
        duplicate(selected[0], folder + '/' + name)
        for name in ('MH_Isolated', 'MH_Editable')
    ]
    opts = u.FbxImportUI()
    for key, value in dict(
        automated_import_should_detect_type=False,
        import_mesh=True,
        import_as_skeletal=True,
        import_animations=False,
        import_materials=False,
        import_textures=False,
        mesh_type_to_import=u.FBXImportType.FBXIT_SKELETAL_MESH,
    ).items():
        opts.set_editor_property(key, value)
    data = opts.get_editor_property('skeletal_mesh_import_data')
    data.set_editor_property('convert_scene', True)
    data.set_editor_property('convert_scene_unit', True)
    task = u.AssetImportTask()
    for key, value in dict(
        filename=str(ROOT / 'fit.fbx'),
        destination_path=folder + '/Source',
        automated=True,
        replace_existing=False,
        save=True,
        options=opts,
    ).items():
        task.set_editor_property(key, value)
    AT.import_asset_tasks([task])
    meshes = [a for a in task.get_objects() if isinstance(a, u.SkeletalMesh)]
    if len(meshes) != 1:
        raise RuntimeError(
            'SkeletalMesh-tuonti epäonnistui. Käytä OHJE.md:n Mesh Fit -reittiä.'
        )
    A['source'] = meshes[0].get_path_name()
    editors = u.get_editor_subsystem(u.AssetEditorSubsystem)
    for tag, mh, asset in zip(('A', 'B'), copies, ('isolated', 'character')):
        options = dict(
            match_vertices_by_u_vs=True,
            use_eye_meshes=False,
            use_teeth_mesh=False,
            isolate_head_from_body=tag == 'A',
        )
        item = dict(
            source=A['source'],
            preset=A['preset'],
            sha256=M['sha256']['fit.fbx'],
            options=options,
            ok=False,
            reopened=False,
            code='unknown',
            units='cm',
            route='fit.fbx / SkeletalMesh',
        )
        machine['fit'][tag] = item
        try:
            sub = edit(mh)
            machine['core_data']['probe'] = 'try_add_object_to_edit onnistui'
            p = u.ImportFromTemplateParams()
            for key, value in options.items():
                p.set_editor_property(key, value)
                if p.get_editor_property(key) != value:
                    raise RuntimeError('Asetus ei tallentunut: ' + key)
            result = sub.import_from_template(mh, meshes[0], None, None, None, p)
            item['code'] = str(result)
            item['ok'] = result == u.ImportErrorCode.SUCCESS
            if item['ok']:
                sub.assemble_for_preview(mh)
            item['asset'] = A[asset] = persist(mh)
            editors.open_editor_for_assets([mh])
            editors.close_all_editors_for_asset(mh)
            loaded = E.load_asset(A[asset])
            item['reopened'] = bool(loaded and editors.open_editor_for_assets([loaded]))
        except Exception as exc:
            item['error'] = str(exc)[:400]
        save()
    R['imported'] = all(x['ok'] and x['reopened'] for x in machine['fit'].values())
    if not R['imported']:
        raise RuntimeError(
            'A/B jäi kesken. Tarkista molemmat tuloskoodit ja Editorin loki.'
        )


def rig_properties(mh):
    R['machine']['rig_asset'] = mh.get_path_name()
    for key in rules['FLAGS']:
        R['machine'][key] = property_state(mh, key)


def adopt():
    if not R['imported'] or 'rigged' in A:
        raise RuntimeError('Tee ensin uusi A/B tai käytä nykyistä rigikopiota.')
    previous = json.loads((ROOT / 'rig-source.json').read_text(encoding='utf-8'))
    origin = ROOT / 'rig-manifest.json'
    rules['validate_report'](
        previous, json.loads(origin.read_text(encoding='utf-8')), digest(origin)
    )
    if (
        previous.get('report_version') != 3
        or previous.get('geometry_sha256') != M['geometry_sha256']
        or not previous.get('rig')
        or previous.get('engine') != R['engine']
        or previous['assets']['preset'] != A['preset']
    ):
        raise RuntimeError(
            'Tarkista aiemman rigin geometria, esiasetus, versio ja näyttö.'
        )
    for key in rules['RIG']:
        if previous['manual'][key] != 'PASS' or not previous['evidence'][key]['sha256']:
            raise RuntimeError('Aiempi näyttö puuttuu.')
    mh = E.load_asset(previous['assets']['rigged'])
    if not mh or property_state(mh, 'has_face_dna_blendshapes')['value'] is not True:
        raise RuntimeError('Täysrigiä ei voitu vahvistaa.')
    if ask(
        'Käytä aiemman täysrigin kopiota ja testaa se uudelleen ilman pilvipyyntöä?'
    ):
        A['rigged'] = persist(duplicate(mh, unique() + '/MH_Cine'))
        R['machine']['rig_source'] = digest(ROOT / 'rig-source.json')
        rig_properties(E.load_asset(A['rigged']))


def cloud():
    if not R['imported']:
        raise RuntimeError('Tee ensin onnistunut Mesh Fit.')
    if 'rigged' in A:
        raise RuntimeError(
            'Tässä viennissä on jo rigikopio. Jatka sen koontia Editorissa.'
        )
    if not ask(
        'Luo kopio ja lähetä hahmon tiedot Epicin pilveen Full Rigiä ja tarkkoja tekstuureja varten?'
    ):
        return
    folder = unique()
    mh = duplicate(E.load_asset(A['character']), folder + '/MH_Cine')
    sub = edit(mh)
    params = u.MetaHumanCharacterAutoRiggingRequestParams()
    params.blocking = True
    params.report_progress = True
    rig = getattr(u.MetaHumanRigType, 'JOINTS_AND_BLEND_SHAPES', None)
    params.rig_type = (
        rig if rig is not None else u.MetaHumanRigType.JOINTS_AND_BLENDSHAPES
    )
    sub.request_auto_rigging(mh, params)
    A['rigged'] = persist(mh)
    tex = u.MetaHumanCharacterTextureRequestParams()
    tex.blocking = True
    tex.report_progress = True
    sub.request_texture_sources(mh, tex)
    persist(mh)
    rig_properties(mh)
    if not sub.can_build_meta_human(mh, True):
        raise RuntimeError(
            'Koonti ei ole valmis. Tarkista kirjautuminen ja Output Log.'
        )
    build = u.MetaHumanCharacterEditorBuildParameters()
    build.pipeline_type = u.MetaHumanDefaultPipelineType.CINEMATIC
    build.name_override = folder.split('/')[-1]
    build.absolute_build_path = folder + '/Assembly'
    sub.build_meta_human(mh, build)
    paths = E.list_assets(folder, recursive=True, include_folder=False)
    bp = [
        p
        for p in paths
        if p.split('/')[-1].startswith('BP_')
        and isinstance(E.load_asset(p), u.Blueprint)
    ]
    if len(bp) == 1:
        A['blueprint'] = bp[0]
    T['UE Cine'] = 'Blueprint löytyi' if len(bp) == 1 else 'Tarkista koontikansio'
    T['Full Rig'] = 'Tarkistettava Editorissa'
    T['Tekstuurit'] = 'Tarkistettava Editorissa'


def binding(seq, actor, comp):
    b = seq.add_possessable(comp)
    b.set_parent(actor)
    return b


def sequence():
    if 'rigged' not in A:
        raise RuntimeError('Luo ensin koottu hahmo.')
    selected = u.EditorUtilityLibrary.get_selected_assets()

    def one(name, default=None):
        items = [item for item in selected if item.get_name().startswith(name)]
        if len(items) == 1:
            return items[0]
        if default:
            return E.load_asset(default)
        raise RuntimeError('Valitse myös ' + name + ' Content Browserissa.')

    bp = one('BP_', A.get('blueprint'))
    face = one('Face_ControlBoard_CtrlRig')
    body = one('MetaHuman_ControlRig')
    if BACKUP.exists():
        raise RuntimeError('Palauta aiempi materiaalikoe ennen uutta testihahmoa.')
    if A.get('blueprint') and path_of(E.load_asset(A['blueprint'])) != path_of(bp):
        raise RuntimeError('Väärä Blueprint. Valitse raporttiin sidottu koonti.')
    if not ask('Onko ' + bp.get_path_name() + ' tämän UE Cine -koonnin Blueprint?'):
        return
    if not ask(
        'Luo uusi 30 sekunnin testi ja lisää valittu Blueprint nykyiseen erilliseen testikenttään?'
    ):
        return
    R['rig'] = R['animation'] = R['skin'] = False
    R['machine'].pop('sequence', None)
    folder = unique()
    actor = u.get_editor_subsystem(u.EditorActorSubsystem).spawn_actor_from_object(
        bp, u.Vector()
    )
    A['blueprint'] = bp.get_path_name()
    A['actor'] = actor.get_path_name()
    world = u.get_editor_subsystem(u.UnrealEditorSubsystem).get_editor_world()
    seq = AT.create_asset(
        'LS_ExpressionTest', folder, u.LevelSequence, u.LevelSequenceFactoryNew()
    )
    seq.set_display_rate(u.FrameRate(30, 1))
    seq.set_playback_start(0)
    seq.set_playback_end(900)
    u.LevelSequenceEditorBlueprintLibrary.open_level_sequence(seq)
    lib = u.ControlRigSequencerLibrary
    parent = seq.add_possessable(actor)
    comps = actor.get_components_by_class(u.SkeletalMeshComponent)
    for name, control in [('face', face), ('body', body)]:
        comp = next(c for c in comps if c.get_name().lower().startswith(name))
        lib.find_or_create_control_rig_track(
            world, seq, control.get_control_rig_class(), binding(seq, parent, comp)
        )
    proxies = lib.get_control_rigs(seq)
    rigs = [p.control_rig for p in proxies]
    if len(rigs) < 2:
        raise RuntimeError('Molemmat Control Rigit tarvitaan.')

    def controls(rig):
        return {
            str(k.name).lower(): str(k.name)
            for k in rig.get_hierarchy().get_keys(u.RigElementType.CONTROL)
        }

    maps = [(r, controls(r)) for r in rigs]
    ok, missing = [], []

    def key(names, kind, keys):
        for name in names.split('|'):
            for rig, ids in maps:
                if name.lower() not in ids:
                    continue
                actual = ids[name.lower()]
                setter = getattr(lib, 'set_local_control_rig_' + kind)
                getter = getattr(lib, 'get_local_control_rig_' + kind)
                t = (
                    getattr(u, 'MovieSceneTimeUnit', None) or u.SequenceTimeUnit
                ).DISPLAY_RATE
                zero = getter(seq, rig, actual, u.FrameNumber(0), time_unit=t)
                for frame, value in [(0, None), *keys, (899, None)]:
                    if value is None:
                        target = zero
                    elif kind == 'float':
                        target = value
                    elif kind == 'vector2d':
                        target = u.Vector2D(*value)
                    else:
                        target = getter(seq, rig, actual, u.FrameNumber(0), time_unit=t)
                        target.rotation = u.Rotator(
                            roll=0, pitch=0, yaw=value
                        ).quaternion()
                    setter(
                        seq,
                        rig,
                        actual,
                        u.FrameNumber(frame),
                        target,
                        time_unit=t,
                        set_key=True,
                    )
                ok.append(actual)
                return
        missing.append(names)

    key(
        'head_ctrl|CTRL_C_head',
        'transform',
        [(25, None), (60, -22), (95, 22), (130, None)],
    )
    for side, sign in [('L', 1), ('R', -1)]:
        key(
            'clavicle_' + side.lower() + '_ctrl|CTRL_' + side + '_clavicle',
            'transform',
            [(30, None), (80, sign * 10), (135, None)],
        )
        key(
            'CTRL_' + side + '_eye',
            'vector2d',
            [(120, None), (140, (-0.45, 0.2)), (170, (0.45, 0)), (192, None)],
        )
        key(
            'CTRL_' + side + '_eye_blink',
            'float',
            [(190, 0.0), (194, 1.0), (198, 0.0), (738, 0.0), (742, 1.0), (746, 0.0)],
        )
        f = 210 if side == 'L' else 255
        key(
            'CTRL_' + side + '_brow_raiseIn|CTRL_' + side + '_brow_raiseOut',
            'float',
            [(f, 0.0), (f + 16, 0.8), (f + 38, 0.0)],
        )
        key(
            'CTRL_' + side + '_eye_squintInner|CTRL_' + side + '_eye_cheekRaise',
            'float',
            [(310, 0.0), (332, 0.7), (350, 0.0)],
        )
        key(
            'CTRL_' + side + '_mouth_cornerPull',
            'float',
            [
                (355, 0.0),
                (390, 0.34),
                (430, 0.95),
                (470, 0.0),
                (500, 0.8 if side == 'L' else 0.05),
                (535, 0.0),
            ],
        )
        key(
            'CTRL_' + side + '_mouth_press|CTRL_' + side + '_mouth_lipsTogetherU',
            'float',
            [(570, 0.0), (605, 0.9), (630, 0.0)],
        )
    speech = [
        (650 + i * 9, (0.0, a))
        for i, a in enumerate(
            [
                0,
                0.31,
                0.06,
                0.52,
                0.24,
                0,
                0.2,
                0.41,
                0.13,
                0.02,
                0.4,
                0.19,
                0,
                0.32,
                0.6,
                0.21,
                0,
                0.22,
                0.07,
                0,
            ]
        )
    ]
    key(
        'CTRL_C_jaw',
        'vector2d',
        [(535, None), (560, (0.0, 0.65)), (582, None), *speech],
    )
    key(
        'CTRL_C_mouth',
        'vector2d',
        [
            (650, None),
            (685, (0.07, 0.2)),
            (726, (-0.13, -0.1)),
            (768, (0.1, 0.16)),
            (825, None),
        ],
    )
    A['sequence'] = persist(seq)
    rate = seq.get_display_rate()
    R['machine']['sequence'] = dict(
        path=A['sequence'],
        actor=A['actor'],
        blueprint=A['blueprint'],
        fps=rate.numerator / rate.denominator,
        frames=seq.get_playback_end() - seq.get_playback_start(),
        keyed=ok,
        missing=missing,
    )
    T['Sequencer'] = 'Avainnettu: ' + ', '.join(ok)
    T['Puuttuvat kontrollit'] = ', '.join(missing) or 'Ei puuttuvia'
    T['MetaHuman Animator'] = 'BLOCKED · puhe on käsin avainnettu'
    R['animation'] = False
    u.log('Tarkista avaimet, tallenna testikenttä ja avaa uudelleen. ' + str(missing))


def face_component():
    actors = u.get_editor_subsystem(u.EditorActorSubsystem).get_selected_level_actors()
    if len(actors) != 1 or actors[0].get_path_name() != A.get('actor'):
        raise RuntimeError(
            'Valitse Outlinerista tämän raportin yksi testihahmo. Tarkista kentän nimi ja actor-polku.'
        )
    actor = actors[0]
    faces = [
        c
        for c in actor.get_components_by_class(u.SkeletalMeshComponent)
        if c.get_name().lower().startswith('face')
    ]
    if len(faces) != 1:
        raise RuntimeError('Yksiselitteinen Face-komponentti puuttuu.')
    return actor, faces[0]


def face_slots(face, channel):
    aliases = {
        'color': ('basecolorbaked', 'basecolor', 'bakedbasecolor'),
        'normal': ('normal', 'normalbaked', 'bakednormal', 'normalmap'),
        'srmf': ('srmf', 'srmfbaked', 'bakedsrmf'),
    }[channel]
    lib = u.MaterialEditingLibrary
    result = []
    for i, slot in enumerate(face.get_material_slot_names()):
        parent = face.get_material(i)
        if not parent:
            continue
        name = parent.get_name()
        T['Slot ' + str(i)] = str(slot) + ' / ' + name
        if not re.search(
            r'(?:face[_ ]*skin|skin[_ ]*face)', name + ' ' + str(slot), re.I
        ):
            continue
        if not isinstance(parent, u.MaterialInstanceConstant):
            raise RuntimeError(
                'Epäselvä ihomateriaali ' + name + '. Käytä materiaaliohjetta.'
            )
        names = lib.get_texture_parameter_names(parent)
        T['Parametrit ' + str(i)] = ', '.join(map(str, names))
        matches = []
        for key in names:
            if re.sub('[^a-z0-9]', '', str(key).lower()) not in aliases:
                continue
            current = lib.get_material_instance_texture_parameter_value(parent, key)
            if (
                isinstance(current, u.Texture2D)
                and 'delta' not in current.get_name().lower()
            ):
                matches.append((key, current))
        if len(matches) != 1:
            raise RuntimeError(
                'Base Color ei ole yksiselitteinen. Katso raportin parametrit ja käytä käsiohjetta.'
            )
        key, current = matches[0]
        T['Väri ' + str(i)] = str(key) + ' / ' + current.get_name()
        result.append((i, parent, key))
    if not result:
        raise RuntimeError(
            'Kasvojen LOD-materiaaleja ei tunnistettu. Katso raportista slotit.'
        )
    return result


def import_color(directory, channel):
    source = {
        'color': 'skin.png',
        'normal': 'Detail/Head_Normal.png',
        'srmf': 'Detail/Head_SRMF.png',
    }[channel]
    if source not in M['sha256'] or digest(ROOT / source) != M['sha256'][source]:
        raise RuntimeError('Kartta puuttuu tai on muuttunut.')
    task = u.AssetImportTask()
    for key, value in dict(
        filename=str(ROOT / source),
        destination_path=directory,
        automated=True,
        replace_existing=False,
        save=False,
    ).items():
        task.set_editor_property(key, value)
    AT.import_asset_tasks([task])
    textures = [a for a in task.get_objects() if isinstance(a, u.Texture2D)]
    if len(textures) != 1:
        raise RuntimeError('Värikartan tuonti epäonnistui.')
    tex = textures[0]
    tex.set_editor_property(
        'compression_settings',
        getattr(
            u.TextureCompressionSettings,
            {'normal': 'TC_NORMALMAP', 'color': 'TC_DEFAULT', 'srmf': 'TC_MASKS'}[
                channel
            ],
        ),
    )
    tex.set_editor_property('srgb', channel == 'color')
    if channel == 'normal':
        tex.set_editor_property('flip_green_channel', False)
        if tex.get_editor_property('flip_green_channel'):
            raise RuntimeError('Y-kanavan kaksoiskäännös.')
    if tex.get_editor_property('srgb') != (channel == 'color'):
        raise RuntimeError('sRGB puuttuu.')
    persist(tex)
    return tex


def path_of(obj):
    return obj.get_path_name() if obj else ''


def swap(actor, face, overrides, expected):
    prior = list(face.get_editor_property('override_materials'))
    with u.ScopedEditorTransaction('MetaHuman Studio · Skin'):
        actor.modify()
        face.modify()
        try:
            face.set_editor_property('override_materials', overrides)
            if not all(
                path_of(face.get_material(int(k))) == v for k, v in expected.items()
            ):
                raise RuntimeError('Materiaalin tarkistus epäonnistui.')
        except Exception:
            face.set_editor_property('override_materials', prior)
            raise


BACKUP = ROOT / 'skin-restore.json'


def apply_skin(channel='color'):
    if not M.get('texture') or not R['imported'] or 'rigged' not in A:
        raise RuntimeError(
            'Tarvitaan tekstuurivienti ja saman geometrian koottu hahmo.'
        )
    if BACKUP.exists():
        raise RuntimeError('Aiempi vaihto on jo tallennettu. Palauta se ensin.')
    actor, face = face_component()
    slots = face_slots(face, channel)
    if not ask(
        'Vaihda testihahmon Face-komponentista vain '
        + channel
        + '? Tarkista LOD-paikat ja parametrit.\n'
        + '\n'.join(f'{i} · {m.get_name()} · {k}' for i, m, k in slots)
    ):
        return
    directory = unique()
    color = import_color(directory, channel)
    lib = u.MaterialEditingLibrary
    layers = list(face.get_editor_property('override_materials'))
    saved = dict(
        channel=channel,
        export=M['export_id'],
        actor=A['actor'],
        component=face.get_path_name(),
        overrides=[path_of(x) for x in layers],
        parents={},
        replacements={},
        keys={},
    )
    for i, parent, key in slots:
        child = AT.create_asset(
            f'MI_Face_Skin_Studio_{i}',
            directory,
            u.MaterialInstanceConstant,
            u.MaterialInstanceConstantFactoryNew(),
        )
        if not child:
            raise RuntimeError('Materiaalin luonti epäonnistui.')
        lib.set_material_instance_parent(child, parent)
        if path_of(child.get_editor_property('parent')) != path_of(parent):
            raise RuntimeError('Perintää ei voitu vahvistaa.')
        inherited = {
            str(k): path_of(
                lib.get_material_instance_texture_parameter_value(parent, k)
            )
            for k in lib.get_texture_parameter_names(parent)
            if str(k) != str(key)
        }
        lib.set_material_instance_texture_parameter_value(child, key, color)
        lib.update_material_instance(child)
        if path_of(
            lib.get_material_instance_texture_parameter_value(child, key)
        ) != path_of(color):
            raise RuntimeError('Parametrin asetus ei onnistunut.')
        for k, original in inherited.items():
            if (
                path_of(
                    lib.get_material_instance_texture_parameter_value(child, u.Name(k))
                )
                != original
            ):
                raise RuntimeError('Muu kartta muuttui: ' + k)
        saved.setdefault('inherited', {})[str(i)] = inherited
        saved['parents'][str(i)] = path_of(parent)
        saved['keys'][str(i)] = str(key)
        saved['replacements'][str(i)] = persist(child)
        while len(layers) <= i:
            layers.append(None)
        layers[i] = child
    BACKUP.write_text(json.dumps(saved, indent=2), encoding='utf-8')
    try:
        swap(actor, face, layers, saved['replacements'])
    except Exception:
        BACKUP.rename(ROOT / ('failed-' + uuid.uuid4().hex + '.json'))
        raise
    A['skin'] = path_of(color)
    R['machine']['material'] = dict(
        channel=channel,
        texture=A['skin'],
        slots=saved['keys'],
        verified=False,
        srgb=channel == 'color',
    )
    R['manual'].update(dict.fromkeys(rules['MAPS'], 'unknown'))
    R['skin'] = R['animation'] = False
    T['Face override'] = 'Asetettu · tarkista uudelleenavauksen jälkeen'
    u.log(
        'Tallenna testikenttä. Tarkista LOD-tasot, kaula ja ilmeet. Avaa kenttä uudelleen ja aja 04_verify.py.'
    )


def saved_skin():
    actor, face = face_component()
    saved = json.loads(BACKUP.read_text(encoding='utf-8'))
    if saved['export'] != M['export_id'] or saved['component'] != face.get_path_name():
        raise RuntimeError('Palautustiedosto kuuluu eri hahmolle.')
    for key, path in saved['replacements'].items():
        if path_of(face.get_material(int(key))) != path:
            raise RuntimeError(
                'Materiaalit ovat vaihtuneet. Tarkista palautusjärjestys.'
            )
    return actor, face, saved


def restore_skin():
    actor, face, saved = saved_skin()
    if not ask('Palauta valitun testihahmon alkuperäiset kasvojen materiaalit?'):
        return
    layers = list(face.get_editor_property('override_materials'))
    old = saved['overrides']
    for k in saved['parents']:
        i = int(k)
        path = old[i] if i < len(old) else ''
        asset = E.load_asset(path) if path else None
        if path and not asset:
            raise RuntimeError('Alkuperäinen materiaaliviite puuttuu.')
        layers[i] = asset
    while len(layers) > len(old) and layers[-1] is None:
        layers.pop()
    swap(actor, face, layers, saved['parents'])
    BACKUP.rename(ROOT / ('restored-' + uuid.uuid4().hex + '.json'))
    R['skin'] = R['animation'] = False
    A.pop('skin', None)
    mat = R['machine'].pop('material', {})
    mat['restored'] = True
    R['machine'].setdefault('trials', []).append(mat)
    for k in ('color', 'lod', 'neck', 'reopen'):
        T.pop(k, None)
    T['Face override'] = 'Palautettu'


def verify_color():
    R['skin'] = False
    if not BACKUP.exists() or 'skin' not in A:
        return
    actor, face, saved = saved_skin()
    for k, parameter in saved['keys'].items():
        mi = face.get_material(int(k))
        color = u.MaterialEditingLibrary.get_material_instance_texture_parameter_value(
            mi, u.Name(parameter)
        )
        if path_of(color) != A['skin'] or color.get_editor_property('srgb') != (
            saved['channel'] == 'color'
        ):
            raise RuntimeError('Värikartta puuttuu tai väriavaruus poikkeaa.')
        for name, expected in saved['inherited'][k].items():
            if (
                path_of(
                    u.MaterialEditingLibrary.get_material_instance_texture_parameter_value(
                        mi, u.Name(name)
                    )
                )
                != expected
            ):
                raise RuntimeError('Ilme- tai muu kartta muuttui.')
        if saved['channel'] == 'normal' and color.get_editor_property(
            'flip_green_channel'
        ):
            raise RuntimeError('Normal-kartan vihreä kanava muuttui.')
    R['machine']['material']['verified'] = True
    checks = dict(
        same_light='Epic-vertailu samassa valossa ja kamerassa',
        deltas='Deltakartat ja kanavat säilyvät ilmeissä',
        color='Kartan UV, silmäkulmat, nenä, huulet ja huokoset',
        lod='Jokainen koonnin LOD ja siirtymät ilman värinvaihtoa',
        neck='Kaula ja vartalon ihonsävy neutraalissa valossa',
        reopen='Sama materiaali tallennuksen ja uudelleenavauksen jälkeen',
    )
    for key, text in checks.items():
        T[key] = approval(key, text)
    R['skin'] = R['rig'] and all(T[k] == 'PASS' for k in checks)
    R['machine']['material']['manual'] = {k: T[k] for k in checks}
    R['machine']['material']['evidence'] = {k: R['evidence'].get(k) for k in checks}


def approval(key, label):
    files = [
        f
        for f in (ROOT / 'evidence').glob(key + '.*')
        if f.suffix.lower() in ('.png', '.jpg', '.mp4', '.mov', '.webm')
        and f.is_file()
        and f.stat().st_size > 0
    ]
    value = 'unknown'
    if len(files) == 1:
        f = files[0]
        R['evidence'][key] = dict(
            file='evidence/' + f.name, sha256=digest(f), bytes=f.stat().st_size
        )
        value = (
            'PASS' if ask(label + ' · hyväksytkö näytön ' + f.name + '?') else 'FAIL'
        )
    else:
        R['evidence'].pop(key, None)
    R['manual'][key] = value
    return value


def verify():
    if not R['imported']:
        raise RuntimeError('Sovitusta ei ole vahvistettu.')
    R['rig'] = R['animation'] = R['skin'] = False
    m = R['machine']
    m.pop('measurements', None)
    if (ROOT / 'measurements.json').exists():
        data = json.loads((ROOT / 'measurements.json').read_text(encoding='utf-8'))
        if data['export_id'] != M['export_id']:
            raise RuntimeError('Mittaus kuuluu toiseen vientiin.')
        for name, value in data['inputs'].items():
            if (
                name not in ('A', 'B')
                or digest(ROOT / 'evidence' / (name + '.obj')) != value
            ):
                raise RuntimeError('Mitattu pinta muuttui.')
        m['measurements'] = data
        m['measurements_sha256'] = digest(ROOT / 'measurements.json')
    m.pop('comparison', None)
    compare = ROOT / 'comparison.json'
    if compare.exists():
        report = json.loads(compare.read_text(encoding='utf-8'))
        if (
            report['export_id'] != M['export_id']
            or report['engine'] != R['engine']
            or report['geometry_sha256'] != M['geometry_sha256']
            or A.get('blueprint') not in report['blueprints']
            or report['motion_sha256'] != digest(ROOT / 'motion.json')
            or report.get('audio_sha256')
            and report['audio_sha256'] != digest(ROOT / 'audio.wav')
        ):
            raise RuntimeError('Vertailun vienti, koonti, liike tai ääni vaihtui.')
        m['comparison'] = {
            k: report.get(k)
            for k in (
                'sequence',
                'fps',
                'keys',
                'keys_verified',
                'motion_sha256',
                'audio_sha256',
                'blueprints',
                'unsupported',
            )
        }
        m['comparison']['sha256'] = digest(compare)
    for key, label in [
        ('core', 'Creator Core Data asennettu'),
        ('reopen_ab', 'A ja B avautuivat projektin uudelleenkäynnistyksen jälkeen'),
        ('audio', 'Oikea äänikoe suoritettu ja ääni täsmää'),
    ]:
        approval(key, label)
    if 'rigged' in A and E.does_asset_exist(A['rigged']):
        rig_properties(E.load_asset(A['rigged']))
        for key in rules['RIG'] + rules['MOTION']:
            approval(key, 'Tarkistettu Editorissa · ' + key)
        R['rig'] = (
            all(m[k]['value'] is not False for k in rules['FLAGS'])
            and all(R['manual'][k] == 'PASS' for k in rules['RIG'])
            and 'actor' in A
            and 'blueprint' in A
            and E.does_asset_exist(A['blueprint'])
        )
        R['animation'] = (
            R['rig']
            and 'sequence' in m
            and E.does_asset_exist(A['sequence'])
            and m['sequence']['fps'] == 30
            and m['sequence']['frames'] == 900
            and not m['sequence']['missing']
            and m['sequence']['keyed'] != []
            and all(R['manual'][k] == 'PASS' for k in rules['MOTION'])
        )
    if M.get('texture'):
        verify_color()


def run(step):
    global R, A, T
    version = u.SystemLibrary.get_engine_version()
    fresh = dict(
        report_version=3,
        manifest_sha256=digest(ROOT / 'manifest.json'),
        content=M['sha256'],
        machine=environment(version),
        manual={},
        evidence={},
        export_id=M['export_id'],
        geometry_sha256=M['geometry_sha256'],
        texture_sha256=M.get('texture', {}).get('sha256'),
        skin=False,
        engine=version,
        imported=False,
        rig=False,
        animation=False,
        assets={},
        notes=[],
        tests={},
    )
    if step == 'import':
        if BACKUP.exists():
            raise RuntimeError('Palauta käynnissä oleva materiaalikoe ensin.')
        if RESULT.exists():
            RESULT.rename(ROOT / ('previous-' + uuid.uuid4().hex + '.json'))
        R = fresh
    else:
        R = json.loads(RESULT.read_text(encoding='utf-8'))
    if any(
        R[k] != fresh[k]
        for k in (
            'export_id',
            'geometry_sha256',
            'engine',
            'manifest_sha256',
            'content',
        )
    ):
        raise RuntimeError('Raportti kuuluu toiseen vientiin.')
    if R.get('texture_sha256') != fresh['texture_sha256']:
        raise RuntimeError('Raportti kuuluu toiselle värikartalle.')
    A, T = R['assets'], R['tests']
    try:
        if not re.match(r'^5\.(7|8)\.', version):
            raise RuntimeError(
                'Tuetut kohdeversiot ovat UE 5.7 ja 5.8. Käytä muuta versiota manuaalisesti.'
            )
        if not hasattr(u, 'MetaHumanCharacterEditorSubsystem'):
            raise RuntimeError(
                'Ota MetaHuman Creator käyttöön ja käynnistä Editori uudestaan.'
            )
        (ROOT / 'evidence').mkdir(exist_ok=True)
        for name in (
            ('head.obj', 'head.fbx', 'fit.fbx') if step == 'restore' else M['sha256']
        ):
            actual = digest(ROOT / name)
            if actual != M['sha256'][name] or (
                name == 'head.obj' and actual != M['geometry_sha256']
            ):
                raise RuntimeError('Virheellinen tiiviste: ' + name)
        if M.get('texture') and step != 'restore':
            color_hash = digest(ROOT / 'skin.png')
            if (
                color_hash != M['sha256']['skin.png']
                or color_hash != R['texture_sha256']
            ):
                raise RuntimeError('Virheellinen värikartan tiiviste.')
        {
            'skin': apply_skin,
            'normal': lambda: apply_skin('normal'),
            'srmf': lambda: apply_skin('srmf'),
            'restore': restore_skin,
            'import': import_head,
            'cloud': cloud,
            'adopt': adopt,
            'sequence': sequence,
            'verify': verify,
        }[step]()
        if step == 'verify':
            rules['validate_report'](R, M, digest(ROOT / 'manifest.json'))
    except Exception as e:
        if step == 'verify':
            R['animation'] = R['rig'] = R['skin'] = False
        R['notes'].append(step + ': ' + str(e)[:600])
        raise
    finally:
        save()
