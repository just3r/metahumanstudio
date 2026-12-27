"""Build a new pair of Sequencer tracks with the same local Studio clip.
Run in a separate Unreal test level. The local rig is never installed over DHI.
"""

import json
import math
import hashlib
from pathlib import Path
import uuid

ROOT = Path(__file__).resolve().parent
SIDES = (('Left', 'L'), ('Right', 'R'))
SIMPLE = {
    'eyeSquint': 'eye_squintInner',
    'browOuterUp': 'brow_raiseOut',
    'browDown': 'brow_down',
    'cheekSquint': 'eye_cheekRaise',
    'noseSneer': 'nose_wrinkleUpper',
    'mouthSmile': 'mouth_cornerPull',
    'mouthFrown': 'mouth_cornerDepress',
    'mouthUpperUp': 'mouth_upperLipRaise',
    'mouthLowerDown': 'mouth_lowerLipDepress',
    'mouthStretch': 'mouth_stretch',
    'mouthDimple': 'mouth_dimple',
}
SHARED = {
    'browInnerUp': ['brow_raiseIn'],
    'mouthPucker': ['mouth_purseU', 'mouth_purseD'],
    'mouthFunnel': ['mouth_funnelU', 'mouth_funnelD'],
    'mouthClose': ['mouth_lipsTogetherU', 'mouth_lipsTogetherD'],
    'cheekPuff': ['mouth_suckBlow'],
    'mouthRollUpper': ['mouth_lipsRollU'],
    'mouthRollLower': ['mouth_lipsRollD'],
}


def read_clip(path, job):
    if path.stat().st_size > 4_000_000:
        raise ValueError('Liiketiedosto on liian suuri.')
    doc = json.loads(path.read_text(encoding='utf-8'))
    if (
        doc.get('format') != 'studio.motion.v1'
        or doc.get('job') != job
        or doc.get('fps') != 30
    ):
        raise ValueError('Tarkista työn tunniste ja liiketiedoston versio.')
    frames = doc['frames']
    if 'timestamps' in doc and doc['timestamps'] != [
        i / 30 for i in range(len(frames))
    ]:
        raise ValueError('Aikaleimat eivät vastaa 30 fps:n kelloa.')
    if not isinstance(frames, list) or not 2 <= len(frames) <= 1081:
        raise ValueError('Virheellinen kesto.')
    for f in frames:
        if (
            not isinstance(f, dict)
            or len(f) > 51
            or any(
                type(x) not in (int, float) or not math.isfinite(x) or not 0 <= x <= 1
                for x in f.values()
            )
        ):
            raise ValueError('Virheellinen liikeavain.')
    return frames


def controls(frames):
    used = set()
    channels = {}

    def add(target, *sources):
        if not any(f.get(k, 0) for f in frames for k in sources if k):
            return
        used.update(sources)
        values = []
        for f in frames:
            if len(sources) == 1:
                values.append(f.get(sources[0], 0))
            elif len(sources) == 2:
                values.append(f.get(sources[0], 0) - f.get(sources[1], 0))
            else:
                x, nx, y, ny = sources
                values.append((f.get(x, 0) - f.get(nx, 0), f.get(y, 0) - f.get(ny, 0)))
        channels[target] = values

    for side, short in SIDES:
        prefix = 'CTRL_' + short + '_'
        add(prefix + 'eye_blink', 'eyeBlink' + side, 'eyeWide' + side)
        for part in ('U', 'D'):
            add(prefix + 'mouth_press' + part, 'mouthPress' + side)
        for key, target in SIMPLE.items():
            add(prefix + target, key + side)
        for key, targets in SHARED.items():
            for target in targets:
                add(prefix + target, key)
        h = ['eyeLookOut' + side, 'eyeLookIn' + side]
        add(
            prefix + 'eye',
            *(h if side == 'Left' else h[::-1]),
            'eyeLookUp' + side,
            'eyeLookDown' + side,
        )
    add('CTRL_C_jaw', 'jawRight', 'jawLeft', 'jawOpen', None)
    add('CTRL_C_jaw_fwdBack', None, 'jawForward')
    add('CTRL_C_mouth', 'mouthLeft', 'mouthRight', 'mouthShrugUpper', 'mouthShrugLower')
    return channels, sorted(
        {k for f in frames for k, v in f.items() if v and k not in used}
    )


def run():
    import unreal as u

    manifest = json.loads((ROOT / 'manifest.json').read_text(encoding='utf-8'))
    frames = read_clip(ROOT / 'motion.json', manifest['job'])
    channels, unknown = controls(frames)
    if not channels:
        raise ValueError('Tässä liikkeessä ei ole tuettuja ohjaimia.')
    selected = u.EditorUtilityLibrary.get_selected_assets()
    bps = sorted(
        [a for a in selected if a.get_name().startswith('BP_')],
        key=lambda a: a.get_path_name(),
    )
    board = [
        a for a in selected if a.get_name().startswith('Face_ControlBoard_CtrlRig')
    ]
    if len(bps) != 2 or len(board) != 1:
        raise RuntimeError(
            'Valitse sovitettu ja Epicin vertailuhahmo sekä Face_ControlBoard_CtrlRig.'
        )
    if (
        u.EditorDialog.show_message(
            'Studio',
            'Lisätäänkö kaksi hahmoa ja uusi jakso testikenttään?',
            u.AppMsgType.YES_NO,
        )
        != u.AppReturnType.YES
    ):
        return
    world = u.get_editor_subsystem(u.UnrealEditorSubsystem).get_editor_world()
    actors = u.get_editor_subsystem(u.EditorActorSubsystem)
    tools = u.AssetToolsHelpers.get_asset_tools()
    tag = uuid.uuid4().hex[:12]
    seq = tools.create_asset(
        'LS_Studio_' + tag,
        '/Game/MHStudio/Compare',
        u.LevelSequence,
        u.LevelSequenceFactoryNew(),
    )
    seq.set_display_rate(u.FrameRate(30, 1))
    seq.set_playback_start(0)
    seq.set_playback_end(len(frames))
    u.LevelSequenceEditorBlueprintLibrary.open_level_sequence(seq)
    lib = u.ControlRigSequencerLibrary
    unit = getattr(u, 'MovieSceneTimeUnit', None) or u.SequenceTimeUnit
    result = dict(
        job=manifest['job'],
        sequence=seq.get_path_name(),
        fps=30,
        keys=len(frames),
        unsupported=unknown,
        actors=[],
        visually_checked=False,
    )
    for index, bp in enumerate(bps):
        actor = actors.spawn_actor_from_object(bp, u.Vector(0, -42 + index * 84, 0))
        (comp,) = [
            c
            for c in actor.get_components_by_class(u.SkeletalMeshComponent)
            if c.get_name().lower().startswith('face')
        ]
        parent = seq.add_possessable(actor)
        bound = seq.add_possessable(comp)
        bound.set_parent(parent)
        previous = {p.control_rig.get_path_name() for p in lib.get_control_rigs(seq)}
        lib.find_or_create_control_rig_track(
            world, seq, board[0].get_control_rig_class(), bound
        )
        (rig,) = [
            p.control_rig
            for p in lib.get_control_rigs(seq)
            if p.control_rig.get_path_name() not in previous
        ]
        names = {
            str(k.name).lower(): str(k.name)
            for k in rig.get_hierarchy().get_keys(u.RigElementType.CONTROL)
        }
        report = dict(
            actor=bp.get_path_name(), keyed=[], missing=[], errors={}, max_error={}
        )
        for control, values in channels.items():
            actual = names.get(control.lower())
            if not actual:
                report['missing'].append(control)
                continue
            vector = isinstance(values[0], tuple)
            kind = 'vector2d' if vector else 'float'
            setter = getattr(lib, 'set_local_control_rig_' + kind)
            getter = getattr(lib, 'get_local_control_rig_' + kind)
            try:
                for k, value in enumerate(values):
                    setter(
                        seq,
                        rig,
                        actual,
                        u.FrameNumber(k),
                        u.Vector2D(*value) if vector else value,
                        time_unit=unit.DISPLAY_RATE,
                        set_key=True,
                    )
                maximum = 0.0
                for k, target in enumerate(values):
                    v = getter(
                        seq, rig, actual, u.FrameNumber(k), time_unit=unit.DISPLAY_RATE
                    )
                    error = (
                        math.hypot(v.x - target[0], v.y - target[1])
                        if vector
                        else abs(v - target)
                    )
                    maximum = max(maximum, error)
                report['max_error'][actual] = maximum
                report['keyed'].append(actual)
            except Exception as exc:
                report['errors'][actual] = str(exc)
        result['actors'].append(report)
    result['saved'] = bool(
        u.EditorAssetLibrary.save_loaded_asset(seq, only_if_is_dirty=False)
    )
    result['keys_verified'] = (
        result['saved']
        and not unknown
        and all(
            len(a['keyed']) == len(channels)
            and not a['errors']
            and not a['missing']
            and max(a['max_error'].values()) < 0.001
            for a in result['actors']
        )
    )
    result.update(
        export_id=manifest['export_id'],
        geometry_sha256=manifest['geometry_sha256'],
        engine=u.SystemLibrary.get_engine_version(),
        motion_sha256=hashlib.sha256((ROOT / 'motion.json').read_bytes()).hexdigest(),
        audio_sha256=hashlib.sha256((ROOT / 'audio.wav').read_bytes()).hexdigest()
        if (ROOT / 'audio.wav').is_file()
        else None,
        blueprints=[bp.get_path_name() for bp in bps],
    )
    output = ROOT / ('comparison-' + tag + '.json')
    output.write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding='utf-8'
    )
    u.log(
        'Studio. Avainten tarkistus '
        + str(result['keys_verified'])
        + '. Raportti '
        + str(output)
    )
    u.log(
        'Tarkista kasvojen liike LOD 0 -lähikuvassa. Raportti ei todista ilmeiden laatua.'
    )


if __name__ == '__main__':
    run()
