"""Compare Blender-evaluated skinned GLB positions with Epic's WASM output."""

import bpy
import sys
import numpy as np
from pathlib import Path

src = Path(sys.argv[-1]).resolve()


def run(file):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.fps = 30
    sc.render.fps_base = 1.0
    bpy.ops.import_scene.gltf(filepath=str(file))
    (rig,) = [o for o in sc.objects if o.type == 'ARMATURE']
    meshes = [o for o in sc.objects if o.type == 'MESH' and o.find_armature() == rig]
    print('Rig', len(rig.data.bones), [o.name for o in meshes])
    assert len(meshes) == 6 and len(rig.data.bones) == 39
    face = max(meshes, key=lambda o: len(o.data.vertices))
    assert len(face.data.shape_keys.key_blocks) == 79

    def read(obj, frame):
        sc.frame_set(frame)
        m = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
        a = np.empty(3 * len(m.data.vertices), dtype='f')
        m.data.vertices.foreach_get('co', a)
        a = a.reshape(-1, 3)
        return a[:, [0, 2, 1]] * [1, 1, -1]

    if file.name == 'speech.glb':
        import json
        track = json.loads(file.with_name('motion.json').read_text())
        jaw = [p.get('jawOpen', 0) for p in track['frames']]
        start = read(face, 0)
        def travel(frame):
            return np.linalg.norm(read(face, frame) - start, axis=1).max() * 1000
        first = travel(int(np.argmax(jaw[:70])))
        second = travel(86 + int(np.argmax(jaw[86:])))
        end = travel(len(jaw) - 1)
        print('Speech max travel per phrase and end, mm', first, second, end)
        assert 1 < first < 25 and 1 < second < 25 and end < 0.1
    elif file.name == 'bones.glb':
        change = np.linalg.norm(read(face, 0) - read(face, 18), axis=1) * 1000
        print('jaw travel, mm', change.max())
        assert 10 < change.max() < 24
    else:
        for record in sorted(file.parent.glob(file.stem + '-*-*')):
            _, f, j = record.name.split('-')
            mesh = next(
                m for m in meshes if m.name.startswith(['Head_Skin', 'Eye_L', '', 'Teeth'][int(j)])
            )
            actual = read(mesh, int(f))
            expected = np.fromfile(record, 'f').reshape(-1, 3)
            diff = np.linalg.norm(actual - expected, axis=1) * 1000
            print('Max error in mm', record.name, diff.max())
            assert diff.max() < 0.015
    print('PASS', file.name)


if src.is_dir():
    for path in sorted(src.glob('*.glb')):
        run(path)
else:
    run(src)
