"""Re-import and evaluate the downloaded expression glTF with a separate application."""

import bpy
import sys
import numpy as np
from pathlib import Path

src = Path(sys.argv[-1]).resolve()
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=str(src))
sc = bpy.context.scene
(rig,) = [o for o in sc.objects if o.type == 'ARMATURE']
meshes = [o for o in sc.objects if o.type == 'MESH' and o.find_armature() == rig]
print('Rig', len(rig.data.bones), [o.name for o in meshes], sc.frame_end)
assert len(meshes) in (3, 5) and len(rig.data.bones) == 18
face = max(meshes, key=lambda o: len(o.data.vertices))


def sample(t, mesh=face):
    frame = t * sc.render.fps / sc.render.fps_base
    sc.frame_set(int(frame), subframe=frame - int(frame))
    obj = mesh.evaluated_get(bpy.context.evaluated_depsgraph_get())
    a = np.empty(3 * len(obj.data.vertices), dtype='f')
    obj.data.vertices.foreach_get('co', a)
    return a.reshape(-1, 3)


neutral = sample(0)
assert len(neutral) == 24408
for t in [2.9, 4.35, 6.76, 10.18, 12.0]:
    a = sample(t)
    change = np.linalg.norm(a - neutral, axis=1) * 1000
    print('t', t, 'moving', np.count_nonzero(change > 0.1), 'max mm', change.max())
    assert np.isfinite(a).all() and (change.max() < 0.001 if t == 12 else 0.8 < change.max() < 8.0)
if len(meshes) == 5:
    assert face.data.shape_keys and len(face.data.shape_keys.key_blocks) == 3
    shut = sample(0.733)
    assert np.linalg.norm(shut - neutral, axis=1).max() > 0.004
    print('PASS blink', np.max(np.linalg.norm(shut - neutral, axis=1)) * 1000)
for eye in [m for m in meshes if m.name.startswith('Globe')]:
    assert np.max(np.abs(sample(0.88, eye) - sample(0, eye))) > 0.0004
print('PASS local joints, skin weights, eyes and animation')
