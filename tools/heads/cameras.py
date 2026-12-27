"""Export fitted optical cameras, aligned with the GLB coordinate frame."""

import json
import sys
from pathlib import Path

import bpy
from mathutils import Matrix

d = Path(sys.argv[sys.argv.index('--') + 1])
bpy.ops.wm.read_factory_settings(use_empty=True)
items = json.loads((d / 'cameras.json').read_text())['items']
axis = Matrix(((1, 0, 0, 0), (0, 0, -1, 0), (0, 1, 0, 0), (0, 0, 0, 1)))
for i, r in enumerate(items):
    w, h = r['image_size']
    cam = bpy.data.cameras.new(f'View_{i + 1:02d}')
    cam.sensor_fit = 'HORIZONTAL'
    cam.sensor_width = 36
    cam.lens = 36 * r['intrinsics']['fx'] / w
    obj = bpy.data.objects.new(cam.name, cam)
    bpy.context.collection.objects.link(obj)
    obj.matrix_world = axis @ Matrix(r['camera_to_world'])
    obj['width'] = w
    obj['height'] = h
    obj['focal_length_35mm'] = r['focal_length_mm']
bpy.ops.export_scene.fbx(
    filepath=str(d / 'cameras.fbx'),
    object_types={'CAMERA'},
    bake_anim=False,
    axis_forward='-Z',
    axis_up='Y',
    use_custom_props=True,
)
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.fbx(filepath=str(d / 'cameras.fbx'), use_anim=False)
cams = sorted(
    [obj for obj in bpy.context.scene.objects if obj.type == 'CAMERA'], key=lambda o: o.name
)
assert len(cams) == len(items)
for obj, r in zip(cams, items):
    expected = axis @ Matrix(r['camera_to_world'])
    assert (obj.matrix_world.translation - expected.translation).length < 0.001
    assert abs(obj.matrix_world.to_quaternion().dot(expected.to_quaternion())) > 0.9999
