"""Blender close-ups of evaluated GLB frames. No reference photos."""

import sys, bpy, math
from mathutils import Vector
from pathlib import Path

src = Path(sys.argv[sys.argv.index('--') + 1])
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
sc.render.fps = 30
sc.render.fps_base = 1.0
bpy.ops.import_scene.gltf(filepath=str(src.resolve()))
sc.render.engine = 'CYCLES'
sc.cycles.device = 'CPU'
sc.cycles.samples = 6
sc.cycles.max_bounces = 2
sc.cycles.use_denoising = True
sc.cycles.seed = 42
sc.render.resolution_x = 360
sc.render.resolution_y = 188
sc.render.resolution_percentage = 100
sc.render.image_settings.file_format = 'PNG'
sc.render.image_settings.color_mode = 'RGB'
sc.view_settings.view_transform = 'Standard'
sc.world = bpy.data.worlds.new('studio world')
sc.world.color = (0.24, 0.25, 0.27)
bpy.ops.object.camera_add()
cam = bpy.context.object
sc.camera = cam
cam.data.type = 'ORTHO'
cam.data.ortho_scale = 0.072
cam.data.clip_start = 0.001
cam.location = (0, -1, -0.002)
cam.rotation_euler = (math.pi / 2, 0, 0)
bpy.ops.object.light_add(type='SUN')
sun = bpy.context.object
sun.data.angle = math.radians(26)
sun.rotation_euler = Vector((0.4, 0.9, -0.55)).to_track_quat('-Z', 'Y').to_euler()
sun.data.energy = 2.7
for i in map(int, sys.argv[sys.argv.index('--') + 2 :]):
    sc.frame_set(i)
    sc.render.filepath = str((src.parent / f'frame{i}.png').resolve())
    bpy.ops.render.render(write_still=True)
