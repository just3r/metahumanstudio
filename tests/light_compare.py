import os, sys, json, math, bpy
from pathlib import Path as D
from mathutils import Vector

name = sys.argv[sys.argv.index('--') + 1]
inp = D('state/jobs') / D(name + '.id').read_text().strip() / 'downloads/glb-png-arkit-v3.glb'
target = D('renders')
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
bpy.ops.import_scene.gltf(filepath=str(inp.resolve()), merge_vertices=False)
meshes = [o for o in sc.objects if o.type == 'MESH']
report = {}
for m in meshes:
    report[m.name] = dict(
        vertices=len(m.data.vertices),
        polygons=len(m.data.polygons),
        materials=[x.name for x in m.data.materials],
        morphs=len(m.data.shape_keys.key_blocks) - 1 if m.data.shape_keys else 0,
    )
report['images'] = {
    im.name: [*im.size, im.colorspace_settings.name] for im in bpy.data.images if im.size[0]
}
print('BLENDER', report, flush=True)
(D(os.environ['E']) / (name + '-blender.json')).write_text(json.dumps(report, indent=2))
if name == 'O':
    sys.exit(0)
sc.render.engine = 'CYCLES'
sc.cycles.device = 'CPU'
sc.cycles.samples = 10
sc.cycles.max_bounces = 3
sc.cycles.use_denoising = True
sc.cycles.seed = 42
sc.render.resolution_x = sc.render.resolution_y = 720
sc.render.resolution_percentage = 100
sc.render.image_settings.file_format = 'PNG'
sc.render.image_settings.color_mode = 'RGB'
sc.view_settings.view_transform = 'Standard'
sc.world = bpy.data.worlds.new('studio world')
sc.world.color = (0.16, 0.17, 0.19)
bpy.ops.object.camera_add()
cam = bpy.context.object
sc.camera = cam
cam.data.type = 'ORTHO'
cam.data.ortho_scale = 0.314
cam.data.clip_start = 0.001
bpy.ops.object.light_add(type='SUN')
sun = bpy.context.object
sun.data.angle = math.radians(26)
bpy.ops.object.light_add(type='SUN')
fill = bpy.context.object
fill.data.angle = math.radians(37)
clay = bpy.data.materials.new('matte')
clay.diffuse_color = (0.54, 0.54, 0.54, 1)
clay.roughness = 0.82
orig = {m.name: [x for x in m.data.materials] for m in meshes}

mat = next(m for m in bpy.data.materials if m.name.startswith('Head_Skin'))
nodes = [n for n in mat.node_tree.nodes if n.type == 'TEX_IMAGE' and n.image]
for n in nodes:
    print(n.name, n.image.name, n.image.colorspace_settings.name)
link = next(n for n in nodes if n.image.colorspace_settings.name == 'sRGB')
for variant in sys.argv[sys.argv.index('--') + 2 :]:
    path = D('state/textures') / variant / 'face.png'
    link.image = bpy.data.images.load(str(path.resolve()))
    for angle in [0, 65]:
        a = math.radians(angle)
        right = Vector((math.cos(a), -math.sin(a), 0))
        front = Vector((-math.sin(a), -math.cos(a), 0))
        up = Vector((0, 0, 1))
        cam.location = front + up * 0.041
        cam.rotation_euler = (-front).to_track_quat('-Z', 'Y').to_euler()
        for side in (-1, 1):
            sun.rotation_euler = (
                (-(front * 0.31 + right * side + up * 0.42)).to_track_quat('-Z', 'Y').to_euler()
            )
            sun.data.energy = 3
            fill.rotation_euler = (
                (-(front * 0.6 - right * side + up * 0.20)).to_track_quat('-Z', 'Y').to_euler()
            )
            fill.data.energy = 0.42
            sc.render.filepath = str((target / f'{variant}-{angle}-{side}.png').resolve())
            bpy.ops.render.render(write_still=True)
    bpy.data.images.remove(link.image)
