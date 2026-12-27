"""Run in Blender background with factory settings. No scene from the user is opened."""

import sys
import json
from pathlib import Path
import bpy
from mathutils import Vector

directory = Path(sys.argv[sys.argv.index('--') + 1])
vertices, uv, faces, corners = [], [], [], []
for line in (directory / 'head.obj').read_text().splitlines():
    p = line.split()
    if p[0] == 'v':
        x, y, z = map(float, p[1:])
        vertices.append(Vector((x / 100, -z / 100, y / 100)))
    if p[0] == 'vt':
        corners.append(tuple(map(float, p[1:])))
    if p[0] == 'f':
        indices = [tuple(int(i) - 1 for i in item.split('/')) for item in p[1:]]
        faces.append(tuple(t[0] for t in indices))
        uv.extend(corners[t[1]] for t in indices)

result = {'blender': bpy.app.version_string}
for skeletal in [False, True]:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    mesh = bpy.data.meshes.new('head_lod0_mesh')
    mesh.from_pydata(vertices, [], faces)
    mesh.update()
    obj = bpy.data.objects.new(mesh.name, mesh)
    bpy.context.collection.objects.link(obj)
    layer = mesh.uv_layers.new(name='UVMap')
    for corner, st in zip(layer.data, uv, strict=True):
        corner.uv = st
    for p in mesh.polygons:
        p.use_smooth = True
    if skeletal:
        # Only a carrier for the UE import_from_template SkeletalMesh parameter.
        bpy.ops.object.armature_add()
        arm = bpy.context.object
        arm.name = 'FitCarrier'
        arm.data.bones[0].name = 'root'
        obj.parent = arm
        obj.modifiers.new('Bind', 'ARMATURE').object = arm
        obj.vertex_groups.new(name='root').add(list(range(len(vertices))), 1, 'REPLACE')
    name = 'fit.fbx' if skeletal else 'head.fbx'
    path = str(directory / name)
    if '--verify-only' not in sys.argv:
        bpy.ops.export_scene.fbx(
            filepath=path,
            object_types={'MESH', 'ARMATURE'},
            use_mesh_modifiers=False,
            add_leaf_bones=False,
            bake_anim=False,
            apply_unit_scale=True,
            axis_forward='-Z',
            axis_up='Y',
            use_triangles=False,
        )
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.fbx(filepath=path, use_anim=False)
    (loaded,) = [o for o in bpy.context.scene.objects if o.type == 'MESH']
    m = loaded.data
    delta = (
        max(
            ((loaded.matrix_world @ b.co) - a).length
            for a, b in zip(vertices, m.vertices, strict=True)
        )
        * 100
    )
    uv_error = max(
        (b.uv - Vector(a)).length for a, b in zip(uv, m.uv_layers.active.data, strict=True)
    )
    same = all(a == tuple(b.vertices) for a, b in zip(faces, m.polygons, strict=True))
    bound = loaded.find_armature() is not None
    valid = same and delta < 0.001 and uv_error < 1e-5 and bound == skeletal
    result[name] = dict(
        vertices=len(m.vertices),
        faces=len(m.polygons),
        ordered_faces=same,
        max_error_cm=delta,
        max_uv_error=uv_error,
        single_root=bound,
        passed=valid,
    )
(directory / 'roundtrip.json').write_text(json.dumps(result, indent=2))
if not all(result[f]['passed'] for f in ('fit.fbx', 'head.fbx')):
    raise ValueError('FBX round trip failed')
