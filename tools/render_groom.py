"""Path-traced local validation of a real Groom and the bound skin. Blender 4.5 Cycles."""

import json
import math
import os
import sys
import time
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

folder, obj, skin, quality, *views = sys.argv[sys.argv.index("--") + 1 :]
folder = Path(folder).resolve()
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
sc.render.engine = "CYCLES"
pref = bpy.context.preferences.addons["cycles"].preferences
pref.compute_device_type = "OPTIX"
pref.get_devices()
for gpu in pref.devices:
    gpu.use = gpu.type == "OPTIX" and "3090" in gpu.name
assert any(gpu.use for gpu in pref.devices)
sc.cycles.device = "GPU"
sc.cycles.samples = int(quality)
sc.cycles.use_denoising = True
sc.cycles.denoiser = "OPENIMAGEDENOISE"
sc.cycles.max_bounces = 6
sc.cycles.diffuse_bounces = 3
sc.cycles.glossy_bounces = 4
sc.cycles_curves.shape = "THICK"
sc.cycles_curves.subdivisions = 2
sc.cycles.use_adaptive_sampling = True
sc.cycles.adaptive_threshold = 0.012
sc.render.resolution_x = 1120 if int(quality) > 16 else 680
sc.render.resolution_y = int(sc.render.resolution_x * 1.17)
sc.render.resolution_percentage = 100
sc.render.image_settings.file_format = "PNG"
sc.render.image_settings.color_mode = "RGB"
sc.view_settings.view_transform = "AgX"
sc.view_settings.look = "AgX - Medium High Contrast"
sc.world = bpy.data.worlds.new("Studio light")
sc.world.use_nodes = True
world = sc.world.node_tree.nodes.get("Background")
world.inputs[0].default_value = (0.49, 0.456, 0.448, 1)
world.inputs[1].default_value = 0.60


def surface(target, name):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    target.data.materials.append(mat)
    ng = mat.node_tree
    return ng.nodes, ng.links.new, ng.nodes.get("Principled BSDF")


def load(nodes, path):
    tex = nodes.new("ShaderNodeTexImage")
    tex.image = bpy.data.images.load(str(Path(path).resolve()))
    return tex


def light(name, position, power, width, color):
    lamp = bpy.data.lights.new(name, "AREA")
    lamp.shape = "DISK"
    lamp.energy = power
    lamp.size = width
    lamp.color = color
    o = bpy.data.objects.new(name, lamp)
    sc.collection.objects.link(o)
    o.location = position
    o.rotation_euler = (
        (Vector((0, 0, 0.7)) - o.location).to_track_quat("-Z", "Y").to_euler()
    )


light("Softbox", (-4.4, -5.7, 5.8), 610, 5.7, (1, 0.955, 0.92))
light("Fill", (4.5, -4, 2.1), 250, 5.4, (0.85, 0.92, 1))
light("Hair", (-1, 3.8, 5.4), 310, 4.2, (1, 0.89, 0.76))
light("Rim", (4.8, 2, 3.7), 180, 3.2, (1, 0.95, 0.9))
verts, uv, loops, polys = [], [], [], []
sockets = [[], []]
for line in Path(obj).read_text().splitlines():
    p = line.split()
    if p[0] == "v":
        x, y, z = map(float, p[1:])
        verts.append((0.1 * x, -0.1 * (z + 0.69), 0.1 * (y - 171.2)))
    if p[0] == "vt":
        uv.append(tuple(map(float, p[1:3])))
    if p[0] == "f":
        ids = [tuple(int(i) - 1 for i in item.split("/")) for item in p[1:]]
        polys.append(tuple(item[0] for item in ids))
        for vertex, tex, *_ in ids:
            u, v = uv[tex]
            loops.append((u, v))
            if 0.87 < v < 0.922 and (u < 0.042 or u > 0.958):
                sockets[int(u > 0.5)].append(verts[vertex])
mesh = bpy.data.meshes.new("Head")
mesh.from_pydata(verts, [], polys)
mesh.update()
head = bpy.data.objects.new(mesh.name, mesh)
sc.collection.objects.link(head)
layer = mesh.uv_layers.new(name="UVMap")
for corner, st in zip(layer.data, loops, strict=True):
    corner.uv = st
for poly in mesh.polygons:
    poly.use_smooth = True
nodes, link, bsdf = surface(head, "Skin")
tex = load(nodes, skin)
link(tex.outputs[0], bsdf.inputs[0])
bsdf.inputs["Roughness"].default_value = 0.51
bsdf.inputs["Subsurface Weight"].default_value = 0.12
bsdf.inputs["Subsurface Scale"].default_value = 0.028
bsdf.inputs["Specular IOR Level"].default_value = 0.31
detail = Path(skin).with_name("normal.png").exists()
if detail:

    def data_texture(name):
        t = load(nodes, Path(skin).with_name(name + ".png"))
        t.image.colorspace_settings.name = "Non-Color"
        return t.outputs[0]

    link(data_texture("roughness"), bsdf.inputs["Roughness"])
    normal = nodes.new("ShaderNodeNormalMap")
    normal.inputs["Strength"].default_value = 0.69
    link(data_texture("normal"), normal.inputs["Color"])
    link(normal.outputs["Normal"], bsdf.inputs["Normal"])
    scatter = nodes.new("ShaderNodeMath")
    scatter.operation = "MULTIPLY"
    scatter.inputs[1].default_value = 0.43
    link(data_texture("scatter"), scatter.inputs[0])
    link(scatter.outputs[0], bsdf.inputs["Subsurface Weight"])
    bsdf.inputs["Subsurface Scale"].default_value = 0.017
    bsdf.inputs["Specular IOR Level"].default_value = 0.26
    light("Window", (-1.5, -4.2, 2.4), 34, 0.67, (0.91, 0.96, 1))
# Preview-only eyes with radial fibres, socket placement from the two small UV islands.
for sign, ring in zip([-1, 1], sockets, strict=True):
    lo = np.min(ring, axis=0)
    hi = np.max(ring, axis=0)
    center = (lo + hi) * 0.5
    radius = (hi[0] - lo[0]) * 0.59
    center[0] -= sign * 0.0067
    center[1] = lo[1] + 0.872 * radius
    center[2] -= 0.0011
    if detail:
        center[2] -= 0.0023
        center[1] += 0.049
        center[0] -= sign * 0.0037
    bpy.ops.mesh.primitive_uv_sphere_add(
        segments=176, ring_count=112, radius=radius, location=center
    )
    eyeball = bpy.context.object
    for f in eyeball.data.polygons:
        f.use_smooth = True
    color = eyeball.data.color_attributes.new(
        name="Iris", type="FLOAT_COLOR", domain="POINT"
    )
    for v in eyeball.data.vertices:
        x, y, z = v.co / radius
        r = math.hypot(x, z)
        ang = math.atan2(z, x)
        if r < (0.168 if detail else 0.20):
            col = (0.004, 0.003, 0.003)
        elif r < (0.455 if detail else 0.493):
            stripe = 0.77 + 0.23 * math.sin(ang * 79 + math.sin(ang * 141) + r * 7)
            k = stripe * (0.42 + 0.58 * max(0, min(1, (0.493 - r) / 0.074)))
            col = (
                (0.099 * k, 0.134 * k, 0.141 * k)
                if detail
                else (0.088 * k, 0.128 * k, 0.135 * k)
            )
        else:
            col = (0.41, 0.366, 0.348) if detail else (0.28, 0.252, 0.235)
        shade = (1 - 0.63 * max(0, min(1, (z + 0.075) * 2.5))) * (
            1 - 0.56 * max(0, min(1, (r - 0.38) * 2))
        )
        color.data[v.index].color = (*(c * shade for c in col), 1)
    nodes, link, bsdf = surface(eyeball, "Iris")
    color = nodes.new("ShaderNodeVertexColor")
    color.layer_name = "Iris"
    link(color.outputs[0], bsdf.inputs[0])
    bsdf.inputs["Roughness"].default_value = 0.074
    bsdf.inputs["IOR"].default_value = 1.345
    bsdf.inputs["Coat Weight"].default_value = 0.074

    # Fine, tapered lash curves on the fitted orbital rim, for the portrait only.
    rng = np.random.default_rng(70 + sign)
    cloud = np.unique(np.array(ring), axis=0)
    lash = bpy.data.curves.new("Lashes", "CURVE")
    lash.dimensions = "3D"
    lash.resolution_u = 3
    lash.bevel_depth = 0.00079 if detail else 0.00046
    lash.bevel_resolution = 1
    brown = bpy.data.materials.new("Lash brown")
    brown.diffuse_color = (0.038, 0.017, 0.011, 1)
    lash.materials.append(brown)
    sc.collection.objects.link(bpy.data.objects.new("Lashes", lash))
    for upper in [True, False]:
        for u in np.linspace(-0.94, 0.96, 106 if upper else 46):
            x0 = (lo[0] + hi[0]) / 2 + sign * u * (hi[0] - lo[0]) * 0.5
            candidates = cloud[np.abs(cloud[:, 0] - x0) < 0.016]
            if not len(candidates):
                continue
            base = candidates[
                np.argmax(candidates[:, 2]) if upper else np.argmin(candidates[:, 2])
            ].copy()
            base[0] = x0
            base[1] -= (0.036 if upper else 0.029) if detail else 0.002
            dist = rng.uniform(0.028, 0.051) * (1 if upper else 0.5) * (0.84 + 0.25 * u)
            base[2] += rng.normal(0, 0.0013)
            if detail:
                base[2] += 0.003 if upper else 0.004
                base[1] -= 0.009
                dist *= 1.24
            spline = lash.splines.new("POLY")
            spline.points.add(4)
            turn = sign * (rng.uniform(0.24, 0.57) + 0.38 * u)
            for k, pt in enumerate(spline.points):
                v = k * 0.25
                pos = base + dist * np.array(
                    [
                        turn * v,
                        -v * 0.86,
                        (0.57 * v * v - 0.12 * v) if upper else -0.61 * v,
                    ]
                )
                pt.co = (*pos, 1)
                pt.radius = 1.2 - v

    if detail:
        from mathutils.bvhtree import BVHTree

        tree = BVHTree.FromPolygons(verts, polys)
        for strand in range(330):
            u = rng.uniform()
            x0 = sign * (0.134 + 0.43 * u)
            y0 = (
                0.832
                + 0.062 * math.sin(2.94 * u)
                - 0.015 * u
                + rng.normal(0, 0.015) * (0.97 - 0.48 * u)
            )
            start, _, _, _ = tree.ray_cast(Vector((x0, -2, y0)), Vector((0, 1, 0)))
            if start is None:
                continue
            spline = lash.splines.new("POLY")
            spline.points.add(4)
            span = rng.uniform(0.028, 0.062)
            for k, pt in enumerate(spline.points):
                tt = k * 0.25
                offset = Vector(
                    (
                        sign * tt * (0.44 + u * 0.58),
                        -0.25 * math.sin(math.pi * tt) - 0.17,
                        tt * (0.91 - u * 1.14) - 0.26 * tt * tt,
                    )
                )
                pt.co = (*(start + offset * span), 1)
                pt.radius = 0.46 * (1 - 0.89 * tt)
bpy.ops.wm.alembic_import(filepath=str(folder / "Studio.abc"), as_background_job=False)
(hair,) = [ob for ob in sc.objects if ob.type == "CURVES"]
manifest = json.loads((folder / "manifest.json").read_text())
assert len(hair.data.curves) == manifest["strands"]
style = manifest.get("style", "classic")
hair.scale = (0.1, 0.1, 0.1)
hair.location = (0, -0.069, -17.12)
nodes, link, old = surface(hair, "Ash blonde")
principled = nodes.new("ShaderNodeBsdfHairPrincipled")
principled.parametrization = "COLOR"
principled.inputs["Roughness"].default_value = 0.345
principled.inputs["Radial Roughness"].default_value = 0.48
principled.inputs["Random Roughness"].default_value = 0.064
attr = nodes.new("ShaderNodeHairInfo")
vec = nodes.new("ShaderNodeCombineXYZ")
# Adjacent filaments sample nearby pixels of a photographed lock.
rng = np.random.default_rng(945)
sizes = json.loads((folder / "groups.json").read_text())
assert sum(sizes) == manifest["strands"]
swatches = np.concatenate(
    [np.clip(rng.normal(rng.uniform(0.025, 0.975), 0.011, n), 0, 1) for n in sizes]
)
hair.data.attributes.new("swatch", "FLOAT", "CURVE").data.foreach_set(
    "value", swatches.astype("f")
)
sample = nodes.new("ShaderNodeAttribute")
sample.attribute_name = "swatch"
link(sample.outputs["Fac"], vec.inputs[0])
link(attr.outputs["Intercept"], vec.inputs[1])
tex = load(nodes, folder / "locks.png")
tex.image_user.use_auto_refresh = False
link(vec.outputs[0], tex.inputs[0])
tint = nodes.new("ShaderNodeMixRGB")
tint.blend_type = "MULTIPLY"
tint.inputs[0].default_value = 1
tint.inputs[2].default_value = (0.395, 0.411, 0.441, 1)
link(tex.outputs[0], tint.inputs[1])
gradient = nodes.new("ShaderNodeValToRGB")
gradient.color_ramp.elements[0].color = (0.42, 0.40, 0.39, 1)
gradient.color_ramp.elements[1].position = 0.24
link(attr.outputs["Intercept"], gradient.inputs[0])
shade = nodes.new("ShaderNodeMixRGB")
shade.blend_type = "MULTIPLY"
shade.inputs[0].default_value = 1
link(tint.outputs[0], shade.inputs[1])
link(gradient.outputs[0], shade.inputs[2])
if style == "classic":
    link(shade.outputs[0], principled.inputs["Color"])
else:
    cine = style == "cinematic"
    # Principled Hair includes internal transmission. Vary absorption per
    # strand as well as by lock, with a shorter dark band for short hairs.
    principled.inputs["Roughness"].default_value = 0.26 if cine else 0.29
    principled.inputs["Radial Roughness"].default_value = 0.39
    principled.inputs["Random Roughness"].default_value = 0.17
    tint.inputs[2].default_value = (0.49, 0.49, 0.48, 1)
    gradient.color_ramp.elements[0].color = (0.32, 0.29, 0.26, 1)
    gradient.color_ramp.elements[1].position = 0.19
    gradient.color_ramp.interpolation = "EASE"
    lightness = nodes.new("ShaderNodeMapRange")
    lightness.inputs["To Min"].default_value = 0.59 if cine else 0.68
    lightness.inputs["To Max"].default_value = 1.48 if cine else 1.36
    link(attr.outputs["Random"], lightness.inputs[0])
    fiber = nodes.new("ShaderNodeMixRGB")
    fiber.blend_type = "MULTIPLY"
    fiber.inputs[0].default_value = 1
    link(shade.outputs[0], fiber.inputs[1])
    link(lightness.outputs[0], fiber.inputs[2])
    link(fiber.outputs[0], principled.inputs["Color"])
link(principled.outputs[0], nodes.get("Material Output").inputs[0])
bpy.ops.object.camera_add()
camera = bpy.context.object
sc.camera = camera
compare = os.environ.get("STUDIO_GROOM_COMPARE") == "1"
camera.data.lens = 96 if compare else (99 if detail else 97)
if compare:
    sc.cycles.adaptive_threshold = 0.006
for value in views:
    yaw = math.radians(float(value))
    target = Vector((0, 0, 0.08 if compare else 0.34))
    camera.location = target + Vector(
        (
            -math.sin(yaw) * 12,
            -math.cos(yaw) * 12,
            0.46 if compare else (0.99 if detail and abs(int(value)) < 60 else 0.24),
        )
    )
    camera.rotation_euler = (
        (target - camera.location).to_track_quat("-Z", "Y").to_euler()
    )
    sc.render.filepath = str(folder / f"portrait-{value}.png")
    start = time.monotonic()
    bpy.ops.render.render(write_still=True)
    print("PASS OptiX", value, quality, round(time.monotonic() - start, 2), flush=True)
