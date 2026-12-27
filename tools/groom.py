"""Generate centimetre-scale hair curves for the fitted head. Run in factory Blender."""

import hashlib
import json
import os
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

args = sys.argv[sys.argv.index("--") + 1 :]
folder, obj, guides = map(Path, args[:3])
(style,) = args[3:] or ["classic"]
if style not in ("classic", "realistic", "cinematic"):
    raise ValueError("Expected classic, realistic or cinematic")
folder = folder.resolve()
abc = folder / "Studio.abc"
bpy.ops.wm.read_factory_settings(use_empty=True)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


mesh_hash = sha(obj)
validation = obj.parent / "validation.json"
meta = json.loads(validation.read_text()) if validation.is_file() else {}
phase3 = mesh_hash == meta.get("geometry_sha256") and (
    (obj.parent / "source.obj").is_file()
    or (
        meta.get("topology") == "PASS"
        and meta.get("vertices") == 24049
        and meta.get("unit") == "cm"
        and meta.get("axes") == "Y up, +Z front"
        and meta.get("template_sha256")
        == "49746887fcceff0f5907d88a15c3da51b12c7d81403a2ad6eb37087fd72b88a3"
    )
)
if not phase3:
    fixture = Path(__file__).resolve().parents[1] / ".fixtures/rig.json"
    if not fixture.is_file() or mesh_hash != json.loads(fixture.read_text())["geometry_sha256"]:
        raise ValueError("Groom vaatii tarkistetun Studio-pään.")
verts, faces = [], []
for line in obj.read_text().splitlines():
    p = line.split()
    if p and p[0] == "v":
        x, y, z = map(float, p[1:])
        verts.append((x, -z, y))
    elif p and p[0] == "f":
        faces.append(tuple(int(f.split("/")[0]) - 1 for f in p[1:]))
tree = BVHTree.FromPolygons(verts, faces)
rng = np.random.default_rng(42)
steps = 40
t = np.linspace(0, 1, steps)
bundles = []
centres = []
for i_guide, line in enumerate(guides.read_text().splitlines()):
    g = json.loads(line)
    coords = np.array(g["points"])[:, [0, 2, 1]] * [1, -1, 1] + [0, 0.69, 171.2]
    # Remove the buried segment, then project each individual root to the actual OBJ.
    for i, point in enumerate(coords[:10]):
        hit, normal, _, distance = tree.find_nearest(point)
        if normal.dot(Vector(point) - hit) > 0:
            coords = coords[i:]
            break
    if len(coords) < 2:
        raise ValueError("Invalid guide")
    coords = np.vstack((hit, coords))
    along = np.r_[0, np.cumsum(np.linalg.norm(np.diff(coords, axis=0), axis=1))]
    # Add an undercoat whose follicles spread out across the sides and crown.
    # Preserve the long, lifted crown locks in the outer layer.
    start = 0.0
    if rng.random() < 0.57 and along[-1] > 25 and i_guide < 2480:
        at_side = coords[np.argmin(abs(coords[:, 2] - 182)), 1] < 5
        end = 0.38 if at_side else 0.50
        start = rng.uniform(0.03, end)
    wind = (start + (1 - start) * t) * along[-1]
    center = np.stack([np.interp(wind, along, coord) for coord in coords.T], axis=-1)
    if start:
        base = tree.find_nearest(center[0])[0]
        if base.z < 181.8 and base.y < 6.0:
            wind = t * along[-1]
            center = np.stack(
                [np.interp(wind, along, coord) for coord in coords.T], axis=-1
            )
        else:
            center += (np.array(base) - center[0]) * np.maximum(
                0, 1 - t[:, None] * 3.8
            ) ** 2
    # Loosely stagger the ends of the clumps, reducing the cut edge.
    center += rng.uniform(-1.35, 1.35, 3) * t[:, None] ** 3
    if along[-1] > 25:
        phase = rng.random() * np.pi * 2
        center[:, 0] += np.sin(phase + t * 14) * np.clip(t - 0.43, 0, 1) * 2.1

    n = (
        117
        if g["width"] > 0.55
        else 54
        if g["width"] > 0.24
        else 22
        if g["width"] > 0.10
        else 8
    )
    radius = max(0.068, g["width"] * 0.29)
    offset = rng.normal(size=(n, 1, 3)) * radius
    wave = rng.uniform(-np.pi, np.pi, size=(n, 1, 3)) + t[None, :, None] * rng.uniform(
        5, 16, size=(n, 1, 1)
    )
    bundle = center + offset + np.sin(wave) * (0.054 + 0.109 * t[:, None])
    bundle += rng.normal(0, 0.37, (n, 1, 3)) * t[None, :, None] ** 3
    # Shift the outer layer in smooth S-curves. Upper strands share the sweep.
    if along[-1] > 25:
        view = np.clip((178 - center[:, 2]) * 0.067, 0, 1)
        side = np.tanh(center[:, 0] * 0.4)
        drape = np.sin(center[:, 2] * 0.46 - 0.2) * view
        bundle[:, :, 0] += drape * side * 0.94
        bundle[:, :, 1] += np.cos(center[:, 2] * 0.39 + phase) * view * 1.14
        bundle[:, :, 0] += np.sin(phase + t * 21) * np.clip(t - 0.35, 0, 1) * 1.24
        # The layer against the skull stays behind the ear.
        bundle[:, :, 1] += (
            view * (1 - view) * np.maximum(0, 5.3 - bundle[:, :, 1]) * 0.77
        )
    if phase3:
        # Keep the roots together and fan out just the perimeter fibres.
        fine = rng.random((n, 1, 1)) < 0.083
        spread = np.sin(np.pi * t)[None, :, None] ** 0.9
        bundle += (
            fine
            * spread
            * (np.sin(wave * 1.35) * 0.19 + rng.normal(0, 0.29, (n, 1, 3)))
        )
        # Flatten the high tufts along the centre part and soften clump boundaries.
        crown = np.clip((bundle[:, :, 2] - 184) / 4, 0, 1)
        bundle[:, :, 2] -= 0.68 * crown
        bundle[:, :, 0] -= 0.29 * crown
    centres.append(n)
    for strand in bundle:
        root = tree.find_nearest(strand[0])[0]
        strand[0] = root
        for k in range(1, steps):
            point = Vector(strand[k])
            hit, norm, _, dist = tree.find_nearest(point, 1.8)
            if hit is not None and norm.dot(point - hit) < 0 and point.z > 156.5:
                strand[k] = hit + norm * 0.025
    bundles.append(bundle)
points = np.concatenate(bundles).astype(np.float32)
if phase3:
    # Thin underlayer along the part. Redistribute a subset instead of inflating the
    # curve budget. Sample the true crown from above and comb away from the seam.
    roots = np.random.default_rng(433)
    for index in roots.choice(len(points), size=8350, replace=False):
        y0 = roots.uniform(-6.86, 3.8)
        line = 1.46 - 0.11 * y0 + 0.17 * np.sin(0.8 * y0)
        x0 = np.clip(roots.normal(line - 0.5, 2.1), -4.25, 4.85)
        if abs(x0 - line) < 0.045:
            continue
        side = np.sign(x0 - line)
        drift = roots.uniform(2.6, 5.0)
        length = roots.uniform(3.2, 5.3)
        lift = roots.uniform(0.16, 0.71)
        path = []
        phase0 = roots.uniform(0, 6.283)
        for u in t:
            cx = (
                x0
                + side * length * u * (1 - 0.26 * u)
                + 0.18 * u * np.sin(phase0 + u * 5)
            )
            cy = y0 + drift * u * u + 0.13 * u * np.sin(phase0 + u * 7)
            hit, normal, _, _ = tree.ray_cast(
                Vector((cx, cy, 205)), Vector((0, 0, -1)), 28
            )
            if hit is None or hit.z < 182.5:
                break
            gap = (0.044 + lift * np.sin(np.pi * u * 0.9)) * (
                1 - np.exp(-26 * u)
            ) + 0.14 * u
            path.append(np.array(hit) + np.array(normal) * gap)
        if len(path) == steps:
            points[index] = path
count = len(points)
radii = (rng.uniform(0.0030, 0.0048, size=(count, 1)) * (1 - 0.93 * t**4)).astype(
    np.float32
)
if phase3:
    radii *= rng.uniform(0.74, 1.02, (count, 1))
if style != "classic":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from groom_fibers import grow

    points, radii, centres = grow(points, centres, tree, style)
    count = len(points)
assert sum(centres) == count
(folder / "groups.json").write_text(json.dumps(centres))
curves = bpy.data.hair_curves.new("Studio")
hair = bpy.data.objects.new("Studio", curves)
bpy.context.scene.collection.objects.link(hair)
curves.add_curves([steps] * count)
curves.attributes.new("radius", "FLOAT", "POINT")
curves.attributes.new("curve_type", "INT8", "CURVE")
# Blender stores Poly as 1, Catmull-Rom as 0.
curves.attributes["curve_type"].data.foreach_set(
    "value", np.zeros(count, dtype=np.int8)
)
curves.attributes["position"].data.foreach_set("vector", points.ravel())
curves.attributes["radius"].data.foreach_set("value", radii.ravel())
bpy.context.view_layer.update()
assert "FINISHED" in bpy.ops.wm.alembic_export(
    filepath=str(abc),
    start=1,
    end=1,
    curves_as_mesh=False,
    global_scale=1,
    as_background_job=False,
)
bpy.ops.wm.read_factory_settings(use_empty=True)
assert "FINISHED" in bpy.ops.wm.alembic_import(
    filepath=str(abc), as_background_job=False
)
(loaded,) = bpy.context.scene.objects
assert loaded.type == "CURVES" and len(loaded.data.curves) == count
xyz = np.empty_like(points)
rr = np.empty_like(radii)
loaded.data.attributes["position"].data.foreach_get("vector", xyz.ravel())
loaded.data.attributes["radius"].data.foreach_get("value", rr.ravel())
err = float(np.max(np.abs(points - xyz)))
width_err = float(np.max(np.abs(radii - rr)))
roots = max(tree.find_nearest(x)[-1] for x in xyz[:, 0])
assert err < 0.001 and roots < 0.001 and width_err < 0.0001
assert np.isfinite(xyz).all() and xyz[:, :, 2].max() > 190
data = {
    "style": style,
    "groups": len(centres),
    "geometry_sha256": mesh_hash,
    "view_angles": {"input": 0, "angle": float(os.environ.get("STUDIO_GROOM_ANGLE", "30")), "side": 90},
    "unit": "cm",
    "up": "+Y",
    "front": "+Z",
    "strands": count,
    "points_per_strand": steps,
    "diameter_cm": [float(2 * radii[:, 0].min()), float(2 * radii[:, 0].max())],
    "max_roundtrip_cm": err,
    "max_radius_error_cm": width_err,
    "max_root_distance_cm": roots,
    "blender": bpy.app.version_string,
    "alembic_sha256": sha(abc),
    "atlas_sha256": sha(folder / "locks.png"),
}
print("PASS", data)
(folder / "manifest.json").write_text(json.dumps(data, indent=2))
