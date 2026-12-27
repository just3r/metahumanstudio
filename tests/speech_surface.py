"""Measure imported triangles and independently evaluated preview in mm, including BVH crossings."""

import os, sys, json, bpy, numpy as np
from pathlib import Path
from mathutils.bvhtree import BVHTree


def read(p):
    return json.loads(Path(p).read_text())


lips = read('frontend/face/lips.json')
u, l = [np.array(lips[k]) for k in ('upper', 'lower')]


def region(ids, tri):
    inside = np.isin(tri, ids).any(1)
    return tri[inside]


def depths(v, tri, upper):
    # Vertical rays through the central contact band. Sample the lowest
    # surface of the upper lip and the highest one of the lower lip.
    p = v[np.asarray(tri)]
    p = p[np.max(abs(p[:, :, 0]), axis=1) < 17]
    a, b, c = p.transpose(1, 0, 2)
    s, t = b - a, c - a
    det = s[:, 0] * t[:, 2] - s[:, 2] * t[:, 0]
    # Grid limited to the projected triangle bounding boxes.
    lo = np.floor(p[:, :, [0, 2]].min(axis=1) * 5).astype(int)
    hi = np.ceil(p[:, :, [0, 2]].max(axis=1) * 5).astype(int)
    size = hi - lo
    n = size.prod(axis=1)
    keep = (abs(det) > 1e-8) & (n > 0)
    n = n * keep
    i = np.repeat(np.arange(len(n)), n)
    k = np.arange(n.sum()) - np.repeat(n.cumsum() - n, n)
    x, z = lo[i].T
    x += k % size[i, 0]
    z += k // size[i, 0]
    dx = x * 0.2 - a[i, 0]
    dz = z * 0.2 - a[i, 2]
    u = (dx * t[i, 2] - dz * t[i, 0]) / det[i]
    w = (dz * s[i, 0] - dx * s[i, 2]) / det[i]
    ok = (u >= 0) & (w >= 0) & (w + u <= 1) & (abs(x) <= 50) & (z >= 300) & (z < 650)
    y = a[i, 1] + u * s[i, 1] + w * t[i, 1]
    result = np.full((101, 350), np.inf if upper else -np.inf)
    (np.minimum if upper else np.maximum).at(result, (x[ok] + 50, z[ok] - 300), y[ok])
    return result


def measure(v):
    border = v[u[12:-12]] - v[l[12:-12]]
    hits = BVHTree.FromPolygons(v.tolist(), upper, all_triangles=True).overlap(
        BVHTree.FromPolygons(v.tolist(), lower, all_triangles=True)
    )
    count = sum(1 for i, j in hits if not set(upper[i]).intersection(lower[j]))
    gap = depths(v, upper, True) - depths(v, lower, False)
    finite = gap[np.isfinite(gap)]
    return dict(
        crossings=count,
        rays=len(finite),
        overlap_mm2=round(float((finite < 0).sum() * 0.04), 3),
        depth_mm=round(max(0.0, -float(finite.min())), 4) if len(finite) else None,
        strip_min_mm=round(float(finite.min()), 4) if len(finite) else None,
        vertical_mm=round(float(np.median(border[:, 1])), 4),
        min_pair_mm=round(float(np.linalg.norm(border, axis=1).min()), 4),
        median_pair_mm=round(float(np.median(np.linalg.norm(border, axis=1))), 4),
        width_mm=round(float(np.linalg.norm(v[u[-1]] - v[u[0]])), 4),
    )


for name in sys.argv[sys.argv.index('--') + 1 :]:
    d = Path(name)
    raw = read(d / 'raw.json')
    track = read(d / 'motion.json')
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.fps = 30
    sc.render.fps_base = 1.0
    bpy.ops.import_scene.gltf(filepath=str((d / 'speech.glb').resolve()), merge_vertices=False)
    face = max([o for o in sc.objects if o.type == 'MESH'], key=lambda o: len(o.data.vertices))
    tri = np.asarray([list(p.vertices) for p in face.data.polygons])
    live = np.fromfile(d / 'live.f32', 'f').reshape(len(track['frames']) + 1, -1, 3) * 1000
    assert len(live[0]) == len(face.data.vertices)
    upper, lower = [region(group, tri).tolist() for group in (u[4:-4], l[4:-4])]
    idx = np.unique(np.array(upper + lower))

    def surface(x):
        sc.frame_set(x)
        m = face.evaluated_get(bpy.context.evaluated_depsgraph_get())
        a = np.empty(3 * len(m.data.vertices), dtype='f')
        m.data.vertices.foreach_get('co', a)
        return a.reshape(-1, 3)[:, [0, 2, 1]] * [1000, 1000, -1000]

    print('rest mm', np.abs(live[-1] - surface(len(track['frames']) - 1)).max(), flush=True)
    assert np.abs(live[-1] - surface(len(track['frames']) - 1)).max() < 0.1
    summary = dict(
        fps=track['fps'],
        source=raw['fps'],
        seconds=raw['seconds'],
        source_frames=len(raw['frames']),
        raw_timestamp_max_error_s=float(
            np.max(np.abs(np.arange(len(raw['frames'])) / 60 - raw['timestamps']))
        ),
        frames=[],
        rest=measure(live[-1]),
    )
    for i, (pose, t) in enumerate(zip(track['frames'], track['timestamps'])):
        b = surface(i)
        summary['frames'].append(
            dict(
                i=i,
                t=t,
                nearest_source=min(2 * i, len(raw['frames']) - 1),
                close=pose.get('mouthClose', 0),
                jaw=pose.get('jawOpen', 0),
                pucker=pose.get('mouthPucker', 0),
                funnel=pose.get('mouthFunnel', 0),
                preview=measure(live[i]),
                glb=measure(b),
            )
        )
    for k in ('preview', 'glb'):
        print(
            k,
            'cross frames',
            sum(bool(f[k]['crossings']) for f in summary['frames']),
            summary['rest'],
        )
    (Path(os.environ['E']) / (name + '-speech.json')).write_text(json.dumps(summary, indent=2))
