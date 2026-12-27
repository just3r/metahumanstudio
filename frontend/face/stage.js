import { mouthContact } from './mouth.js';
import { guardSurface } from './constraints.js';
import { tissue } from './tissue.js';
import { faceSpec } from './fit.js';
import { compileDNA } from './logic.js';

// The GLB splits vertices at UV cuts. Share the rebuilt normals on both sides.
function seamGroups(p) {
  const match = new Map();
  for (let i = 0; i < p.length; i += 3) {
    const key = p[i] + ',' + p[i + 1] + ',' + p[i + 2];
    if (!match.has(key)) match.set(key, []);
    match.get(key).push(i);
  }
  return [...match.values()].filter((group) => group.length > 1);
}
function surfaceNormals(g, groups) {
  g.computeVertexNormals();
  const a = g.attributes.normal.array;
  for (const group of groups) {
    let x = 0,
      y = 0,
      z = 0;
    for (const i of group) {
      x += a[i];
      y += a[i + 1];
      z += a[i + 2];
    }
    const length = Math.hypot(x, y, z) || 1;
    for (const i of group) {
      a[i] = x / length;
      a[i + 1] = y / length;
      a[i + 2] = z / length;
    }
  }
}
export async function makeStage(parts, anchors, id) {
  const start = performance.now();
  const spec = faceSpec(parts, anchors, id, tissue);
  const rig = await compileDNA(spec);
  const guard = guardSurface(spec.meshes[0]);
  const mouth = mouthContact(spec);
  const seams = spec.meshes.map((m) => (m.name === 'Head_Skin' ? seamGroups(m.position) : []));
  const names = spec.joints.map((j) => j.name);
  const elapsed = Math.round(performance.now() - start);
  const neutral = spec.meshes.map((m) => m.normal.slice());
  return {
    rig,
    names,
    elapsed,
    spec,
    apply(pose) {
      const o = rig.calculate(pose);
      const rest = !o.shapes.some((x) => x !== 0);
      parts.forEach(({ geometry: g }, i) => {
        const { position, normal } = g.attributes;
        const vertices = rig.skin(i);
        if (i === 0 && !rest) {
          mouth(vertices, rig.skin(3), pose);
          guard(vertices);
        }
        position.array.set(vertices);
        position.needsUpdate = true;
        if (!rest) surfaceNormals(g, seams[i]);
        else {
          normal.array.set(neutral[i]);
          normal.needsUpdate = true;
        }
        g.boundingSphere = null;
        g.boundingBox = null;
      });
    },
  };
}
