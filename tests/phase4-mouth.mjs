import { asset } from './phase4-asset.mjs';
import { faceSpec } from '../frontend/face/fit.js';
import { compileDNA } from '../frontend/face/logic.js';
import { tissue } from '../frontend/face/tissue.js';
import { guardSurface } from '../frontend/face/constraints.js';
import { mouthContact } from '../frontend/face/mouth.js';
import lips from '../frontend/face/lips.json' with { type: 'json' };
import factory from '../.candidate/static/riglogic.mjs';
import assert from 'node:assert/strict';
const { anchors, parts } = asset(),
  spec = faceSpec(parts, anchors, 'mouthtest', tissue);
const rig = await compileDNA(spec, factory);
const mouth = mouthContact(spec),
  guard = guardSurface(spec.meshes[0]);
const distance = (p, i, j) =>
  Math.hypot(p[3 * i] - p[3 * j], p[3 * i + 1] - p[3 * j + 1], p[3 * i + 2] - p[3 * j + 2]);
const teeth = parts[3].geometry,
  rest = teeth.attributes.position.array;
let max = 0,
  closures = [];
for (const jawOpen of [0, 0.08, 0.15, 0.25, 0.35, 0.45, 0.54]) {
  for (const mouthClose of [0, 1]) {
    const pose = { jawOpen, mouthClose };
    rig.calculate(pose);
    const t = rig.skin(3),
      v = rig.skin(0);
    mouth(v, t, pose);
    guard(v);
    for (let k = 0; k < teeth.index.array.length; k++) {
      const a = teeth.index.array[k],
        b = teeth.index.array[k % 3 === 2 ? k - 2 : k + 1];
      if (a < 2977 || b < 2977) continue;
      max = Math.max(max, Math.abs(distance(rest, a, b) - distance(t, a, b)) * 1000);
    }
    for (let i = 2977 * 3; i < 5185 * 3; i++) assert.ok(Math.abs(rest[i] - t[i]) < 1e-6);
    const gap = lips.upper.map((i, k) => (v[3 * i + 1] - v[3 * lips.lower[k] + 1]) * 1000);
    const neutral = lips.upper.map(
      (i, k) =>
        (spec.meshes[0].position[3 * i + 1] - spec.meshes[0].position[3 * lips.lower[k] + 1]) * 10,
    );
    const dy = gap.map((g, i) => g - neutral[i]).slice(5, -5);
    console.log(
      jawOpen,
      mouthClose,
      'relative lip gap mm',
      ...[Math.min(...dy), dy[18], Math.max(...dy)].map((x) => x.toFixed(2)),
    );
    if (mouthClose && jawOpen <= 0.25) closures.push(Math.abs(dy[18]));
  }
}
console.log('Maximum crown edge change, mm', max);
assert.ok(max < 0.00005);
assert.ok(Math.max(...closures) < 0.6);
