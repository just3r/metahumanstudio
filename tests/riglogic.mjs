import assert from 'node:assert/strict';
import { compileDNA } from '../frontend/face/logic.js';
import factory from '../.candidate/static/riglogic.mjs';
const dna = await compileDNA(
  {
    name: 'Math test',
    raw: ['lift', 'open'],
    pairs: { raised: ['lift', 'open'] },
    maps: { creases: 'lift' },
    joints: [
      { name: 'root', pivot: [0, 0, 0] },
      { name: 'jaw', pivot: [0, 0, 0], drivers: { open: [0, 0, 0, 90], lift: [0, 1, 0] } },
    ],
    meshes: [
      {
        name: 'strip',
        position: new Float32Array([0, 0, 0, 1, 0, 0, 0, 0, 1]),
        normal: new Float32Array([0, 1, 0, 0, 1, 0, 0, 1, 0]),
        uv: new Float32Array(6),
        tri: new Uint32Array([0, 2, 1]),
        slots: 1,
        bones: new Uint16Array([0, 0, 1]),
        weights: new Float32Array([1, 1, 1]),
        targets: { raised: new Float32Array([0, 0, 0, 1, 0, 0, 0, 0, 0]) },
      },
    ],
  },
  factory,
);
assert.equal(new TextDecoder().decode(dna.bytes().slice(0, 3)), 'DNA');
const near = (x, v) =>
  assert.ok(Math.abs(x - v) < 1e-6 * Math.max(1, Math.abs(v)), x + ' != ' + v);
for (const [lift, open] of [
  [0.25, 0.8],
  [1, 1],
  [0, 0],
  [0.9, 0],
  [0, 0.6],
]) {
  const { joints, shapes, maps } = dna.calculate({ lift, open });
  near(shapes[0], lift);
  near(shapes[1], open);
  near(shapes[2], lift * open);
  near(joints[10], lift);
  near(joints[12], 90 * open);
  near(maps[0], lift);
  const p = dna.skin(0);
  near(p[3], (1 + lift * open) / 100);
  near(p[7], (lift - Math.sin((open * Math.PI) / 2)) / 100);
  near(p[8], Math.cos((open * Math.PI) / 2) / 100);
}
console.log(
  'PASS OpenRigLogic DNA readback, skinning, joint rotation, PSD, animated map and reset',
  dna.size,
);
