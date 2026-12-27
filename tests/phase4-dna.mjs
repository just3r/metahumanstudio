import fs from 'node:fs';
import assert from 'node:assert/strict';
import { asset } from './phase4-asset.mjs';
import { faceSpec } from '../frontend/face/fit.js';
import { compileDNA } from '../frontend/face/logic.js';
import factory from '../.candidate/static/riglogic.mjs';
const a = asset(),
  t = performance.now();
const spec = faceSpec(a.parts, a.anchors, 'v19');
const fit = performance.now();
const rig = await compileDNA(spec, factory);
const done = performance.now();
console.log(
  'fit, compile (ms)',
  Math.round(fit - t),
  Math.round(done - fit),
  'memory MB',
  rig.memory / 1e6,
  'DNA',
  rig.size,
);
fs.writeFileSync('.candidate/p4/v19.dna', rig.bytes());
for (const [i, m] of spec.meshes.entries()) {
  console.log(m.name, m.position.length / 3, m.tri.length / 3);
  for (let u = 0; u < m.weights.length; u += m.slots) {
    let sum = 0;
    for (let j = 0; j < m.slots; j++) sum += m.weights[u + j];
    assert.ok(Math.abs(1 - sum) < 0.00001);
  }
}
const times = [];
for (const pose of [
  {},
  ...spec.raw.map((key) => ({ [key]: 1 })),
  { mouthSmileLeft: 0.8, cheekSquintLeft: 0.45, jawOpen: 0.4 },
  {},
]) {
  const begin = performance.now();
  const o = rig.calculate(pose);
  for (const arr of Object.values(o)) assert.ok(arr.every(Number.isFinite));
  if (pose.mouthSmileLeft === 0.8) assert.ok(Math.abs(o.shapes[51] - 0.36) < 1e-5);
  const result = spec.meshes.map((m, i) => rig.skin(i));
  times.push(performance.now() - begin);
  result.forEach((v, i) => {
    assert.ok(v.every(Number.isFinite));
    const part = a.parts[i],
      p = part.geometry.attributes.position.array;
    if (!Object.keys(pose).length) assert.ok(v.every((x, j) => Math.abs(x - p[j]) < 1e-6));
    else if (i === 0 && Object.keys(pose).length === 1) {
      const key = Object.keys(pose)[0],
        g = part.geometry.morphAttributes.position[part.morphTargetDictionary[key]].array;
      let peak = 0;
      for (let j = 0; j < v.length; j++) peak = Math.max(peak, Math.abs(v[j] - p[j] - g[j]));
      assert.ok(peak < 0.000002, key + ' ' + peak);
    }
  });
}
console.log('PASS 51 raw + mixed + neutral, median ms', times.sort((a, b) => a - b)[27]);
