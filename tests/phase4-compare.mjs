import fs from 'node:fs';
import { execFileSync } from 'node:child_process';
import assert from 'node:assert/strict';
import { asset } from './phase4-asset.mjs';
import { clips } from '../frontend/motion.js';
import { faceSpec } from '../frontend/face/fit.js';
import { mouthContact } from '../frontend/face/mouth.js';
import { guardSurface } from '../frontend/face/constraints.js';
import { tissue } from '../frontend/face/tissue.js';
import { compileDNA } from '../frontend/face/logic.js';
import { sampleClip } from '../frontend/face/export.js';
import factory from '../.candidate/static/riglogic.mjs';

const { anchors, parts } = asset();
const spec = faceSpec(parts, anchors, 'compare', tissue),
  rig = await compileDNA(spec, factory);
const mesh = spec.meshes[0],
  guard = guardSurface(mesh),
  contact = mouthContact(spec);
const raw = execFileSync('.venv/bin/python', [
  '-B',
  '-c',
  'from studio import skin; import numpy as np,sys;sys.stdout.buffer.write(np.unique(skin.layout()[0],return_index=True)[1].astype("<u4").tobytes())',
]);
const index = new Uint32Array(raw.buffer, raw.byteOffset, raw.length / 4);
const set = process.env.BASELINE ? (await import('../.candidate/p4/old-motion.mjs')).clips : clips;
const out = process.env.COMPARE || '.candidate/p4';
fs.mkdirSync(out, { recursive: true });
const geo = fs.openSync(out + '/studio.f32', 'w', 0o600);
const samples = [],
  tracks = [];
for (const [name, keys] of set) {
  const start = samples.length,
    poses = sampleClip(keys);
  for (const pose of poses) {
    const res = rig.calculate(pose);
    const a = rig.skin(0);
    if (res.shapes.some((x) => x !== 0)) {
      contact(a, rig.skin(3), pose);
      guard(a);
    }
    const v = new Float32Array(index.length * 3);
    index.forEach((j, i) => {
      for (let k = 0; k < 3; k++) v[3 * i + k] = 100 * a[3 * j + k];
    });
    assert.ok(v.every(Number.isFinite));
    fs.writeSync(geo, v);
    samples.push(pose);
  }
  tracks.push({ name, first: start, last: samples.length - 1 });
}
fs.closeSync(geo);
fs.writeFileSync(out + '/studio.json', JSON.stringify({ samples, tracks }));
console.log('PASS', samples.length, index.length);
