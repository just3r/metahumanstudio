import { mouthContact } from '../frontend/face/mouth.js';
import { guardSurface } from '../frontend/face/constraints.js';
import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import assert from 'node:assert/strict';
import { asset } from './phase4-asset.mjs';
import { faceSpec } from '../frontend/face/fit.js';
import { compileDNA } from '../frontend/face/logic.js';
import { tissue } from '../frontend/face/tissue.js';
import factory from '../.candidate/static/riglogic.mjs';
import { pull, constrained, poseAt } from '../frontend/motion.js';
import { defaultClips } from '../frontend/face/performance.js';
const clips = defaultClips();
const { anchors, parts } = asset();
const spec = faceSpec(parts, anchors, 'v19', tissue);
const rig = await compileDNA(spec, factory);
const { position, tri } = spec.meshes[0];
const guard = guardSurface(spec.meshes[0]);
const mouth = mouthContact(spec);
const marks = JSON.parse(fs.readFileSync('tools/phase3/anchors.json'));
const layout = JSON.parse(
  execFileSync('.venv/bin/python', [
    '-B',
    '-c',
    'from studio import skin; import numpy as np,json;print(json.dumps(np.unique(skin.layout()[0],return_index=True)[1].tolist()))',
  ]),
);
const median = (x) => x.sort((a, b) => a - b)[Math.floor(x.length / 2)];
const measure = (arr, fn) => {
  const ds = [];
  for (let u = 0; u < arr.length; u += 3) {
    if (fn(position[u], position[u + 1], position[u + 2]))
      ds.push(Math.hypot(arr[u], arr[u + 1], arr[u + 2]));
  }
  return median(ds);
};
function point(arr, id) {
  const p = [0, 0, 0];
  marks.vertices[id].forEach((j, i) => {
    for (let k = 0; k < 3; k++) p[k] += arr[3 * layout[j] + k] * marks.weights[id][i];
  });
  return p;
}
function cross(p, i) {
  const j = tri[i] * 3,
    l = tri[i + 1] * 3,
    q = tri[i + 2] * 3;
  const x = p[l] - p[j],
    y = p[l + 1] - p[j + 1],
    z = p[l + 2] - p[j + 2];
  const a = p[q] - p[j],
    b = p[q + 1] - p[j + 1],
    c = p[q + 2] - p[j + 2];
  return [y * c - z * b, z * a - x * c, x * b - y * a];
}
const delta = (v) => v.map((x, i) => (x * 100 - position[i]) * 10);
function check(tag, pose) {
  rig.calculate(constrained(pose));
  const v = rig.skin(0);
  if (Object.values(pose).some(Boolean)) mouth(v, rig.skin(3), pose);
  guard(v);
  const d = delta(v);
  const reg = (a, b) => measure(d, (x, y, z) => Math.hypot(x - a, y - b) < 0.85 && z > 5.5);
  const q = point(d, 54),
    mid = reg(4, 3.1),
    high = reg(3.9, 5.1);
  let flips = 0,
    bad = [];
  for (let i = 0; i < tri.length; i += 3) {
    const a = cross(position, i),
      b = cross(v, i);
    const ratio =
      (1e4 * (a[0] * b[0] + a[1] * b[1] + a[2] * b[2])) / (a[0] ** 2 + a[1] ** 2 + a[2] ** 2);
    if (ratio < 0) {
      flips++;
      bad.push(tri[i]);
    }
  }
  const metrics = {
    tag,
    corner: q.map((x) => +x.toFixed(2)),
    distance: +Math.hypot(...q).toFixed(2),
    mid: +mid.toFixed(2),
    high: +high.toFixed(2),
    lowerLid: +Math.hypot(...point(d, 46)).toFixed(2),
    flips,
  };
  console.log(JSON.stringify(metrics));
  assert.ok(d.every(Number.isFinite));
  assert.equal(flips, 0, tag);
  if (process.env.DETAIL && bad.length)
    console.log(
      bad
        .slice(0, 5)
        .map((i) => [i, ...Array.from(position.slice(3 * i, 3 * i + 3)).map((x) => x.toFixed(1))]),
    );
  return metrics;
}
check('neutral', {});
const side = check('side', pull({}, { kind: 'corner', side: 'Left' }, 1, 0, false));
check('up', pull({}, { kind: 'corner', side: 'Left' }, 0, 1, false));
check('cheek', pull({}, { kind: 'cheek', side: 'Left' }, 0, 1, false));
check('jaw', { jawOpen: 0.54 });
for (const [i, t] of [0.93, 0.34, 0.81, 0.62, 0.44, 1.49, 0.78, 1.26, 0.87].entries())
  check(clips[i][0], poseAt(clips[i][1], t));
assert.ok(side.mid > 0.85 && side.high > 0.18);
assert.ok(Math.abs(side.corner[1]) < 0.6);
fs.writeFileSync('.candidate/p4/v19-fit.dna', rig.bytes());
if (process.env.ALL_FRAMES) {
  let total = 0;
  for (const [label, keys] of clips) {
    for (let i = 0; i <= Math.ceil(keys.at(-1)[0] * 30); i++) {
      const t = i / 30;
      const pose = poseAt(keys, t);
      for (const value of Object.values(pose))
        assert.ok(Number.isFinite(value) && value >= 0 && value <= 1);
      const metrics = check(label + ' ' + i, pose);
      assert.equal(metrics.flips, 0);
      total++;
    }
  }
  console.log('PASS', total, 'frames,', tri.length / 3, 'head triangles');
}
if (process.env.AUDIO_JSON) {
  const { frames, fps, audio } = JSON.parse(fs.readFileSync(process.env.AUDIO_JSON));
  assert.equal(fps, 30);
  assert.equal(frames.length, Math.ceil(audio.seconds * fps) + 1);
  const maxJaw = (low, high) => Math.max(...frames.slice(low, high).map((p) => p.jawOpen || 0));
  assert.ok(maxJaw(8, 68) > 0.12 && maxJaw(86, 170) > 0.12);
  assert.ok(maxJaw(74, 79) < 0.001);
  for (const [i, frame] of frames.entries()) {
    for (const value of Object.values(frame))
      assert.ok(Number.isFinite(value) && value >= 0 && value <= 1);
    check('bridge ' + i, frame);
  }
  console.log('PASS', frames.length, 'Audio2Face frames,', tri.length / 3, 'head triangles');
}
