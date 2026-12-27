import assert from 'node:assert/strict';
import { clips, constrained, poseAt } from '../frontend/motion.js';
import { performClip, defaultLife } from '../frontend/face/performance.js';
import { sampleClip } from '../frontend/face/export.js';
import { asset } from './phase4-asset.mjs';
import { faceSpec } from '../frontend/face/fit.js';
import { compileDNA } from '../frontend/face/logic.js';
import { mouthContact } from '../frontend/face/mouth.js';
import { guardSurface } from '../frontend/face/constraints.js';
import { tissue } from '../frontend/face/tissue.js';
import lips from '../frontend/face/lips.json' with { type: 'json' };
import factory from '../.candidate/static/riglogic.mjs';

const { anchors, parts } = asset();
const spec = faceSpec(parts, anchors, 'timing', tissue);
const rig = await compileDNA(spec, factory);
const guard = guardSurface(spec.meshes[0]),
  mouth = mouthContact(spec);
const speech = clips[5];
const at = (clip, t) => constrained(poseAt(clip[1], t));
function same(a, b) {
  for (const key of Object.keys({ ...a, ...b }))
    assert.ok(Math.abs((a[key] || 0) - (b[key] || 0)) < 1e-8, key);
}
const original = JSON.stringify(clips);
for (const clip of clips) {
  assert.equal(performClip(clip, 0, 9), clip);
  const a = performClip(clip),
    b = performClip(clip);
  assert.deepEqual(sampleClip(a[1]), sampleClip(b[1]));
  for (let take = 1; take <= 8; take++) {
    const current = performClip(clip, 100, take);
    const end = clip[1].at(-1)[0];
    same(at(current, 0), at(clip, 0));
    same(at(current, end), at(clip, end));
    for (const [t, f] of current[1]) {
      assert.ok(Object.entries(f).every(([k, v]) => spec.raw.includes(k) && v >= 0 && v <= 1));
      assert.ok((f.jawOpen || 0) <= 0.54);
      const old = at(clip, t);
      for (const side of ['Left', 'Right'])
        assert.ok(Math.abs((old['eyeBlink' + side] || 0) - (f['eyeBlink' + side] || 0)) < 1e-7);
      if (old.mouthClose === 1) assert.ok(f.mouthClose > 0.999);
    }
  }
}
assert.equal(JSON.stringify(clips), original);
const own = [
  'Oma liike',
  Array.from({ length: 60 }, (_, i) => [
    i * 0.6,
    i % 2
      ? { jawOpen: 0.38, mouthSmileLeft: 0.37, mouthSmileRight: 0.31 }
      : { mouthClose: 1, eyeBlinkRight: 1 },
  ]),
];
const varied = performClip(own, 100, 2, true);
for (const [t, p] of own[1]) same(at(varied, t), constrained(p));
assert.notDeepEqual(at(varied, 0.3), at(own, 0.3));
assert.notDeepEqual(at(performClip(speech, 85, 1), 0.87), at(performClip(speech, 85, 2), 0.87));
console.log('PASS 9 presets × 8 takes, exact custom poses, 0%, closure, blink and repeatability');

function trajectory(clip) {
  const pos = spec.meshes[0].position;
  const frames = [];
  for (let k = 0; k <= 252; k++) {
    const p = at(clip, k / 120);
    const result = rig.calculate(p);
    const v = rig.skin(0);
    if (result.shapes.some((x) => x !== 0)) {
      mouth(v, rig.skin(3), p);
      guard(v);
    }
    const dy = (i) => v[3 * i + 1] * 1000 - 10 * pos[3 * i + 1];
    const y = lips.upper.map(dy);
    const bottom = lips.lower.map(dy);
    const gap = y.map((value, i) => value - bottom[i]);
    frames.push({
      t: k / 120,
      p,
      up: y[23],
      down: bottom[23],
      gap: gap[23],
      seam: Math.max(...gap.slice(6, -6).map(Math.abs)),
      side: y[42] - y[4],
      lip: lips.upper
        .concat(lips.lower)
        .flatMap((i) => [0, 1, 2].map((axis) => v[i * 3 + axis] * 1000)),
    });
  }
  return frames;
}
const max = (a) => Math.max(...a);
const round = (x) => +x.toFixed(3);
function stats(clip) {
  const f = trajectory(clip);
  const peak = (k) => f.reduce((a, b) => ((a.p[k] || 0) > (b.p[k] || 0) ? a : b)).t;
  const acceleration = f
    .slice(1, -1)
    .flatMap(({ lip }, i) => lip.map((v, j) => Math.abs(f[i].lip[j] + f[i + 2].lip[j] - 2 * v)))
    .sort((a, b) => a - b);
  const out = {
    stretchPeakMs: Math.round((peak('mouthStretchRight') - peak('mouthStretchLeft')) * 1000),
    smilePeakMs: Math.round((peak('mouthSmileRight') - peak('mouthSmileLeft')) * 1000),
    maxUpperLiftMm: round(max(f.map((a) => a.up))),
    peakSideDifferenceMm: round(max(f.map((a) => Math.abs(a.side)))),
    upperTravelMm: round(max(f.map((a) => a.up)) - Math.min(...f.map((a) => a.up))),
    largestOpeningMm: round(max(f.map((a) => a.gap))),
    maxSealErrorMm: round(f[64].seam),
    lipStepChange99Mm: round(acceleration[Math.floor(0.99 * acceleration.length)]),
    lipStepChangeMaxMm: round(max(acceleration)),
  };
  if (process.env.DETAIL)
    console.table(
      f
        .filter((_, i) => !(i % 8))
        .map(({ t, up, down, gap, side }) => [t, up, down, gap, side].map(round)),
    );
  console.log(out);
  return out;
}
const old = stats(speech);
const first = stats(performClip(speech, defaultLife, 1));
const second = stats(performClip(speech, defaultLife, 2));
assert.equal(old.stretchPeakMs, 0);
for (const sample of [first, second]) {
  assert.ok(Math.abs(sample.stretchPeakMs) >= 8);
  assert.ok(sample.maxSealErrorMm < 0.2);
  assert.ok(sample.largestOpeningMm > 4);
}
