import fs from 'node:fs';
import { asset } from './phase4-asset.mjs';
import { faceSpec } from '../frontend/face/fit.js';
import { compileDNA } from '../frontend/face/logic.js';
import { tissue } from '../frontend/face/tissue.js';
import { rigGlb, sampleClip } from '../frontend/face/export.js';
import { defaultClips } from '../frontend/face/performance.js';
const clips = defaultClips();
import factory from '../.candidate/static/riglogic.mjs';
const path = process.env.GLB || 'reports/local/multifit/v19/live/custom.glb';
const { anchors, parts } = asset(path),
  spec = faceSpec(parts, anchors, 'v19', tissue);
const rig = await compileDNA(spec, factory);
const source = fs.readFileSync(path),
  out = process.env.OUT || 'reports/phase4/roundtrip/';
fs.mkdirSync(out, { recursive: true });
for (const i of [1, 5, 6, 7, 8]) {
  const [name, frames] = clips[i];
  const blob = rigGlb(
    source.buffer.slice(source.byteOffset, source.byteLength + source.byteOffset),
    { spec, rig },
    frames,
    name,
  );
  fs.writeFileSync(out + i + '.glb', new Uint8Array(await blob.arrayBuffer()));
  const poses = sampleClip(frames);
  for (const frame of [0, [0, 10, 0, 0, 0, 34, 23, 38, 47][i], poses.length - 1]) {
    rig.calculate(poses[frame]);
    for (const j of [0, 1, 3]) fs.writeFileSync(out + i + '-' + frame + '-' + j, rig.skin(j));
  }
}
