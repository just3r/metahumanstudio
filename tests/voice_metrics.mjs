import fs from 'node:fs';
import { asset } from './phase4-asset.mjs';
import { mouthContact } from '../frontend/face/mouth.js';
import { guardSurface } from '../frontend/face/constraints.js';
import { faceSpec } from '../frontend/face/fit.js';
import { compileDNA } from '../frontend/face/logic.js';
import { tissue } from '../frontend/face/tissue.js';
import factory from '../.candidate/static/riglogic.mjs';
import { constrained } from '../frontend/motion.js';
const { anchors, parts } = asset(),
  spec = faceSpec(parts, anchors, 'voice', tissue),
  rig = await compileDNA(spec, factory);
const mouth = mouthContact(spec),
  guard = guardSurface(spec.meshes[0]);
for (const dir of process.argv.slice(2)) {
  const { frames } = JSON.parse(fs.readFileSync(dir + '/motion.json'));
  const file = fs.openSync(dir + '/live.f32', 'w');
  for (const pose of frames.concat([{}])) {
    rig.calculate(constrained(pose));
    const v = rig.skin(0);
    if (Object.values(pose).some(Boolean)) mouth(v, rig.skin(3), pose);
    guard(v);
    fs.writeSync(file, v);
  }
  fs.closeSync(file);
}
