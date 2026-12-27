import fs from 'node:fs';
import { join } from 'node:path';
import { asset } from './phase4-asset.mjs';
import { faceSpec } from '../frontend/face/fit.js';
import { compileDNA } from '../frontend/face/logic.js';
import { tissue } from '../frontend/face/tissue.js';
import { guardSurface } from '../frontend/face/constraints.js';
import factory from '../.candidate/static/riglogic.mjs';
import rims from '../tools/heads/rims.json' with { type: 'json' };
const { anchors, parts } = asset();
const spec = faceSpec(parts, anchors, 'eyetest', tissue);
const rig = await compileDNA(spec, factory);
const path = process.env.EYE_CASES || '.candidate/p4/eyes';
fs.mkdirSync(path, { recursive: true });
const raw = parts.find((p) => p.material.name === 'Head_Skin');
fs.writeFileSync(join(path, 'unfitted'), raw.geometry.attributes.position.array);
const guard = guardSurface(spec.meshes[0]);
const cases = {};
for (const i of [0, 4, 5]) fs.writeFileSync(join(path, 'tri-' + i), spec.meshes[i].tri);
for (const [name, extra] of Object.entries({
  rest: {},
  up: { eyeLookUpLeft: 0.72, eyeLookUpRight: 0.72 },
  down: { eyeLookDownLeft: 0.72, eyeLookDownRight: 0.72 },
  side: { eyeLookInLeft: 0.72, eyeLookOutRight: 0.72 },
  smile: {
    mouthSmileLeft: 0.68,
    mouthSmileRight: 0.68,
    cheekSquintLeft: 0.42,
    cheekSquintRight: 0.42,
  },
})) {
  for (const value of [0, 0.25, 0.5, 0.75, 1]) {
    const key = name + '-' + value;
    const pose = { ...extra, eyeBlinkLeft: value, eyeBlinkRight: value };
    rig.calculate(pose);
    const pos = guard(rig.skin(0));
    const stats = {};
    for (const [side, r] of Object.entries(rims)) {
      const loops = r[2],
        id = loops[17],
        lower = loops[43];
      const diff = (i) =>
        +(1000 * pos[i * 3 + 1] - spec.meshes[0].position[i * 3 + 1] * 10).toFixed(3);
      stats[side] = [diff(id), diff(lower)];
    }
    cases[key] = { name, value, stats };
    fs.writeFileSync(join(path, key + '-0'), pos);
    for (const m of [4, 5]) fs.writeFileSync(join(path, key + '-' + m), rig.skin(m));
  }
}
fs.writeFileSync(join(path, 'cases.json'), JSON.stringify(cases));
