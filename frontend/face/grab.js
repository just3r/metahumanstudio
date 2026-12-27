import { Vector3 } from 'three';
import { constrained, pull } from '../motion.js';

const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
const dofs = {
  corner: {
    mouthSmile: 0.8,
    mouthFrown: 0.64,
    mouthStretch: 0.69,
    mouthDimple: 0.38,
    cheekSquint: 0.43,
    mouthPucker: 0.49,
    mouthPress: 0.25,
  },
  cheek: {
    cheekSquint: 0.8,
    cheekPuff: 0.57,
    mouthSmile: 0.46,
    mouthDimple: 0.33,
    eyeSquint: 0.32,
    noseSneer: 0.26,
    mouthFrown: 0.39,
  },
  nose: { noseSneer: 0.69, mouthUpperUp: 0.41, cheekSquint: 0.33, eyeSquint: 0.19 },
  upper: {
    mouthUpperUp: 0.74,
    mouthPucker: 0.57,
    mouthRollUpper: 0.37,
    mouthShrugUpper: 0.32,
    noseSneer: 0.32,
    mouthPress: 0.24,
  },
  lower: {
    mouthLowerDown: 0.75,
    mouthShrugLower: 0.37,
    mouthPucker: 0.39,
    mouthRollLower: 0.24,
    mouthPress: 0.24,
  },
  brow: { browOuterUp: 0.85, browDown: 0.78, browInnerUp: 0.68, eyeWide: 0.29, eyeSquint: 0.18 },
  squint: { eyeSquint: 0.74, cheekSquint: 0.45, eyeWide: 0.39 },
};
const centre = new Set([
  'browInnerUp',
  'cheekPuff',
  'mouthPucker',
  'mouthRollUpper',
  'mouthShrugUpper',
  'mouthRollLower',
  'mouthShrugLower',
]);
const key = (name, side) => (centre.has(name) ? name : name + side);
function follow(zone, initial, prior, dx, dy, mirror) {
  const away = zone.side === 'Left' ? dx : -dx;
  for (const s of mirror ? ['Left', 'Right'] : [zone.side]) {
    const add = (name, amount, max) => {
      prior[name + s] = clamp((initial[name + s] || 0) + amount, 0, max);
    };
    const bilateral = (name, amount, max) => {
      prior[name] = clamp((initial[name] || 0) + amount, 0, max);
    };
    switch (zone.kind) {
      case 'corner':
        add('mouthStretch', away * 0.59, 0.69);
        add('mouthDimple', Math.max(0, away) * 0.083, 0.28);
        add('cheekSquint', Math.max(0, away) * 0.041 + dy * 0.23, 0.43);
        bilateral('mouthPucker', -away * 0.54, 0.49);
        break;
      case 'cheek':
        add('mouthSmile', dy * 0.26, 0.46);
        add('mouthFrown', -dy * 0.24, 0.39);
        add('eyeSquint', dy * 0.14, 0.32);
        add('mouthDimple', away * 0.17, 0.33);
        break;
      case 'nose':
        add('mouthUpperUp', dy * 0.23, 0.41);
        add('cheekSquint', dy * 0.22, 0.33);
        break;
      case 'brow':
        add('eyeWide', dy * 0.12, 0.29);
        break;
      case 'upper':
        add('noseSneer', dy * 0.16, 0.32);
        break;
      case 'squint':
        add('cheekSquint', dy * 0.41, 0.45);
        break;
    }
  }
  return prior;
}
// Bounded damped least squares. The columns are recomputed from actual
// RigLogic output on grab. Joint and PSD response therefore depend on the
// individual face, the current expression, picked triangle and view direction.
export function makeGrab(rig, hit, camera, rect, initial, mirror) {
  const { zone, ids, bary } = hit;
  const variables = dofs[zone.kind];
  if (!variables) return null; // Hinge, eyeball and blink have explicit constraints.
  const sides = mirror ? ['Left', 'Right'] : [zone.side];
  const origin = new Vector3(),
    v = new Vector3();
  function screen(p) {
    rig.calculate(p);
    const pos = rig.skin(0);
    origin.set(0, 0, 0);
    for (let i = 0; i < 3; i++) origin.addScaledVector(v.fromArray(pos, ids[i] * 3), bary[i]);
    origin.project(camera);
    return [origin.x * rect.width * 0.5, origin.y * rect.height * 0.5];
  }
  const start = screen(initial);
  const columns = [];
  for (const [name, max] of Object.entries(variables)) {
    const keys = [...new Set(sides.map((s) => key(name, s)))];
    const sample = { ...initial };
    const step = keys.some((k) => (initial[k] || 0) > 0.94) ? -0.05 : 0.05;
    for (const k of keys) sample[k] = (initial[k] || 0) + step;
    const projected = screen(sample);
    const x = (projected[0] - start[0]) / step,
      y = (projected[1] - start[1]) / step;
    columns.push({ name, keys, x, y, max });
  }
  rig.calculate(initial);
  return (move, du, dv, scale) => {
    if (!du && !dv) return { ...initial };
    const prior = follow(
      zone,
      initial,
      pull(initial, zone, move.x, move.y, mirror),
      move.x,
      move.y,
      mirror,
    );
    const length = Math.hypot(du, dv) * scale;
    // Keep an anatomical prior for underdetermined and out-of-reach drags.
    const gain = Math.min(1, 1.22 / Math.max(0.001, length));
    let errX = -du * gain,
      errY = -dv * gain;
    const vars = columns.map(({ name, keys, x, y, max }) => {
      const value =
        keys.reduce((a, k) => a + ((prior[k] || 0) - (initial[k] || 0)), 0) / keys.length;
      const lo = Math.max(...keys.map((k) => -(initial[k] || 0)));
      let hi = Math.min(...keys.map((k) => Math.max(0, max - (initial[k] || 0))));
      // A horizontal pull may need a small vertical correction. Do not recruit
      // antagonists to fake horizontal reach after the stretch limit.
      if (name === 'mouthSmile') hi = Math.min(hi, clamp(move.y * 1.12 + 0.043, 0, max));
      if (name === 'mouthFrown') hi = Math.min(hi, clamp(-move.y * 1.12, 0, max));
      if (name === 'browDown' && move.y >= 0) hi = 0;
      if (name === 'browOuterUp' && move.y <= 0) hi = 0;
      const z = clamp(value, lo, hi);
      const regularizer = (centre.has(name) ? 1.05 : name === 'mouthDimple' ? 1.13 : 0.69) / scale;
      errX += x * z;
      errY += y * z;
      return { x, y, z, prior: z, keys, lo, hi, lambda: regularizer ** 2 };
    });
    for (let step = 0; step < 12; step++)
      for (const c of vars) {
        const delta =
          -(c.x * errX + c.y * errY + c.lambda * (c.z - c.prior)) /
          (c.x * c.x + c.y * c.y + c.lambda);
        const next = clamp(c.z + delta, c.lo, c.hi);
        errX += c.x * (next - c.z);
        errY += c.y * (next - c.z);
        c.z = next;
      }
    const result = { ...initial };
    for (const c of vars) for (const k of c.keys) result[k] = (initial[k] || 0) + c.z;
    return constrained(result);
  };
}
