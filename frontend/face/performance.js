// Sample coherent gestures once, in clip time. Replaying, seeking, or exporting
// a take never consumes random numbers or depends on the display refresh rate.
import { clips as source, poseAt, constrained } from '../motion.js';

export const defaultLife = 85;
const clamp = (x) => Math.min(1, Math.max(0, x));
const ease = (x) => clamp(x) ** 2 * (3 - 2 * clamp(x));
const mix = (a, b, t) => a + t * (b - a);

// Each take has a dominant side and correlated changes in effort and tempo.
// The knot spacing is in seconds, unrelated to the sample rate.
function variation(take) {
  let seed = Math.imul(take, 0x9e3779b1);
  function next() {
    seed ^= seed << 13;
    seed ^= seed >>> 17;
    seed ^= seed << 5;
    return (seed >>> 0) / 2147483648 - 1;
  }
  function curve(period) {
    const values = Array.from({ length: 2 + Math.ceil(36 / period) }, next);
    return (t) => {
      const i = Math.floor(t / period);
      return mix(values[i], values[i + 1], ease(t / period - i));
    };
  }
  const lead = (take % 2 ? 1 : -1) * (0.66 + next() * 0.21);
  const balance = curve(0.46),
    energy = curve(0.37),
    tempo = curve(0.51);
  return (t) => ({ side: lead + 0.44 * balance(t), effort: energy(t), pace: tempo(t) });
}

// Overlapping articulation targets for the built-in phrase only. Lip rounding
// anticipates the vowel, the jaw peaks later, pressure outlasts lip contact.
// A short flat stop spans a 30 Hz export sample even at the fastest take.
function envelope(...knots) {
  const track = knots.map(([t, v]) => [t, { v }]);
  return (t) => poseAt(track, t).v;
}
const jaw = envelope(
  [0, 0],
  [0.085, 0.019],
  [0.24, 0.155],
  [0.366, 0.285],
  [0.493, 0.062],
  [0.56, 0.048],
  [0.742, 0.194],
  [0.79, 0.187],
  [0.94, 0.232],
  [1.123, 0.041],
  [1.21, 0.06],
  [1.305, 0.109],
  [1.506, 0.318],
  [1.677, 0.104],
  [1.775, 0.057],
  [2.1, 0],
);
const funnel = envelope(
  [0, 0],
  [0.168, 0.26],
  [0.242, 0.21],
  [0.411, 0],
  [0.48, 0],
  [0.63, 0.081],
  [0.84, 0],
);
const purse = envelope([0.489, 0], [0.56, 0.075], [0.66, 0.407], [0.719, 0.338], [0.888, 0]);
const stretch = envelope(
  [0.21, 0],
  [0.39, 0.071],
  [0.545, 0],
  [0.707, 0],
  [0.89, 0.235],
  [0.974, 0.198],
  [1.19, 0.038],
  [1.314, 0.081],
  [1.538, 0],
);
const contact = envelope([0.412, 0], [0.48, 0.615], [0.508, 1], [0.557, 1], [0.65, 0]);
const press = envelope([0.44, 0], [0.54, 0.207], [0.65, 0], [0.986, 0], [1.122, 0.086], [1.245, 0]);
const lift = envelope(
  [0.177, 0],
  [0.337, 0.103],
  [0.5, 0],
  [0.71, 0],
  [0.913, 0.087],
  [1.075, 0],
  [1.283, 0.237],
  [1.432, 0.087],
  [1.69, 0],
);
const lower = envelope(
  [0.224, 0],
  [0.408, 0.09],
  [0.512, 0],
  [0.72, 0],
  [0.96, 0.122],
  [1.134, 0],
  [1.305, 0.032],
  [1.529, 0.154],
  [1.736, 0],
);
const corner = envelope(
  [0.733, 0],
  [0.98, 0.058],
  [1.17, 0.029],
  [1.382, 0.088],
  [1.48, 0.052],
  [1.712, 0.247],
  [1.862, 0.147],
  [2.1, 0],
);
const roll = envelope(
  [0.372, 0],
  [0.496, 0.079],
  [0.583, 0.042],
  [0.669, 0],
  [0.977, 0],
  [1.092, 0.047],
  [1.244, 0],
);
const follow = envelope(
  [0.251, 0],
  [0.46, 0.057],
  [0.544, 0],
  [0.747, 0.071],
  [0.944, 0],
  [1.28, 0],
  [1.57, 0.097],
  [1.773, 0],
);
const sway = envelope(
  [0, 0],
  [0.302, 0.023],
  [0.528, 0],
  [0.697, 0.012],
  [1.127, 0],
  [1.36, 0.018],
  [1.713, 0.033],
  [2.1, 0],
);

const raise = envelope(
  [0.13, 0],
  [0.32, 0.152],
  [0.44, 0.037],
  [0.482, 0],
  [0.63, 0],
  [0.846, 0.138],
  [0.98, 0.089],
  [1.121, 0],
  [1.266, 0.214],
  [1.49, 0.119],
  [1.615, 0.062],
  [1.813, 0],
);
function articulate(out, t, { side, effort, pace }) {
  const u = t + 0.022 * pace;
  const seal = contact(t); // Keep the consonant fixed between takes.
  const j = jaw(t + 0.014 * pace * (1 - seal)) * (1 + 0.084 * effort);
  out.jawOpen = j;
  out.mouthFunnel = funnel(u);
  out.mouthPucker = purse(u) * (1 + 0.09 * effort);
  out.mouthClose = seal;
  out.mouthRollLower = roll(u);
  out.mouthShrugUpper = raise(u) * (1 + 0.12 * effort);
  out.mouthShrugLower = follow(u);
  // A small lateral travel changes direction over the pause without a jump.
  const lateral = side * sway(u) * (1 - 2 * ease((t - 0.97) / 0.31));
  out.mouthLeft = Math.max(0, lateral);
  out.mouthRight = Math.max(0, -lateral);
  for (const [s, sign] of [
    ['Left', 1],
    ['Right', -1],
  ]) {
    const a = side * sign;
    const lip = u + 0.031 * a;
    const smile = corner(lip) * (1 + 0.16 * a + 0.1 * effort);
    out['mouthPress' + s] = press(t + 0.009 * a) * (1 + 0.11 * a);
    out['mouthStretch' + s] = stretch(lip) * (1 + 0.18 * a);
    out['mouthSmile' + s] = smile;
    out['mouthUpperUp' + s] = 1.47 * lift(lip) * (1 + 0.2 * a);
    out['mouthLowerDown' + s] = lower(u + 0.01 * a) * (1 - 0.09 * a);
    out['noseSneer' + s] = 0.15 * lift(lip - 0.025) + 0.086 * j + 0.09 * smile;
    // The last smile continues into the cheek after the corner relaxes.
    out['cheekSquint' + s] = (out['cheekSquint' + s] || 0) + 0.18 * corner(lip - 0.048);
  }
}

// Offset neighbouring muscle groups together, without offsetting the eyes
// independently or moving a user key. Avoid slipping a jaw through a seal.
function gesture(track, label, t, envelope, change) {
  const { side, effort, pace } = change;
  const base = poseAt(track, t);
  const out = { ...base };
  const speech = label === 'Puhe';
  // Preserve the model's jaw and lip timing across takes.
  const synced = label === 'Audio2Face';
  const closed = base.mouthClose || 0;
  const offset = (seconds) => poseAt(track, t + envelope * seconds);
  const shift = 0.029 * pace;
  const jawPose = synced ? base : offset((shift - 0.037) * (1 - closed));
  const brow = offset(shift + 0.038);
  if (!speech && (base.jawOpen || jawPose.jawOpen))
    out.jawOpen = (jawPose.jawOpen || 0) * (1 + 0.035 * effort * (1 - closed));
  if (base.browInnerUp || brow.browInnerUp)
    out.browInnerUp = (brow.browInnerUp || 0) * (1 + 0.064 * effort);
  for (const [s, sign] of [
    ['Left', 1],
    ['Right', -1],
  ]) {
    const a = side * sign;
    const corner = synced ? base : offset((shift + 0.035 * a) * (1 - closed));
    const cheek = offset(shift + 0.022 * a - 0.058);
    const copy = (key, from, scale) => {
      if (base[key + s] || from[key + s]) out[key + s] = (from[key + s] || 0) * scale;
    };
    if (!speech) {
      for (const name of [
        'mouthSmile',
        'mouthDimple',
        'mouthFrown',
        'mouthStretch',
        'mouthUpperUp',
        'mouthLowerDown',
      ])
        copy(name, corner, 1 + (0.079 * a + 0.047 * effort) * (1 - closed));
    }
    for (const name of ['browOuterUp', 'browDown'])
      copy(name, brow, 1 + 0.074 * a + 0.067 * effort);
    copy('cheekSquint', cheek, 1 + 0.091 * a + 0.064 * effort);
    copy('eyeSquint', cheek, 1 + 0.052 * a);
    const blink = base['eyeBlink' + s] || 0;
    if (blink)
      out['cheekSquint' + s] = (out['cheekSquint' + s] || 0) + blink * 0.033 * (1 + 0.18 * a);
  }
  if (speech) articulate(out, t, change);
  return [base, out];
}

export function performClip(clip, strength = defaultLife, take = 1, custom = false) {
  const [label, track] = clip;
  if (!strength || track.length < 2) return clip;
  const end = track.at(-1)[0],
    change = variation(take);
  const times = new Set(track.map(([time]) => time));
  for (let i = 1; i < end * 60; i++) times.add(i / 60);
  const keys = [...times].sort((a, b) => a - b);
  let segment = 1;
  const frames = keys.map((t) => {
    while (track[segment][0] < t) segment++;
    const start = custom ? track[segment - 1][0] : 0;
    const stop = custom ? track[segment][0] : end;
    const weight = ease(Math.min(t - start, stop - t) / (custom ? 0.21 : 0.17));
    if (!weight) return [t, poseAt(track, t)];
    const [base, next] = gesture(track, label, t, weight, change(t));
    for (const k in next)
      next[k] = clamp(mix(base[k] || 0, next[k], weight * clamp(strength / 100)));
    return [t, constrained(next)];
  });
  return [label, frames];
}

export function defaultClips() {
  return source.map((clip) => performClip(clip));
}
