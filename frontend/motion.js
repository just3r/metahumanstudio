// Coordinates are in the neutral fitted head frame, in centimetres.
const sides = ['Left', 'Right'];
const cap = (v, max = 1) => Math.min(max, Math.max(0, v));
const both = (name, value) => ({ [name + 'Left']: value, [name + 'Right']: value });
const blink = (value) => both('eyeBlink', value);
const smile = (v) => ({
  ...both('mouthSmile', v),
  ...both('cheekSquint', v * 0.55),
  ...both('eyeSquint', v * 0.2),
  jawOpen: v * 0.19,
});
const look = (x) =>
  x > 0 ? { eyeLookOutLeft: x, eyeLookInRight: x } : { eyeLookInLeft: -x, eyeLookOutRight: -x };
const wonder = {
  ...both('eyeWide', 0.61),
  ...both('browOuterUp', 0.59),
  browInnerUp: 0.45,
  jawOpen: 0.38,
  mouthFunnel: 0.25,
};
const thoughtful = {
  browOuterUpLeft: 0.7,
  browDownRight: 0.36,
  eyeSquintRight: 0.36,
  mouthDimpleLeft: 0.33,
  ...look(-0.24),
};

// The mouth, the two stresses in the phrase, and the attention shift have
// different timing. Bake their independent curves to the same track used for
// playback and export. In particular a blink must not stop articulation.
function speech(articulation) {
  const expression = [
    [0, {}],
    [
      0.14,
      {
        browInnerUp: 0.07,
        browOuterUpLeft: 0.055,
        browOuterUpRight: 0.032,
        cheekSquintLeft: 0.022,
      },
    ],
    [
      0.32,
      {
        browInnerUp: 0.175,
        browOuterUpLeft: 0.19,
        browOuterUpRight: 0.115,
        eyeWideLeft: 0.085,
        eyeWideRight: 0.061,
        cheekSquintLeft: 0.048,
        cheekSquintRight: 0.027,
      },
    ],
    [
      0.5,
      {
        browInnerUp: 0.14,
        browOuterUpLeft: 0.145,
        browOuterUpRight: 0.1,
        eyeWideLeft: 0.034,
        eyeWideRight: 0.028,
        cheekSquintLeft: 0.066,
        cheekSquintRight: 0.061,
      },
    ],
    [
      0.76,
      {
        browInnerUp: 0.046,
        browOuterUpLeft: 0.057,
        browOuterUpRight: 0.043,
        eyeSquintLeft: 0.035,
        eyeSquintRight: 0.021,
        cheekSquintLeft: 0.087,
        cheekSquintRight: 0.06,
      },
    ],
    [
      0.96,
      {
        browOuterUpLeft: 0.04,
        browOuterUpRight: 0.023,
        eyeSquintLeft: 0.088,
        eyeSquintRight: 0.072,
        cheekSquintLeft: 0.116,
        cheekSquintRight: 0.095,
      },
    ],
    [
      1.18,
      {
        browOuterUpLeft: 0.028,
        browOuterUpRight: 0.012,
        cheekSquintLeft: 0.069,
        cheekSquintRight: 0.073,
      },
    ],
    [
      1.36,
      {
        browOuterUpLeft: 0.071,
        browOuterUpRight: 0.12,
        browInnerUp: 0.102,
        cheekSquintLeft: 0.055,
        cheekSquintRight: 0.062,
        eyeWideLeft: 0.035,
        eyeWideRight: 0.049,
      },
    ],
    [
      1.55,
      {
        browOuterUpLeft: 0.065,
        browOuterUpRight: 0.142,
        browInnerUp: 0.078,
        cheekSquintLeft: 0.067,
        cheekSquintRight: 0.085,
      },
    ],
    [
      1.76,
      {
        browOuterUpLeft: 0.044,
        browOuterUpRight: 0.085,
        browInnerUp: 0.05,
        cheekSquintLeft: 0.041,
        cheekSquintRight: 0.057,
        eyeSquintLeft: 0.037,
        eyeSquintRight: 0.051,
      },
    ],
    [2.1, {}],
  ];
  const attention = [
    [0, {}],
    [0.06, look(0.012)],
    [0.14, look(0.097)],
    [0.23, look(0.084)],
    [0.63, look(0.073)],
    [0.8, look(0.053)],
    [1.05, look(0.042)],
    [1.12, look(0.041)],
    [1.19, look(-0.12)],
    [1.32, look(-0.103)],
    [1.58, look(-0.099)],
    [1.83, look(-0.084)],
    [1.94, look(0.01)],
    [2.1, {}],
  ];
  const eyelids = [
    [0, {}],
    [1.01, {}],
    [1.12, blink(1)],
    [1.17, blink(1)],
    [1.24, blink(0.44)],
    [1.34, blink(0.055)],
    [1.46, {}],
    [2.1, {}],
  ];
  const phrase = [articulation, expression, attention, eyelids];
  const duration = articulation.at(-1)[0];
  const times = new Set(phrase.flatMap((track) => track.map(([t]) => t)));
  for (let i = 0; i < duration * 60; i++) times.add(i / 60);
  return [...times]
    .sort((a, b) => a - b)
    .map((t) => {
      const out = {};
      for (const track of phrase) {
        for (const [k, v] of Object.entries(poseAt(track, t))) out[k] = (out[k] || 0) + v;
      }
      // Alar and nasolabial motion follows the upper lip and jaw, not the
      // high frequency eyelid track. Keep this release and pull asymmetric.
      for (const side of sides) {
        const tension =
          0.16 * (out['mouthUpperUp' + side] || 0) +
          0.084 * (out.jawOpen || 0) +
          0.09 * (out['mouthSmile' + side] || 0);
        if (tension) out['noseSneer' + side] = tension * (side === 'Left' ? 0.91 : 1);
      }
      return [t, out];
    });
}

export const clips = [
  [
    'Hymy',
    [
      [0, {}],
      [0.17, { mouthSmileLeft: 0.045, mouthSmileRight: 0.024 }],
      [0.35, { ...smile(0.18), mouthSmileRight: 0.146, cheekSquintRight: 0.056, jawOpen: 0.012 }],
      [
        0.68,
        { ...smile(0.54), mouthSmileLeft: 0.57, cheekSquintLeft: 0.24, cheekSquintRight: 0.195 },
      ],
      [0.93, smile(0.68)],
      [
        1.13,
        { ...smile(0.668), cheekSquintLeft: 0.411, cheekSquintRight: 0.387, eyeSquintLeft: 0.17 },
      ],
      [1.45, smile(0.63)],
      [1.89, { ...smile(0.232), mouthSmileRight: 0.259, cheekSquintRight: 0.17 }],
      [2.25, {}],
    ],
  ],
  [
    'Räpäytys',
    [
      [0, {}],
      [0.21, {}],
      [0.32, blink(1)],
      [0.37, blink(1)],
      [0.54, blink(0.08)],
      [0.68, {}],
      [1.25, {}],
    ],
  ],
  [
    'Yllätys',
    [
      [0, {}],
      [0.24, {}],
      [0.48, { ...wonder, jawOpen: 0.12 }],
      [0.81, wonder],
      [1.18, wonder],
      [2, {}],
    ],
  ],
  [
    'Epäilys',
    [
      [0, {}],
      [0.25, look(-0.2)],
      [0.62, thoughtful],
      [1.4, thoughtful],
      [2.2, {}],
    ],
  ],
  [
    'Katse',
    [
      [0, {}],
      [0.13, look(0.012)],
      [0.235, look(0.46)],
      [0.3, look(0.44)],
      [0.62, look(0.447)],
      [0.88, look(0.44)],
      [0.956, { ...look(0.24), ...blink(0.7) }],
      [1.0, blink(1)],
      [1.067, { ...look(-0.48), ...blink(0.64) }],
      [1.19, look(-0.47)],
      [1.75, look(-0.47)],
      [1.86, look(0.024)],
      [2.2, {}],
    ],
  ],
  [
    'Puhe',
    speech([
      [0, {}],
      [0.22, { jawOpen: 0.17, mouthFunnel: 0.29 }],
      [0.38, { jawOpen: 0.34 }],
      [0.53, { ...both('mouthPress', 0.23), jawOpen: 0.053, mouthClose: 1 }],
      [0.7, { mouthPucker: 0.53, jawOpen: 0.19 }],
      [0.94, { jawOpen: 0.29, ...both('mouthStretch', 0.3) }],
      [1.16, {}],
      [1.32, { jawOpen: 0.12, ...both('mouthUpperUp', 0.3) }],
      [1.49, { jawOpen: 0.38 }],
      [1.7, smile(0.25)],
      [2.1, {}],
    ]),
  ],
  [
    'Puolihymy',
    [
      [0, {}],
      [0.18, look(0.065)],
      [0.42, { ...look(0.052), mouthSmileLeft: 0.32, mouthDimpleLeft: 0.12 }],
      [
        0.78,
        {
          ...look(0.04),
          mouthSmileLeft: 0.59,
          mouthSmileRight: 0.05,
          cheekSquintLeft: 0.32,
          eyeSquintLeft: 0.18,
          browOuterUpRight: 0.17,
        },
      ],
      [
        1.25,
        {
          mouthSmileLeft: 0.52,
          mouthSmileRight: 0.075,
          cheekSquintLeft: 0.34,
          eyeSquintLeft: 0.14,
        },
      ],
      [1.83, { mouthSmileLeft: 0.1, cheekSquintLeft: 0.093 }],
      [2.28, {}],
    ],
  ],
  [
    'Mikroilmeet',
    [
      [0, {}],
      [0.34, look(0.014)],
      [0.435, look(0.16)],
      [0.51, look(0.144)],
      [
        0.93,
        { ...look(0.14), browOuterUpLeft: 0.105, browOuterUpRight: 0.067, browInnerUp: 0.076 },
      ],
      [1.13, { ...look(0.14), mouthSmileLeft: 0.064, browInnerUp: 0.055 }],
      [1.25, { ...blink(1), ...look(0.074), mouthSmileLeft: 0.084 }],
      [1.29, { ...blink(1), ...look(-0.082), mouthSmileLeft: 0.087 }],
      [
        1.48,
        { ...look(-0.103), mouthSmileLeft: 0.13, mouthSmileRight: 0.058, cheekSquintLeft: 0.051 },
      ],
      [
        1.98,
        { ...look(-0.09), mouthSmileLeft: 0.107, mouthSmileRight: 0.073, cheekSquintLeft: 0.06 },
      ],
      [2.26, { ...look(-0.085), mouthPressRight: 0.045, cheekSquintLeft: 0.021 }],
      [2.66, { ...look(-0.08), eyeSquintRight: 0.075, eyeSquintLeft: 0.043 }],
      [2.76, { ...look(0.012), eyeSquintRight: 0.062 }],
      [3.1, {}],
    ],
  ],
  [
    'Huulisulku',
    [
      [0, {}],
      [0.52, { jawOpen: 0.26 }],
      [0.87, { jawOpen: 0.25, mouthClose: 1 }],
      [1.13, { jawOpen: 0.22, mouthClose: 1, ...both('mouthPress', 0.12) }],
      [1.59, { jawOpen: 0.37 }],
      [2.03, { jawOpen: 0.19, mouthFunnel: 0.26 }],
      [2.5, {}],
    ],
  ],
];

// Shape-preserving Hermite tangents prevent both a stop at every key and
// overshoot. Each channel has its own slopes, with flat extrema at closure.
function tangent(frames, i, k) {
  if (i <= 0 || i >= frames.length - 1) return 0;
  const [a, p] = frames[i - 1],
    [b, q] = frames[i],
    [c, r] = frames[i + 1];
  const l = ((q[k] || 0) - (p[k] || 0)) / (b - a),
    m = ((r[k] || 0) - (q[k] || 0)) / (c - b);
  if (l * m <= 0) return 0;
  const u = 2 * (c - b) + (b - a),
    v = c - b + 2 * (b - a);
  return (u + v) / (u / l + v / m);
}

export function poseAt(frames, t) {
  const b = frames.findIndex(([time]) => time >= t);
  if (b < 1) return { ...frames[b < 0 ? frames.length - 1 : 0][1] };
  const [start, p] = frames[b - 1],
    [end, q] = frames[b];
  const a = (t - start) / (end - start),
    w = a * a * (3 - 2 * a);
  const out = {};
  for (const k of Object.keys({ ...p, ...q })) {
    const v = (1 - w) * (p[k] || 0) + w * (q[k] || 0);
    out[k] = cap(
      v +
        (end - start) *
          a *
          (1 - a) *
          ((1 - a) * tangent(frames, b - 1, k) - a * tangent(frames, b, k)),
    );
  }
  return out;
}

export function region([x, y, z], p, material) {
  const side = x > 0 ? 'Left' : 'Right';
  const at = (kind, label) => ({ kind, label, side });
  if (/^(Eye|Cornea)/.test(material)) return at('gaze', 'Katse');
  if (material === 'Teeth') return at('jaw', 'Alaleuka');
  if (z < 1.6 || y < p[8][1] - 0.9 || Math.abs(x) > 6.6) return null;
  const f = x > 0 ? 42 : 36;
  const ey = (p[f + 1][1] + p[f + 2][1] + p[f + 4][1] + p[f + 5][1]) / 4;
  const ex = (p[f][0] + p[f + 3][0]) / 2;
  const dy = y - ey,
    dx = Math.abs(x - ex);
  if (dx < 1.91 && dy > -1.05 && dy <= 1.11)
    return dy > -0.06 ? at('lid', 'Yläluomi') : at('squint', 'Alaluomi');
  if (dy > 1.11 && dy < 4.2 && Math.abs(x) < 5.5) return at('brow', 'Kulmakarva');
  const mouth = (p[62][1] + p[66][1]) / 2;
  const mx = Math.abs(x - (p[48][0] + p[54][0]) / 2);
  if (y < p[57][1] - 0.23 || (mx > 3.1 && y < mouth - 0.72)) return at('jaw', 'Alaleuka');
  if (mx < 3.04 && y < p[51][1] + 0.58) {
    if (mx > Math.abs(p[54][0] - p[48][0]) * 0.29) return at('corner', 'Suupieli');
    return y >= mouth ? at('upper', 'Ylähuuli') : at('lower', 'Alahuuli');
  }
  if (mx < 1.97 && y < ey - 0.9) return at('nose', 'Nenänpieli');
  if (mx >= 1.9 && y < ey - 0.65) return at('cheek', 'Poski');
  return null;
}

// Positive vertical motion lifts tissue. Never move a vertex independently.
export function pull(initial, zone, dx, dy, mirror) {
  const p = { ...initial };
  const get = (k) => initial[k] || 0;
  const set = (k, v, limit) => (p[k] = cap(v, limit));
  const pair = (up, down, amount, max = 1) => {
    const v = get(up) - get(down) + amount;
    set(up, v, max);
    set(down, -v, max);
  };
  if (zone.kind === 'jaw') {
    // Occlusion at 0. No negative extension or arbitrary side motion.
    set('jawOpen', get('jawOpen') - dy / 3.2, 0.54);
    return p;
  }
  if (zone.kind === 'gaze') {
    const h = get('eyeLookOutLeft') - get('eyeLookInLeft') + dx / 1.3;
    const v = get('eyeLookUpLeft') - get('eyeLookDownLeft') + dy / 1.35;
    const norm = Math.max(1, Math.hypot(h, v) / 0.78);
    for (const s of sides) {
      set('eyeLookUp' + s, v / norm);
      set('eyeLookDown' + s, -v / norm);
      set('eyeLookOut' + s, (s === 'Left' ? h : -h) / norm);
      set('eyeLookIn' + s, (s === 'Left' ? -h : h) / norm);
    }
    return p;
  }
  for (const s of mirror ? sides : [zone.side]) {
    const add = (name, change, limit) => set(name + s, get(name + s) + change, limit);
    const outward = zone.side === 'Left' ? dx : -dx;
    switch (zone.kind) {
      case 'lid':
        pair('eyeWide' + s, 'eyeBlink' + s, dy / 0.92);
        set('eyeWide' + s, p['eyeWide' + s], 0.69);
        set('eyeSquint' + s, get('eyeSquint' + s) * (1 - p['eyeBlink' + s]));
        break;
      case 'squint':
        add('eyeSquint', dy / 0.82, 0.68);
        break;
      case 'brow':
        pair('browOuterUp' + s, 'browDown' + s, dy / 1.42, 0.82);
        set('browInnerUp', get('browInnerUp') + dy * 0.31, 0.53);
        break;
      case 'nose':
        add('noseSneer', dy / 1.25, 0.65);
        break;
      case 'cheek':
        add('cheekSquint', dy / 1.45, 0.78);
        set('cheekPuff', get('cheekPuff') + outward / 2, 0.61);
        break;
      case 'corner':
        pair('mouthSmile' + s, 'mouthFrown' + s, dy / 1.72, 0.79);
        add('mouthStretch', outward / 2.5, 0.38);
        add('cheekSquint', dy * 0.26, 0.43);
        break;
      case 'upper':
        add('mouthUpperUp', dy / 1.12, 0.73);
        set('mouthPucker', get('mouthPucker') - outward / 1.9, 0.56);
        break;
      case 'lower':
        add('mouthLowerDown', -dy / 1.14, 0.76);
        set('mouthShrugLower', get('mouthShrugLower') + dy / 0.9, 0.29);
        break;
    }
  }
  return p;
}

export function constrained(p) {
  const result = { ...p, jawOpen: cap(p.jawOpen || 0, 0.54) };
  for (const side of sides) {
    // Avoid folding the eyelid under the cornea or adding several max lip shapes.
    const blink = result['eyeBlink' + side] || 0;
    for (const name of ['eyeSquint', 'eyeWide'])
      result[name + side] = Math.min(result[name + side] || 0, 1 - blink);
    for (const group of [
      ['mouthSmile', 'mouthStretch', 'mouthFrown', 'mouthUpperUp'],
      ['mouthLowerDown', 'mouthShrugLower'],
    ]) {
      const total = group.reduce((a, k) => a + (result[k + side] || 0), 0);
      if (total > 1)
        for (const key of group) result[key + side] = (result[key + side] || 0) / total;
    }
  }
  return result;
}
