import { CatmullRomCurve3, Vector3 } from 'three';

// Hand-fitted guides, in centimetres relative to the preview origin. The first
// coordinate is image-right. Consecutive rows span the part from brow to nape.
// The front sweep clears the ear and falls over the left side of the image.
const sweep = [
  [
    [1.5, 13.4, 6.7],
    [0.4, 14.4, 8.3],
    [-2.2, 14.3, 8.4],
    [-5.2, 12.7, 7.2],
    [-7.4, 10.2, 6.8],
    [-9.5, 9.2, 4.7],
    [-10.8, 9.1, 1.3],
    [-10.4, 8.5, -4.8],
    [-10.3, 1.1, -5.7],
    [-9.4, -4, -1.6],
    [-8, -8, 4.6],
    [-8.8, -13, 7.2],
    [-12, -20, 9],
  ],
  [
    [2.2, 14.9, 5.8],
    [2.5, 17.1, 7.1],
    [-1.3, 17.5, 7.5],
    [-5.7, 15.5, 7.2],
    [-7.5, 13.3, 5.8],
    [-8.8, 10.6, 4.1],
    [-9.5, 9.2, 1.6],
    [-10.2, 6, -1.7],
    [-9.6, 1, -1.6],
    [-8.2, -4, -1.2],
    [-6.2, -8, 1.1],
    [-6.5, -13, 5.2],
    [-9, -21, 8],
  ],
  [
    [2.5, 17.5, 2.5],
    [1, 19.4, 3.1],
    [-2.8, 20.1, 3.6],
    [-6.1, 18.4, 3.2],
    [-8.3, 15.6, 2.9],
    [-9.1, 12.7, 1.3],
    [-9.5, 10, -1.6],
    [-9.5, 6.1, -3.6],
    [-9.1, 1, -4.7],
    [-7.6, -4, -4.1],
    [-7, -9, -3.2],
    [-7.9, -14, -1.5],
    [-10.5, -22, 5.7],
  ],
  [
    [2, 18, -2],
    [0.4, 19.8, -1.8],
    [-3, 20, -1.2],
    [-6, 18.7, -1],
    [-8.5, 15.6, -2],
    [-9.3, 12.9, -2.8],
    [-10.2, 10, -4.2],
    [-10.2, 6, -5.7],
    [-9.8, 1, -6.8],
    [-9.1, -4, -7.3],
    [-9.3, -8, -8.8],
    [-10.4, -13, -10],
    [-11, -20, -9.8],
  ],
  [
    [1.8, 17, -5.5],
    [0.4, 19.1, -5.6],
    [-3, 19.2, -6.3],
    [-5.7, 17.1, -6.7],
    [-7.4, 15, -6.6],
    [-8.4, 12.2, -7.1],
    [-8.8, 9.3, -7.6],
    [-9, 6, -8.1],
    [-8.7, 1, -8.8],
    [-8.1, -4, -9.5],
    [-7.1, -8, -10],
    [-8.2, -14, -10.8],
    [-10, -21, -10.4],
  ],
];
const tucked = [
  [
    [1.8, 13.7, 6.5],
    [4.5, 14.5, 7.3],
    [6.5, 13.9, 6.6],
    [7.3, 12, 5.7],
    [8.2, 10.1, 4],
    [9.2, 9, 2],
    [9.8, 7.1, -1.7],
    [9.5, 4.7, -3.9],
    [8.6, 1, -3.4],
    [7.6, -3, -2.4],
    [6, -8, -1.6],
    [7.4, -14, -5],
    [9.5, -19, -7],
  ],
  [
    [2.7, 15.3, 5.7],
    [4.8, 16.8, 6.1],
    [6.7, 15, 5.8],
    [7.9, 12.9, 4.3],
    [8.9, 11, 2.9],
    [9.4, 9.3, 1],
    [9.7, 7.6, -2.4],
    [9.3, 4.5, -4],
    [8.1, 1, -4.4],
    [6.5, -3, -4.4],
    [6.4, -8, -5.7],
    [8.1, -13, -9.5],
    [10, -20, -10],
  ],
  [
    [2.5, 17.6, 2.3],
    [5, 18.4, 2.7],
    [7, 16.6, 2.4],
    [8.3, 14.4, 2.5],
    [8.9, 12, 1.1],
    [9.3, 10, -0.2],
    [9.7, 7.4, -2.6],
    [9.7, 4.7, -4.5],
    [9.4, 1, -5.4],
    [8, -4, -6.7],
    [8, -8, -8.6],
    [8.8, -13, -9.8],
    [9.4, -20, -10.2],
  ],
  [
    [2, 18, -2],
    [5, 18.4, -2],
    [7.2, 17, -2.6],
    [8.5, 14.8, -2.9],
    [9.3, 12, -3.2],
    [9.4, 9.6, -3.9],
    [9.6, 7.2, -5.1],
    [9.4, 4.4, -6.5],
    [8.9, 1, -7.6],
    [7.7, -4, -8.8],
    [7.2, -8, -9.8],
    [8.8, -13, -10.4],
    [8, -21, -10],
  ],
  [
    [1.8, 17, -5.5],
    [4.5, 18, -6.3],
    [6.4, 16, -7],
    [7.4, 13.8, -7.3],
    [8, 11, -7.6],
    [8, 9, -8],
    [8.4, 6.5, -8.9],
    [8.7, 4, -9.4],
    [8, 0, -9.7],
    [6.8, -4, -9.7],
    [6.5, -8, -10.3],
    [7.3, -13, -10.6],
    [8, -21, -10],
  ],
];
function back(s) {
  const x = 8.2 * s,
    z = 4 * s * s;
  return [
    [0.4 * x, 17, -3],
    [0.58 * x, 19.6 - 1.6 * s * s, -4.4],
    [0.86 * x, 18.4 - 1.7 * s * s, -7.9 + z * 0.35],
    [x, 15, -10.7 + z * 0.74],
    [x, 11, -12 + z],
    [x * 1.04, 7, -12.1 + z],
    [x * 1.08, 3, -11.7 + z * 0.7],
    [x * 0.98, -1, -11.4 + z * 0.5],
    [x * 0.97, -5, -10.9 + z * 0.29],
    [x * 1.07, -9, -11.8 + z * 0.3],
    [x * 1.12, -13, -11.5 + z * 0.25],
    [x * 1.17, -17, -11 + z * 0.25],
    [x * 1.08, -22, -10.9 + z * 0.21],
  ];
}
function mix(rows, s) {
  const i = Math.floor(s);
  return rows[i].map((p, j) => p.map((v, k) => v + (rows[i + 1][j][k] - v) * (s - i)));
}
export function randomGenerator(seed) {
  return () => (seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 4294967296;
}
export function* guides() {
  const rand = randomGenerator(93421);
  const c = () => rand() * 2 - 1;
  for (let i = 0; i < 248; i++) {
    const s = i < 103 ? Math.pow(rand(), 1.42) * 4 : rand() * 4;
    const points = i < 103 ? mix(sweep, s) : i < 176 ? mix(tucked, s) : back(c());
    // Comb past the ear before the fall. The ends split into a forward and a back layer.
    const left = i < 103;
    if (i < 176) {
      const sign = left ? -1 : 1;
      const low = s < 1.6;
      for (let k = 5; k < 9; k++) {
        if (k === 5) {
          points[k][1] = Math.max(9.9, points[k][1]);
          continue;
        }
        const drop = k - 6;
        points[k][1] = [9.7, 7.6, 1.8][drop] + 0.27 * c();
        points[k][2] = Math.min(points[k][2], [-1.5, -6.45, -6.65][drop] + 0.18 * c());
        points[k][0] =
          Math.max(Math.abs(points[k][0]), [9, 9.1, 9.4][drop] - (low ? 0.5 : 0)) * sign;
      }
      if (left && s < 1.78) {
        points[9] = [-8.4 + c() * 1.2, -3.3, -5.7 + c() * 1.55];
        points[10] = [-7.9 + c() * 1.64, -8, -2.8 + c() * 2.35];
        points[11] = [-8.5 + c() * 1.89, -12, 2.25 + c() * 1.3];
        points[12] = [-12 + c() * 2.5, -21, 6.6 + c() * 1.6];
      } else {
        points[9][2] = Math.min(points[9][2], -5.8);
        points[10][2] = Math.min(points[10][2], -8.5);
        points[11][2] = Math.min(points[11][2], -10);
        points[12][2] = Math.min(points[12][2], -10.4);
      }
    }
    // A few shorter locks break up the part and follow the wind-swept outline.
    const short = left && s < 1.3 && i % 4 === 0;
    const crest = left && i % 9 === 1;
    const looseWave = i < 176 && i % 5 === 1;
    if (crest) {
      points.splice(
        0,
        7,
        [2.4, 13.4, 6.6],
        [3.3, 17.1, 8.2],
        [1, 18.3, 8.7],
        [-2.8, 16.9, 8.8],
        [-6.3, 13.3, 7.3],
        [-8.1, 11, 3.8],
        [-9.2, 9.6, -1.7],
      );
    }
    if (i < 176) {
      const offset = rand() * 2.1;
      for (let k = 3; k <= 6; k++) {
        if (k === 4) points[k][2] -= 1.65;
        if (k === 5) points[k][2] -= 1.21;
        if (k === 3) points[k][2] -= 0.55;
        if (k === 4 || k === 5) points[k][1] += offset * 0.73;
        if (k === 6) points[k][1] -= offset * 0.29;
        if (k === 3) points[k][0] += left ? 1.06 : -0.36;
        if (k === 4) points[k][0] += left ? 0.65 : -0.45;
        if (k === 5) points[k][0] += left ? 0.43 : -0.28;
      }
    }
    if (short) {
      points.splice(
        3,
        5,
        [-4.5, 14.4, 8.7],
        [-6.3, 11.3, 7.7],
        [-8.6, 9, 5.2],
        [-11, 8.1, 2.4],
        [-13.8, 6.4, -1],
      );
      points.length = 8;
      points[6][1] += c() * 1.28;
      points[7][0] += c() * 2;
      points[7][1] += c() * 2.2;
      points[7][2] += c() * 1.8;
    } else if (looseWave) {
      points[2][2] -= 2;
      points[3][2] -= 2.2;
      points[4][1] += 1.7;
      points[5][1] += 0.93;
    }
    const phase = rand() * 6.28,
      frequency = rand() * 1.7 + 1.6;
    const lift = c() * 0.6,
      depth = c() * 0.86,
      shift = c() * 0.49;
    const length = rand() * 4.4 + (i >= 103 || s > 1.8 ? 2 : 0);
    for (let j = 0; j < 10; j++) {
      const fly = j === 9,
        fine = j >= 3;
      const jitter = fly ? 1.22 : fine ? 0.64 : 0.29;
      const dx = c() * jitter,
        dz = c() * jitter,
        dy = c() * jitter;
      const tone = (0.81 + rand() * 0.35) * (fine ? 1.24 : 1) * (crest || short ? 1.18 : 1);
      const strand = points.map(([x, y, z], k) => {
        const loose = Math.max(0, (k - 5) / 7);
        const w = Math.sin(k * frequency + phase);
        const curl = w * (0.28 + loose * 0.66);
        const f = fly ? 1.12 : 0.45;
        if (!k) {
          const scatter = i < 176 ? 1.5 : 2.6;
          return new Vector3(x + c() * scatter, y - 1.1 + dy * 0.2, z + dz * 0.4);
        }
        if (k < 4 && i < 176) {
          if (k === 2 && s > 1.3) y -= 0.45;
          if (k === 3 && s < 1.1) y += 0.5;
          if (k === 2 && s < 1.1 && left) x -= 0.35;
          y -= 0.26;
          if (left && s < 1.2 && k === 1) x += 0.84;
          z -= 0.46;
        }
        if (i >= 176 && k <= 6) {
          z -= 0.64;
          x += 0.57 * Math.sin(0.94 * k + phase);
        }
        if (i >= 176 && k >= 8) z -= 0.99;
        if (k === 12 && i >= 176) y += 1.2;
        if (i >= 176 && k === 2) y += 0.38;
        if (i < 176 && s < 1.55 && k >= 3 && k < 6 && fly) x += left ? -1.35 : 1;
        if (short && k === 7) {
          x += dx * 1.6 + c();
          y += dy * 1.7 + c();
          z += dz * 1.3;
        }
        if (k === 12 && i < 103 && s < 1.78) x -= 1.4 * rand();
        return new Vector3(
          x + shift + dx + curl + f * c() * 0.36,
          y + lift + dy + f * c() * 0.34 + (k === 12 ? length + c() * 1.2 : 0),
          z + depth + dz + w * 0.37 + f * c() * 0.32,
        );
      });
      const path = new CatmullRomCurve3(strand);
      const samples = path.getPoints(short ? 38 : fine ? 44 : 56);
      // A low-pass pass along the length prevents kinks at the artist's knots.
      for (let loop = 0; loop < (fine ? 4 : 8); loop++) {
        let last = samples[0];
        for (let a = 1; a < samples.length - 1; a++) {
          const here = samples[a];
          samples[a] = here
            .clone()
            .multiplyScalar(0.5)
            .addScaledVector(last, 0.25)
            .addScaledVector(samples[a + 1], 0.25);
          last = here;
        }
      }
      const width =
        (j === 0 ? 0.83 : j === 1 ? 0.38 : j === 2 ? 0.145 : fly ? 0.039 : 0.053) *
        (0.76 + rand() * 0.42) *
        (short ? (fine ? 0.65 : 0.19) : 1);
      yield {
        samples,
        width,
        fine,
        tone,
        strip: Math.floor(rand() * 8),
        phase: rand(),
        group: i,
        short,
      };
    }
  }
  // Overlapping crown layer. These guides cross the part behind the crest and
  // follow the occipital contour before falling behind the shoulders.
  for (let i = 0; i < 54; i++) {
    const x = i < 38 ? (i - 18.5) * 0.291 : (i - 45.5) * 0.59;
    const phase = rand() * 6.28,
      drop = 0.052 * x * x,
      a = 0.28 * c();
    const points = [
      [x * 0.7, 17.1 - drop, 2.1],
      [x * 0.86, 19.5 - drop, 1.4],
      [x + 0.42, 19.99 - drop, -2.5],
      [x - 0.29, 19.21 - drop, -5.7],
      [x * 0.96 - 0.74, 17.52 - drop, -8.71 + drop * 0.52],
      [x * 1.14 - 0.75, 14.4, -11.03 + drop * 0.89],
      [x * 1.15 - 0.27, 10.03, -12.17 + drop * 0.93],
      [x * 1.16 + 0.4, 6.15, -12.45 + drop * 0.91],
      [x * 1.31 - 0.34, 1, -12.31 + drop * 0.7],
      [x * 1.15 - 0.76, -4.2, -11.87 + drop * 0.58],
      [x * 1.28 + 0.28, -8.6, -11.91],
      [x * 1.26 - 0.37, -13, -11.65],
      [x * 1.5, -17 + c() * 2.2, -11.3],
    ].map(([u, v, z], k) => new Vector3(u + 0.24 * Math.cos(k + phase), v + a, z + c() * 0.29));
    yield {
      samples: new CatmullRomCurve3(points).getPoints(52),
      width: i < 38 ? 0.62 : 0.18,
      fine: false,
      tone: 0.84 + rand() * 0.31,
      strip: Math.floor(rand() * 8),
      phase: rand(),
      group: 248 + i,
    };
  }
}
