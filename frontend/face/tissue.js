import { smooth } from './smooth.js';
import { fitMouth } from './mouth.js';
import { fitLids } from './eyelids.js';
const bell = (x, y) => Math.exp(-0.5 * (x * x + y * y));
// Diffuse the additional displacement along triangles, welding only coincident
// UV duplicates. Opposing lip and lid surfaces never share spatial neighbours.
export function membrane(mesh) {
  const p = mesh.position,
    n = p.length / 3,
    tri = mesh.tri;
  const weld = new Map(),
    index = new Uint32Array(n);
  for (let i = 0; i < n; i++) {
    const u = i * 3,
      key = p[u] + ',' + p[u + 1] + ',' + p[u + 2];
    if (!weld.has(key)) weld.set(key, i);
    index[i] = weld.get(key);
  }
  const a = new Uint32Array(tri.length),
    b = new Uint32Array(tri.length),
    w = new Float32Array(tri.length);
  const sum = new Float32Array(n);
  for (let t = 0; t < tri.length; t++) {
    const j = index[tri[t]],
      k = index[tri[t % 3 === 2 ? t - 2 : t + 1]];
    a[t] = j;
    b[t] = k;
    const d = Math.hypot(
      p[j * 3] - p[k * 3],
      p[j * 3 + 1] - p[k * 3 + 1],
      p[j * 3 + 2] - p[k * 3 + 2],
    );
    w[t] = 1 / Math.max(0.055, d);
    sum[j] += w[t];
    sum[k] += w[t];
  }
  const tmp = new Float32Array(p.length);
  return (v, loops = 4, amount = 0.5) => {
    for (let iter = 0; iter < loops; iter++) {
      tmp.fill(0);
      for (let t = 0; t < a.length; t++) {
        const j = a[t] * 3,
          k = b[t] * 3,
          f = w[t];
        for (let l = 0; l < 3; l++) {
          tmp[j + l] += f * v[k + l];
          tmp[k + l] += f * v[j + l];
        }
      }
      for (let i = 0; i < n; i++) {
        const j = index[i];
        if (sum[j])
          for (let l = 0; l < 3; l++)
            v[i * 3 + l] += (tmp[j * 3 + l] / sum[j] - v[i * 3 + l]) * amount;
      }
    }
    return v;
  };
}
export function tissue(spec) {
  const mesh = spec.meshes.find((m) => m.name === 'Head_Skin');
  const { position: p, targets: d } = mesh;
  const diffuse = membrane(mesh);
  const a = spec.anchors;
  for (const name of Object.keys(spec.pairs)) d[name] = new Float32Array(p.length);
  for (const [s, h, c, n, lid] of [
    ['Left', 1, 54, 35, 46],
    ['Right', -1, 48, 31, 41],
  ]) {
    const x0 = a[c][0] * h,
      y0 = a[c][1],
      w = x0 / 2.5,
      height = (a[lid][1] - y0) / 6.44;
    const correction = {};
    for (const k of [
      'mouthStretch',
      'mouthSmile',
      'mouthFrown',
      'cheekSquint',
      'mouthDimple',
      'noseSneer',
      'mouthUpperUp',
      'browOuterUp',
      'browDown',
      'eyeSquint',
      'eyeBlink',
      'smileCheek',
      'smileJaw',
      'cheekBlink',
      'browSquint',
    ])
      correction[k] = new Float32Array(p.length);
    for (let i = 0; i < p.length; i += 3) {
      const x = (p[i] * h) / w,
        y = (p[i + 1] - y0) / height,
        z = p[i + 2];
      if (x < -0.85 || x > 7.5 || y < -5 || y > 15 || z < 2.8) continue;
      const skin = smooth(2.8, 6.6, z) * smooth(-0.8, 1.8, x);
      const cheek = skin * bell((x - 3.85) / 1.52, (y - 2.34) / 2.02);
      const malar = skin * bell((x - 4.1) / 1.48, (y - 4.23) / 1.29);
      const pull = skin * bell((x - 2.56) / 1.38, (y - 0.2) / 1.33);
      const side = skin * bell((x - 4.1) / 1.45, (y + 0.52) / 1.7);
      const wing =
        smooth(a[n][2] - 2.35, a[n][2] - 0.45, z) * bell((x - 1.6) / 0.92, (y - 2.4) / 0.92);
      const eye = skin * bell((x - 3.4) / 1.82, (y - 6.46) / 1.02);
      const forehead = skin * bell((x - 2.85) / 2.07, (y - 10.45) / 1.89);
      const crease = skin * bell((x - (2.84 - 0.38 * y)) / 0.39, (y - 1.36) / 1.42);
      const put = (name, dx, dy, dz) => {
        const g = correction[name];
        g[i] = dx * h * w;
        g[i + 1] = dy * height;
        g[i + 2] = dz;
      };
      // The risorius draws laterally while the zygomatic pair elevates.
      // Keep the fold inside the cheek and preserve the convex malar pad.
      put(
        'mouthStretch',
        0.215 * pull + 0.248 * cheek + 0.064 * side,
        0.235 * pull + 0.065 * cheek + 0.081 * malar,
        0.323 * pull + 0.075 * cheek + 0.058 * malar - 0.046 * crease,
      );
      put(
        'mouthSmile',
        0.035 * cheek,
        0.144 * malar + 0.062 * cheek + 0.037 * wing,
        0.128 * malar + 0.103 * cheek - 0.067 * crease + 0.054 * pull,
      );
      put('mouthDimple', 0.078 * side, 0.057 * cheek, 0.103 * cheek - 0.05 * pull);
      put('mouthFrown', 0.052 * side, -0.15 * side - 0.055 * cheek, 0.065 * side);
      put('cheekSquint', -0.043 * malar, 0.081 * cheek, 0.143 * malar + 0.053 * cheek);
      put('mouthUpperUp', -0.024 * wing, 0.05 * malar, 0.074 * cheek - 0.038 * crease);
      put('noseSneer', -0.061 * malar, 0.135 * malar + 0.062 * eye, 0.055 * cheek + 0.07 * malar);
      put('browOuterUp', 0.013 * forehead, 0.22 * forehead + 0.058 * eye, 0.014 * forehead);
      put('browDown', -0.065 * forehead, -0.112 * forehead - 0.04 * eye, 0.042 * forehead);
      put('eyeSquint', -0.026 * malar, 0.13 * malar + 0.036 * cheek, 0.085 * malar);
      put('eyeBlink', 0, 0.026 * malar, 0.029 * malar);
      put('smileCheek', -0.125 * malar, -0.13 * eye + 0.055 * wing, 0.19 * malar - 0.085 * crease);
      put('smileJaw', 0.27 * pull, 0.29 * pull + 0.13 * side, 0.28 * pull + 0.17 * side);
      put('cheekBlink', 0.018 * eye, -0.042 * eye, -0.064 * eye);
      put('browSquint', -0.044 * eye, 0.036 * eye, 0.074 * eye);
    }
    for (const [name, v] of Object.entries(correction)) {
      diffuse(v, 4);
      const target = d[name + s];
      for (let k = 0; k < v.length; k++) target[k] += v[k];
    }
  }
  // Platysma and submental follow: transmit opening under the chin, with
  // a fixed neckline. The mandible itself is constrained by its fitted hinge.
  const neck = new Float32Array(p.length);
  for (let i = 0; i < p.length; i += 3) {
    const x = p[i],
      y = p[i + 1] - a[8][1],
      z = p[i + 2];
    const t = bell(x / 3.05, (y + 1.23) / 1.84) * smooth(-1.3, 3.8, z) * smooth(1, -1.7, y);
    neck[i] = -0.025 * x * t;
    neck[i + 1] = -0.41 * t;
    neck[i + 2] = -0.235 * t;
  }
  diffuse(neck);
  for (let k = 0; k < p.length; k++) d.jawOpen[k] += neck[k];
  fitLids(spec);
  fitMouth(spec);
}
