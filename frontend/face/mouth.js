import lips from './lips.json' with { type: 'json' };
import { smooth } from './smooth.js';

// Determine lip ownership by distance along the skin, never by vertical height.
// At rest the two borders are in contact and their y coordinates may overlap.
function distance(mesh, seeds) {
  const { tri, position: p } = mesh;
  const n = p.length / 3,
    dist = new Float32Array(n).fill(Infinity);
  for (const i of seeds) dist[i] = 0;
  const a = [],
    b = [],
    length = [];
  for (let t = 0; t < tri.length; t++) {
    const i = tri[t],
      j = tri[t % 3 === 2 ? t - 2 : t + 1];
    if (Math.abs(p[3 * i]) > 4 || Math.abs(p[3 * i + 1]) > 3 || p[3 * i + 2] < 6.3) continue;
    a.push(i);
    b.push(j);
    length.push(
      Math.hypot(p[3 * i] - p[3 * j], p[3 * i + 1] - p[3 * j + 1], p[3 * i + 2] - p[3 * j + 2]),
    );
  }
  for (let pass = 0; pass < 72; pass++) {
    let changed = false;
    for (let k = 0; k < a.length; k++) {
      const i = a[k],
        j = b[k],
        w = length[k];
      if (dist[i] > dist[j] + w + 0.00001) {
        dist[i] = dist[j] + w;
        changed = true;
      }
      if (dist[j] > dist[i] + w + 0.00001) {
        dist[j] = dist[i] + w;
        changed = true;
      }
    }
    if (!changed) break;
  }
  return dist;
}
export function fitMouth(spec) {
  const mesh = spec.meshes[0],
    p = mesh.position,
    d = mesh.targets;
  const top = distance(mesh, lips.upper),
    bottom = distance(mesh, lips.lower);
  const seal = d.sealOpen;
  for (let i = 0; i < top.length; i++) {
    const u = 3 * i;
    const dist = Math.min(top[i], bottom[i]);
    const soft = smooth(2.4, 0.15, dist) * smooth(2.85, 1.58, Math.abs(p[u]));
    const fraction = smooth(-0.6, 0.6, top[i] - bottom[i]);
    for (let k = 0; k < 3; k++) {
      // Close the soft lips in front of partially open teeth. Avoid the
      // inherited additive "close" shape lifting the chin through the nose.
      d.mouthClose[u + k] = 0;
      if (!soft) continue;
      seal[u + k] = (-d.jawOpen[u + k] + (k === 1 ? -0.61 : k === 2 ? -0.1 : 0)) * soft;
    }
    if (!soft) continue;
    d.mouthClose[u + 1] = soft * (fraction - 0.5) * 0.043;
    d.mouthClose[u + 2] = soft * 0.057;
  }
}
function interpolate(row, x) {
  const t = Math.max(0, Math.min(row.length - 1.001, x));
  const i = Math.floor(t);
  return row[i] + (row[i + 1] - row[i]) * (t - i);
}
export function mouthContact(spec) {
  const mesh = spec.meshes[0],
    p = mesh.position;
  const a = lips.upper,
    b = lips.lower,
    n = a.length,
    mid = (n - 1) / 2;
  const top = distance(mesh, a),
    bottom = distance(mesh, b);
  const vertices = [];
  for (let i = 0; i < top.length; i++) {
    const dist = Math.min(top[i], bottom[i]);
    if (dist > 1.92) continue;
    const x = p[3 * i];
    const part = smooth(-0.23, 0.23, top[i] - bottom[i]);
    const j = part > 0.5 ? b : a;
    let k = 1;
    while (k < n - 1 && p[3 * j[k]] < x) k++;
    const low = p[3 * j[k - 1]],
      hi = p[3 * j[k]];
    const s = k - 1 + Math.min(1, Math.max(0, (x - low) / Math.max(0.0001, hi - low)));
    const soft = smooth(1.92, 0.1, dist) * smooth(mid + 0.1, mid - 3, Math.abs(s - mid));
    if (soft > 0) vertices.push({ i: i * 3, s, part, soft, dist });
  }
  const shift = new Float32Array(n);
  return (v, teeth, pose) => {
    const close = pose.mouthClose || 0;
    for (let k = 0; k < n; k++) {
      const u = a[k] * 3 + 1,
        l = b[k] * 3 + 1;
      const gap = v[u] - v[l] - (p[u] - p[l]) * 0.01;
      shift[k] = Math.max(-0.002, Math.min(0.003, Math.max(0, -gap) - close * Math.max(0, gap)));
    }
    for (let pass = 0; pass < 3; pass++) {
      let last = shift[0];
      for (let k = 1; k < n - 1; k++) {
        const prev = shift[k];
        shift[k] = 0.26 * last + 0.48 * shift[k] + 0.26 * shift[k + 1];
        last = prev;
      }
    }
    // A soft contact envelope in front of the upper and lower teeth.
    const grid = new Float32Array(40 * 32);
    for (let i = 2977 * 3; i < teeth.length; i += 3) {
      const x = Math.floor(20 + teeth[i] * 600),
        y = Math.floor(16 + teeth[i + 1] * 600);
      if (x < 1 || x >= 39 || y < 1 || y >= 31) continue;
      for (let dx = -1; dx <= 1; dx++)
        for (let dy = -1; dy <= 1; dy++) {
          const j = 40 * (y + dy) + x + dx;
          grid[j] = Math.max(grid[j], teeth[i + 2] + 0.00035 - 0.00053 * (dx * dx + dy * dy));
        }
    }
    for (const { i, s, part, soft, dist } of vertices) {
      v[i + 1] += interpolate(shift, s) * soft * (0.43 - part);
      if (dist > 1.05) continue;
      const x = Math.floor(20 + v[i] * 600),
        y = Math.floor(16 + v[i + 1] * 600);
      if (x < 0 || x >= 40 || y < 0 || y >= 32) continue;
      const gap = grid[40 * y + x] - v[i + 2];
      if (gap > 0) v[i + 2] += Math.min(0.0016, gap) * soft * smooth(1.05, 0.14, dist);
    }
  };
}
