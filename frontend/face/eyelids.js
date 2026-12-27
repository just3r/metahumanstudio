import rims from '../../tools/heads/rims.json' with { type: 'json' };

// Solve a screened membrane on the eyelid surface with a moving Dirichlet
// boundary along the complete tarsal margin. Width follows topology, not a
// circle around the pupil. Both canthi remain shared endpoints.
function solvePatch(mesh, eye, pin, out) {
  const pos = mesh.position;
  const welded = new Map(),
    index = new Int32Array(pos.length / 3).fill(-1),
    local = [],
    affected = [];
  for (let i = 0; i < pos.length; i += 3) {
    const x = pos[i],
      y = pos[i + 1],
      z = pos[i + 2];
    if (
      Math.abs(x - eye[0]) > 3.32 ||
      x * eye[0] <= 0 ||
      Math.abs(y - eye[1]) > 2.65 ||
      z < eye[2] - 0.42
    )
      continue;
    const key = x + ',' + y + ',' + z;
    if (!welded.has(key)) {
      welded.set(key, local.length);
      local.push(i);
    }
    index[i / 3] = welded.get(key);
    affected.push(i);
  }
  const adj = local.map(() => new Map()),
    sum = new Float64Array(local.length);
  const links = (a, b) => {
    const i = index[a],
      j = index[b];
    if (i < 0 || i === j || adj[i].has(j)) return;
    const k = a * 3,
      l = b * 3;
    const dist = Math.hypot(pos[k] - pos[l], pos[k + 1] - pos[l + 1], pos[k + 2] - pos[l + 2]);
    const w = 1 / Math.max(0.018, dist);
    sum[i] += w;
    adj[i].set(j, w);
  };
  for (let t = 0; t < mesh.tri.length; t++) {
    const a = mesh.tri[t],
      b = mesh.tri[t % 3 === 2 ? t - 2 : t + 1];
    links(a, b);
    links(b, a);
  }
  const values = new Float64Array(3 * local.length),
    locked = new Set();
  for (const [k, v] of pin) {
    const j = index[k];
    if (j < 0) throw Error('Luomireunan sovitus epäonnistui.');
    locked.add(j);
    values.set(v, j * 3);
  }
  const active = [];
  for (let i = 0; i < local.length; i++) {
    if (locked.has(i) || adj[i].has(-1) || !sum[i]) continue;
    const j = local[i],
      height = pos[j + 1] - eye[1];
    // Much less mobility below the lash line than on the upper lid.
    const rigidity = height > 0 ? 0.36 : 1.04;
    const decay = (rigidity * adj[i].size ** 2) / sum[i];
    active.push({
      i: i * 3,
      f: 1 / (sum[i] + decay),
      edges: [...adj[i]].map(([j, w]) => [j * 3, w]),
    });
  }
  for (let iter = 0; iter < 68; iter++) {
    for (const { i, f, edges } of active) {
      let x = 0,
        y = 0,
        z = 0;
      for (const [j, w] of edges) {
        x += values[j] * w;
        y += values[j + 1] * w;
        z += values[j + 2] * w;
      }
      values[i] += 1.53 * (x * f - values[i]);
      values[i + 1] += 1.53 * (y * f - values[i + 1]);
      values[i + 2] += 1.53 * (z * f - values[i + 2]);
    }
  }
  for (const k of affected) {
    const j = index[k / 3] * 3;
    out[k] = values[j];
    out[k + 1] = values[j + 1];
    out[k + 2] = values[j + 2];
  }
}
function interpolate(p, ring, x, sign) {
  const u = x * sign;
  for (let j = 1; j < ring.length; j++) {
    const ia = ring[j - 1] * 3,
      ib = ring[j] * 3;
    if (p[ib] * sign < u && j < ring.length - 1) continue;
    const f = Math.min(
      1,
      Math.max(0, (u - p[ia] * sign) / Math.max(0.0001, (p[ib] - p[ia]) * sign)),
    );
    return [p[ia + 1] + (p[ib + 1] - p[ia + 1]) * f, p[ia + 2] + (p[ib + 2] - p[ia + 2]) * f];
  }
}
// Some fitted sockets drape the inner UV island over the iris. Recess only
// the hidden lining of the upper lid. Never move a seam, a visible point
// of the facial skin, or the globe / iris fitted to the photos.
export function fitLining(spec, mesh) {
  const { position: p, uv, tri, normal } = mesh;
  const rest = p.slice(),
    surface = new Set(),
    moved = new Set();
  const key = (i) => p[i] + ',' + p[i + 1] + ',' + p[i + 2];
  const inner = (j) =>
    Math.abs(uv[2 * j] - 0.5) > 0.45 && uv[2 * j + 1] > 0.06 && uv[2 * j + 1] < 0.15;
  for (let i = 0; i < p.length; i += 3) if (!inner(i / 3)) surface.add(key(i));
  for (const [sign, side, index] of [
    [1, 'Left', 2],
    [-1, 'Right', 3],
  ]) {
    const eye = spec.joints[index].pivot;
    const ring = rims[side][2].slice(0, 31);
    const globe = spec.meshes.find((m) => m.name === 'Eye_' + side[0]);
    const radius = Math.hypot(...eye.map((v, k) => globe.position[k] - v));
    for (let i = 0; i < p.length; i += 3) {
      if (!inner(i / 3) || surface.has(key(i)) || sign * p[i] < 0) continue;
      const dx = p[i] - eye[0],
        dy = p[i + 1] - eye[1],
        dz = p[i + 2] - eye[2];
      if (dy < 0.02 || dz < 0.5 || Math.abs(dx) > 0.88 * radius) continue;
      const [rimY, rimZ] = interpolate(p, ring, p[i], sign);
      const above = rimY - p[i + 1];
      if (above < 0.01 || rimZ - p[i + 2] < 0.11) continue;
      const f = Math.min(1, Math.max(0, (0.88 - Math.abs(dx) / radius) / 0.32));
      const lift = Math.min(0.155, above * 0.88) * f;
      const excess = dz - Math.sqrt(Math.max(0, radius ** 2 - dx ** 2 - (dy + lift) ** 2));
      if (excess < -0.12) continue;
      p[i + 1] += lift;
      p[i + 2] -= Math.min(0.18, Math.max(0, excess + 0.035) * 0.72) * f;
      moved.add(i / 3);
    }
  }
  // Back off on unusual anatomy instead of inverting a lining triangle.
  const triangles = [];
  for (let i = 0; i < tri.length; i += 3) {
    if (moved.has(tri[i]) || moved.has(tri[i + 1]) || moved.has(tri[i + 2])) triangles.push(i);
  }
  const cross = (v, i) => {
    const a = 3 * tri[i],
      b = 3 * tri[i + 1],
      c = 3 * tri[i + 2];
    const x = v[b] - v[a],
      y = v[b + 1] - v[a + 1],
      z = v[b + 2] - v[a + 2];
    const u = v[c] - v[a],
      w = v[c + 1] - v[a + 1],
      h = v[c + 2] - v[a + 2];
    return [y * h - z * w, z * u - x * h, x * w - y * u];
  };
  const dot = (u, v) => u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
  for (let attempt = 0; attempt < 6; attempt++) {
    if (
      triangles.every((i) => {
        const before = cross(rest, i);
        return dot(before, cross(p, i)) >= 0.17 * dot(before, before);
      })
    )
      break;
    if (attempt === 5) {
      p.set(rest);
      return;
    }
    for (const j of moved) for (let k = 3 * j; k < 3 * j + 3; k++) p[k] = (p[k] + rest[k]) * 0.5;
  }
  for (const j of moved) normal.fill(0, 3 * j, 3 * j + 3);
  for (const i of triangles) {
    const n = cross(p, i);
    for (const id of [tri[i], tri[i + 1], tri[i + 2]])
      if (moved.has(id)) {
        for (let j = 0; j < 3; j++) normal[3 * id + j] += n[j];
      }
  }
  for (const j of moved) {
    const len = Math.hypot(...normal.subarray(j * 3, j * 3 + 3)) || 1;
    for (let i = 0; i < 3; i++) normal[3 * j + i] /= len;
  }
}

export function fitLids(spec) {
  const mesh = spec.meshes[0],
    p = mesh.position;
  if (p.length !== 24408 * 3) throw Error('Tuntematon luomiverkko.');
  fitLining(spec, mesh);
  for (const [s, sign] of [
    ['Left', 1],
    ['Right', -1],
  ]) {
    const target = mesh.targets['eyeBlink' + s];
    target.fill(0);
    const eye = spec.joints[sign > 0 ? 2 : 3].pivot;
    const margin = rims[s][2];
    const head = margin.slice(0, 31),
      base = [margin[0], ...margin.slice(30).reverse()];
    const pins = new Map(),
      x1 = p[3 * margin[0]],
      x2 = p[3 * margin[30]];
    if ((x2 - x1) * sign < 1.6) throw Error('Luomireunan leveys ei täsmää.');
    for (let i = 0; i < 60; i++) {
      const u = margin[i] * 3;
      const t = Math.max(0, Math.min(1, (p[u] - x1) / (x2 - x1)));
      const [top, zt] = interpolate(p, head, p[u], sign),
        [bottom, zb] = interpolate(p, base, p[u], sign);
      const q = 4 * t * (1 - t);
      const inner = p[3 * margin[0] + 1],
        outer = p[3 * margin[30] + 1];
      const y = inner + (outer - inner) * t - 0.103 * q;
      const goal = 0.76 * y + 0.24 * (0.81 * bottom + 0.19 * top);
      const upper = i < 30;
      const dy = goal - p[u + 1] + (upper ? -0.012 : 0.012) * q;
      const dz = 0.54 * zt + 0.46 * zb + 0.053 * q + (upper ? 0.016 : -0.016) * q - p[u + 2];
      for (const [r, ring] of rims[s].entries()) {
        const w = i === 0 || i === 30 ? 0 : [0.94, 0.99, 1, 0.997, 0.976][r];
        pins.set(ring[i], [0, w * dy, w * dz]);
      }
    }
    solvePatch(mesh, eye, pins, target);
    // Keep eye rotation independent of lid closure. PSDs cancel the
    // extra motion of the *skin* at the margin as a blink completes.
    for (const k of [
      'eyeLookUp',
      'eyeLookDown',
      'eyeLookIn',
      'eyeLookOut',
      'mouthSmile',
      'noseSneer',
      'cheekSquint',
      'browOuterUp',
      'browDown',
    ]) {
      const drive = k + s;
      const name = k === 'cheekSquint' ? 'cheekBlink' + s : 'blink_' + drive;
      const lift = mesh.targets[drive];
      spec.pairs[name] = ['eyeBlink' + s, drive];
      const cancel = (mesh.targets[name] = new Float32Array(p.length));
      for (let i = 0; i < p.length; i += 3) {
        const dx = p[i] - eye[0],
          dy = p[i + 1] - eye[1];
        const radius = Math.hypot(dx, dy * 1.52, Math.max(0, eye[2] + 0.03 - p[i + 2]) * 2);
        let weight = Math.max(0, Math.min(1, (2.43 - radius) / 0.73));
        weight *= weight * (3 - 2 * weight);
        for (let l = 0; l < 3; l++) cancel[i + l] = -weight * lift[i + l];
      }
    }
    // A second-order term keeps the upper lid on an arc during travel.
    // The correction cancels at rest and at full closure.
    const name = 'blinkArc' + s;
    spec.pairs[name] = ['eyeBlink' + s, 'eyeBlink' + s];
    const arc = (mesh.targets[name] = new Float32Array(p.length));
    for (let i = 0; i < p.length; i += 3) {
      const amount = 0.31 * target[i + 1] ** 2;
      target[i + 2] += amount;
      arc[i + 2] = -amount;
    }
  }
}
