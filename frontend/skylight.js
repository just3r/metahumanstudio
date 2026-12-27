// Sample an area light above the head. Cache the occluded fraction per vertex with the mesh.
// All measurements are in metres. Only surfaces separated by > 18 mm cast a broad shadow here.
export function skylight(geometry) {
  const pos = geometry.attributes.position;
  const count = pos.count;
  const index = geometry.getIndex()?.array;
  const blocked = new Float32Array(count);
  if (!index || count > 90000) return blocked;
  const size = 320,
    samples = 24;
  const depth = new Float32Array(size * size);
  const x = new Float32Array(count),
    y = new Float32Array(count),
    z = new Float32Array(count);
  const scale = size / 0.53;
  for (let k = 0; k < samples; k++) {
    // Stratified cap, with a bias towards the front of the head.
    const a = 2.39996323 * k;
    const h = 0.44 + 0.55 * ((k + 0.5) / samples);
    const r = Math.sqrt(1 - h * h);
    const u = Math.cos(a),
      v = Math.sin(a);
    const weight = (1 + 0.72 * v * r) / samples;
    depth.fill(-1);
    for (let i = 0; i < count; i++) {
      const sx = pos.getX(i),
        sy = pos.getY(i),
        sz = pos.getZ(i);
      const radial = sx * u + sz * v;
      x[i] = (sx * v - sz * u) * scale + size / 2;
      y[i] = (h * radial - r * sy) * scale + size / 2;
      z[i] = r * radial + h * sy;
    }
    for (let j = 0; j < index.length; j += 3) {
      const A = index[j],
        B = index[j + 1],
        C = index[j + 2];
      const x0 = x[A],
        y0 = y[A],
        dx = x[B] - x0,
        dy = y[B] - y0,
        ex = x[C] - x0,
        ey = y[C] - y0;
      const det = dx * ey - ex * dy;
      if (Math.abs(det) < 0.00001) continue;
      const left = Math.max(0, Math.ceil(Math.min(x0, x[B], x[C])));
      const right = Math.min(size - 1, Math.floor(Math.max(x0, x[B], x[C])));
      const top = Math.max(0, Math.ceil(Math.min(y0, y[B], y[C])));
      const bottom = Math.min(size - 1, Math.floor(Math.max(y0, y[B], y[C])));
      for (let py = top; py <= bottom; py++) {
        for (let px = left; px <= right; px++) {
          const b = ((px - x0) * ey - (py - y0) * ex) / det;
          const c = ((py - y0) * dx - (px - x0) * dy) / det;
          if (b < 0 || c < 0 || b + c > 1) continue;
          const p = py * size + px;
          depth[p] = Math.max(depth[p], z[A] + (z[B] - z[A]) * b + (z[C] - z[A]) * c);
        }
      }
    }
    for (let i = 0; i < count; i++) {
      const px = Math.round(x[i]),
        py = Math.round(y[i]);
      if (px < 0 || px >= size || py < 0 || py >= size) continue;
      const gap = depth[py * size + px] - z[i];
      blocked[i] += Math.max(0, Math.min(1, (gap - 0.018) / 0.021)) * weight;
    }
  }
  // Diffuse the samples across connected triangles. Avoid filtering across gaps.
  const sums = new Float32Array(count),
    degrees = new Uint16Array(count);
  for (const p of index) degrees[p]++;
  for (let pass = 0; pass < 4; pass++) {
    sums.fill(0);
    for (let j = 0; j < index.length; j += 3) {
      const a = index[j],
        b = index[j + 1],
        c = index[j + 2];
      sums[a] += blocked[b] + blocked[c];
      sums[b] += blocked[a] + blocked[c];
      sums[c] += blocked[a] + blocked[b];
    }
    for (let i = 0; i < count; i++)
      if (degrees[i]) blocked[i] = 0.4 * blocked[i] + (0.3 * sums[i]) / degrees[i];
  }
  return blocked;
}
