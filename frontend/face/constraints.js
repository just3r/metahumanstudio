// Project compressed surface elements against their own rest normals.
// All computations here operate in metres, including the seam representatives.
export function guardSurface({ position, tri }) {
  const p = position.map((x) => x * 0.01),
    rep = new Map(),
    index = new Uint32Array(p.length / 3);
  const copies = [];
  for (let i = 0; i < p.length; i += 3) {
    const key = p[i] + ',' + p[i + 1] + ',' + p[i + 2];
    if (!rep.has(key)) rep.set(key, i);
    index[i / 3] = rep.get(key);
    if (index[i / 3] !== i) copies.push(i, index[i / 3]);
  }
  const ids = tri.map((i) => index[i]),
    norm = new Float64Array(ids.length);
  const area = new Float64Array(ids.length / 3);
  const edges = Array.from(index, () => []);
  for (let t = 0; t < ids.length; t += 3) {
    const i = ids[t],
      j = ids[t + 1],
      k = ids[t + 2];
    const x = p[j] - p[i],
      y = p[j + 1] - p[i + 1],
      z = p[j + 2] - p[i + 2];
    const a = p[k] - p[i],
      b = p[k + 1] - p[i + 1],
      c = p[k + 2] - p[i + 2];
    norm[t] = y * c - z * b;
    norm[t + 1] = z * a - x * c;
    norm[t + 2] = x * b - y * a;
    area[t / 3] = norm[t] ** 2 + norm[t + 1] ** 2 + norm[t + 2] ** 2;
    for (const u of [i, j, k]) edges[u / 3].push(t);
  }
  const frontier = new Int32Array(ids.length / 3),
    seen = new Uint8Array(ids.length / 3);
  return (v) => {
    let size = 0;
    for (let pass = 0; pass < 24; pass++) {
      let violations = 0;
      const count = pass === 0 ? ids.length / 3 : size;
      for (let f = 0; f < count; f++) {
        const t = pass === 0 ? 3 * f : frontier[f],
          i = ids[t],
          j = ids[t + 1],
          k = ids[t + 2];
        const x = v[j] - v[i],
          y = v[j + 1] - v[i + 1],
          z = v[j + 2] - v[i + 2];
        const a = v[k] - v[i],
          b = v[k + 1] - v[i + 1],
          c = v[k + 2] - v[i + 2];
        const u = norm[t],
          w = norm[t + 1],
          r = norm[t + 2];
        const dot = u * (y * c - z * b) + w * (z * a - x * c) + r * (x * b - y * a);
        const square = area[t / 3];
        if (dot >= 0.1 * square || square < 1e-24) continue;
        const gx = b * r - c * w,
          gy = c * u - a * r,
          gz = a * w - b * u;
        const hx = w * z - r * y,
          hy = r * x - u * z,
          hz = u * y - w * x;
        const step =
          (0.125 * square - dot) /
          Math.max(
            1e-30,
            gx * gx +
              gy * gy +
              gz * gz +
              hx * hx +
              hy * hy +
              hz * hz +
              (gx + hx) ** 2 +
              (gy + hy) ** 2 +
              (gz + hz) ** 2,
          );
        v[j] += step * gx;
        v[j + 1] += step * gy;
        v[j + 2] += step * gz;
        v[k] += step * hx;
        v[k + 1] += step * hy;
        v[k + 2] += step * hz;
        v[i] -= step * (gx + hx);
        v[i + 1] -= step * (gy + hy);
        v[i + 2] -= step * (gz + hz);
        ++violations;
        for (let l = 0; l < 3; l++)
          for (const other of edges[ids[t + l] / 3]) {
            if (!seen[other / 3]) {
              frontier[size++] = other;
              seen[other / 3] = 1;
            }
          }
      }
      if (!violations) break;
    }
    for (let j = 0; j < size; j++) seen[frontier[j] / 3] = 0;
    for (let j = 0; j < copies.length; j += 2) {
      const k = copies[j],
        i = copies[j + 1];
      v[k] = v[i];
      v[k + 1] = v[i + 1];
      v[k + 2] = v[i + 2];
    }
    return v;
  };
}
