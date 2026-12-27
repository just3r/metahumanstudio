// Inputs are generated from this job's trusted GLB. Never parse an arbitrary DNA
// in the service. Emscripten memory belongs to a single animation dialog.
export async function compileDNA(spec, factory) {
  const { name, raw, pairs, joints, maps, meshes } = spec;
  const labels = [...raw, ...Object.keys(pairs)];
  const index = (key) => {
    const i = labels.indexOf(key);
    if (i < 0) throw Error('Tuntematon ohjain ' + key);
    return i;
  };
  if (!factory)
    factory = (await import(new URL('/static/riglogic.mjs', import.meta.url).href)).default;
  const wasm = await factory();
  const temp = [];
  const pass = (data) => {
    if (typeof data === 'string') data = new TextEncoder().encode(data + '\0');
    const ptr = wasm._malloc(data.byteLength || 1);
    if (!ptr) throw Error('Muisti ei riittänyt DNA-sovitukseen.');
    temp.push(ptr);
    wasm.HEAPU8.set(new Uint8Array(data.buffer, data.byteOffset, data.byteLength), ptr);
    return ptr;
  };
  const clean = () => {
    while (temp.length) wasm._free(temp.pop());
  };
  const matrix = new Float32Array(joints.length * 6 * labels.length);
  joints.forEach(({ drivers = {} }, j) => {
    for (const [k, v] of Object.entries(drivers))
      v.forEach((value, i) => {
        matrix[(j * 6 + i) * labels.length + index(k)] = value;
      });
  });
  const drivers = Object.values(maps);
  const links = Object.values(pairs).flat();
  if (links.length !== (labels.length - raw.length) * 2 || links.some((k) => !raw.includes(k)))
    throw Error('Ilmeparin ohjain puuttuu.');
  wasm._defineRig(
    pass(name),
    raw.length,
    links.length / 2,
    pass(Uint16Array.from(links, index)),
    joints.length,
    pass(Float32Array.from(joints.flatMap((j) => j.pivot))),
    pass(matrix),
    drivers.length,
    pass(Uint16Array.from(drivers, index)),
    meshes.length,
  );
  clean();
  [raw, joints.map((j) => j.name), labels, Object.keys(maps), meshes.map((m) => m.name)].forEach(
    (list, k) => {
      list.forEach((s, i) => wasm._setLabel(k, i, pass(s)));
      clean();
    },
  );
  meshes.forEach(({ position, normal, uv, tri, slots, bones, weights, targets }, m) => {
    const n = position.length / 3;
    if (
      n < 3 ||
      n % 1 ||
      normal.length !== 3 * n ||
      uv.length !== 2 * n ||
      tri.length % 3 ||
      bones.length !== n * slots ||
      weights.length !== n * slots ||
      !(tri instanceof Uint32Array) ||
      !(bones instanceof Uint16Array) ||
      ![position, normal, uv, weights].every((a) => a instanceof Float32Array)
    )
      throw Error('Verkon rakenne ei sovi DNA-tiedostoon.');
    wasm._geometry(
      m,
      n,
      pass(position),
      pass(normal),
      pass(uv),
      tri.length / 3,
      pass(tri),
      slots,
      pass(bones),
      pass(weights),
    );
    clean();
    Object.entries(targets).forEach(([k, a], t) => {
      if (!(a instanceof Float32Array) || a.length !== 3 * n)
        throw Error('Virheellinen ilmemuoto.');
      wasm._target(m, t, index(k), n, pass(a));
      clean();
    });
  });
  const size = wasm._finishRig();
  if (!size) throw Error('DNA · ' + wasm.UTF8ToString(wasm._errorMessage()));
  const floats = (ptr, length) => new Float32Array(wasm.HEAPF32.buffer, ptr, length);
  const controls = floats(wasm._controls(), raw.length);
  const output = {
    joints: floats(wasm._joints(), 9 * joints.length),
    shapes: floats(wasm._shapes(), labels.length),
    maps: floats(wasm._animated(), drivers.length),
  };
  return {
    labels,
    raw,
    output,
    size,
    get memory() {
      return wasm.HEAPU8.byteLength;
    },
    bytes() {
      const ptr = wasm._dnaBytes();
      return wasm.HEAPU8.slice(ptr, ptr + size);
    },
    calculate(pose) {
      for (let i = 0; i < raw.length; i++) {
        const v = pose[raw[i]];
        controls[i] = Number.isFinite(v) ? Math.max(0, Math.min(v, 1)) : 0;
      }
      wasm._calculate();
      return output;
    },
    skin(i) {
      return floats(wasm._skin(i), meshes[i].position.length);
    },
  };
}
