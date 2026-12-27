// Centimetres in the GLB's fitted face frame. Control names stay compatible
// with previous Studio keyframes. This is a local DNA definition, not DHI.
const clamp = (x) => Math.min(1, Math.max(0, x));
const cm = (a) => a.map((x) => 100 * x);
const plus = (p, x = 0, y = 0, z = 0) => [p[0] + x, p[1] + y, p[2] + z];
const eyeJoint = (eye, s, sign) => {
  const center = [];
  for (let i = 0; i < 3; i++) {
    let lo = Infinity,
      hi = -Infinity;
    for (let k = i; k < eye.position.length; k += 3) {
      lo = Math.min(lo, eye.position[k]);
      hi = Math.max(hi, eye.position[k]);
    }
    center.push((lo + hi) / 2);
  }
  return {
    name: 'FACIAL_' + s[0] + '_Eye',
    pivot: center,
    drivers: {
      ['eyeLookUp' + s]: [0, 0, 0, -21],
      ['eyeLookDown' + s]: [0, 0, 0, 24],
      ['eyeLookOut' + s]: [0, 0, 0, 0, 27 * sign],
      ['eyeLookIn' + s]: [0, 0, 0, 0, -23 * sign],
    },
  };
};
function surfaceJoints(p) {
  const list = [];
  const add = (name, pivot, x, y, z) =>
    list.push({ name: 'FACIAL_' + name, pivot, radius: [x, y, z], drivers: {} });
  add('C_Forehead', plus(p[27], 0, 3.8, -1), 2.2, 2.1, 2.5);
  add('C_Nose', p[30], 1, 1.3, 1.1);
  add('C_UpperLip', p[51], 0.95, 0.49, 0.9);
  add('C_LowerLip', p[57], 1, 0.63, 0.94);
  add('C_Chin', plus(p[8], 0, 0.88, 0.74), 2.1, 1.4, 1.7);
  for (const [side, h, corner, brow, eye, nose] of [
    ['L_', 1, 54, 22, 42, 35],
    ['R_', -1, 48, 21, 39, 31],
  ]) {
    const c = p[corner],
      b = p[brow],
      n = p[nose],
      o = p[eye + 3 * h];
    add(side + 'LipCorner', c, 1.05, 0.96, 1.13);
    add(side + 'LipUpper', p[51 + h], 0.74, 0.44, 0.74);
    add(side + 'LipLower', p[57 - h], 0.76, 0.55, 0.81);
    add(side + 'Chin', plus(c, -0.28 * h, -2.16, -0.1), 1.2, 1.3, 1.2);
    add(side + 'Nasolabial', plus(n, 0.86 * h, -0.46, -0.35), 1, 1.05, 1);
    add(side + 'CheekLower', plus(c, 1.6 * h, 0.57, -0.83), 1.42, 1.41, 1.74);
    add(side + 'Cheek', plus(c, 1.64 * h, 3.05, -0.56), 1.52, 1.7, 1.54);
    add(side + 'CheekUpper', plus(o, -0.46 * h, -1.62, 0.65), 1.45, 1.22, 1.46);
    add(side + 'Nostril', n, 0.7, 0.76, 0.87);
    add(side + 'BrowInner', b, 0.9, 0.95, 1);
    add(side + 'BrowMid', p[brow + 2 * h], 1.2, 1.36, 1.73);
    add(side + 'BrowOuter', p[brow + 4 * h], 1, 1.17, 1.6);
    add(side + 'Temple', plus(o, 0.95 * h, 0.06, -1.14), 0.98, 1.38, 1.3);
    add(side + 'LidUpper', p[h > 0 ? 44 : 37], 1, 0.52, 0.7);
    add(side + 'LidLower', p[h > 0 ? 46 : 41], 1, 0.58, 0.75);
  }
  return list;
}
function pivotJaw(p) {
  const k = Math.max(0.87, Math.min(1.13, (p[27][1] - p[8][1]) / 11.2));
  return {
    name: 'FACIAL_C_Jaw',
    pivot: [p[8][0], p[27][1] - 1.32 * k, p[8][2] - 10.0 * k],
    drivers: {
      jawOpen: [0, -0.025 * k, 0.13 * k, 14.9],
      jawForward: [0, 0, 0.54 * k],
      jawLeft: [0.53 * k],
      jawRight: [-0.53 * k],
    },
  };
}
function bind(mesh, joints) {
  const head = mesh.name === 'Head_Skin',
    teeth = mesh.name === 'Teeth';
  const n = mesh.position.length / 3,
    slots = head ? 4 : teeth ? 2 : 1;
  mesh.slots = slots;
  const bones = (mesh.bones = new Uint16Array(slots * n)),
    weights = (mesh.weights = new Float32Array(slots * n));
  if (!head && !teeth) {
    bones.fill(mesh.name.endsWith('_L') ? 2 : 3);
    weights.fill(1);
    mesh.targets = {};
    return;
  }
  const position = mesh.position,
    jaw = joints[1],
    delta = mesh.targets.jawOpen;
  const a = (jaw.drivers.jawOpen[3] * Math.PI) / 180;
  const local = joints.slice(4);
  const influence = new Float64Array(n * local.length);
  const mass = new Float64Array(local.length);
  for (let i = 0; i < n; i++) {
    const u = i * 3,
      v = i * slots,
      x = position[u],
      y = position[u + 1],
      z = position[u + 2];
    const y0 = y - jaw.pivot[1],
      z0 = z - jaw.pivot[2];
    const jy = (Math.cos(a) - 1) * y0 - Math.sin(a) * z0 + jaw.drivers.jawOpen[1];
    const jz = (Math.cos(a) - 1) * z0 + Math.sin(a) * y0 + jaw.drivers.jawOpen[2];
    let w = clamp((jy * delta[u + 1] + jz * delta[u + 2]) / (jy * jy + jz * jz + 0.0001));
    if (teeth) {
      // Crowns are rigid. Gum and tongue vertices retain the fitted transition.
      if (n !== 7389) throw Error('Tuntematon hammasverkko.');
      // ICT FaceKit uses a continuous soft mouth before the 32 individual crowns.
      if (i >= 2977) w = Number(Math.abs(delta[u + 1]) > 0.35);
      weights[v] = w || 1;
      bones[v] = w ? 1 : 0;
      if (w > 0) weights[v + 1] = 1 - w;
      continue;
    }
    w *= 0.84;
    const pool = [];
    if (z > 1 && y > -6 && y < 15) {
      for (let j = 0; j < local.length; j++) {
        const { pivot: q, radius: r } = local[j];
        const d = ((x - q[0]) / r[0]) ** 2 + ((y - q[1]) / r[1]) ** 2 + ((z - q[2]) / r[2]) ** 2;
        if (d > 10) continue;
        const t = Math.exp(-d * 0.7);
        mass[j] += t * t * t;
        influence[i * local.length + j] = t * t * t;
        pool.push([j + 4, t]);
      }
    }
    pool.sort((a, b) => b[1] - a[1]);
    pool.length = Math.min(2, pool.length);
    const sum = pool.reduce((a, b) => a + b[1], 0),
      fraction = (0.94 * (1 - w)) / (sum + 0.115);
    weights[v] = 1 - w - sum * fraction;
    let ptr = v + 1;
    if (w > 0) {
      bones[ptr] = 1;
      weights[ptr++] = w;
    }
    for (const [id, t] of pool) {
      bones[ptr] = id;
      weights[ptr++] = t * fraction;
    }
  }
  if (teeth) {
    mesh.targets = {};
    return;
  }
  // Factor the broad motion into surface joint translations and store only
  // the residual in the morphs. This avoids applying displacement twice.
  for (const [name, target] of Object.entries(mesh.targets)) {
    if (!name.startsWith('jaw')) {
      for (let j = 0; j < local.length; j++) {
        if (mass[j] < 1e-5) continue;
        const v = [0, 0, 0];
        for (let i = 0; i < n; i++) {
          const w = influence[i * local.length + j];
          if (w) for (let k = 0; k < 3; k++) v[k] += target[i * 3 + k] * w;
        }
        local[j].drivers[name] = v.map((x) => x / mass[j]);
      }
    }
    for (let i = 0; i < n; i++) {
      const u = i * 3;
      for (let j = i * slots; j < (i + 1) * slots && weights[j] > 0; j++) {
        const joint = joints[bones[j]],
          v = joint.drivers?.[name];
        if (!v) continue;
        const w = weights[j];
        for (let k = 0; k < 3; k++) target[u + k] -= w * (v[k] || 0);
        if (bones[j] === 1 && name === 'jawOpen') {
          // Invert the weighted rotation at full travel to get a pre-skin residual.
          const c = 1 + w * (Math.cos(a) - 1),
            s = w * Math.sin(a),
            den = c * c + s * s;
          const y = position[u + 1] - jaw.pivot[1],
            z = position[u + 2] - jaw.pivot[2];
          const ty = target[u + 1] - (c - 1) * y + s * z,
            tz = target[u + 2] - (c - 1) * z - s * y;
          target[u + 1] = (c * ty + s * tz) / den;
          target[u + 2] = (c * tz - s * ty) / den;
        }
      }
    }
  }
}
export function faceSpec(parts, anchors, id, refine) {
  const meshes = parts.map(({ material, geometry: g, morphTargetDictionary: dict }) => ({
    name: material.name,
    position: cm(g.attributes.position.array),
    normal: g.attributes.normal.array.slice(),
    uv: g.attributes.uv.array,
    tri: Uint32Array.from(g.index.array),
    targets: Object.fromEntries(
      Object.entries(dict).map(([k, i]) => [k, cm(g.morphAttributes.position[i].array)]),
    ),
  }));
  const find = (name) => meshes.find((m) => m.name === name);
  const face = find('Head_Skin'),
    raw = Object.keys(face.targets);
  const joints = [
    { name: 'root', pivot: [0, 0, 0] },
    pivotJaw(anchors),
    eyeJoint(find('Eye_L'), 'Left', 1),
    eyeJoint(find('Eye_R'), 'Right', -1),
    ...surfaceJoints(anchors),
  ];
  const pairs = {},
    maps = {};
  for (const side of ['Left', 'Right']) {
    pairs['smileCheek' + side] = ['mouthSmile' + side, 'cheekSquint' + side];
    pairs['smileJaw' + side] = ['mouthSmile' + side, 'jawOpen'];
    pairs['cheekBlink' + side] = ['cheekSquint' + side, 'eyeBlink' + side];
    pairs['browSquint' + side] = ['browDown' + side, 'eyeSquint' + side];
    for (const k of [
      'mouthSmile',
      'cheekSquint',
      'noseSneer',
      'browDown',
      'browOuterUp',
      'eyeSquint',
    ])
      maps[k + side] = k + side;
  }
  maps.browInnerUp = 'browInnerUp';
  pairs.sealOpen = ['mouthClose', 'jawOpen'];
  const spec = { name: 'Studio_' + id, raw, pairs, maps, joints, meshes, anchors };
  refine?.(spec);
  meshes.forEach((m) => bind(m, joints));
  return spec;
}
