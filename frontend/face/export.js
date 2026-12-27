import { Euler, Matrix4, Quaternion } from 'three';
import { constrained, poseAt } from '../motion.js';

export function sampleClip(frames) {
  const n = Math.ceil(frames.at(-1)[0] * 30) + 1;
  return Array.from({ length: n }, (_, i) => constrained(poseAt(frames, i / 30)));
}
export function legacyPose(p) {
  return { ...p, mouthClose: Math.min(p.jawOpen * 0.75, (p.mouthClose || 0) * p.jawOpen * 0.75) };
}
// Standalone skinned GLB: preserve the job's texture images without re-encoding.
// Remove old unreferenced targets and write the actual OpenRigLogic outputs.
export function rigGlb(source, face, frames, name) {
  const { rig, spec } = face;
  const inputView = new DataView(source);
  const bytes = inputView.getUint32(12, true);
  const doc = JSON.parse(new TextDecoder().decode(new Uint8Array(source, 20, bytes)));
  const original = doc.bufferViews;
  doc.accessors = [];
  doc.bufferViews = [];
  let length = 0;
  const chunks = [];
  function append(arr) {
    const i =
      doc.bufferViews.push({ buffer: 0, byteOffset: length, byteLength: arr.byteLength }) - 1;
    const padded = (4 - (arr.byteLength % 4)) % 4;
    chunks.push(arr);
    if (padded) chunks.push(new Uint8Array(padded));
    length += arr.byteLength + padded;
    return i;
  }
  function attr(arr, type, bounds = false) {
    const stride = { SCALAR: 1, VEC2: 2, VEC3: 3, VEC4: 4, MAT4: 16 }[type];
    const accessor = {
      bufferView: append(arr),
      type,
      componentType: arr instanceof Uint32Array ? 5125 : arr instanceof Uint16Array ? 5123 : 5126,
      count: arr.length / stride,
    };
    if (bounds) {
      const min = Array(stride).fill(Infinity),
        max = Array(stride).fill(-Infinity);
      for (let i = 0; i < arr.length; i++) {
        const k = i % stride;
        if (arr[i] < min[k]) min[k] = arr[i];
        if (arr[i] > max[k]) max[k] = arr[i];
      }
      Object.assign(accessor, { min, max });
    }
    return doc.accessors.push(accessor) - 1;
  }
  for (const image of doc.images || []) {
    const v = original[image.bufferView];
    image.bufferView = append(
      new Uint8Array(source, 28 + bytes + (v.byteOffset || 0), v.byteLength),
    );
  }
  const clips = sampleClip(frames);
  const output = clips.map((p) => {
    const v = rig.calculate(p);
    return { joints: v.joints.slice(), shapes: v.shapes.slice() };
  });
  const input = attr(
    Float32Array.from(clips, (_, i) => i / 30),
    'SCALAR',
    true,
  );
  const anim = { name, channels: [], samplers: [] };
  const track = (node, path, data, type) => {
    const sampler =
      anim.samplers.push({ input, output: attr(data, type), interpolation: 'LINEAR' }) - 1;
    anim.channels.push({ sampler, target: { node, path } });
  };
  doc.animations = [anim];
  doc.asset.generator = 'Studio · OpenRigLogic 13.2.9';
  const cm = 0.01,
    rad = Math.PI / 180;
  const inverse = new Float32Array(16 * spec.joints.length);
  const nodes = spec.joints.map((joint, i) => {
    const translation = joint.pivot.map((v) => cm * v);
    new Matrix4().makeTranslation(...translation.map((x) => -x)).toArray(inverse, 16 * i);
    const rotation = new Float32Array(4 * clips.length),
      movement = new Float32Array(3 * clips.length);
    let animated = false,
      rotated = false;
    const q = new Quaternion();
    output.forEach(({ joints: b }, k) => {
      const u = i * 9;
      for (let j = 0; j < 3; j++) {
        movement[3 * k + j] = translation[j] + cm * b[u + j];
        if (b[u + j]) animated = true;
        if (b[u + 3 + j]) rotated = true;
      }
      q.setFromEuler(new Euler(b[u + 3] * rad, b[u + 4] * rad, b[u + 5] * rad, 'ZYX')).toArray(
        rotation,
        k * 4,
      );
    });
    if (animated) track(i, 'translation', movement, 'VEC3');
    if (rotated) track(i, 'rotation', rotation, 'VEC4');
    return { name: joint.name, translation };
  });
  const ids = nodes.map((_, i) => i);
  nodes[0].children = ids.slice(1);
  doc.skins = [
    { name: spec.name, joints: ids, skeleton: 0, inverseBindMatrices: attr(inverse, 'MAT4') },
  ];
  const roots = [0];
  const prim = doc.meshes[0].primitives;
  doc.meshes = spec.meshes.map((m, i) => {
    const count = m.position.length / 3,
      skin = new Uint16Array(4 * count),
      w = new Float32Array(skin.length);
    for (let k = 0; k < count; k++)
      for (let j = 0; j < m.slots; j++) {
        w[4 * k + j] = m.weights[k * m.slots + j];
        skin[4 * k + j] = m.bones[k * m.slots + j];
      }
    const a = {
      POSITION: attr(
        m.position.map((x) => x * cm),
        'VEC3',
        true,
      ),
      NORMAL: attr(m.normal, 'VEC3'),
      TEXCOORD_0: attr(m.uv, 'VEC2'),
      JOINTS_0: attr(skin, 'VEC4'),
      WEIGHTS_0: attr(w, 'VEC4'),
    };
    const part = { attributes: a, indices: attr(m.tri, 'SCALAR'), material: prim[i].material };
    const mesh = { name: m.name, primitives: [part] };
    const node = nodes.push({ mesh: i, skin: 0, name: m.name }) - 1;
    roots.push(node);
    if (i === 0) {
      const keys = rig.labels;
      part.targets = keys.map((k) => ({
        POSITION: attr(
          m.targets[k].map((x) => x * cm),
          'VEC3',
          true,
        ),
      }));
      mesh.extras = { targetNames: keys };
      mesh.weights = keys.map(() => 0);
      const values = new Float32Array(keys.length * output.length);
      output.forEach((v, f) => values.set(v.shapes, f * keys.length));
      track(node, 'weights', values, 'SCALAR');
    }
    return mesh;
  });
  doc.nodes = nodes;
  doc.scenes = [{ nodes: roots }];
  doc.buffers = [{ byteLength: length }];
  const json = new TextEncoder().encode(JSON.stringify(doc));
  const padded = Math.ceil(json.length / 4) * 4;
  return new Blob(
    [
      new Uint32Array([0x46546c67, 2, 28 + padded + length, padded, 0x4e4f534a]),
      json,
      ' '.repeat(padded - json.length),
      new Uint32Array([length, 0x004e4942]),
      ...chunks,
    ],
    { type: 'model/gltf-binary' },
  );
}
