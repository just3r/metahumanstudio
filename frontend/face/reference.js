import * as T from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { makeStage } from './stage.js';
import { mouthContact } from './mouth.js';
import { guardSurface } from './constraints.js';
import { fittedLens } from '../view.js';
import lips from './lips.json' with { type: 'json' };

const distance = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);
const spans = (p) => ({ gap: distance(p[62], p[66]), width: distance(p[48], p[54]) });

// Solve small bounded changes to an independent rig. No keys or mesh files are written.
function estimate(face, data, lens) {
  const { rig, spec } = face;
  const { marks, target, eyes } = data;
  const mouth = mouthContact(spec),
    guard = guardSurface(spec.meshes[0]);
  const project = (p) => {
    const v = new T.Vector3(...p).project(lens);
    return [192 * (1 + v.x), 192 * (1 - v.y)];
  };
  const lids = Object.entries(eyes);
  const irises = lids.flatMap(([side, eye]) => {
    if (!eye.iris) return [];
    const index = side === 'Left' ? 1 : 2;
    const uv = spec.meshes[index].uv;
    if (!uv) return [];
    let best = Infinity,
      vertex = 0;
    for (let i = 0; i < uv.length; i += 2) {
      const error = (uv[i] - 0.5) ** 2 + (uv[i + 1] - 0.5) ** 2;
      if (error < best) {
        best = error;
        vertex = i / 2;
      }
    }
    const image = project(
      spec.meshes[index].position.slice(3 * vertex, 3 * vertex + 3).map((n) => n / 100),
    );
    return distance(image, eye.iris) < 6 ? [{ index, vertex, center: eye.iris }] : [];
  });
  const point = (v, j) => project(v.subarray(3 * j, 3 * j + 3));
  function observe(pose) {
    rig.calculate(pose);
    const v = rig.skin(0);
    if (Object.values(pose).some(Boolean)) {
      mouth(v, rig.skin(3), pose);
      guard(v);
    }
    const p = {};
    for (const id of [48, 54, 62, 66, ...lids.flatMap(([, e]) => [e.top, e.bottom])]) {
      p[id] = project(
        marks.offset[id].map(
          (x, k) =>
            x / 100 +
            marks.vertices[id].reduce((s, j, i) => s + marks.weights[id][i] * v[3 * j + k], 0),
        ),
      );
    }
    const center = Math.floor(lips.upper.length / 2);
    const surface = point(v, lips.lower[center])[1] - point(v, lips.upper[center])[1];
    const iris = irises.map(({ index, vertex, center }) =>
      distance(point(rig.skin(index), vertex), center),
    );
    return { ...spans(p), surface, p, iris };
  }
  const neutral = observe({}),
    goal = spans(target);
  const bounds = [
    ['jawOpen', 0.25],
    ['mouthFunnel', 0.27],
    ['mouthClose', 0.3],
    ['mouthUpperUp', 0.22],
    ['mouthLowerDown', 0.2],
    ['mouthSmile', 0.13],
    ['mouthStretch', 0.1],
    ['mouthPucker', 0.14],
  ];
  const channels = bounds.map(([key, max]) => [
    rig.raw.includes(key) ? [key] : [key + 'Left', key + 'Right'],
    max,
  ]);
  for (const [side] of lids) channels.push([['eyeBlink' + side], 0.18], [['eyeWide' + side], 0.16]);
  if (irises.length === 2)
    for (const pair of [
      ['Out', 'In'],
      ['In', 'Out'],
      ['Up', 'Up'],
      ['Down', 'Down'],
    ])
      channels.push([['eyeLook' + pair[0] + 'Left', 'eyeLook' + pair[1] + 'Right'], 0.18]);
  function cost(pose) {
    const s = observe(pose);
    let loss = 7 * (s.gap - goal.gap) ** 2 + 2 * (s.width - goal.width) ** 2;
    for (const id of [48, 54, 62, 66]) loss += 0.19 * distance(s.p[id], target[id]) ** 2;
    for (const [, e] of lids)
      loss +=
        (distance(s.p[e.top], s.p[e.bottom]) - distance(target[e.top], target[e.bottom])) ** 2;
    for (const d of s.iris) loss += 0.55 * d * d;
    // The projected anchor gap is a proxy. Also limit separation of the actual lip rims.
    loss += 0.48 * (s.surface - neutral.surface - goal.gap) ** 2;
    loss += Object.values(pose).reduce((sum, x) => sum + x * x, 0) * 2;
    return loss;
  }
  let pose = {},
    best = cost(pose);
  for (const step of [1, 0.5, 0.25, 0.125, 0.0625]) {
    for (const [names, max] of channels) {
      const at = pose[names[0]] || 0;
      for (const value of [Math.min(max, at + step * max), Math.max(0, at - step * max)]) {
        const trial = { ...pose };
        for (const name of names) trial[name] = value;
        const loss = cost(trial);
        if (loss + 1e-6 < best) {
          pose = trial;
          best = loss;
        }
      }
    }
  }
  return {
    pose,
    goal,
    neutral,
    restored: observe(pose),
    target: [48, 54, 62, 66].map((i) => target[i]),
  };
}

export async function showReference(job, index, camera, canvases, valid) {
  const base = '/api/heads/' + job.id;
  const res = await fetch(base + '/expression/' + index);
  if (!res.ok)
    throw Error('Tässä kuvassa ei ole riittävästi luotettavia havaintoja. Kokeile etukuvaa.');
  const data = await res.json();
  const file = await new GLTFLoader().loadAsync(
    base + '/model?format=glb&texture=jpg&blendshapes=arkit',
  );
  const parts = [];
  file.scene.traverse((m) => {
    if (m.isMesh && m.morphTargetDictionary) parts.push(m);
  });
  let renderer;
  try {
    if (!valid()) return;
    const face = await makeStage(parts, file.parser.json.meshes[0].extras.anchorsCM, job.id);
    if (!valid()) return;
    for (const { geometry } of parts) geometry.morphAttributes = {};
    const lens = fittedLens(job, index, camera);
    lens.updateMatrixWorld(true);
    const result = estimate(face, data, lens);
    // Avoid a bright diffuse strip in the darker oral cavity.
    parts[3].material.color.setScalar(0.52);
    const scene = new T.Scene();
    scene.background = new T.Color(0xb9afaa);
    const lamp = new T.DirectionalLight(0xfffaf7, 1.9);
    lamp.position.set(-0.12, 0.32, 1);
    scene.add(file.scene, lamp, new T.HemisphereLight(0xfff8f2, 0xe1eaff, 1.35));
    renderer = new T.WebGLRenderer({ antialias: true });
    renderer.setSize(768, 768);
    for (const [i, output] of canvases.entries()) {
      face.apply(i ? result.pose : {});
      renderer.render(scene, lens);
      output.width = output.height = 768;
      output.getContext('2d').drawImage(renderer.domElement, 0, 0);
    }
    face.apply({});
    return result;
  } finally {
    const used = new Set();
    for (const m of parts) {
      for (const tex of Object.values(m.material))
        if (tex?.isTexture && !used.has(tex)) {
          used.add(tex);
          tex.dispose();
          tex.image?.close?.();
        }
      m.material.dispose();
      m.geometry.dispose();
    }
    renderer?.dispose();
  }
}
