import { speechPanel, speechPlayer } from './face/speech.js';
import { legacyPose, rigGlb, sampleClip } from './face/export.js';
import { expressiveSkin } from './face/skin.js';
import { makeGrab } from './face/grab.js';
import { makeStage } from './face/stage.js';
import * as T from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { url } from './heads.js';
import { cameraTip, panOrbit } from './navigation.js';
import { clips, constrained, poseAt, pull, region } from './motion.js';
import { performClip, defaultLife } from './face/performance.js';

// Append a weights animation to the original GLB. Keep all six primitives,
// material extensions, texture bytes and morph indices exactly as exported.
export function animatedGlb(source, frames, name) {
  const view = new DataView(source);
  const bytes = view.getUint32(12, true);
  const doc = JSON.parse(new TextDecoder().decode(new Uint8Array(source, 20, bytes)));
  const bin = new Uint8Array(source, 28 + bytes, view.getUint32(20 + bytes, true));
  const names = doc.meshes[0].extras.targetNames;
  const count = Math.ceil(frames.at(-1)[0] * 30) + 1;
  const t = Float32Array.from({ length: count }, (_, i) => i / 30);
  const values = new Float32Array(count * names.length);
  t.forEach((time, i) => {
    const pose = legacyPose(constrained(poseAt(frames, time)));
    names.forEach((key, j) => (values[i * names.length + j] = pose[key] || 0));
  });
  const add = (data, offset, extra = {}) => {
    const bufferView =
      doc.bufferViews.push({ buffer: 0, byteOffset: offset, byteLength: data.byteLength }) - 1;
    return (
      doc.accessors.push({
        bufferView,
        componentType: 5126,
        type: 'SCALAR',
        count: data.length,
        ...extra,
      }) - 1
    );
  };
  const input = add(t, bin.length, { min: [0], max: [t.at(-1)] });
  const output = add(values, bin.length + t.byteLength);
  doc.animations = [
    {
      name,
      samplers: [{ input, output, interpolation: 'LINEAR' }],
      channels: [{ sampler: 0, target: { node: 0, path: 'weights' } }],
    },
  ];
  const length = bin.length + t.byteLength + values.byteLength;
  doc.buffers[0].byteLength = length;
  const json = new TextEncoder().encode(JSON.stringify(doc));
  const padded = Math.ceil(json.length / 4) * 4;
  const head = new Uint32Array([0x46546c67, 2, 28 + padded + length, padded, 0x4e4f534a]);
  return new Blob(
    [
      head,
      json,
      ' '.repeat(padded - json.length),
      new Uint32Array([length, 0x004e4942]),
      bin,
      t,
      values,
    ],
    { type: 'model/gltf-binary' },
  );
}

// Blend only active channels. This also avoids drivers with too few morph texture layers.
function actor(mesh) {
  const g = mesh.geometry,
    dictionary = mesh.morphTargetDictionary;
  const base = g.attributes.position.clone();
  const attributes = ['position', 'normal']
    .filter((k) => g.morphAttributes[k])
    .map((k) => ({
      base: g.attributes[k].array.slice(),
      buffer: g.attributes[k],
      targets: g.morphAttributes[k],
    }));
  g.morphAttributes = {};
  mesh.morphTargetInfluences = undefined;
  mesh.morphTargetDictionary = undefined;
  mesh.frustumCulled = false;
  mesh.userData.rest = base;
  return (pose) => {
    for (const { base, buffer, targets } of attributes) {
      const arr = buffer.array;
      arr.set(base);
      for (const [key, w] of Object.entries(pose)) {
        if (!w) continue;
        const delta = targets[dictionary[key]]?.array;
        if (!delta) continue;
        for (let i = 0; i < arr.length; i++) arr[i] += delta[i] * w;
        // Interpolate the fitted jaw chord on a hinge arc about the left-right axis.
        // The glTF jaw target already encodes skin falloff and lower teeth motion.
        if (key === 'jawOpen') {
          const theta = 0.27;
          const along = 0.5 + Math.sin((w - 0.5) * theta) / (2 * Math.sin(0.5 * theta)) - w;
          const bend =
            (Math.cos(0.5 * theta) - Math.cos((w - 0.5) * theta)) / (2 * Math.sin(0.5 * theta));
          for (let i = 1; i < arr.length; i += 3) {
            arr[i] += along * delta[i] - bend * delta[i + 1];
            arr[i + 1] += along * delta[i + 1] + bend * delta[i];
          }
        }
      }
      buffer.needsUpdate = true;
    }
    g.boundingSphere = null;
    g.boundingBox = null;
  };
}

export async function animation(host, job) {
  const dialog = host.closest('dialog');
  const root = document.createElement('div');
  root.className = 'motion';
  host.replaceChildren(root);
  root.innerHTML = `
    <div class="moView">
      <div class="moStage"><span>Ladataan ilmemallia…</span></div>
      <div class="moBar">
        <output id="moRegion">Tartu kasvoihin</output>
        <button id="moHome" title="Palauta kamera">Edestä</button>
      </div>
      <span class="moDot" hidden></span>
      <div class="moTimeline">
        <button id="moPlay" aria-label="Toista" title="Toista">▶</button>
        <input type="range" min="0" max="1" step=".001" value="0" aria-label="Aikajana" id="moTime">
        <output id="moClock">0,00 s</output>
      </div>
    </div>
    <div class="moControls">
      <div class="moEngine"><strong id="moEngine">Sovitetaan kasvoluita…</strong>
        <span id="moInfo"></span>
        <div class="moSplit"><button id="moCompare" aria-pressed="false" disabled>Vertaa aiempaan</button><button id="moDNA" disabled>Lataa DNA</button></div>
      </div>
      ${speechPanel}
      <h3>Valmiit animaatiot</h3>
      <div class="moClips">${clips.map(([name], i) => '<button data-clip="' + i + '">' + name + '</button>').join('')}</div>
      <div class="moLife">
        <label for="moLife">Elävyys <output id="moAmount" for="moLife"></output></label>
        <input id="moLife" type="range" min="0" max="100" step="5" value="${defaultLife}" aria-describedby="moHelp">
        <div><button id="moBack" aria-label="Edellinen otto">‹</button>
          <output id="moTake" aria-live="polite"></output><button id="moNext">Uusi otto</button></div>
        <small id="moHelp">0 % palauttaa alkuperäisen liikkeen. Valittu otto siirtyy vientiin.</small>
      </div>
      <div class="moLine"></div>
      <h3>Muotoile ilmettä</h3>
      <p>Vedä luomea, kulmaa, silmää, poskea, nenänpieltä, huulta tai leukaa. Kierrä päätä taustasta.</p>
      <p>${cameraTip}</p>
      <div class="moSplit"><label><input id="moMirror" type="checkbox"> Molemmat puolet</label>
      <label><input id="moOrbit" type="checkbox"> Kierrä</label></div>
      <div class="moSplit"><label><input id="moCreases" type="checkbox" checked> Ihopoimut</label>
      <label><input id="moSeal" type="checkbox"> Huulisulku</label></div>
      <div class="moSplit"><button id="moUndo" disabled>Kumoa veto</button><button id="moReset">Nollaa ilme</button></div>
      <div class="moLine"></div>
      <h3>Oma liike <span id="moCount"></span></h3>
      <div class="moSplit"><button id="moKey">+ Lisää asento</button><button id="moRemove" disabled>Poista viimeinen</button></div>
      <p id="moMessage">Tallenna asennot selaimeen 0,6 s välein.</p>
      <div class="moSplit"><button id="moOwn" disabled>Toista oma</button><button id="moRigFile" disabled>Vie liike</button></div>
      <details class="moFormats"><summary>Muut vientimuodot</summary>
        <div class="moSplit"><button id="moFile">GLB · 51 ilmettä</button><button id="moJSON">Käyrät · JSON</button></div>
        <p>Vie liike tallentaa luut ja korjausmuodot. Perinteinen 51 ilmeen GLB käyttää aiempaa rigiä.</p>
      </details>
    </div>`;
  const el = (id) => root.querySelector('#mo' + id);
  const stage = root.querySelector('.moStage'),
    dot = root.querySelector('.moDot');
  const controller = new AbortController();
  dialog.addEventListener('close', () => controller.abort(), { once: true });
  const response = await fetch(url(job, 'glb', 'jpg', true), { signal: controller.signal });
  if (!response.ok) throw Error('Vienti ei onnistunut (' + response.status + ').');
  const raw = await response.arrayBuffer();
  const file = await new GLTFLoader().parseAsync(raw, '');
  const landmarks = file.parser.json.meshes[0].extras.anchorsCM;
  const parts = [];
  file.scene.traverse((m) => {
    if (m.isMesh && m.morphTargetDictionary) parts.push(m);
  });
  function dispose() {
    const used = new Set();
    for (const m of parts) {
      for (const k of Object.values(m.material))
        if (k?.isTexture && !used.has(k)) {
          used.add(k);
          k.dispose();
          k.image?.close?.();
        }
      m.material.dispose();
      m.geometry.dispose();
    }
  }
  if (!dialog.open || !root.isConnected) {
    dispose();
    return;
  }
  if (!landmarks?.length || !parts.length) {
    dispose();
    throw Error('Mallin kasvo-ohjaimet puuttuvat.');
  }
  let face,
    previous = false;
  try {
    stage.firstChild.textContent = 'Sovitetaan kasvoluita ja ilmeitä…';
    await new Promise((resolve) => requestAnimationFrame(resolve));
    face = await makeStage(parts, landmarks, job.id);
    root.dataset.engine = 'OpenRigLogic';
    root.dataset.fitMs = String(face.elapsed);
    el('Engine').textContent = 'OpenRigLogic · Studio DNA';
    el('Info').textContent =
      face.names.length +
      ' luuta · ' +
      face.rig.raw.length +
      ' ohjainta · ' +
      (face.rig.labels.length - face.rig.raw.length) +
      ' ilmeparia';
    el('Compare').disabled = false;
    el('DNA').disabled = false;
    el('RigFile').disabled = false;
    el('DNA').title = 'Hahmon paikallinen Studio-rigi. Ei MetaHuman Creatorin Full Rig.';
    el('DNA').onclick = () => {
      const a = document.createElement('a');
      a.href = URL.createObjectURL(
        new Blob([face.rig.bytes()], { type: 'application/octet-stream' }),
      );
      a.download = 'Studio-' + job.id + '.dna';
      a.click();
      setTimeout(() => URL.revokeObjectURL(a.href), 15000);
    };
  } catch (e) {
    console.warn('OpenRigLogic', e);
    root.dataset.engine = 'legacy';
    el('Engine').textContent = 'Perusilmeet · 51';
    el('Info').textContent = 'DNA-sovitus ei onnistunut. ' + e.message;
  }
  if (!dialog.open || !root.isConnected) {
    dispose();
    return;
  }
  const shade = face ? expressiveSkin(parts[0], landmarks) : null;
  el('Creases').disabled = el('Seal').disabled = !face;
  const blend = parts.map(actor);
  for (const mesh of parts) {
    const mat = mesh.material;
    if (mat.name === 'Teeth') {
      // Occlusion increases with distance behind the lips.
      mat.onBeforeCompile = (shader) => {
        shader.vertexShader =
          'varying vec3 mouthPosition;\n' +
          shader.vertexShader.replace(
            '#include <begin_vertex>',
            '#include <begin_vertex>\nmouthPosition=position;',
          );
        shader.fragmentShader =
          'varying vec3 mouthPosition;\n' +
          shader.fragmentShader.replace(
            '#include <opaque_fragment>',
            'outgoingLight*=.046+.53*smoothstep(.058,.096,mouthPosition.z);\n#include <opaque_fragment>',
          );
      };
    } else if (mat.name.startsWith('Eye_')) {
      mat.roughness = 0.45;
      mat.onBeforeCompile = (shader) => {
        shader.fragmentShader = shader.fragmentShader.replace(
          '#include <opaque_fragment>',
          'outgoingLight*=.85-.44*smoothstep(-.05,.42,normal.y);\n' +
            'outgoingLight+=vec3(.62)*pow(max(0.,dot(normal,normalize(vec3(-.15,.095,1.)))),420.);\n#include <opaque_fragment>',
        );
      };
    }
  }
  const scene = new T.Scene(),
    camera = new T.PerspectiveCamera(26, 1, 0.005, 4);
  const renderer = new T.WebGLRenderer({ alpha: true, antialias: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 1.7));
  const canvas = renderer.domElement;
  canvas.setAttribute('aria-label', '3D-kasvot. Vedä kasvonpiirteitä muokataksesi ilmettä.');
  stage.replaceChildren(canvas);
  const controls = new OrbitControls(camera, canvas);
  controls.minDistance = 0.21;
  controls.maxDistance = 1.28;
  panOrbit(controls);
  controls.minPolarAngle = 0.48;
  controls.maxPolarAngle = 2.58;
  const home = () => {
    controls.target.set(0, 0.044, 0.055);
    camera.position.set(0, 0.044, 0.626);
    controls.update();
  };
  home();
  el('Home').onclick = home;
  const key = new T.DirectionalLight(0xfff5ec, 1.85),
    fill = new T.DirectionalLight(0xe4eeff, 0.65);
  key.position.set(-0.6, 0.88, 1.16);
  fill.position.set(0.9, 0.22, 0.56);
  scene.add(file.scene, new T.HemisphereLight(0xfff8f2, 0xe1eaff, 1.25), key, fill);
  const render = () => renderer.render(scene, camera);
  const resize = new ResizeObserver(() => {
    if (!stage.clientWidth || !stage.clientHeight) return;
    camera.aspect = stage.clientWidth / stage.clientHeight;
    camera.updateProjectionMatrix();
    renderer.setSize(stage.clientWidth, stage.clientHeight);
    render();
  });
  resize.observe(stage);
  controls.addEventListener('change', render);
  let pose = {},
    drag = null,
    timer = 0,
    selected = 0,
    time = 0,
    undo = [],
    saved = [];
  const storage = 'mh.motion.v1.' + job.id;
  try {
    const items = JSON.parse(localStorage.getItem(storage));
    const valid = new Set(file.parser.json.meshes[0].extras.targetNames);
    if (
      Array.isArray(items) &&
      items.length <= 60 &&
      items.every(
        (item) =>
          item &&
          Object.entries(item).every(
            ([k, v]) => valid.has(k) && Number.isFinite(v) && v >= 0 && v <= 1,
          ),
      )
    )
      saved = items;
  } catch {}
  const own = () => ['Oma liike', saved.map((p, i) => [i * 0.6, p])];
  // Keep the baked curves shared by the timeline and all three exporters.
  let current,
    take = 1;
  const clip = () => current;
  const AUDIO = -2;
  const voice = speechPlayer(el, job, controller.signal, {
    select: () => select(AUDIO),
    stop,
    seek: (t) => {
      select(AUDIO, false);
      display(t);
    },
    save,
  });
  function prepare() {
    const life = Number(el('Life').value);
    const input = selected === AUDIO ? voice.clip() : selected === -1 ? own() : clips[selected];
    current = performClip(input, life, take, selected === -1);
    el('Amount').textContent = life + ' %';
    el('Take').textContent = life ? 'Otto ' + take : 'Alkuperäinen';
    el('Back').disabled = !life || take === 1;
    el('Next').disabled = !life;
  }
  const total = () => clip()[1].at(-1)?.[0] || 0;
  function paint(next) {
    pose = constrained(next);
    if (face && !previous) {
      face.apply(pose);
      shade(el('Creases').checked ? face.rig.output.maps : null, pose);
    } else {
      shade?.(null);
      for (const update of blend) update(legacyPose(pose));
    }
    el('Seal').checked = (pose.mouthClose || 0) > 0.5;
    render();
    root.dataset.pose = JSON.stringify(pose);
  }
  el('Creases').onchange = () => paint(pose);
  el('Seal').onchange = () => {
    stop();
    remember();
    paint({ ...pose, mouthClose: el('Seal').checked ? 1 : 0 });
  };
  el('Compare').onclick = () => {
    previous = !previous;
    el('Creases').disabled = el('Seal').disabled = previous;
    el('Compare').setAttribute('aria-pressed', String(previous));
    el('Compare').textContent = previous ? 'Palaa uuteen' : 'Vertaa aiempaan';
    el('Engine').textContent = previous ? 'Aiempi liike' : 'OpenRigLogic · Studio DNA';
    root.dataset.engine = previous ? 'legacy' : 'OpenRigLogic';
    paint(pose);
  };
  function stop() {
    voice.halt();
    cancelAnimationFrame(timer);
    timer = 0;
    el('Play').textContent = '▶';
    el('Play').setAttribute('aria-label', 'Toista');
    el('Play').title = 'Toista';
  }
  function display(t) {
    time = t;
    el('Time').max = total();
    el('Time').value = t;
    el('Clock').textContent = t.toFixed(2).replace('.', ',') + ' s';
    if (selected === AUDIO) voice.progress(t);
    paint(poseAt(clip()[1], time));
  }
  function play() {
    if (timer) {
      stop();
      return;
    }
    if (time >= total()) time = 0;
    const start = performance.now() - 1000 * time;
    const audioClock = selected === AUDIO ? voice.start(time) : null;
    el('Play').textContent = 'Ⅱ';
    el('Play').setAttribute('aria-label', 'Tauko');
    el('Play').title = 'Tauko';
    function frame(now) {
      if (!root.isConnected || !dialog.open) return;
      display(Math.max(0, Math.min(audioClock ? audioClock() : (now - start) / 1000, total())));
      if (time < total()) timer = requestAnimationFrame(frame);
      else stop();
    }
    timer = requestAnimationFrame(frame);
  }
  function select(index, autoplay = true) {
    stop();
    selected = index;
    prepare();
    root
      .querySelectorAll('[data-clip]')
      .forEach((b, i) => b.setAttribute('aria-pressed', String(i === index)));
    el('Own').setAttribute('aria-pressed', String(index === -1));
    el('Listen').setAttribute('aria-pressed', String(index === AUDIO));
    el('File').title = 'Vie animaatio · ' + clip()[0];
    el('RigFile').title = 'Vie liike · ' + clip()[0];
    display(0);
    if (autoplay) play();
  }
  root.querySelectorAll('[data-clip]').forEach((b, i) => (b.onclick = () => select(i)));
  el('Life').oninput = () => {
    prepare();
    display(time);
  };
  function changeTake(delta) {
    take = Math.max(1, take + delta);
    select(selected);
  }
  el('Back').onclick = () => changeTake(-1);
  el('Next').onclick = () => changeTake(1);
  el('Play').onclick = play;
  el('Time').oninput = (e) => {
    stop();
    display(Number(e.target.value));
  };
  function remember() {
    if (undo.length >= 32) undo.shift();
    undo.push({ ...pose });
    el('Undo').disabled = false;
  }
  el('Reset').onclick = () => {
    stop();
    remember();
    paint({});
    el('Region').textContent = 'Tartu kasvoihin';
  };
  el('Undo').onclick = () => {
    stop();
    paint(undo.pop());
    el('Undo').disabled = !undo.length;
  };
  function keys(write) {
    el('Key').disabled = saved.length >= 60;
    el('Remove').disabled = !saved.length;
    el('Own').disabled = saved.length < 2;
    el('Count').textContent = saved.length + ' / 60';
    if (saved.length)
      el('Message').textContent =
        saved.length < 2
          ? 'Lisää vielä toinen asento.'
          : 'Oma liike · ' +
            ((saved.length - 1) * 0.6).toFixed(1).replace('.', ',') +
            ' s · Tallennettu selaimeen';
    else el('Message').textContent = 'Tallenna asennot selaimeen 0,6 s välein.';
    if (write)
      try {
        localStorage.setItem(storage, JSON.stringify(saved));
      } catch {
        el('Message').textContent = 'Selaintallennus estetty. Vie liike ennen sulkemista.';
      }
  }
  el('Key').onclick = () => {
    stop();
    saved.push({ ...pose });
    keys(true);
    if (saved.length > 1) {
      select(-1, false);
      display(total());
    }
  };
  el('Remove').onclick = () => {
    stop();
    saved.pop();
    keys(true);
    if (selected === -1) select(saved.length < 2 ? 0 : -1, false);
  };
  el('Own').onclick = () => select(-1);
  function save(blob, label, ext) {
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = 'Studio-' + label.replaceAll(' ', '-') + '.' + ext;
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 30000);
  }
  el('RigFile').onclick = () => {
    stop();
    const [label, frames] = clip();
    try {
      save(rigGlb(raw, face, frames, label), label, 'glb');
    } finally {
      paint(pose);
    }
  };
  el('JSON').onclick = () => {
    const [label, frames] = clip();
    const samples = sampleClip(frames);
    save(
      new Blob(
        [
          JSON.stringify({
            format: 'studio.motion.v1',
            fps: 30,
            job: job.id,
            name: label,
            ...(selected === AUDIO ? { audio: voice.metadata() } : {}),
            life: Number(el('Life').value),
            take,
            frames: samples,
            timestamps: samples.map((_, index) => index / 30),
          }),
        ],
        { type: 'application/json' },
      ),
      label,
      'json',
    );
  };
  el('File').onclick = () => {
    const [name, frames] = clip();
    const a = document.createElement('a');
    a.href = URL.createObjectURL(animatedGlb(raw, frames, name));
    a.download = 'MetaHuman-' + name.replace(' ', '-') + '.glb';
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 15000);
  };
  const ray = new T.Raycaster();
  function hit(e) {
    if (el('Orbit').checked) return;
    const rect = canvas.getBoundingClientRect();
    ray.setFromCamera(
      new T.Vector2(
        (2 * (e.clientX - rect.left)) / rect.width - 1,
        1 - (2 * (e.clientY - rect.top)) / rect.height,
      ),
      camera,
    );
    const found = ray.intersectObjects(parts, false)[0];
    if (!found) return;
    const { face, object, barycoord } = found;
    const q = new T.Vector3();
    [face.a, face.b, face.c].forEach((idx, i) =>
      q.addScaledVector(
        new T.Vector3().fromBufferAttribute(object.userData.rest, idx),
        barycoord?.getComponent(i) ?? 1 / 3,
      ),
    );
    const zone = region(q.multiplyScalar(100).toArray(), landmarks, object.material.name);
    if (zone)
      return {
        zone,
        point: found.point,
        ids: [face.a, face.b, face.c],
        bary: barycoord?.toArray() || [1 / 3, 1 / 3, 1 / 3],
      };
  }
  function label(h) {
    canvas.style.cursor = h ? 'grab' : 'move';
    el('Region').textContent =
      h?.zone.label || (el('Orbit').checked ? 'Kierrä päätä' : 'Tartu kasvoihin');
  }
  function mark(e) {
    const r = stage.getBoundingClientRect();
    dot.hidden = false;
    dot.style.left = e.clientX - r.left + 'px';
    dot.style.top = e.clientY - r.top + 'px';
  }
  canvas.addEventListener(
    'pointerdown',
    (e) => {
      if (drag || e.button !== 0 || !e.isPrimary) return;
      const h = hit(e);
      if (!h) return;
      e.stopImmediatePropagation();
      e.preventDefault();
      stop();
      remember();
      label(h);
      controls.enabled = false;
      canvas.setPointerCapture(e.pointerId);
      const scale =
        (200 * Math.tan((camera.fov * Math.PI) / 360) * camera.position.distanceTo(h.point)) /
        canvas.clientHeight;
      drag = { ...h, id: e.pointerId, x: e.clientX, y: e.clientY, scale, initial: pose };
      if (face && !previous)
        drag.solve = makeGrab(
          face.rig,
          h,
          camera,
          canvas.getBoundingClientRect(),
          pose,
          el('Mirror').checked,
        );
      mark(e);
      canvas.style.cursor = 'grabbing';
    },
    true,
  );
  canvas.addEventListener(
    'pointermove',
    (e) => {
      if (!drag) {
        if (!e.buttons) label(hit(e));
        return;
      }
      if (e.pointerId !== drag.id) return;
      e.stopImmediatePropagation();
      const move = new T.Vector3(e.clientX - drag.x, drag.y - e.clientY, 0)
        .applyQuaternion(camera.quaternion)
        .multiplyScalar(drag.scale);
      paint(
        drag.solve
          ? drag.solve(move, e.clientX - drag.x, drag.y - e.clientY, drag.scale)
          : pull(drag.initial, drag.zone, move.x, move.y, el('Mirror').checked),
      );
      mark(e);
    },
    true,
  );
  function release(e) {
    if (!drag || drag.id !== e.pointerId) return;
    e.stopImmediatePropagation();
    if (e.type === 'pointercancel') paint(drag.initial);
    drag = null;
    dot.hidden = true;
    controls.enabled = true;
    if (canvas.hasPointerCapture(e.pointerId)) canvas.releasePointerCapture(e.pointerId);
    canvas.style.cursor = 'grab';
  }
  for (const name of ['pointerup', 'pointercancel', 'lostpointercapture'])
    canvas.addEventListener(name, release, true);
  canvas.onpointerleave = () => {
    if (!drag) label(null);
  };
  keys(false);
  select(0, false);
  root.dataset.ready = 'true';
  dialog.addEventListener(
    'close',
    () => {
      stop();
      resize.disconnect();
      controls.dispose();
      dispose();
      renderer.dispose();
      renderer.forceContextLoss();
      root.remove();
    },
    { once: true },
  );
}
