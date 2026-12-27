import { skylight } from './skylight.js';
import * as T from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';

import { makeHair } from './hair.js';
import { eyes, tearFilm } from './eyes.js';
import { panGestures } from './navigation.js';
const host = document.querySelector('#render');
const canvas = document.querySelector('#axes');
const ctx = canvas.getContext('2d');
const renderer = new T.WebGLRenderer({ antialias: true, alpha: true });
renderer.setPixelRatio(Math.min(2, devicePixelRatio));
renderer.autoClear = false;
host.append(renderer.domElement);
let hairstyle = null,
  hairSource = '',
  hairRequest = 0,
  motion = true,
  frameId = 0,
  lastTime = 0;
const velocity = new T.Vector2();
function stopSway() {
  cancelAnimationFrame(frameId);
  frameId = 0;
  velocity.set(0, 0);
  hairstyle?.spring.set(0, 0);
  host.dataset.sway = '0';
}
function step(time) {
  const offset = hairstyle.spring;
  let dt = Math.min(0.8, Math.max(0, (time - lastTime) * 0.001));
  lastTime = time;
  // Damped oscillator. Substeps keep it stable even on a slow software renderer.
  while (dt > 0) {
    const h = Math.min(0.005, dt);
    velocity.addScaledVector(offset, -390 * h).multiplyScalar(Math.exp(-19 * h));
    offset.addScaledVector(velocity, h);
    dt -= h;
  }
  if (offset.length() + velocity.length() * 0.04 < 0.00045) stopSway();
  else {
    host.dataset.sway = offset.length().toFixed(5);
    frameId = requestAnimationFrame(step);
  }
  draw();
}
function moveHead(dx, dy) {
  if (!hairstyle || !motion || wire || (!dx && !dy)) return;
  hairstyle.spring.add(new T.Vector2(dx, dy).multiplyScalar(0.0027)).clampLength(0, 0.084);
  velocity.multiplyScalar(0.72);
  host.dataset.sway = hairstyle.spring.length().toFixed(5);
  if (!frameId) {
    lastTime = performance.now();
    frameId = requestAnimationFrame(step);
  }
}
export async function setHair(url, animate = true) {
  motion = animate;
  if (!motion && frameId) {
    stopSway();
    draw();
  }
  if (hairSource === url) return;
  stopSway();
  hairstyle?.dispose();
  hairstyle = null;
  hairSource = url;
  host.dataset.hair = 'off';
  draw();
  if (!url) return;
  const request = ++hairRequest;
  let fresh;
  try {
    fresh = await makeHair(url, keyLight);
  } catch (error) {
    if (request === hairRequest) hairSource = '';
    throw error;
  }
  if (hairSource !== url || request !== hairRequest) return fresh.dispose();
  hairstyle = fresh;
  host.dataset.hair = 'on';
  draw();
}
const cam = new T.OrthographicCamera(-1, 1, 1, -1, 0.01, 8);
cam.position.z = 2;
const scene = new T.Scene();
const loader = new GLTFLoader();
const keyLight = { value: new T.Vector3(-0.72, 0.87, 0.63) };
const neutral = { value: false };
const softbox = { value: false };
export function light(mode) {
  softbox.value = mode === 'front';
  neutral.value = mode !== 'studio';
  keyLight.value.fromArray(
    { front: [-0.12, 0.32, 1], oblique: [-0.86, 0.5, 0.75], side: [-1, 0.28, 0.1] }[mode] || [
      -0.72, 0.87, 0.63,
    ],
  );
  draw();
}
function material(map, normalMap, roughnessMap) {
  return new T.ShaderMaterial({
    uniforms: {
      skinMap: { value: map },
      normals: { value: normalMap },
      surface: { value: roughnessMap },
      hasDetail: { value: !!(normalMap && roughnessMap) },
      isSkin: { value: !!map },
      styled: { value: false },
      neckPhoto: { value: false },
      keyLight,
      neutral,
      softbox,
    },
    vertexColors: true,
    vertexShader: `
    varying vec3 n;
    varying vec2 coord;
    varying float ao;
    varying float covered;
    varying float wet;
    varying vec3 localPos;
    varying vec3 viewPoint;
    void main(){
      coord=uv;
      viewPoint=(modelViewMatrix*vec4(position,1.)).xyz;
      localPos=position*100.;
      n=normalMatrix*normal;
      ao=color.r;
      covered=color.g;
      wet=color.b;
      gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);
    }`,
    fragmentShader: `
    uniform sampler2D skinMap;
    uniform sampler2D surface;
    uniform sampler2D normals;
    uniform bool hasDetail;
    uniform bool isSkin;
    uniform bool styled;
    uniform bool neutral;
    uniform bool softbox;
    uniform bool neckPhoto;
    uniform vec3 keyLight;
    varying vec3 n;
    varying vec2 coord;
    varying float ao;
    varying float covered;
    varying float wet;
    varying vec3 localPos;
    varying vec3 viewPoint;
    void main(){
      vec3 N=normalize(n);
      vec3 key=normalize(keyLight);
      vec3 fill=normalize(vec3(.8,.12,.65));
      float a=max(0.,dot(N,key)*.86+.14);
      float rim=pow(max(0.,dot(N,normalize(vec3(.76,.55,-.58)))),2.1);
      vec3 base=vec3(.047,.06,.085)+vec3(.75,.72,.69)*a+vec3(.12,.145,.18)*max(0.,dot(N,fill));
      base+=vec3(.43,.58,.72)*rim+vec3(.28,.29,.32)*pow(max(0.,dot(N,normalize(vec3(-1.,.4,-.48)))),2.);
      float spec=pow(max(0.,dot(N,normalize(key+vec3(0.,0.,1.)))),25.);
      base+=vec3(.095)*spec;
      base*=pow(clamp(ao,.01,1.),1.12);
      if(neutral || isSkin){
        vec3 pigment=isSkin?texture2D(skinMap,coord).rgb:vec3(.66,.68,.71);
        float diffuse=.33+.62*max(0.,dot(N,key)*.82+.18)+.115*max(0.,dot(N,fill))+.06*N.y;
        base=(diffuse*pigment + vec3(.022*spec+.045*rim))*pow(clamp(ao,.01,1.),.88);
      }
      if(hasDetail){
        vec2 materialValues=texture2D(surface,coord).rg;
        vec2 bump=texture2D(normals,coord).xy*2.-1.;
        vec2 d1=dFdx(coord),d2=dFdy(coord);
        vec3 p1=cross(dFdy(viewPoint),N);
        vec3 p2=cross(N,dFdx(viewPoint));
        vec3 T=p1*d1.x+p2*d2.x,B=p1*d1.y+p2*d2.y;
        vec3 micro=normalize(N+.85*(bump.x*T+bump.y*B)*inversesqrt(max(1.e-20,max(dot(T,T),dot(B,B)))));
        float scatter=materialValues.r;
        float rough=clamp(materialValues.g,.22,.85);
        float wrap=dot(micro,key);
        float keyAmount=max(0.,(wrap+.24)/1.24);
        float edgeLight=pow(1.-clamp(dot(N,vec3(0.,0.,1.)),0.,1.),3.);
        vec3 skin=texture2D(skinMap,coord).rgb;
        vec3 light=vec3(.31,.31,.33)+keyAmount*vec3(.69,.66,.63)+max(dot(micro,fill),0.)*vec3(.105,.12,.15);
        light+=scatter*vec3(.23,.079,.031)*max(0.,1.-abs(wrap*1.35));
        vec3 H=normalize(vec3(0.,0.,1.)+key);
        float lobe=pow(max(0.,dot(H,micro)),mix(137.,9.,rough));
        float highlight=lobe*.054*(1.-rough)+.018*spec;
        base=(skin*light+vec3(highlight+.048*rim+.019*edgeLight))*pow(clamp(ao,.01,1.),.78);
      }
      if (softbox && isSkin) {
        // Large neutral light for a photograph whose broad shading is still partially present.
        // Leave the other studio light rigs available for inspecting relief.
        vec3 pigment=texture2D(skinMap,coord).rgb;
        float diffuse=.805+.216*max(0.,dot(N,key))+.022*max(0.,dot(N,fill));
        vec3 soft=pigment*diffuse*pow(clamp(ao,.01,1.),.3);
        // Upper hemisphere fill. Down-facing and occluded facets receive less skylight.
        float downward=smoothstep(.04,.97,-N.y);
        float shadow=smoothstep(.42,.93,covered);
        float sky=1.023-.091*downward-.06*max(0.,1.-ao)-.26*shadow;
        base=mix(soft,base,.18)*sky;
        if (neckPhoto) {
          // The projected neck already carries the broad shadow of the chin.
          // Keep the jaw and the unobserved rear neck in the full studio light.
          float band=smoothstep(4.9,7.8,-localPos.y)*(1.-smoothstep(13.7,16.9,-localPos.y));
          band*=smoothstep(-5.2,-.9,localPos.z)*(1.-smoothstep(5.8,9.,abs(localPos.x)));
          base=mix(base,pigment,.72*band);
        }
      }
      if (isSkin && wet > 0.) {
        vec3 lining=texture2D(skinMap,coord).rgb;
        float film=smoothstep(.03,.81,wet);
        vec3 eyeLight=normalize(key+vec3(0.,-.13,1.));
        float highlight=pow(max(0.,dot(N,eyeLight)),34.);
        base=mix(base,lining*vec3(.81,.8,.86),.62*film);
        base+=film*(.09*highlight+.012)*vec3(1.,.85,.88);
      }
      if(styled){
        vec3 p=localPos;
        float x=abs(p.x);
        float edge=14.04-.059*x*x-1.10*smoothstep(4.,6.,x) +.12*sin(p.x*3.1)+.09*sin(p.x*7.7);
        float line=p.y-edge+max(0.,3.7-p.z)*.32;
        float neck=(1.-smoothstep(-7.3,-4.,p.z))*(1.-smoothstep(6.6,8.,x)) * smoothstep(-1.,4.,p.y);
        float scalp=max(smoothstep(-.38,.88,line),neck);
        float shadow=1.-.37*smoothstep(-1.64,.04,line);
        shadow*=1.-.30*smoothstep(4.,7.8,x)*smoothstep(5.,10.,p.y);
        shadow*=1.-.3*smoothstep(3.,7.,x)*(1.-smoothstep(-4.,2.,p.z));
        base=mix(base*shadow,vec3(.039,.025,.018),scalp);
      }
      gl_FragColor=vec4(base,1.);
      #include <colorspace_fragment>
    }`,
  });
}
const wireMaterial = new T.LineBasicMaterial({ color: 0x142229, transparent: true, opacity: 0.77 });
const cache = new Map();
let eyePreview = false;
export function toggleEyes(enabled) {
  eyePreview = enabled;
  draw();
}
function embedded(name) {
  const bytes = atob(document.getElementById(name).textContent.trim());
  return Uint8Array.from(bytes, (c) => c.charCodeAt(0)).buffer;
}
let visible = [],
  version = 0,
  wire = false,
  yaw = -23,
  pitch = 1,
  panX = 0,
  panY = 0,
  zoom = 1;
panGestures(host, (dx, dy) => {
  panX += dx / host.clientHeight / zoom;
  panY += dy / host.clientHeight / zoom;
  draw();
});
function gizmo(rot) {
  ctx.clearRect(0, 0, 160, 160);
  const items = ['X', 'Y', 'Z']
    .map((label, i) => {
      const v = new T.Vector3().setComponent(i, 1).applyEuler(rot);
      return {
        label,
        x: 80 + v.x * 51,
        y: 80 - v.y * 51,
        z: v.z,
        color: ['#ed818a', '#74dbaa', '#83b6fc'][i],
      };
    })
    .sort((a, b) => a.z - b.z);
  for (const p of items) {
    ctx.strokeStyle = p.color;
    ctx.fillStyle = p.color;
    ctx.lineWidth = 3;
    ctx.beginPath();
    ctx.moveTo(80, 80);
    ctx.lineTo(p.x, p.y);
    ctx.stroke();
    ctx.beginPath();
    ctx.arc(p.x, p.y, 14, 0, Math.PI * 2);
    ctx.fill();
    ctx.font = 'bold 17px Inter';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillStyle = '#141822';
    ctx.fillText(p.label, p.x, p.y + 1);
  }
}
function draw() {
  const w = host.clientWidth,
    h = host.clientHeight;
  if (!w || !h) return;
  // Supersample thin strands only at rest. Limit the backing buffer on large displays.
  const scale = hairstyle ? (frameId ? 1 : Math.max(1.7, devicePixelRatio)) : devicePixelRatio;
  const ratio = Math.max(1, Math.min(2, scale, Math.sqrt(3000000 / (w * h))));
  if (renderer.getPixelRatio() !== ratio) renderer.setPixelRatio(ratio);
  const rot = new T.Euler((pitch * Math.PI) / 180, (yaw * Math.PI) / 180, 0, 'XYZ');
  gizmo(rot);
  renderer.setScissorTest(false);
  renderer.clear();
  renderer.setScissorTest(true);
  const width = w / (visible.length || 1);
  visible.forEach((g, i) => {
    if (!g) return;
    g.rotation.copy(rot);
    g.children[1].visible = wire;
    if (g.children[2]) g.children[2].visible = eyePreview && !wire;
    const mat = g.children[0].material;
    mat.polygonOffset = wire;
    mat.polygonOffsetUnits = 1;
    mat.polygonOffsetFactor = 1;
    const reference = host.querySelector('img');
    // Match the head in a typical portrait. The common camera is unchanged for two 3D views.
    const inset = visible.length === 2 ? 165 : hairstyle && w < 820 ? 119 : 94;
    const frame = reference
      ? ((hairstyle ? 0.262 : 0.254) * h) / Math.min(width, reference.clientHeight) / zoom
      : Math.max(
          (hairstyle ? 0.45 : 0.415) / (1 - Math.min(0.46, inset / h)),
          (0.345 * h) / width,
        ) / zoom;
    const focus = reference ? 0.077 : visible.length === 2 ? 0.009 : -0.013 * frame;
    cam.top = frame * 0.5 + focus;
    cam.bottom = -frame * 0.5 + focus;
    cam.right = (frame * width) / h / 2;
    cam.left = -cam.right;
    cam.left -= panX * frame * zoom;
    cam.right -= panX * frame * zoom;
    cam.top += panY * frame * zoom;
    cam.bottom += panY * frame * zoom;
    cam.updateProjectionMatrix();
    renderer.setViewport(i * width, 0, width, h);
    renderer.setScissor(i * width, 0, width, h);
    scene.add(g);
    const styled = hairstyle && !wire && mat.uniforms.isSkin.value && i === visible.length - 1;
    mat.uniforms.styled.value = !!styled;
    if (styled) g.add(hairstyle.mesh);
    renderer.render(scene, cam);
    if (styled) g.remove(hairstyle.mesh);
    scene.remove(g);
  });
  document
    .querySelectorAll('[data-angle]')
    .forEach((b) => b.classList.toggle('active', yaw === Number(b.dataset.angle) && !pitch));
}
function resize() {
  renderer.setSize(host.clientWidth, host.clientHeight, false);
  draw();
}
new ResizeObserver(resize).observe(host);
async function load(path) {
  if (!path) return null;
  if (!cache.has(path)) {
    const capture = host.dataset.capture === 'true';
    const iris = JSON.parse(host.dataset.iris || '{}');
    const [file, edges] =
      path === 'embedded'
        ? [await loader.parseAsync(embedded('modelData'), ''), embedded('edgeData')]
        : await Promise.all([
            loader.loadAsync(path + 'preview.glb'),
            fetch(path + 'edges.bin').then((r) => r.arrayBuffer()),
          ]);
    const mesh = file.scene.getObjectByProperty('isMesh', true);
    const geo = mesh.geometry;
    const map = mesh.material.map;
    if (map) {
      map.colorSpace = T.SRGBColorSpace;
      map.anisotropy = Math.min(8, renderer.capabilities.getMaxAnisotropy());
      const ao = geo.getAttribute('_occlusion');
      if (!geo.attributes.uv || !ao) throw Error('UV-koordinaatit tai varjostus puuttuvat.');
      const colors = new Float32Array(ao.count * 3);
      const coverage = skylight(geo);
      for (let i = 0; i < ao.count; i++) {
        colors[3 * i] = ao.getX(i);
        colors[3 * i + 1] = coverage[i];
      }
      if (capture && iris?.fit) tearFilm(geo, colors);
      geo.setAttribute('color', new T.BufferAttribute(colors, 3));
    }
    mesh.material.dispose();
    const mat = material(map, mesh.material.normalMap, mesh.material.roughnessMap);
    if (!geo.attributes.normal) geo.computeVertexNormals();
    const lines = new T.BufferGeometry();
    lines.setAttribute('position', geo.attributes.position);
    lines.setIndex(new T.BufferAttribute(new Uint16Array(edges), 1));
    const group = new T.Group();
    group.add(new T.Mesh(geo, mat), new T.LineSegments(lines, wireMaterial));
    if (map) group.add(eyes(geo, keyLight, mat.uniforms.hasDetail.value, capture, iris));
    cache.set(path, group);
  }
  return cache.get(path);
}
export async function show(paths, image) {
  const key = ++version;
  host.dataset.ready = 'false';
  const meshes = await Promise.all(paths.map(load));
  if (key !== version) return;
  visible = meshes;
  host.querySelector('img')?.remove();
  if (image) {
    const pic = new Image();
    pic.src = image;
    pic.alt = 'Vertailukuva';
    host.append(pic);
  }
  for (const [path, g] of cache)
    if (cache.size > 4 && !paths.includes(path)) {
      g.children.forEach((o) => o.geometry?.dispose());
      g.children[2]?.children.forEach((o) => {
        o.geometry.dispose();
        o.material.dispose();
      });
      const m = g.children[0].material;
      for (const k of ['skinMap', 'normals', 'surface']) {
        const t = m.uniforms[k].value;
        t?.dispose();
        t?.image?.close?.();
      }
      m.dispose();
      cache.delete(path);
    }
  host.dataset.ready = paths.length ? 'true' : 'false';
  draw();
}
export function camera(angle = -23) {
  moveHead(angle - yaw, -pitch);
  yaw = angle;
  pitch = angle === -23 ? 1 : 0;
  panX = panY = 0;
  zoom = 1;
  draw();
}
let start,
  touches = new Map();
const distance = () => {
  const [a, b] = touches.values();
  return Math.hypot(a.x - b.x, a.y - b.y);
};
host.onpointerdown = (e) => {
  host.setPointerCapture(e.pointerId);
  touches.set(e.pointerId, e);
  start = { x: e.x, y: e.y, yaw, pitch, zoom, dist: touches.size === 2 ? distance() : 0 };
};
host.onpointermove = (e) => {
  if (!touches.has(e.pointerId)) return;
  touches.set(e.pointerId, e);
  if (touches.size === 2 && start?.dist)
    zoom = T.MathUtils.clamp((start.zoom * distance()) / start.dist, 0.55, 4);
  else if (touches.size === 1 && start) {
    const prevYaw = yaw,
      prevPitch = pitch;
    yaw = start.yaw + (e.x - start.x) * 0.46;
    pitch = T.MathUtils.clamp(start.pitch + (e.y - start.y) * 0.4, -89, 89);
    moveHead(yaw - prevYaw, pitch - prevPitch);
  }
  draw();
};
host.onlostpointercapture =
  host.onpointerup =
  host.onpointercancel =
    (e) => {
      touches.delete(e.pointerId);
      start = null;
    };
host.addEventListener(
  'wheel',
  (e) => {
    e.preventDefault();
    zoom = T.MathUtils.clamp(zoom * Math.exp(-e.deltaY * 0.0012), 0.55, 4);
    draw();
  },
  { passive: false },
);
for (const button of document.querySelectorAll('[data-angle]')) {
  button.onclick = () => camera(Number(button.dataset.angle));
}
document.querySelector('#reset').onclick = () => camera();
for (const id of ['wire', 'solid'])
  document.getElementById(id).onclick = () => {
    wire = id === 'wire';
    document.querySelector('#wire').classList.toggle('active', wire);
    document.querySelector('#solid').classList.toggle('active', !wire);
    draw();
  };

// Render through the fitted camera, including the optical centre of an automatic crop.
export async function renderFitted(
  job,
  frame,
  output,
  cameraData,
  offset = 0,
  region = null,
  temples = null,
) {
  const b = job.bindings[0] || { texture: job.captureTexture, variant: 'face' };
  const path = '/api/textures/' + b.texture + '/0/' + b.variant + '/';
  const [g, calibrated] = await Promise.all([load(path), cameraData]);
  if (
    !output.isConnected ||
    output.dataset.fittedView !== frame + '/' + offset + '/' + (region?.id || 0)
  )
    return;
  const lens = fittedLens(job, frame, calibrated, offset, region);
  const old = keyLight.value.clone(),
    before = renderer.getPixelRatio(),
    oldBox = softbox.value;
  const width = renderer.domElement.width,
    height = renderer.domElement.height;
  const size = temples ? 580 : 1280;
  // Isolate edits from the cached mesh shared by the viewer and comparison.
  const skin = g.children[0];
  const saved = skin.geometry;
  try {
    if (temples && temples.current !== temples.target) {
      const editable = saved.clone();
      skin.geometry = editable;
      const pos = editable.attributes.position;
      if (temples.weights.length !== pos.count) throw Error('Pinnan pisteistö on muuttunut.');
      for (let i = 0; i < pos.count; i++) {
        const amount = temples.weights[i] / 100;
        pos.setX(i, (pos.getX(i) * (1 + temples.target * amount)) / (1 + temples.current * amount));
      }
      editable.computeVertexNormals();
      editable.computeBoundingSphere();
    }
    renderer.setPixelRatio(1);
    renderer.setSize(size, size, false);
    renderer.setScissorTest(false);
    renderer.setViewport(0, 0, size, size);
    renderer.clear();
    g.rotation.set(0, 0, 0);
    g.children[1].visible = false;
    if (g.children[2]) g.children[2].visible = true;
    g.children[0].material.uniforms.styled.value = false;
    g.children[0].material.uniforms.neckPhoto.value =
      !!job.fit?.neck?.views?.length &&
      (b.texture === job.captureTexture ||
        job.textures?.some((t) => t.id === b.texture && t.enhancedFrom === job.captureTexture));
    keyLight.value.set(-0.12, 0.32, 1);
    softbox.value = true;
    scene.add(g);
    renderer.render(scene, lens);
    output.width = output.height = size;
    const context = output.getContext('2d');
    context.fillStyle = '#b9afaa';
    context.fillRect(0, 0, size, size);
    context.drawImage(renderer.domElement, 0, 0);
    output.dataset.ready = 'true';
  } finally {
    if (skin.geometry !== saved) {
      skin.geometry.dispose();
      skin.geometry = saved;
    }
    g.children[0].material.uniforms.neckPhoto.value = false;
    scene.remove(g);
    keyLight.value.copy(old);
    softbox.value = oldBox;
    renderer.setPixelRatio(before);
    renderer.setSize(width / before, height / before, false);
    draw();
  }
}

export function fittedLens(job, frame, calibrated, offset = 0, region = null) {
  const rec = calibrated.items[frame],
    n = rec.crop.size * (region?.size ?? 1);
  const { fx, fy, cx, cy } = rec.intrinsics;
  const manual = !!job.capture.photos[frame].crop;
  const u = cx - (manual ? 0 : rec.crop.x) - (region?.x || 0) * rec.crop.size,
    v = cy - (manual ? 0 : rec.crop.y) - offset - (region?.y || 0) * rec.crop.size;
  const lens = new T.PerspectiveCamera();
  lens.matrix.fromArray(rec.camera_to_world.flat()).transpose();
  lens.matrix.decompose(lens.position, lens.quaternion, lens.scale);
  lens.projectionMatrix.makePerspective(
    (-u * 0.01) / fx,
    ((n - u) * 0.01) / fx,
    (v * 0.01) / fy,
    ((v - n) * 0.01) / fy,
    0.01,
    100,
  );
  lens.projectionMatrixInverse.copy(lens.projectionMatrix).invert();
  return lens;
}
