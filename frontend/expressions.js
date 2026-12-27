import { panGestures } from './navigation.js';
import * as T from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { makeHair } from './hair.js';

export function portraits(host, path) {
  host.innerHTML =
    '<div class="renderTabs"></div><img class="rayPortrait" alt="Kampauksen Cycles-koerenderöinti">';
  const image = host.querySelector('img');
  for (const [a, text] of [
    [0, 'Edestä'],
    [32, 'Viisto'],
    [90, 'Sivulta'],
    [-45, 'Vasen'],
    [180, 'Takaa'],
  ]) {
    const button = document.createElement('button');
    button.textContent = text;
    button.onclick = () => {
      image.src = path + 'portrait-' + a + '.png';
      host.querySelectorAll('button').forEach((b) => b.classList.toggle('active', b === button));
    };
    host.querySelector('div').append(button);
    if (!a) button.click();
  }
}

export async function expressions(host, path, withHair) {
  host.innerHTML = `<div id="performance"></div>
  <div class="playback"><button id="play">Tauko</button>
    <input id="scrub" aria-label="Ilmetestin aika" type="range" min="0" max="12" value="0" step="0.01">
    <output>0,0 s</output>
    <a class="link" href="${path}expressions.glb" download="Studio-Ilmeet.glb">Lataa GLB</a>
  </div>`;
  const panel = host.querySelector('#performance'),
    dialog = host.closest('dialog');
  const bar = host.querySelector('input'),
    label = host.querySelector('output'),
    play = host.querySelector('#play');
  const key = { value: new T.Vector3(-0.4, 0.62, 0.85) };
  const [file, hair] = await Promise.all([
    new GLTFLoader().loadAsync(path + 'expressions.glb'),
    withHair ? makeHair(path + 'locks.png', key) : null,
  ]);
  if (!dialog.open || !panel.isConnected) {
    hair?.dispose();
    return;
  }
  const scene = new T.Scene();
  const camera = new T.OrthographicCamera(-1, 1, 1, -1, 0.01, 4);
  camera.position.set(0, 0.044, 1);
  const renderer = new T.WebGLRenderer({ antialias: true, alpha: true });
  renderer.setPixelRatio(Math.min(1.7, devicePixelRatio));
  panel.append(renderer.domElement);
  const subject = new T.Group();
  scene.add(subject);
  subject.add(file.scene);
  if (hair) subject.add(hair.mesh);
  const ambient = new T.HemisphereLight(0xfffaf7, 0xd1d6e5, 1.52);
  const sun = new T.DirectionalLight(0xfff8ef, 2.01);
  sun.position.copy(key.value);
  const fill = new T.DirectionalLight(0xdce9ff, 0.67);
  fill.position.set(0.9, 0.15, 0.4);
  scene.add(ambient, sun, fill);
  file.scene.traverse((mesh) => {
    if (!mesh.isMesh) return;
    mesh.frustumCulled = false;
    const geo = mesh.geometry,
      ao = geo.getAttribute('_occlusion');
    if (ao) {
      const colors = new Float32Array(ao.count * 3);
      const positions = geo.getAttribute('position');
      for (let i = 0; i < ao.count; i++) {
        const x = positions.getX(i) * 100,
          y = positions.getY(i) * 100,
          z = positions.getZ(i) * 100;
        const edge = 14.1 - 0.065 * x * x - Math.max(0, 3.8 - z) * 0.31;
        const shadow = hair ? 1 - 0.83 * T.MathUtils.smoothstep(y, edge - 1.6, edge + 1.3) : 1;
        colors.fill(ao.getX(i) * shadow, 3 * i, 3 * i + 3);
      }
      geo.setAttribute('color', new T.BufferAttribute(colors, 3));
      mesh.material.vertexColors = true;
    }
  });
  const mixer = new T.AnimationMixer(file.scene);
  const animation = mixer.clipAction(file.animations[0]);
  animation.play();
  let time = 0,
    playing = true,
    frame = 0,
    last = performance.now(),
    drag = null,
    zoom = 1,
    dirty = true;
  const draw = () => {
    if (!panel.isConnected) return;
    camera.top = 0.189 / zoom;
    camera.bottom = -camera.top;
    camera.right = camera.top * (panel.clientWidth / panel.clientHeight);
    camera.left = -camera.right;
    camera.updateProjectionMatrix();
    mixer.setTime(time);
    bar.value = time;
    label.value = time.toFixed(1).replace('.', ',') + ' s';
    renderer.render(scene, camera);
    dirty = false;
  };
  const observer = new ResizeObserver(() => {
    renderer.setSize(panel.clientWidth, panel.clientHeight, false);
    draw();
  });
  observer.observe(panel);
  const animate = (now) => {
    const dt = Math.max(0, (now - last) / 1000);
    last = now;
    if (playing) time = (time + dt) % 12;
    const moving = hair && hair.spring.length() > 0.0001;
    if (moving) hair.spring.multiplyScalar(Math.exp(-dt * 9));
    if (playing || dirty || moving) draw();
    frame = requestAnimationFrame(animate);
  };
  const pause = () => {
    playing = false;
    play.textContent = 'Toista';
  };
  play.onclick = () => {
    if (playing) pause();
    else {
      playing = true;
      play.textContent = 'Tauko';
    }
  };
  bar.oninput = () => {
    pause();
    time = Number(bar.value);
    draw();
  };
  panGestures(panel, (dx,dy) => {
    const scale=.378/zoom/panel.clientHeight;
    camera.position.x-=dx*scale;
    camera.position.y+=dy*scale;
    dirty=true;
  });
  panel.onpointerdown = (e) => {
    panel.setPointerCapture(e.pointerId);
    drag = e;
  };
  panel.onlostpointercapture = panel.onpointerup = () => {
    drag = null;
  };
  panel.onpointermove = (e) => {
    if (!drag) return;
    const dx = (e.clientX - drag.clientX) * 0.009,
      dy = (e.clientY - drag.clientY) * 0.008;
    subject.rotation.y += dx;
    subject.rotation.x = T.MathUtils.clamp(subject.rotation.x + dy, -1.2, 1.2);
    if (hair && localStorage.getItem('mh.sway') !== 'off')
      hair.spring.add(new T.Vector2(dx, dy).multiplyScalar(0.14)).clampLength(0, 0.084);
    drag = e;
    dirty = true;
  };
  panel.onwheel = (e) => {
    e.preventDefault();
    zoom = T.MathUtils.clamp(zoom * Math.exp(-e.deltaY * 0.0011), 0.64, 2.8);
    dirty = true;
  };
  frame = requestAnimationFrame(animate);
  dialog.addEventListener(
    'close',
    () => {
      cancelAnimationFrame(frame);
      observer.disconnect();
      mixer.stopAllAction();
      mixer.uncacheRoot(file.scene);
      const used = new Set();
      file.scene.traverse((m) => {
        m.geometry?.dispose();
        for (const tex of [m.material?.map, m.material?.normalMap, m.material?.roughnessMap]) {
          if (tex && !used.has(tex)) {
            tex.dispose();
            tex.image?.close?.();
            used.add(tex);
          }
        }
        m.material?.dispose();
      });
      hair?.dispose();
      renderer.dispose();
      panel.remove();
    },
    { once: true },
  );
}
