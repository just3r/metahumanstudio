import { Vector3 } from 'three';

export const cameraTip =
  'Vasen kiertää · Oikea siirtää pystysuunnassa · Ctrl + vasen siirtää vapaasti · Rulla zoomaa';

// Intercept the two mouse gestures before OrbitControls or a skin handle can claim them.
export function panGestures(element, move) {
  let drag;
  element.addEventListener('contextmenu', (e) => e.preventDefault());
  element.addEventListener(
    'pointerdown',
    (e) => {
      if (e.pointerType === 'touch' || !(e.button === 2 || (e.button === 0 && e.ctrlKey))) return;
      e.stopImmediatePropagation();
      e.preventDefault();
      drag = { id: e.pointerId, x: e.clientX, y: e.clientY, vertical: e.button === 2 };
      element.setPointerCapture(e.pointerId);
      element.dataset.pan = drag.vertical ? 'y' : 'xy';
    },
    true,
  );
  element.addEventListener(
    'pointermove',
    (e) => {
      if (e.pointerId !== drag?.id) return;
      e.stopImmediatePropagation();
      move(drag.vertical ? 0 : e.clientX - drag.x, e.clientY - drag.y);
      drag.x = e.clientX;
      drag.y = e.clientY;
    },
    true,
  );
  for (const event of ['pointerup', 'pointercancel', 'lostpointercapture']) {
    element.addEventListener(
      event,
      (e) => {
        if (e.pointerId !== drag?.id) return;
        e.stopImmediatePropagation();
        drag = null;
        delete element.dataset.pan;
      },
      true,
    );
  }
}

export function panOrbit(controls) {
  const view = controls.domElement,
    camera = controls.object;
  controls.enablePan = false;
  panGestures(view, (dx, dy) => {
    const scale =
      (2 * camera.position.distanceTo(controls.target) * Math.tan((camera.fov * Math.PI) / 360)) /
      view.clientHeight;
    const shift = new Vector3(-dx, dy, 0).applyQuaternion(camera.quaternion).multiplyScalar(scale);
    camera.position.add(shift);
    controls.target.add(shift);
    controls.update();
  });
}
