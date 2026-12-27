const $ = (id) => document.getElementById(id);
const canvas = $('photo'),
  ctx = canvas.getContext('2d'),
  range = $('zoom');
let img,
  meta,
  crops,
  view = 'front',
  drag;
const clamp = (v, max) => Math.round(Math.max(0, Math.min(v, max)));
export const data = () => ({ image: meta?.id, crops });
export function mode(key, initial) {
  view = key;
  if (!crops[view]) crops[view] = { ...initial };
  $('views').querySelector('span').textContent = {
    front: 'Rajaa vertailukuvat',
    angle: 'Viisto · vaihda etukuvaan',
    side: 'Sivu · vaihda etukuvaan',
  }[view];
  draw();
}
export async function source(m, existing, valid = () => true) {
  const image = new Image();
  image.src = '/api/images/' + m.id + '/small.png';
  await image.decode();
  if (!valid()) return;
  img = image;
  meta = m;
  crops = structuredClone(existing || { front: meta.crop });
  canvas.width = canvas.height = 840;
  range.max = Math.min(32, Math.min(meta.w, meta.h) / 64);
  $('drop').hidden = true;
  mode('front');
}
export function region(key, number) {
  const c = { ...meta.crop };
  if (meta.w / meta.h >= 3.5) c.x += Math.floor((number * meta.w) / 5);
  if (meta.h / meta.w >= 3.5) c.y += Math.floor((number * meta.h) / 5);
  mode(key, c);
}
function draw() {
  const { w, h } = meta,
    c = crops[view];
  const sx = img.width / w,
    sy = img.height / h;
  ctx.clearRect(0, 0, 840, 840);
  ctx.drawImage(img, c.x * sx, c.y * sy, c.size * sx, c.size * sy, 0, 0, 840, 840);
  const left = Math.max(0, -c.x),
    right = Math.max(0, c.x + c.size - w);
  ctx.save();
  ctx.translate(840, 0);
  ctx.scale(-1, 1);
  if (left)
    ctx.drawImage(
      img,
      0,
      c.y * sy,
      Math.min(left, 8) * sx,
      c.size * sy,
      840 - (left * 840) / c.size,
      0,
      (left * 840) / c.size,
      840,
    );
  if (right)
    ctx.drawImage(
      img,
      (w - Math.min(right, 8)) * sx,
      c.y * sy,
      Math.min(right, 8) * sx,
      c.size * sy,
      0,
      0,
      (right * 840) / c.size,
      840,
    );
  ctx.restore();
  range.value = Math.min(w, h) / c.size;
  range.style.setProperty('--amount', ((range.value - 1) / (range.max - 1)) * 100 + '%');
}
function move(x, y) {
  const c = crops[view];
  const pad = meta.h > meta.w ? Math.floor(c.size * 0.15) : 0;
  c.x = clamp(x + pad, meta.w - c.size + 2 * pad) - pad;
  c.y = clamp(y, meta.h - c.size);
  draw();
}
$('crop').onpointerdown = (e) => {
  if (!meta) return;
  $('crop').setPointerCapture(e.pointerId);
  drag = { ...crops[view], u: e.x, v: e.y };
};
$('crop').onpointermove = (e) => {
  if (!drag) return;
  const scale = drag.size / canvas.clientWidth;
  move(drag.x + (drag.u - e.x) * scale, drag.y + (drag.v - e.y) * scale);
};
$('crop').onlostpointercapture = () => (drag = null);
$('crop').onkeydown = (e) => {
  if (!meta || !e.key.startsWith('Arrow')) return;
  e.preventDefault();
  const c = crops[view],
    k = e.shiftKey ? 30 : 3;
  move(
    c.x + ({ ArrowLeft: -k, ArrowRight: k }[e.key] || 0),
    c.y + ({ ArrowUp: -k, ArrowDown: k }[e.key] || 0),
  );
};
range.oninput = () => {
  if (!meta) return;
  const c = crops[view],
    s = c.size;
  c.size = Math.round(Math.min(meta.w, meta.h) / range.value);
  move(c.x + (s - c.size) / 2, c.y + (s - c.size) / 2);
};
$('crop').addEventListener(
  'wheel',
  (e) => {
    if (!meta) return;
    e.preventDefault();
    range.value = range.value * Math.exp(-e.deltaY * 0.001);
    range.oninput();
  },
  { passive: false },
);
$('resetCrop').onclick = () => {
  if (meta) {
    delete crops[view];
    region(view, { front: 0, angle: 1, side: 2 }[view]);
  }
};
export function clear() {
  meta = img = crops = null;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  $('drop').hidden = false;
}
