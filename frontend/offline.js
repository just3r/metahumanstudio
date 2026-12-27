import { show, light, setHair, toggleEyes, camera } from './view.js';
const $ = (id) => document.getElementById(id);
$('lighting').onchange = () => light($('lighting').value);
$('eyes').onclick = () => {
  const active = $('eyes').classList.toggle('active');
  $('eyes').setAttribute('aria-pressed', String(active));
  toggleEyes(active);
};
const payload = $('hairData'),
  prefs = payload.dataset.prefs;
if (prefs[2] === '1') $('eyes').click();
if (payload.textContent) {
  const url = 'data:image/png;base64,' + payload.textContent.trim();
  let active = prefs[0] === '1',
    motion = prefs[1] === '1';
  const refresh = () => {
    for (const [id, on] of [
      ['hair', active],
      ['sway', motion],
    ]) {
      $(id).hidden = false;
      $(id).classList.toggle('active', on);
      $(id).setAttribute('aria-pressed', String(on));
    }
    $('sway').disabled = !active;
    setHair(active ? url : '', motion);
  };
  $('hair').onclick = () => {
    active = !active;
    refresh();
  };
  $('sway').onclick = () => {
    motion = !motion;
    refresh();
  };
  for (const b of document.querySelectorAll('[data-angle]'))
    b.dataset.angle = String(Math.abs(Number(b.dataset.angle)));
  refresh();
}
show(['embedded'])
  .then(() => {
    $('loading').remove();
    light('front');
    camera(0);
  })
  .catch((e) => {
    $('loading').textContent = e.message;
  });
