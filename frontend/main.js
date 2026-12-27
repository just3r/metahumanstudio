import {
  createIcons,
  createElement,
  Trash2,
  Palette,
  Download,
  History,
  ChevronDown,
  CircleHelp,
  PackageOpen,
  Image,
  Upload,
  ImagePlus,
  ZoomOut,
  ZoomIn,
  RotateCcw,
  Scan,
  ChevronRight,
  SlidersHorizontal,
  Sparkles,
  LockKeyhole,
  Cpu,
  Circle,
  Box,
  Maximize,
  Layers,
  Columns2,
  Check,
  Timer,
  Boxes,
  ClipboardCheck,
  ChevronUp,
  X,
} from 'lucide';
import { show, camera, light, setHair, toggleEyes } from './view.js';
import * as crop from './crop.js';
import { capture, downloads, expressions51 } from './heads.js';
import { basicCompare } from './basicCompare.js';
import { basicMode } from './basic.js';
import { compareFit } from './fit.js';
import { animation } from './animation.js';
import { expressions, portraits } from './expressions.js';
import { hair as hairEnabled } from './features.json';

const $ = (id) => document.getElementById(id);
const icons = {
  Palette,
  Download,
  History,
  ChevronDown,
  CircleHelp,
  PackageOpen,
  Image,
  Upload,
  ImagePlus,
  ZoomOut,
  ZoomIn,
  RotateCcw,
  Scan,
  ChevronRight,
  SlidersHorizontal,
  Sparkles,
  LockKeyhole,
  Cpu,
  Circle,
  Box,
  Maximize,
  Layers,
  Columns2,
  Check,
  Timer,
  Boxes,
  ClipboardCheck,
  ChevronUp,
  X,
};
const refreshIcons = () => createIcons({ icons });
const dialog = document.querySelector('dialog'),
  body = $('body');
let jobs = [],
  models = {},
  current = null,
  seed = 0,
  count = 4,
  comparing = false,
  renderKey = '',
  timer,
  busy = false,
  started = false;
const active = () => jobs.find((j) => j.id === current);
const asset = (s) => '/api/jobs/' + current + '/files/' + s + '/';
const title = (s) => 'Versio ' + String(Number(s) + 1).padStart(2, '0');
const running = (j) => ['running', 'queued', 'stopping'].includes(j?.status);
const states = {
  done: 'Valmis',
  running: 'Käsitellään',
  stopping: 'Peruutetaan',
  queued: 'Jonossa',
  cancelled: 'Peruutettu',
  failed: 'Virhe',
};
const refs = { input: 'Etukuva', angle: 'Viisto kuva', side: 'Sivukuva' };
const ready = () => Object.values(models).length === 3 && Object.values(models).every(Boolean);
function toast(message) {
  clearTimeout(timer);
  $('toast').textContent = message;
  $('toast').hidden = false;
  timer = setTimeout(() => ($('toast').hidden = true), 5500);
}
let addDialogPhotos;
function modal(title, text = '') {
  addDialogPhotos = null;
  $('modalTitle').textContent = title;
  body.replaceChildren();
  if (text) paragraph(text);
  dialog.showModal();
}
function paragraph(text) {
  const p = document.createElement('p');
  p.textContent = text;
  body.append(p);
}
function line(label, value, ok = false) {
  const row = document.createElement('div');
  row.className = 'row';
  const name = document.createElement('span');
  name.textContent = label;
  const val = document.createElement('b');
  val.textContent = value;
  if (ok) val.className = 'ok';
  row.append(name, val);
  body.append(row);
}
function option(label, action) {
  const b = document.createElement('button');
  b.textContent = label;
  b.onclick = () => {
    dialog.close();
    action();
  };
  body.append(b);
  return b;
}
$('close').onclick = () => dialog.close();
window.addEventListener('unhandledrejection', (e) => {
  e.preventDefault();
  toast(e.reason.message || String(e.reason));
});
async function api(endpoint, payload, raw = false) {
  const post = payload !== undefined;
  const response = await fetch(
    '/api/' + endpoint,
    post
      ? {
          method: 'POST',
          headers: {
            'X-Studio': '1',
            'Content-Type': raw ? 'application/octet-stream' : 'application/json',
          },
          body: raw ? payload : JSON.stringify(payload),
        }
      : {},
  );
  if (!response.ok) {
    const err = await response.json().catch(() => ({}));
    throw new Error(
      typeof err.detail === 'string'
        ? err.detail
        : response.status === 413
          ? 'Tiedosto on liian suuri.'
          : 'Pyyntö epäonnistui (' + response.status + ').',
    );
  }
  return response.headers.get('content-type').includes('json') ? response.json() : response;
}
function setCount(n) {
  count = n;
  document
    .querySelectorAll('[data-count]')
    .forEach((b) => b.classList.toggle('active', Number(b.dataset.count) === n));
}
document
  .querySelectorAll('[data-count]')
  .forEach((b) => (b.onclick = () => setCount(Number(b.dataset.count))));
let sourceVersion = 0;
async function loadSource(job) {
  const token = ++sourceVersion;
  const valid = () => token === sourceVersion;
  if (job?.hasSource)
    await crop.source(await api('images/' + job.image + '/meta.json'), job.crops, valid);
  else crop.clear();
  return valid();
}
async function openJob(job) {
  if (!(await loadSource(job))) return false;
  job = jobs.find((j) => j.id === job.id) || job;
  resetTexture();
  skinPanel = !!job.bindings[job.selected] || job.textures.some(running);
  if (job.textures.some(running)) pending = job.textures.find(running).id;
  localStorage.setItem('mh.job', job.id);
  current = job.id;
  seed = job.selected ?? 0;
  comparing = false;
  setCount(job.count);
  if (location.search && location.search !== '?mode=advanced')
    history.replaceState(null, '', location.pathname);
  camera(job.hasHair || job.capture ? 0 : -23);
  refresh();
}
const jobName = (job) => 'Työ ' + String(job.number).padStart(2, '0');
const jobDate = new Intl.DateTimeFormat('fi-FI', {
  day: 'numeric',
  month: 'numeric',
  year: 'numeric',
  hour: '2-digit',
  minute: '2-digit',
});
const historyKey = (list) =>
  list.map((j) => [j.id, j.status, j.hasReference, j.textures.some(running)].join('/')).join(',');

function showHistory(focusId) {
  modal('Työhistoria');
  const start = option('Uusi työ', () =>
    basic.enabled ? $('basicNew').click() : $('file').click(),
  );
  start.id = 'historyStart';
  if (!jobs.length) paragraph('Ei tallennettuja töitä.');
  for (const j of jobs) {
    const row = document.createElement('div');
    row.className = 'historyRow';
    const b = document.createElement('button');
    b.className = 'entry';
    b.onclick = () => {
      dialog.close();
      basic.history(j);
    };
    if (j.hasReference !== false) {
      const im = document.createElement('img');
      im.alt = '';
      im.loading = 'lazy';
      im.src = '/api/jobs/' + j.id + '/reference/input';
      b.append(im);
    }
    const details = document.createElement('span');
    const label = document.createElement('b');
    label.textContent = [
      jobName(j),
      j.versions[0]?.testSource && 'Testipää',
      j.fit?.engine === 'faceanything' && 'Face Anything',
      j.fit && j.fit.views.length + (j.fit.views.length === 1 ? ' kuva' : ' kuvaa'),
      { max: 'Maksimi', ultra: 'Ultra' }[j.capture?.quality],
    ]
      .filter(Boolean)
      .join(' · ');
    const meta = document.createElement('small');
    const status = document.createElement('span');
    status.textContent = states[j.status];
    if (j.status === 'done') status.className = 'ok';
    meta.append(jobDate.format(j.created * 1000), ' · ', status);
    details.append(label, meta);
    b.append(details);
    const remove = document.createElement('button');
    remove.className = 'deleteProject';
    remove.innerHTML = '<span>Poista projekti</span>';
    remove.prepend(createElement(Trash2));
    remove.setAttribute('aria-label', 'Poista projekti ' + jobName(j));
    remove.disabled = running(j) || j.textures.some(running);
    remove.title = remove.disabled
      ? 'Odota työn valmistumista tai peruuta se ensin.'
      : 'Poista projekti';
    remove.onclick = () => confirmDelete(j);
    row.append(b, remove);
    body.append(row);
    if (j.id === focusId) remove.focus();
  }
  if (!jobs.length) start.focus();
}
$('history').onclick = () => showHistory();

function confirmDelete(job) {
  modal('Poistetaanko projekti?', jobName(job) + ' · ' + jobDate.format(job.created * 1000));
  paragraph(
    'Kaikki työn versiot, tekstuurit ja vientipaketit poistetaan pysyvästi. Alkuperäiset kuvat säilyvät.',
  );
  const actions = document.createElement('div');
  actions.className = 'deleteActions';
  const cancel = document.createElement('button');
  cancel.textContent = 'Peruuta';
  cancel.onclick = () => showHistory(job.id);
  const confirm = document.createElement('button');
  confirm.textContent = 'Poista projekti';
  const error = document.createElement('div');
  error.setAttribute('role', 'alert');
  confirm.onclick = async () => {
    cancel.disabled = confirm.disabled = true;
    error.textContent = '';
    try {
      await api('jobs/' + job.id + '/delete', {});
    } catch (e) {
      error.textContent = e.message;
      cancel.disabled = confirm.disabled = false;
      return;
    }
    // Discard any state request started before the deletion was acknowledged.
    appliedState = ++requestedState;
    jobs = jobs.filter((j) => j.id !== job.id);
    forgetJob(job.id);
    refresh();
    if (dialog.open && actions.isConnected) showHistory();
  };
  actions.append(cancel, confirm);
  body.append(actions, error);
  cancel.focus();
}

function forgetJob(id) {
  if (localStorage.getItem('mh.job') === id) localStorage.removeItem('mh.job');
  basic.forget(id);
  if (current !== id) return;
  ++sourceVersion;
  current = null;
  seed = 0;
  skinPanel = comparing = false;
  resetTexture();
  crop.clear();
  setCount(4);
}
$('drop').onclick = $('replace').onclick = () => $('file').click();
$('file').onchange = (e) => {
  const f = e.target.files[0];
  e.target.value = '';
  if (f) upload(f);
};
async function upload(file) {
  if (file.size > 16777216) return toast('Kuvan enimmäiskoko on 16 Mt.');
  const token = ++sourceVersion;
  const m = await api('images', file, true);
  await crop.source(m, undefined, () => token === sourceVersion);
  if (token !== sourceVersion) return;
  current = null;
  resetTexture();
  skinPanel = false;
  comparing = false;
  seed = 0;
  setCount(4);
  refresh();
  if (Math.max(m.w / m.h, m.h / m.w) >= 3.5)
    toast('Ensimmäinen ruutu rajattu. Vedä kuvaa vaihtaaksesi ruutua.');
  if (innerWidth < 861) $('crop').scrollIntoView({ block: 'center' });
}
window.addEventListener('paste', (e) => {
  if (
    e.defaultPrevented ||
    e.target.isContentEditable ||
    e.target.closest?.('input, textarea, select')
  )
    return;
  const files = Array.from(e.clipboardData?.files ?? []).filter((file) =>
    file.type.startsWith('image/'),
  );
  if (!files.length) return;
  if (dialog.open) {
    if (!addDialogPhotos) return;
    e.preventDefault();
    addDialogPhotos(files);
  } else if (!$('basicStart').hidden) {
    e.preventDefault();
    basic.add(files);
  } else if (!basic.enabled && !$('drop').hidden && !skinPanel) {
    e.preventDefault();
    upload(files[0]);
  }
});
window.ondragover = (e) => {
  e.preventDefault();
  if (!dialog.open) document.body.classList.add('drag');
};
window.ondragleave = () => document.body.classList.remove('drag');
window.ondrop = (e) => {
  e.preventDefault();
  document.body.classList.remove('drag');
  if (dialog.open) return;
  if (basic.enabled) {
    const slot = e.target.closest('#photoSlots button');
    return basic.add(
      Array.from(e.dataTransfer.files),
      slot ? Number(slot.dataset.index) : undefined,
    );
  }
  if (e.dataTransfer.files[0]) upload(e.dataTransfer.files[0]);
};
$('views').onclick = () => {
  modal(
    'Rajaa näkymät',
    'Vedä kollaasia rajausruudussa. Luo ensin pää etukuvasta. Voit sen jälkeen sovittaa valmiin version kaikkiin rajattuihin kuviin.',
  );
  option('Etukuva · mallin syöte', () => crop.region('front', 0));
  option('Viisto kuva', () => crop.region('angle', 1));
  option('Sivukuva', () => crop.region('side', 2));
  option('Poista lisänäkymät', () => {
    delete crop.data().crops.angle;
    delete crop.data().crops.side;
    crop.region('front', 0);
  });
};
$('refine').onclick = () => {
  const j = active(),
    selected = seed,
    n = Object.keys(j.crops).length;
  modal(
    'Sovita useasta kuvasta',
    title(selected) +
      ' · ' +
      n +
      ' tallennettua rajausta. Voit lisätä saman henkilön kasvokuvia eri suunnista. Käytä neutraalia ilmettä ja pidä kasvot kuvan keskellä. Lisäkuvista rajataan keskeltä neliö.',
  );
  const input = document.createElement('input');
  input.type = 'file';
  input.multiple = true;
  input.accept = 'image/png,image/jpeg,image/webp';
  input.id = 'additional';
  input.setAttribute('aria-label', 'Lisäkuvat');
  const info = document.createElement('p'),
    start = document.createElement('button');
  start.id = 'fitStart';
  start.className = 'primary';
  start.textContent = 'Sovita uutena työnä';
  function update() {
    const m = n + input.files.length;
    start.disabled = m < 2 || m > 6;
    info.textContent = start.disabled
      ? 'Tarvitaan yhteensä 2–6 kuvaa.'
      : m + ' kuvaa · Uusi työ sisältää sovitetun geometrian. Voit luoda sille oman tekstuurin.';
  }
  input.onchange = update;
  update();
  start.onclick = async () => {
    start.disabled = true;
    input.disabled = true;
    try {
      const extras = [];
      for (const f of input.files) {
        if (f.size > 16777216) throw Error('Kuvan enimmäiskoko on 16 Mt.');
        const res = await api('images', f, true);
        extras.push(res.id);
      }
      const r = await api('jobs/' + j.id + '/refine', { seed: selected, extras });
      dialog.close();
      await load();
      await openJob(jobs.find((x) => x.id === r.id));
    } catch (e) {
      input.disabled = false;
      update();
      toast(e.message);
    }
  };
  body.append(input, info, start);
};
$('generate').onclick = async () => {
  $('generate').disabled = true;
  try {
    const j = active();
    const args = { ...crop.data(), count };
    const same =
      j &&
      j.image === args.image &&
      JSON.stringify(j.crops) === JSON.stringify(args.crops) &&
      j.count === count;
    const r = await api(same ? 'jobs/' + current + '/retry' : 'jobs', same ? {} : args);
    current = r.id;
    localStorage.setItem('mh.job', r.id);
    resetTexture();
    skinPanel = false;
    seed = 0;
    comparing = false;
    crop.region('front', 0);
    camera();
    await load();
    if (innerWidth < 861) scrollTo(0, 0);
  } finally {
    refresh();
  }
};
$('cancel').onclick = async () => {
  await api('jobs/' + current + '/cancel', {});
  await load();
};
$('select').onclick = async () => {
  const id = current,
    s = seed;
  await api('jobs/' + id + '/select/' + s, {});
  await load();
  if (current === id && s === seed) toast(title(s) + ' valittu vientiin.');
};
$('full').onclick = () => $('viewport').classList.toggle('expanded');
document.addEventListener('keydown', (e) => {
  if (e.key === 'Escape') $('viewport').classList.remove('expanded');
});
function compare() {
  pair = false;
  comparing = !comparing;
  if (comparing) {
    const j = active();
    const options = j.versions.map((v) => [String(v.seed), title(v.seed)]);
    const pics = Object.keys(j.hasReference !== false ? j.crops || {} : {})
      .map((k) => (k === 'front' ? 'input' : k))
      .map((k) => [k, refs[k]]);
    $('left').replaceChildren(...[...pics, ...options].map(([id, name]) => new Option(name, id)));
    $('right').replaceChildren(...options.map(([id, name]) => new Option(name, id)));
    $('right').value = seed;
    camera(0);
  }
  refresh();
}
$('compare').onclick = compare;
$('left').onchange = () => {
  const angle = { input: 0, angle: -45, side: -90 }[$('left').value];
  if (angle != null) camera(active()?.viewAngles?.[$('left').value] ?? angle);
  if (onlyNumeric($('left').value) && $('left').value == seed) {
    seed = active().versions.find((v) => v.seed !== seed)?.seed ?? seed;
    $('right').value = seed;
  }
  refresh();
};
const onlyNumeric = (s) => /^\d+$/.test(s);
function focusSeed(s) {
  if (comparing) {
    if ($('left').value == s) $('left').value = seed === s ? 'input' : seed;
    $('right').value = s;
  }
  seed = s;
  focused = null;
  pair = false;
  refresh();
}
$('right').onchange = () => focusSeed(Number($('right').value));
function refresh() {
  const job = active(),
    versions = job?.versions || [],
    v = versions.find((v) => v.seed === seed);
  $('render').dataset.capture = String(!!job?.capture);
  $('render').dataset.iris = JSON.stringify(job?.iris || {});
  const map = updateTextures(job, v);
  $('headTools').hidden = !(v && job?.capture && job?.status === 'done');
  $('fitCheck').hidden = !job?.fit;
  if (job?.fit) $('fitCheck').querySelector('span').textContent = job.fit.views.length + ' kuvaa';
  $('refine').hidden = !(v && job.canRefine && job.hasReference && job.status === 'done');
  const loaded = !!crop.data().image;
  $('models').querySelector('span').textContent = ready() ? 'Mallit valmiina' : 'Tarkista mallit';
  $('models').classList.toggle('failed', !ready());
  $('generate').disabled = !loaded || !ready() || running(job);
  $('views').disabled = $('resetCrop').disabled = $('zoom').disabled = !loaded;
  const selected = v && job.selected === seed;
  $('select').disabled = !v || selected;
  $('select').classList.toggle('chosen', !!selected);
  $('select').querySelector('span').textContent = selected ? 'Valittu' : 'Valitse versio';
  $('export').disabled = !selected || busy || (!!map && !isBound(map));
  const texture = job?.textures.find((t) => t.id === map?.texture);
  const sizeText = texture?.sizes?.[map?.variant]?.join(' × ') || '–';
  const description = v
    ? title(seed) +
      ' · ' +
      v.sha.slice(0, 8) +
      ' · ' +
      (map ? map.variant + ' · ' + sizeText + ' PNG' : 'ei väriä')
    : '';
  $('export').title = 'Unreal ZIP · OBJ + FBX · ' + description;
  $('export').setAttribute('aria-description', $('export').title);
  $('assetInfo').hidden = !v;
  $('assetInfo').textContent =
    description +
    (map?.variant === 'raw' && job.capture ? ' · Projektiossa voi olla aukkoja.' : '') +
    (texture?.legacySize?.includes(map?.variant)
      ? ' · Vanhan kartan kokomerkintä poikkeaa PNG:stä.'
      : '');
  $('offline').disabled = !v || (!!map && !isBound(map));
  $('compare').disabled = !v;
  $('compare').classList.toggle('active', comparing);
  $('comparison').hidden = !comparing;
  $('viewport').classList.toggle('compare', comparing || pair);
  $('version').textContent =
    comparing || pair ? 'Vertailu' : v ? v.label || title(seed) : '3D-näkymä';
  document.querySelector('.seed').textContent =
    v && !comparing && !pair
      ? map
        ? isBound(map)
          ? job.textures.some((t) => t.id === map.texture && t.detail) && map.variant === 'face'
            ? sizeText + ' · Iho'
            : 'Ihotekstuuri'
          : 'Esikatselu'
        : 'Siemen ' + seed
      : '';
  document.querySelector('.viewinfo').hidden = !(v && !comparing && !pair && !map);
  $('empty').hidden = !!v || running(job);
  $('progress').hidden = !running(job);
  if (running(job)) {
    const p = job.progress;
    $('stage').textContent = p.stage || states[job.status];
    $('elapsed').textContent =
      (job.capture
        ? p.step != null
          ? 'Askel ' + p.step + ' · '
          : ''
        : p.seed != null
          ? title(p.seed) + ' / ' + job.count + ' · '
          : '') +
      job.duration.toFixed(1) +
      ' s';
    $('cancel').disabled = job.status === 'stopping';
    const bar = $('progress').querySelector('progress');
    if (job.capture && p.step != null) bar.value = (100 * p.step) / (p.steps || 50);
    else if (p.seed != null) bar.value = (100 * (p.seed + (p.step ?? 50) / 50)) / job.count;
    else bar.removeAttribute('value');
  }
  basic.update(job, busy);
  const task = skinPanel
    ? job?.textures.find(running) ||
      job?.textures.find((t) => t.id === map?.texture) ||
      job?.textures[0] ||
      job
    : job;
  $('vram').textContent = task?.vram
    ? (task.vram / 1024).toFixed(2).replace('.', ',') + ' / 24 Gt'
    : '–';
  document.querySelector('.meter div').style.width = (task?.vram || 0) / 245.76 + '%';
  $('status').textContent = states[task?.status] || 'Valmis';
  $('time').textContent = task ? task.duration.toFixed(1).replace('.', ',') + ' s' : '–';
  document.querySelector('.state').className = 'state ' + (running(task) ? 'busy' : task?.status);
  $('total').textContent = versions.length;
  const key = [
    current,
    seed,
    job?.selected,
    versions.length,
    comparing,
    $('left').value,
    job?.status,
    loaded,
    pair,
    map?.texture,
    map?.variant,
    JSON.stringify(job?.bindings),
  ].join('/');
  if (comparing && $('right').options.length !== versions.length) {
    const keep = $('left').value;
    $('right').replaceChildren(...versions.map((v) => new Option(title(v.seed), v.seed)));
    $('right').value = seed;
    for (const v of versions)
      if (![...$('left').options].some((o) => o.value == v.seed))
        $('left').add(new Option(title(v.seed), v.seed));
    $('left').value = keep;
  }
  if (renderKey === key) return;
  renderKey = key;
  if (job?.error) toast(job.error);
  const left = $('left').value;
  const url = (s, m) =>
    m ? '/api/textures/' + m.texture + '/' + s + '/' + m.variant + '/' : asset(s);
  const paths = v ? [url(seed, map)] : [];
  if (pair && map) paths.unshift(asset(seed));
  if (comparing) paths.unshift(onlyNumeric(left) ? url(left, job.bindings[left]) : null);
  show(paths, comparing && refs[left] ? '/api/jobs/' + current + '/reference/' + left : null);
  $('cards').replaceChildren();
  for (const version of versions) {
    const s = version.seed;
    const b = document.createElement('button');
    b.classList.toggle('active', s === seed);
    b.classList.toggle('chosen', s === job.selected);
    b.dataset.seed = s;
    b.innerHTML =
      '<img alt="" src="' +
      asset(s) +
      'view0.png"><span>' +
      title(s) +
      '<small>' +
      (version.label || 'Siemen ' + s) +
      '</small></span>' +
      (s === job.selected ? '<i data-lucide="check"></i>' : '');
    b.onclick = () => focusSeed(s);
    $('cards').append(b);
  }
  if (!versions.length) {
    const info = document.createElement('p');
    info.textContent =
      job?.error ||
      (running(job) ? 'Versiot ilmestyvät tähän valmistuessaan.' : 'Ei vielä versioita.');
    $('cards').append(info);
  }
  refreshIcons();
}
$('models').onclick = () => {
  modal('Mallit ja suorituskyky');
  for (const [name, ok] of Object.entries(models)) line(name, ok ? 'Valmis' : 'Puuttuu', ok);
  line('TOPOS-Texture · Qwen 2511', textureModels ? 'Valmis' : 'Puuttuu', textureModels);
  const t = active()?.textures[0];
  if (t) {
    line('Tekstuuri · RAM', t.ram + ' MiB');
    line('Tekstuuri · VRAM', t.vram + ' MiB');
  }
  line('Näytönohjain', 'RTX 3090 · 24 Gt');
  line('Laskenta', 'SDPA · 50 askelta');
  if (active()) {
    line('Prosessien RAM-huippu', active().ram + ' MiB');
    line('PyTorchin VRAM-varaus', active().vram + ' MiB');
    for (const v of active().versions) line(title(v.seed) + ' · laskenta', v.compute + ' s');
  }
};
$('help').onclick = () => {
  modal(
    'MetaHuman Studio',
    'Lataa kasvokuva tai raahaa se sivulle. Keskitä koko pää vetämällä kuvaa. Rajaa kollaasista etukuva ja halutessasi viisto- ja sivukuva vertailuun.',
  );
  paragraph(
    'Tarkka 3D-pää sovittaa 1–15 kuvaa ja laskee ihon. Kuvat voi lisätä missä järjestyksessä tahansa. Myös vapaasti valitut viistokuvat täydentävät muotoa ja ihon sävyjä. Avaa Ilmeet tai Lataa malli valmiin työn sivupalkista.',
  );
  paragraph(
    'Luo lähtöpää tuottaa yhden tai neljä versiota. Vasen hiirenpainike kiertää, oikea siirtää pystysuunnassa ja Ctrl + vasen siirtää vapaasti. Zoomaa rullalla tai nipistämällä. Animoinnissa voit tarttua kasvoihin suoraan. Kierrä silloin taustasta tai valitse Kierrä.',
  );
  paragraph(
    'Valitse versio ja vie paketti. Paikallinen generointi säilyttää kuvat ja historian tällä koneella. Täysi rigi ja tarkat tekstuurit pyydetään erikseen Epicin pilvestä Unreal Editorissa.',
  );
  paragraph(
    'Avaa Tekstuuri ja luo ihotekstuuri alkuperäisestä eturajauksesta. Tarkista kohdistus valolla ja rinnakkaisvertailussa. Valitse värikartta ja pää ennen vientiä. Palauta alkuperäinen poistaa sidoksen ja säilyttää versiot.',
  );
  paragraph(
    'Studio toimii omassa lähiverkossa ilman kirjautumista. Kaikki verkon laitteet näkevät työt ja voivat käyttää jonoa. Tämän selaimen osoite on ' +
      location.origin +
      '.',
  );
  paragraph(
    'Iho säilyttää huulten ja luomien sävyn ja häivyttää saumat sisäreunaan. Tasattu yhdistää reunojen sävyt molempiin suuntiin. Raaka näyttää alkuperäisen ennusteen tai suoran kuvaprojektion. Katselun silmät ovat arvio. Tarkka GLB sisältää omat silmät ja hampaat.',
  );
  option('Lataa nykyinen pää HTML-katselimeen', saveOffline);
  option('Lataa SSH-käynnistimet toiselle koneelle', () =>
    location.assign('/static/MetaHuman-Local.zip'),
  );
  option('Unreal-tilanne', steps);
};
let reference;
function steps(external = false) {
  const other = external === true;
  const v = other ? reference : active()?.versions.find((v) => v.seed === seed),
    p = v?.report;
  modal('Unreal-tilanne · ' + (other ? 'H · erillinen siirtopaketti' : title(seed)));
  if (reference && !other) option('Avaa erillisen H-siirron raportti', () => steps(true));
  if (other)
    paragraph('H on erillinen vertailuvienti. Raportti ei muuta avoimen työn hyväksyntää.');
  if (p && !p.machine)
    paragraph('Vanha raportti. Näyttöä ei ole tarkistettu nykyisillä säännöillä.');
  for (const [label, ok] of [
    ['Pää generoitu', v],
    ['Vienti validoitu', v?.export],
    ['Unreal-tuonti', p?.imported],
    ['Full Rig', p?.rig],
    ['Ihon materiaali', p?.skin],
    ['Animaatio testattu', p?.animation],
  ]) {
    line(label, ok ? 'Valmis' : 'Ei vahvistettu', !!ok);
  }
  if (v?.export) line('Vientitunnus', v.export);
  if (v?.archive?.mismatch)
    paragraph(
      'Varoitus. Vanhan ZIPin kokotieto on virheellinen. Ihokartta on ' +
        v.archive.resolution.join(' × ') +
        ' px. Tee uusi vienti.',
    );
  if (v?.archive?.unreadable) paragraph('Vanhaa pakettia ei voitu tarkistaa.');
  if (p) {
    line('Tuotu raportti', p.engine);
    for (const [name, path] of Object.entries(p.assets)) line(name, path);
    if (p.machine) {
      paragraph('Editorin havainnot');
      for (const [name, value] of Object.entries(p.machine)) {
        if (typeof value !== 'object' || value === null) {
          line(name, String(value));
          continue;
        }
        const details = document.createElement('details'),
          summary = document.createElement('summary');
        const output = document.createElement('pre');
        const labels = {
          plugins: 'Lisäosat',
          features: 'Python-ominaisuudet',
          core_data: 'Creator Core Data',
          fit: 'A ja B · sovitus',
          measurements: 'Jäykkä kohdistus · mm',
          sequence: 'Sequencer',
          material: 'Materiaali',
          trials: 'Palautetut materiaalikokeet',
          comparison: 'Ääni ja liikkeen vertailu',
        };
        const status =
          name === 'measurements'
            ? [value.source_A?.goal, value.A_B?.goal].join(' / ')
            : value.value;
        summary.textContent = (labels[name] || name) + (status != null ? ' · ' + status : '');
        output.className = 'transferEvidence';
        output.textContent = JSON.stringify(value, null, 2);
        details.className = 'templeEdit';
        details.append(summary, output);
        body.append(details);
      }
      paragraph('Käsin tarkistetut kohdat');
      for (const [name, value] of Object.entries(p.manual || {})) {
        const proof = p.evidence?.[name];
        line(
          name,
          value + (proof ? ' · ' + proof.file + ' · ' + proof.sha256.slice(0, 12) : ''),
          value === 'PASS',
        );
      }
    }
    for (const [name, result] of Object.entries(p.tests)) line(name, result, result === 'PASS');
    for (const note of p.notes) paragraph(note);
  }
  paragraph(
    'Unreal-vaiheet perustuvat tuomaasi raporttiin. Full Rig ja tarkat tekstuurit käyttävät Epicin pilveä vain erillisellä komennolla Editorissa.',
  );
  if (!other && v?.export)
    option('Lataa tarkistettu ZIP', () => location.assign('/api/exports/' + v.export));
  if (!other && v) option('Lataa paikallinen 3D-katselin', saveOffline);
  option('Tuo Unreal-raportti', () => $('report').click());
}
$('steps').onclick = steps;
$('report').onchange = async (e) => {
  const f = e.target.files[0];
  e.target.value = '';
  if (!f) return;
  if (f.size > 524288) throw Error('Raportti on liian suuri.');
  const r = await api('report', JSON.parse(await f.text()));
  await load();
  if (r.transfer) return steps(true);
  await openJob(jobs.find((j) => j.id === r.id));
  focusSeed(r.seed);
  steps();
};
$('export').onclick = async () => {
  const id = current,
    s = seed;
  busy = true;
  refresh();
  $('export').querySelector('span').textContent = 'Validoidaan…';
  try {
    const r = await api('jobs/' + id + '/export', { mesh: s, ...active()?.bindings[s] });
    const href = URL.createObjectURL(await r.blob());
    const link = document.createElement('a');
    link.href = href;
    link.download = 'MetaHuman-' + id.slice(0, 8) + '-V0' + (s + 1) + '.zip';
    link.click();
    setTimeout(() => URL.revokeObjectURL(href), 30000);
    await load();
    toast('Vienti validoitu. Pura ZIP ja avaa OHJE.md.');
  } finally {
    busy = false;
    $('export').querySelector('span').textContent = 'Vie Unrealiin';
    refresh();
  }
};
let requestedState = 0,
  appliedState = 0;
async function load() {
  const request = ++requestedState;
  const data = await api('state');
  if (request < appliedState) return;
  appliedState = request;
  const previous = active();
  const historyChanged =
    dialog.open && $('historyStart') && historyKey(jobs) !== historyKey(data.jobs);
  jobs = data.jobs;
  if (previous && !active()) forgetJob(previous.id);
  if (historyChanged) showHistory();
  reference = data.reference;
  if (previous?.capture && running(previous) && active()?.status === 'done') {
    await openJob(active());
    toast('3D-pää, tekstuurit ja ilmeet valmistuivat.');
  }
  models = data.models;
  textureModels = data.textureModels;
  if (!started) {
    started = true;
    const first =
      jobs.find((j) => j.id === new URLSearchParams(location.search).get('tyo')) ||
      jobs.find((j) => j.id === localStorage.getItem('mh.job')) ||
      jobs.find((j) => running(j) || j.status === 'done');
    const query = new URLSearchParams(location.search);
    const comparison = Number(query.get('pari'));
    const hairless = query.get('hiukset') === '0';
    if (basic.enabled) {
      const resumed = jobs.find((j) => j.id === basic.id);
      if (basic.supports(resumed)) {
        basic.select(resumed.id);
        await openJob(resumed);
      } else basic.select(null);
    } else if (first) await openJob(first);
    if (query.get('animointi') === '1' && first?.capture && first.status === 'done') {
      $('motionStudio').click();
    } else if (
      first?.capture &&
      first.fit &&
      Number.isInteger(comparison) &&
      comparison >= 1 &&
      comparison <= first.fit.views.length
    ) {
      const openComparison = () => {
        if (current !== first.id || document.querySelector('dialog[open]')) return;
        modal('Sovitus kuviin · ' + title(first.fit.seed));
        compareFit(
          body,
          first,
          comparison - 1,
          hairless,
          query.get('kaula') === '1',
          Number(query.get('korva')),
          query.get('nena') === '1',
        );
      };
      if ($('render').dataset.ready === 'true') openComparison();
      else {
        const observer = new MutationObserver(() => {
          if ($('render').dataset.ready !== 'true') return;
          observer.disconnect();
          openComparison();
        });
        observer.observe($('render'), { attributes: true, attributeFilter: ['data-ready'] });
        setTimeout(() => observer.disconnect(), 60000);
      }
    }
  }
  refresh();
}
async function poll() {
  try {
    await load();
  } catch (e) {
    toast(e.message);
  }
  setTimeout(poll, jobs.some((j) => running(j) || j.textures.some(running)) ? 600 : 5000);
}

let skinPanel = false,
  pair = false,
  focused = null,
  pending = null,
  replacement = false,
  textureModels = false,
  submitting = false;
let mapListKey = '',
  currentLight = '';
const chosen = () => active()?.bindings[seed];
const displayed = () => focused || chosen();
const isBound = (m) => m && m.texture === chosen()?.texture && m.variant === chosen()?.variant;
const pngUrl = (m) => '/api/textures/' + m.texture + '/' + m.variant + '.png';
const skinTask = (j) =>
  j?.textures.find((t) => t.status === 'running' || t.status === 'stopping') ||
  j?.textures.find(running) ||
  j?.textures[0];
function resetTexture() {
  focused = pending = null;
  replacement = pair = false;
  mapListKey = '';
}
function setPanel(skin) {
  skinPanel = skin;
  if (!skin) {
    focused = null;
    pair = false;
  }
  refresh();
}
$('geoTab').onclick = () => setPanel(false);
$('skinTab').onclick = () => {
  if (!chosen() && !focused) {
    const t = active()?.textures.find((t) => t.status === 'done');
    if (t) focused = { texture: t.id, variant: 'face' };
  }
  setPanel(true);
};
$('revertSource').onclick = async () => {
  const job = active();
  if (!(await loadSource(job))) return;
  replacement = false;
  refresh();
};
$('skinSource').onclick = () => $('skinFile').click();
$('skinFile').onchange = async (e) => {
  const f = e.target.files[0];
  e.target.value = '';
  if (!f) return;
  const token = ++sourceVersion;
  const m = await api('images', f, true);
  await crop.source(m, undefined, () => token === sourceVersion);
  if (token !== sourceVersion) return;
  replacement = true;
  refresh();
};
$('newSkin').onclick = () => {
  $('noise').value = crypto.getRandomValues(new Uint32Array(1))[0];
  $('noise').focus();
  toast('Uusi siemen valittu. Paina Luo ihotekstuuri.');
};
$('quality').value = localStorage.getItem('mh.quality') === '20' ? '20' : '50';
$('quality').onchange = () => localStorage.setItem('mh.quality', $('quality').value);
$('noise').value = localStorage.getItem('mh.seed') || 42;
$('createSkin').onclick = async () => {
  const noise = Number($('noise').value);
  if (!$('noise').value || !$('noise').checkValidity() || !Number.isInteger(noise))
    return toast('Anna kokonaisluku väliltä 0–4294967295.');
  const id = current;
  submitting = true;
  refresh();
  try {
    localStorage.setItem('mh.seed', String(noise));
    const args = { mesh: seed, seed: noise, steps: Number($('quality').value) };
    if (replacement)
      Object.assign(args, { image: crop.data().image, crop: crop.data().crops.front });
    const result = await api('jobs/' + id + '/textures', args);
    if (id === current) pending = result.id;
    await load();
  } finally {
    submitting = false;
    refresh();
  }
};
$('taskAction').onclick = async () => {
  const t = skinTask(active());
  if (!t) return;
  const result = await api('textures/' + t.id + (running(t) ? '/cancel' : '/retry'), {});
  if (result.id) pending = result.id;
  await load();
};
function inspectMap(texture, variant) {
  focused = { texture, variant };
  refresh();
}
$('faceMap').onclick = () => inspectMap(displayed().texture, 'face');
$('baseMap').onclick = () => inspectMap(displayed().texture, 'base');
$('rawMap').onclick = () => inspectMap(displayed().texture, 'raw');
$('seeUV').onclick = () => {
  const m = displayed();
  const t = active().textures.find((t) => t.id === m.texture);
  modal(
    'UV-kartta · ' + m.variant + ' · ' + (t.sizes?.[m.variant]?.join(' × ') || '–') + ' · sRGB',
  );
  const im = document.createElement('img');
  im.className = 'uvMap';
  im.alt = 'Kasvojen värikartta';
  im.src = pngUrl(displayed());
  body.append(im);
};
$('png').onclick = () => {
  const m = displayed(),
    a = document.createElement('a');
  a.href = pngUrl(m);
  a.download = 'Skin-' + m.texture.slice(0, 8) + '-' + m.variant + '.png';
  a.click();
};
async function bind(m) {
  busy = true;
  refresh();
  try {
    const id = current,
      s = seed,
      selection = focused;
    await api('jobs/' + id + '/binding', { mesh: s, ...m });
    if (current === id && s === seed && selection === focused) {
      focused = null;
      pair = false;
    }
    await load();
    if (current === id && s === seed)
      toast(m ? 'Värikartta valittu · ' + title(s) : 'Alkuperäinen pinta palautettu.');
  } finally {
    busy = false;
    refresh();
  }
}
$('bind').onclick = () => bind(displayed());
$('restore').onclick = () => bind(null);
$('surfacePair').onclick = () => {
  comparing = false;
  pair = !pair;
  refresh();
};
$('lighting').onchange = () => {
  localStorage.setItem('mh.light', $('lighting').value);
  refresh();
};
$('lighting').value = localStorage.getItem('mh.light') || 'front';

function updateTextures(job, v) {
  $('geoTab').classList.toggle('active', !skinPanel);
  $('skinTab').classList.toggle('active', skinPanel);
  $('sourcePanel').hidden = skinPanel && !replacement;
  $('views').hidden = $('replace').hidden = skinPanel;
  $('revertSource').hidden = !replacement;
  $('geometryPanel').hidden = skinPanel;
  $('skinPanel').hidden = !skinPanel;
  const all = job?.textures || [];
  const completed = all.filter((t) => t.status === 'done');
  const task = skinTask(job);
  if (pending && completed.some((t) => t.id === pending) && skinPanel) {
    focused = { texture: pending, variant: 'face' };
    pending = null;
    toast('Ihotekstuuri on valmis. Valitse se vientiin.');
  }
  const map = v && !basic.plain && displayed();
  if (!map) pair = false;
  const item = completed.find((t) => t.id === map?.texture);
  const lamp = map || skinPanel ? $('lighting').value : 'studio';
  if (currentLight !== lamp) {
    currentLight = lamp;
    light(lamp);
  }
  document.querySelector('.skinTools').hidden = !map;
  const fitted = !!map && seed === job.hairSeed;
  const styled = hairEnabled && fitted && job.hasHair;
  const hasExpressions =
    fitted && !!job.performance && map.variant === 'face' && item?.face_sha256 === job.performance;
  $('hairControls').hidden = !styled && !hasExpressions;
  $('extras').hidden = !hasExpressions;
  $('hairDownload').closest('.row').hidden = !styled;
  $('hairDownload').hidden = !styled || !job.hasGroom;
  $('portraits').hidden = !styled;
  $('hair').closest('.row').hidden = !styled;
  for (const { button, angle, label } of sideViews) {
    const side = job?.viewAngles?.side > 0 ? 1 : -1;
    const value = basic.enabled ? (angle === 45 ? -90 : 90) : angle * side;
    const text = basic.enabled ? (value < 0 ? 'Vasen' : 'Oikea') : label;
    if (button.textContent !== text) button.textContent = text;
    if (button.dataset.angle !== String(value)) button.dataset.angle = String(value);
  }
  $('hair').setAttribute('aria-pressed', String(useHair));
  $('sway').setAttribute('aria-pressed', String(useMotion));
  $('sway').disabled = !useHair;
  const eyeSetting = localStorage.getItem('mh.eyes');
  const wantEyes = eyeSetting === null ? fitted || !!job?.capture : eyeSetting === 'yes';
  if ($('eyes').getAttribute('aria-pressed') !== String(wantEyes)) previewEyes(wantEyes);
  setHair(styled && useHair ? '/api/jobs/' + job.id + '/hair/locks.png' : '', useMotion).catch(() =>
    toast('Hiustekstuurin lataus epäonnistui.'),
  );
  $('surfacePair').hidden = comparing;
  document.querySelector('.skinTools').classList.toggle('refView', comparing);
  $('surfacePair').classList.toggle('active', pair);
  $('modelname').lastChild.textContent = skinPanel ? 'TOPOS-Texture · BF16' : 'TOPOS · DiT + VAE';
  if (job?.fit)
    $('modelname').lastChild.textContent =
      item?.detail && map?.variant === 'face'
        ? job.fit.views.length + ' kuvaa · ' + (item.sizes?.face?.join(' × ') || '–')
        : (job.fit.engine === 'faceanything' ? 'Face Anything · ' : 'TOPOS · ') +
          job.fit.views.length +
          ' näkymää';
  if (!skinPanel) return map;
  $('skinTarget').textContent = v ? title(seed) : 'Valitse valmis pää';
  const size = replacement ? crop.data().crops.front.size : job?.crops?.front?.size;
  $('skinResolution').textContent = size ? 'Etukuva · ' + size + ' × ' + size : 'Etukuva puuttuu';
  $('skinPhoto').hidden = !v || !job.hasSource || job.hasReference === false || replacement;
  $('skinSource').hidden = !v;
  if (!$('skinPhoto').hidden) {
    const url = '/api/jobs/' + job.id + '/reference/input';
    if ($('skinPhoto').getAttribute('src') !== url) $('skinPhoto').src = url;
  }
  $('createSkin').disabled =
    !v || !textureModels || submitting || running(task) || !(job?.hasSource || replacement);
  $('newSkin').hidden = !completed.length;
  $('skinHint').textContent = !v
    ? 'Avaa aiempi työ tai luo pää Geometria-välilehdellä.'
    : !textureModels
      ? 'Malli puuttuu. Suorita ./studio.sh texture-models ja käynnistä palvelu uudelleen.'
      : !job.hasSource && !replacement
        ? 'Valitse uusi etukuva ja rajaa kasvot.'
        : item && !isBound(map)
          ? 'Esikatselu · Valitse kartta vientiin.'
          : item?.enhancedFrom && map?.variant === 'face'
            ? '8K · Real-ESRGAN · arvioidut yksityiskohdat'
            : item?.localHead
              ? job.capture.texture === 'raw'
                ? '4K · Suora kuvaprojektio'
                : '4K · PBR · ' + job.fit.views.length + ' kuvaa'
              : item?.detail && map?.variant === 'face'
                ? '4K · ' + job.fit.views.length + ' näkymää'
                : '1024 × 1024 · sRGB · paikallinen laskenta';
  const actual = item?.sizes?.[map?.variant];
  if (v && actual && textureModels && isBound(map) && (job.hasSource || replacement)) {
    $('skinHint').textContent =
      actual.join(' × ') +
      ' px · ' +
      map.variant +
      ' · sRGB PNG' +
      (map.variant === 'raw' && job.capture
        ? ' · Projektiossa voi olla aukkoja.'
        : item.enhancedFrom && map.variant === 'face'
          ? ' · Real-ESRGAN · arvioidut yksityiskohdat'
          : '');
  }
  $('skinTask').hidden = !task || task.status === 'done';
  if (!$('skinTask').hidden) {
    const p = task.progress,
      bar = $('skinProgress');
    $('skinStage').textContent = p.stage || states[task.status];
    $('taskAction').textContent = running(task) ? 'Peruuta' : 'Yritä uudelleen';
    $('taskAction').disabled = task.status === 'stopping';
    bar.hidden = !running(task);
    if (p.step) {
      bar.max = p.steps || task.steps || 1;
      bar.value = p.step;
    } else bar.removeAttribute('value');
    $('skinTime').textContent =
      task.error ||
      [
        p.step
          ? p.step + ' / ' + (p.steps || task.steps) + (task.steps ? ' askelta' : ' aluetta')
          : '',
        task.duration.toFixed(1) + ' s',
      ]
        .filter(Boolean)
        .join(' · ');
  }
  $('skinResults').hidden = !v || !completed.length;
  for (const id of ['seeUV', 'png', 'faceMap', 'baseMap', 'rawMap']) $(id).disabled = !map;
  $('bind').disabled = busy || !map || isBound(map);
  $('bind').classList.toggle('chosen', !!isBound(map));
  $('bind').querySelector('span').textContent = isBound(map) ? 'Valittu' : 'Valitse';
  $('enhance').hidden =
    !map ||
    !!item?.enhancedFrom ||
    !!(item?.localHead && job.capture?.texture === 'raw') ||
    map.variant !== 'face';
  $('enhance').disabled = !!submitting || running(task);
  $('enhance').textContent = completed.some((t) => t.enhancedFrom === item?.id && t.mesh === seed)
    ? 'Näytä 8K-versio'
    : 'Tarkenna iho 8K-tasolle';
  $('restore').disabled = !map || busy;
  $('faceMap').classList.toggle('active', map?.variant === 'face');
  $('rawMap').classList.toggle('active', map?.variant === 'raw');
  $('baseMap').classList.toggle('active', map?.variant === 'base');
  const key = JSON.stringify([completed.map((t) => t.id), map, chosen(), seed]);
  if (mapListKey !== key) {
    mapListKey = key;
    $('maps').replaceChildren();
    completed.forEach((t, index) => {
      const b = document.createElement('button');
      b.dataset.texture = t.id;
      b.classList.toggle('active', t.id === map?.texture);
      const thumb = document.createElement('img');
      thumb.alt = '';
      thumb.src = pngUrl({ texture: t.id, variant: 'face' });
      const label = document.createElement('span');
      label.textContent = t.enhancedFrom
        ? '8K · Real-ESRGAN'
        : t.localHead && job.capture.texture === 'raw'
          ? 'Kuvaprojektio · 4K'
          : t.detail
            ? (job.fit?.views?.length || 6) + ' näkymää · 4K'
            : 'Iho ' +
              String(completed.length - index).padStart(2, '0') +
              ' · ' +
              t.steps +
              ' askelta';
      const sub = document.createElement('small');
      sub.textContent =
        t.detail || t.localHead
          ? (t.localHead ? 'Koko työ · ' : 'Jälkikäsittely · ') + Math.round(t.duration) + ' s'
          : 'Siemen ' + t.seed + ' · ' + Math.round(t.duration) + ' s';
      label.append(sub);
      b.append(thumb, label);
      if (t.id === chosen()?.texture)
        b.insertAdjacentHTML('beforeend', '<i data-lucide="check"></i>');
      b.onclick = () => inspectMap(t.id, t.id === chosen()?.texture ? chosen().variant : 'face');
      $('maps').append(b);
    });
    refreshIcons();
  }
  return map;
}
function previewEyes(on) {
  $('eyes').setAttribute('aria-pressed', String(on));
  toggleEyes(on);
}
let useHair = hairEnabled && localStorage.getItem('mh.hair') !== 'off';
let useMotion = hairEnabled && localStorage.getItem('mh.sway') !== 'off';
$('hair').onclick = () => {
  useHair = !useHair;
  localStorage.setItem('mh.hair', useHair ? 'on' : 'off');
  refresh();
};
$('sway').onclick = () => {
  useMotion = !useMotion;
  localStorage.setItem('mh.sway', useMotion ? 'on' : 'off');
  refresh();
};
$('fitCheck').onclick = () => {
  modal('Sovitus kuviin · ' + title(active().fit.seed));
  compareFit(body, active());
};
$('portraits').onclick = () => {
  modal('Groom · 65 000 hiusta');
  portraits(body, '/api/jobs/' + current + '/hair/');
  paragraph(
    'Blender Cycles · 96 näytettä. Renderöity samasta ihokartasta ja erillisestä Alembic-kampauksesta. Silmät ja ripset ovat arvioita.',
  );
};
$('expressions').onclick = async () => {
  modal('Paikallinen ilmetesti · 18 luuta');
  const path = '/api/jobs/' + current + '/hair/';
  try {
    await expressions(body, path, useHair);
    if (dialog.open)
      paragraph(
        'Katse, kulmat, hymy ja leuka. Vedä mallia tai aikajanaa. GLB sisältää paikallisen kasvorigin ja silmät. MetaHuman Full Rig tehdään Unrealissa.',
      );
  } catch (e) {
    if (dialog.open) paragraph('Ilmetestin avaaminen epäonnistui. ' + e.message);
  }
};
$('hairDownload').onclick = () => {
  location.href = '/api/jobs/' + current + '/hair/groom.zip';
};
previewEyes(localStorage.getItem('mh.eyes') === 'yes');
$('eyes').onclick = () => {
  const on = $('eyes').getAttribute('aria-pressed') !== 'true';
  localStorage.setItem('mh.eyes', on ? 'yes' : 'no');
  previewEyes(on);
  if (on) toast('Silmät ovat katselimen arvio. Vienti säilyttää Epicin silmämateriaalit.');
};
const sideViews = [...document.querySelectorAll('[data-angle]')]
  .filter((button) => Number(button.dataset.angle))
  .map((button) => ({
    button,
    angle: Math.abs(Number(button.dataset.angle)),
    label: button.textContent,
  }));
const basic = basicMode({
  compare() {
    modal('Vertaa kuviin');
    basicCompare(body, active(), api);
  },
  api,
  running,
  open: openJob,
  refresh,
  active,
  resumeAdvanced() {
    const previous =
      jobs.find((j) => j.id === localStorage.getItem('mh.job')) ||
      jobs.find((j) => running(j) || j.status === 'done');
    if (!current && previous) return openJob(previous);
    refresh();
  },
  async submit(id) {
    await load();
    const job = jobs.find((j) => j.id === id);
    if (!job) throw Error('Työtä ei löydy.');
    await openJob(job);
  },
});
refreshIcons();
poll();

async function saveOffline() {
  if (!active() || !active().versions.some((v) => v.seed === seed))
    return toast('Avaa valmis pää.');
  const m = displayed();
  if (m && !isBound(m)) return toast('Valitse ensin tekstuuri.');
  const currentSeed = seed;
  const capture = !!active()?.capture,
    iris = $('render').dataset.iris || '{}';
  const prefs = [+useHair, +useMotion, +($('eyes').getAttribute('aria-pressed') === 'true')].join(
    '',
  );
  const path = m ? '/api/textures/' + m.texture + '/' + seed + '/' + m.variant + '/' : asset(seed);
  async function binary(name) {
    const res = await fetch(name.startsWith('/') ? name : path + name);
    if (!res.ok) throw Error('Mallin lukeminen epäonnistui.');
    const data = new Uint8Array(await res.arrayBuffer());
    let str = '';
    for (let i = 0; i < data.length; i += 16384)
      str += String.fromCharCode(...data.subarray(i, i + 16384));
    return btoa(str);
  }
  const [template, glb, edges, hair] = await Promise.all([
    fetch('/static/viewer.html').then((r) => {
      if (!r.ok) throw Error('Katselinta ei löydy.');
      return r.text();
    }),
    binary('preview.glb'),
    binary('edges.bin'),
    hairEnabled && m && active().hasHair && currentSeed === active().hairSeed
      ? binary('/api/jobs/' + current + '/hair/locks.png')
      : '',
  ]);
  const html = template
    .replace(
      'id="render"',
      'id="render" data-capture="' +
        capture +
        '" data-iris="' +
        iris.replaceAll('"', '&quot;') +
        '"',
    )
    .replace('@@MODEL@@', glb)
    .replace('@@EDGES@@', edges)
    .replace('@@HAIR@@', hair)
    .replace('@@PREFS@@', prefs)
    .replace('@@EYES@@', m ? '' : 'hidden');
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([html], { type: 'text/html;charset=utf-8' }));
  a.download = 'MetaHuman-V0' + (currentSeed + 1) + '.html';
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 30000);
  toast('Avaa ladattu HTML selaimessa. Katselu toimii ilman verkkoyhteyttä.');
}
$('offline').onclick = saveOffline;

$('capture').onclick = () => {
  modal('Tarkka 3D-pää');
  addDialogPhotos = capture(body, active(), seed, api, async (id) => {
    dialog.close();
    await load();
    await openJob(jobs.find((j) => j.id === id));
  });
};
$('downloadHead').onclick = () => {
  modal('Lataa 3D-malli');
  downloads(body, active());
};
$('motionStudio').onclick = async () => {
  modal('Animointi');
  try {
    await animation(body, active());
  } catch (e) {
    if (dialog.open && body.querySelector('.motion')) {
      body.replaceChildren();
      paragraph('Animoinnin avaaminen epäonnistui. ' + e.message);
    }
  }
};
$('animateHead').onclick = async () => {
  modal('Ilmeet · 51 ARKit-muotoa');
  try {
    await expressions51(body, active());
  } catch (e) {
    if (dialog.open) {
      body.replaceChildren();
      paragraph('Mallin lataus epäonnistui. ' + e.message);
    }
  }
};

$('enhance').onclick = async () => {
  const job = active(),
    source = displayed().texture;
  const found = job.textures.find(
    (t) => t.status === 'done' && t.enhancedFrom === source && t.mesh === seed,
  );
  if (found) return inspectMap(found.id, 'face');
  submitting = true;
  refresh();
  try {
    const r = await api('jobs/' + job.id + '/enhance/' + seed + '/' + source, {});
    if (current === job.id) pending = r.id;
    await load();
  } finally {
    submitting = false;
    refresh();
  }
};
