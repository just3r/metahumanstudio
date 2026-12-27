import { hqViews } from './hqviews.js';
import { url } from './heads.js';
const $ = (id) => document.getElementById(id);
const key = 'mh.basic.job';

// OBJ and GLB use capture V01. Require that exact binding for Unreal too.
function resolution(job) {
  const b = job.bindings[0];
  if (job.selected !== 0 || b?.variant !== 'face' || !job.captureTexture) return;
  const hd = job.textures.find((t) => t.mesh === 0 && t.enhancedFrom === job.captureTexture);
  if (b.texture === job.captureTexture) return 4096;
  if (b.texture === hd?.id) return 8192;
}

export function basicMode({
  api,
  compare,
  running,
  open,
  refresh,
  submit,
  active,
  resumeAdvanced,
}) {
  const params = new URLSearchParams(location.search);
  let enabled =
    (!params.has('tyo') || params.get('mode') === 'basic') &&
    params.get('mode') !== 'advanced' &&
    !params.has('animointi') &&
    !params.has('pari');
  let id = enabled ? params.get('tyo') || sessionStorage.getItem(key) : null;
  let locked = false,
    plain = false,
    slot = 0;
  const photos = [null, null, null];
  $('history').insertAdjacentHTML(
    'afterend',
    `<div class="seg" id="modes" aria-label="Työtila">
 <button id="basicMode">Basic</button><button id="advancedMode">Advanced</button></div>`,
  );
  document.querySelector('main').insertAdjacentHTML(
    'beforebegin',
    `
 <div id="basicStart" hidden><div class="basicForm">
 <small>3 KUVAA &nbsp; / &nbsp; MAKSIMI &nbsp; / &nbsp; 8K PBR</small>
 <h1>Luo 3D-pää kuvista</h1>
 <p>Lisää etukuva. Lisää sivukuvat itse tai luo puuttuvat profiilit. Käytä samaa ilmettä ja tasaista valoa.</p>
 <input hidden type="file" multiple id="basicFiles" accept="image/png,image/jpeg,image/webp">
 <div id="photoSlots"></div>
 <button id="chooseThree" class="quiet"><i data-lucide="image-plus"></i>Valitse kuvat tai pudota ne tähän</button>
 <p class="basicHint">Liitä kuva leikepöydältä painamalla ${/Mac/.test(navigator.platform) ? '⌘V' : 'Ctrl+V'}.</p>
 <div id="basicHQ"></div><div role="status" id="basicNote"></div>
 <button class="primary" id="buildBasic"><i data-lucide="box"></i>Luo 3D-malli</button>
 <p class="basicHint">Kuvajärjestys on vapaa. Face Anything · ei-kaupalliseen käyttöön.</p>
 </div></div>`,
  );
  $('versions').insertAdjacentHTML(
    'beforebegin',
    `
 <div id="basicResult" hidden>
 <div class="basicActions">
 <button id="basicNew">Uusi työ</button>
 <div class="seg"><button id="plainView">Geometria</button><button id="skinView">Tekstuuri</button><button id="basicCompare">Vertaa kuviin</button></div>
 <button id="basicEdit">Muokkaa Advancedissa</button></div>
 <div class="basicExports">
 <button id="basicObj"><i data-lucide="box"></i>3D-malli <small>OBJ · ZIP</small></button>
 <button id="basicGlb"><i data-lucide="palette"></i>Malli + tekstuuri <small></small></button>
 <button id="basicUE" class="primary"><i data-lucide="package-open"></i>Vie Unrealiin <small>ZIP</small></button>
 </div><div id="basicInfo" role="status"></div></div>`,
  );

  const progressPhotos = document.createElement('div');
  progressPhotos.id = 'basicProgressPhotos';
  $('progress').prepend(progressPhotos);

  function layout() {
    document.body.classList.toggle('basic', enabled);
    document.body.classList.toggle('basicInput', enabled && !id);
    $('viewport').classList.remove('expanded');
    $('basicStart').hidden = !enabled || !!id;
    for (const [name, on] of [
      ['basicMode', enabled],
      ['advancedMode', !enabled],
    ]) {
      $(name).classList.toggle('active', on);
      $(name).setAttribute('aria-pressed', String(on));
    }
  }
  function supports(job) {
    return (
      job?.capture?.photos.length === 3 &&
      job.capture.quality === 'max' &&
      job.capture.texture === 'pbr'
    );
  }
  function select(value) {
    id = value;
    plain = false;
    if (id) sessionStorage.setItem(key, id);
    else sessionStorage.removeItem(key);
    layout();
  }
  function advanced() {
    enabled = false;
    history.replaceState(null, '', location.pathname + '?mode=advanced');
    layout();
    resumeAdvanced();
  }
  $('advancedMode').onclick = $('basicEdit').onclick = advanced;
  $('basicMode').onclick = () => {
    if (!enabled) {
      enabled = true;
      history.replaceState(null, '', location.pathname);
      select(active()?.id === id ? id : null);
      refresh();
    }
  };
  $('basicNew').onclick = () => {
    const job = active();
    const retry = job?.id === id && ['cancelled', 'failed'].includes(job.status);
    select(null);
    photos.fill(null);
    if (retry) photos.splice(0, 3, ...job.capture.photos);
    draw();
    refresh();
  };
  const slots = ['Vasen', 'Edestä', 'Oikea'].map((label, i) => {
    const b = document.createElement('button');
    b.innerHTML = `<svg viewBox="0 0 100 110" fill="none" stroke="currentColor" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
 <g transform="${i === 2 ? 'translate(100 0) scale(-1 1)' : ''}">
 ${i === 1 ? '<path d="M22 51C14 2 86 2 78 51Q88 45 80 65L76 67Q72 82 56 91Q50 94 44 91Q28 82 24 67L20 65Q12 45 22 51ZM32 48Q37 45 43 48M57 48Q63 45 68 48M50 53L47 63H52M42 74Q50 76 58 74M33 83L31 99M67 83L69 99"/>' : '<path d="M65 99L65 80Q82 62 79 38C75 6 30 5 24 37L24 48L15 63L24 65L23 73L27 75L24 78L27 88Q29 92 43 89L46 99M43 89L55 83M32 47L41 49M58 53C69 43 68 64 58 67"/>'}
 </g></svg><img hidden alt=""><span></span>`;
    b.dataset.label = label;
    b.dataset.index = i;
    b.onclick = () => pick(i);
    $('photoSlots').append(b);
    return b;
  });
  const input = $('basicFiles');
  function pick(i) {
    slot = i;
    input.click();
  }
  $('chooseThree').onclick = () => pick(Math.max(0, photos.indexOf(null)));
  input.onchange = () => {
    const files = Array.from(input.files);
    input.value = '';
    add(files, photos.every(p => !p) && files.length === 1 ? 1 : slot);
  };
  const generated = new Set();
  const hq = hqViews($('basicHQ'), api, () => photos.filter(Boolean),
    value => { locked = value; draw(); },
    images => {
      for (const m of images) {
        const wanted = (m.hqhead || m.slotKey) === 'left90' ? 0 : 2;
        const i = photos[wanted] ? photos.indexOf(null) : wanted;
        photos[i] = { image:m.id, crop:null };
        if (m.hqhead) generated.add(m.id);
      }
      draw();
    }, true);
  function draw(note = '') {
    hq(locked);
    const count = photos.filter(Boolean).length;
    slots.forEach((b, i) => {
      const img = b.querySelector('img');
      img.hidden = !photos[i];
      if (photos[i]) img.src = '/api/images/' + photos[i].image + '/small.png';
      else img.removeAttribute('src');
      b.querySelector('svg').style.visibility = photos[i] ? 'hidden' : '';
      b.querySelector('span').textContent = photos[i]
        ? (generated.has(photos[i].image) ? 'HQ-Head · vaihda' : 'Vaihda kuva ' + (i + 1))
        : '＋ ' + b.dataset.label;
      b.disabled = locked;
    });
    $('chooseThree').disabled = $('history').disabled = $('advancedMode').disabled = locked;
    $('buildBasic').disabled = locked || count !== 3;
    $('basicNote').textContent =
      note || (count === 3 ? '3 / 3 kuvaa · Valmis tarkistukseen' : count + ' / 3 kuvaa');
  }
  async function add(files, index) {
    if (locked || id || !files.length) return;
    if (files.length === 1 && photos.every(p => !p) && index == null) index = 1;
    const free = photos.flatMap((p, i) => (p ? [] : [i]));
    const targets = files.length === 3 ? [0, 1, 2] : files.length === 1 ? [index ?? free[0]] : free;
    if (files.length > targets.length || targets[0] == null)
      return draw('Valitse kolme kuvaa tai vaihda yksittäinen kuva napsauttamalla sitä.');
    // An interrupted replacement must not leave a mix of old and new photos ready to run.
    if (files.length === 3) photos.fill(null);
    locked = true;
    draw('Ladataan kuvia…');
    let note = '';
    try {
      for (const [i, file] of files.entries()) {
        const meta = await api('images', file, true);
        if (photos[targets[i]] && !generated.has(photos[targets[i]].image)) {
          photos.forEach((p,j) => { if (p && generated.has(p.image)) photos[j] = null; });
        }
        photos[targets[i]] = { image: meta.id, crop: null };
      }
    } catch (e) {
      note = e.message;
    } finally {
      locked = false;
      draw(note);
    }
  }
  $('buildBasic').onclick = async () => {
    if (locked || photos.includes(null)) return;
    locked = true;
    draw('Tarkistetaan kuvakulmat…');
    let note = '';
    try {
      const spec = {
        photos,
        mode: 'default',
        quality: 'max',
        skin_detail: 'photo',
        texture: 'pbr',
        cleanup: true,
        refine_ears: true,
        refine_lids: true,
        match_tone: true,
        focal_length: 'auto',
        fixed_primary: false,
        fill_steps: 50,
      };
      const check = await api('heads/angles', spec);
      if (!check.complete || check.repeated?.length) {
        const angles = check.angles
          .map((a, i) => 'Kuva ' + (i + 1) + ' · ' + Math.round(a) + '°')
          .join(' / ');
        throw Error(
          angles + '. Tarvitaan ' + (check.missing.join(' ja ') || 'kolme eri kuvakulmaa') + '.',
        );
      }
      draw('Käynnistetään sovitus…');
      const result = await api('heads', spec);
      select(result.id);
      await submit(result.id);
    } catch (e) {
      note = e.message;
      if (id) {
        select(null);
        note += ' Tarkista työhistoria ennen uutta ajoa.';
      }
    } finally {
      locked = false;
      draw(note);
    }
  };
  $('plainView').onclick = () => {
    plain = true;
    refresh();
  };
  $('skinView').onclick = () => {
    plain = false;
    refresh();
  };
  $('basicCompare').onclick = compare;
  $('basicUE').onclick = () => $('export').click();
  let downloading = false;
  async function download(job, format, res) {
    if (downloading) return;
    const textured = format === 'glb';
    downloading = true;
    refresh();
    try {
      const path =
        url(job, format, textured ? 'png' : 'none') + (textured ? '&resolution=' + res : '');
      const response = await fetch(path);
      if (!response.ok) {
        const error = await response.json().catch(() => ({}));
        throw Error(error.detail || 'Vienti epäonnistui.');
      }
      const link = document.createElement('a');
      link.href = URL.createObjectURL(await response.blob());
      link.download = 'Studio-' + job.number + (textured ? '-' + res / 1024 + 'K.glb' : '-OBJ.zip');
      link.click();
      setTimeout(() => URL.revokeObjectURL(link.href), 60000);
    } finally {
      downloading = false;
      refresh();
    }
  }
  function update(job, busy) {
    busy = busy || downloading;
    const viewing = enabled && id && job?.id === id;
    $('basicResult').hidden = !viewing || running(job);
    if (!viewing) return;
    if (running(job)) {
      if (progressPhotos.dataset.job !== job.id) {
        progressPhotos.dataset.job = job.id;
        progressPhotos.replaceChildren(
          ...job.capture.photos.map((p) => {
            const img = new Image();
            img.src = '/api/images/' + p.image + '/small.png';
            img.alt = '';
            return img;
          }),
        );
      }
      const minutes = Math.floor(job.duration / 60);
      const time = minutes + ' min ' + Math.floor(job.duration % 60) + ' s';
      const p = job.progress;
      $('elapsed').textContent =
        (p.step != null ? 'Vaihe ' + p.step + ' / ' + (p.steps || 50) + ' · ' : '') + time;
      return;
    }
    const done = job.status === 'done';
    const res = done && resolution(job);
    $('basicResult').querySelector('.basicExports').hidden = !res;
    $('basicResult').querySelector('.seg').hidden = !done;
    $('basicEdit').hidden = !done;
    $('basicNew').textContent = done ? 'Uusi työ' : 'Takaisin kuviin';
    $('basicCompare').hidden = !job.fit;
    $('empty').hidden = true;
    $('plainView').classList.toggle('active', plain);
    $('skinView').classList.toggle('active', !plain);
    $('basicInfo').textContent = !done
      ? job.error || 'Työ peruutettiin.'
      : !res
        ? 'Valittu versio vaatii Advanced-viennin.'
        : busy
          ? 'Valmistellaan vientiä…'
          : (job.fit?.engine === 'faceanything' ? 'Face Anything · ' : '') +
            (job.versions[0]?.testSource ? 'Testipää · yksi kuvista on renderöity. ' : '') +
            (res === 4096 ? 'Käytössä 4K-tekstuuri. ' : '') +
            'Unreal-tuonti tehdään Editorissa paketin OHJE.md-tiedoston mukaan.';
    if (!res) return;
    $('basicGlb').querySelector('small').textContent = 'GLB · ' + res / 1024 + 'K';
    $('basicUE').disabled = busy || $('export').disabled;
    $('basicObj').disabled = $('basicGlb').disabled = busy;
    $('basicObj').onclick = () => download(job, 'obj', res);
    $('basicGlb').onclick = () => download(job, 'glb', res);
  }
  layout();
  draw();
  return {
    get enabled() {
      return enabled;
    },
    get id() {
      return id;
    },
    get plain() {
      return enabled && id && plain;
    },
    update,
    add,
    supports,
    select,
    forget(jobId) {
      if (sessionStorage.getItem(key) === jobId) sessionStorage.removeItem(key);
      if (id !== jobId) return;
      select(null);
      photos.fill(null);
      progressPhotos.replaceChildren();
      draw();
    },
    async history(job) {
      if (enabled && supports(job)) select(job.id);
      else if (enabled) {
        enabled = false;
        history.replaceState(null, '', location.pathname + '?mode=advanced');
        layout();
      }
      await open(job);
    },
  };
}
