import { hqViews } from './hqviews.js';
import * as T from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { renderFitted } from './view.js';
import { panOrbit } from './navigation.js';

export function capture(host, job, seed, api, submit) {
  host.innerHTML = `<div class="capture">
  <section class="viewGuide">
    <strong>Vapaat kuvakulmat · 1–15 kuvaa</strong>
    <p>Lisää saman henkilön kuvat missä järjestyksessä tahansa. Studio valitsee pääkuvan ja sovittaa jokaisen kuvan suunnan automaattisesti.</p>
    <div class="viewSteps"><span>Edestä</span><span>Molemmilta sivuilta</span><span>Hieman ylä- tai alaviistosta</span></div>
    <p>Yksikin kuva riittää. Tasainen valo ja sama ilme auttavat muodon ja ihon sovituksessa.</p>
    <button id="checkViews" type="button">Tarkista kuvakulmat</button>
    <output id="angleReport" aria-live="polite"></output>
  </section>
  <div id="reviewHQ"></div><input hidden type="file" id="multiFiles" multiple accept="image/png,image/jpeg,image/webp">
  <button id="dropSet"><strong>Valitse, pudota tai liitä kuvia</strong><small>JPG · PNG · WebP</small></button>
  <div class="headRow"><button id="reuseSet">Lisää avoimen työn kuvat</button><button id="clearSet">Tyhjennä</button></div>
  <div id="photoStrip"></div>
  <div id="tunePhoto" hidden>
    <canvas width="380" height="380" aria-label="Siirrä rajausta vetämällä"></canvas>
    <div><b id="photoName"></b><label>Rajaus<input type="range" min="0" max="1" step=".001" id="photoZoom"></label>
    <button id="autoPhoto">Automaattinen rajaus</button><div class="headRow"><button id="frontPhoto">Pääkuvaksi</button><button id="removePhoto">Poista</button></div></div>
  </div>
  <div class="headRow">
    <label>Kuvat<select id="captureMode"><option value="default">Muotokuvat</option><option value="scan">Skannaus</option></select></label>
    <label>Geometria<select id="captureQuality"><option value="quick">Pika</option><option value="high" selected>Tarkka</option><option value="ultra">Ultra</option><option value="max">Maksimi</option></select></label>
  </div>
  <label>Muotomalli<select id="headEngine"><option value="faceanything">Face Anything · CC BY-NC 4.0</option><option value="topos">TOPOS · aiempi malli</option></select></label>
  <div id="scanOptions" hidden><div class="headRow">
    <label>Tekstuuri<select id="projection"><option value="clean">PBR · siistitty</option><option value="pbr">PBR · ilman täyttöä</option><option value="raw">Raaka · vain väri</option></select></label>
    <label>Polttoväli<select id="focalMode"><option value="auto">EXIF tai arvio</option><option value="auto_common">Yhteinen arvio</option><option value="manual">Käsin · 35 mm vastaava</option></select></label>
  </div><label id="mmField" hidden>Polttoväli millimetreinä · yksi tai jokaiselle kuvalle välilyönnillä eroteltuna<input type="text" id="focalValues" value="85"></label>
  <p>Käytä yhtenäistä kuvasarjaa ja samaa ilmettä. Käsin rajattu ruutu käsitellään itsenäisenä kuvana.</p></div>
  <label class="usePrior"><input id="usePrior" type="checkbox"> Käytä avointa päätä ja sen ihoa pohjana</label>
  <details class="templeEdit" id="templeEdit">
    <summary>Leveys korvien yläpuolella <output id="widthValue" for="templeWidth">0 %</output></summary>
    <div id="widthPair" hidden>
      <figure><canvas id="widthSource" data-fitted-view="0/0/0" aria-label="Nykyinen leveys"></canvas><figcaption>Nykyinen</figcaption></figure>
      <figure><canvas id="widthPreview" data-fitted-view="0/0/0" aria-label="Uusi leveys"></canvas><figcaption>Esikatselu</figcaption></figure>
    </div>
    <div id="widthNote" role="status"></div>
    <input id="templeWidth" type="range" min="-10" max="6" step="1" value="0" aria-label="Ohimoiden leveyden muutos prosentteina">
    <div class="widthActions"><span>−10 %</span><button type="button" id="widthReset">Palauta 0 %</button><span>+6 %</span></div>
    <p>Säätö vaikuttaa voimakkaimmin kallon sivuilla ja vaimenee korvien kohdalla. 0 % palauttaa sovitetun leveyden.</p>
  </details>
  <div class="headRow">
    <label id="surfaceMode">Ihon yksityiskohdat<select id="skinDetail">
      <option value="classic">Perus</option><option value="photo">Pääkuvan yksityiskohdat</option>
      <option value="guide" hidden>Hiukseton AI-apukuva</option>
    </select></label>
    <label>Päälaen madallus<select id="crownMm">
      ${Array.from({ length: 11 }, (_, i) => '<option value="' + i + '">' + i + ' mm</option>').join('')}
    </select></label>
  </div>
  <label class="usePrior"><input id="refineEars" type="checkbox"> Tarkista korvien muoto vielä lopullisilla kameroilla</label>
  <label class="usePrior"><input id="refineLids" type="checkbox"> Sovita silmäluomien kaaret kuvien mukaan</label>
  <label class="usePrior"><input id="matchTone" type="checkbox"> Sovita ihon sävyt pääkuvaan</label>
  <p id="pigmentNote">Siistitty PBR-iho vähentää kuvien varjoja ja heijastuksia. Tasainen valo auttaa ihon oman sävyn erottamisessa.</p>
  <p id="guideNote" hidden>Hiukseton AI-kuva täydentää ihon pintaa ja voi tarkentaa sen sävyjä. Se voi lisätä arvioituja huokosia ja juonteita. Kasvot sovitetaan alkuperäisiin kuviin.</p>
  <details class="templeEdit"><summary>Valinnaiset kokeet</summary>
    <label class="usePrior"><input id="compact_search" type="checkbox"> Ultra · Tarkka-haku (enintään 16) ja Ultran viimeistely</label>
    <label class="usePrior"><input id="color_4k" type="checkbox"> Pidä 4K-väri myös Ultra- ja Maksimi-laadulla</label>
    <label class="usePrior"><input id="overlap_tone" type="checkbox"> Kuvien yhteisen ihoalueen sävy lineaarivalossa</label>
    <label class="usePrior"><input id="conservative_ears" type="checkbox"> Vaadi korvan ääriviivalle kaksi havaintoa</label>
    <label>Täytön askeleet<select id="fillSteps"><option>50</option><option>40</option><option>32</option></select></label>
  </details>
  <div class="fitPlan"><strong id="planTitle"></strong><p id="method"></p><p id="effective"></p></div>
  <details class="templeEdit" id="lastRun" hidden><summary>Avoimen työn toteutuneet asetukset</summary><p></p></details>
  <div id="repeatHead" hidden><button id="rebuildHead">Sovita avoin työ uudelleen kopiona</button>
  <button id="refreshLids" hidden>Päivitä luomet ja iho kopiona</button>
  <p>Kopio käyttää valittua geometrialaatua sekä työn alkuperäisiä rajauksia ja ihoasetuksia. Alkuperäinen säilyy.</p></div><div role="alert" id="captureError"></div>
  <button id="runCapture" class="primary">Luo tarkka 3D-pää</button></div>`;
  const el = (id) => host.querySelector('#' + id);
  const items = [];
  let active = 0,
    busy = false;
  const canvas = host.querySelector('canvas'),
    ctx = canvas.getContext('2d');
  const current = () => items[active];
  const saved =
    job?.capture?.photos ||
    Object.values(job?.crops || {}).map((crop) => ({ image: job.image, crop }));
  el('reuseSet').hidden = !saved.length || !job?.hasSource;
  el('usePrior').parentElement.hidden =
    !job?.versions.some((v) => v.seed === seed) || job.status !== 'done';
  const fit = (m) => Math.min(m.w, m.h);
  function draw(target, item) {
    const { meta: m, img, crop } = item;
    const c = target.getContext('2d');
    const size = target.width;
    c.fillStyle = '#111418';
    c.fillRect(0, 0, size, size);
    const s = crop?.size || Math.max(m.w, m.h);
    const x = crop?.x ?? (m.w - s) / 2,
      y = crop?.y ?? (m.h - s) / 2;
    c.drawImage(img, (-x * size) / s, (-y * size) / s, (m.w * size) / s, (m.h * size) / s);
  }
  if (job?.capture?.quality) el('captureQuality').value = job.capture.quality;
  const savedSurface = job?.capture?.skin_detail || 'classic';
  const savedCrown = job?.capture?.crown_mm || 0;
  const savedLids = job?.capture?.refine_lids || false;
  const lids = el('refineLids');
  lids.checked = job?.capture ? savedLids : true;
  lids.onchange = options;
  const savedTone = job?.capture?.match_tone || false;
  const tone = el('matchTone');
  tone.checked = job?.capture ? savedTone : true;
  tone.onchange = options;
  const savedEars = job?.capture?.refine_ears || false;
  const surface = el('skinDetail');
  const crown = el('crownMm');
  const ears = el('refineEars');
  surface.value = job?.capture ? savedSurface : 'photo';
  crown.value = String(savedCrown);
  ears.checked = job?.capture ? savedEars : true;
  const flags = ['compact_search', 'color_4k', 'overlap_tone', 'conservative_ears'];
  function loadExperiments(source) {
    for (const id of flags) el(id).checked = !!source?.[id];
    el('fillSteps').value = String(source?.fill_steps ?? 50);
  }
  loadExperiments(job?.capture);
  let trialsEdited = false;
  for (const id of [...flags, 'fillSteps'])
    el(id).addEventListener('change', () => {
      trialsEdited = true;
    });
  function experiments() {
    return {
      ...Object.fromEntries(flags.map((id) => [id, el(id).checked])),
      fill_steps: Number(el('fillSteps').value),
    };
  }
  const yes = (x) => (x ? 'kyllä' : 'ei');
  const last = job?.realized;
  if (last) {
    el('lastRun').hidden = false;
    const f = last.fill;
    const lines = [
      [
        last.profile,
        last.detail,
        'sävynsovitus ' + yes(last.tone),
        'luomet ' + yes(last.lids),
        'korvien ääriviiva ' + yes(last.ears),
      ].join(' · '),
      (last.reused_fit ? 'Sovitus kopioitu. ' : '') +
        (last.selected || '') +
        ' · erillisiä sisäisiä testikuvia ' +
        (last.internal?.length ?? 'ei tietoa'),
      last.budget ? 'Ehdokkaita ' + last.budget + ' · TOPOS 581ad9e2' : null,
      last.inherited ? 'Kopio työstä ' + last.inherited : null,
      f?.pinned ? 'Valittu kartta · ' + f.texture + ' · ' + f.variant : null,
      last.batch_reductions?.length
        ? 'GPU-muistiraja · pienennetyt erät ' + last.batch_reductions.join(', ')
        : null,
      last.fallback ? '8K-tarkennus epäonnistui. Käytössä 4K.' : null,
      !last.experts ? 'Asiantuntijamallien tulosta ei kirjattu.' : null,
      last.overlap ? 'Yhteisen ihon pisteet kuvittain ' + last.overlap.join(', ') : null,
      f?.origin
        ? [
            f.model,
            f.revision || 'versio tuntematon',
            'siemen ' + (f.seed ?? '–'),
            (f.input_size?.join(' × ') || '–') + ' → ' + (f.resolution?.join(' × ') || '–'),
            'uusia askeleita ' + f.new_steps + ', alkuperäisiä ' + (f.steps ?? '–'),
            'alkuperä ' + f.origin,
            'LoRA ' + (f.adapter || 'tuntematon'),
          ].join(' · ')
        : 'Ei kirjattua täyttöä.',
      'Asetus · ' +
        savedSurface +
        ' · sävynsovitus ' +
        yes(savedTone) +
        ' · luomet ' +
        yes(savedLids),
    ];
    el('lastRun').querySelector('p').textContent = lines.filter(Boolean).join('\n');
  }
  let guides = {};
  fetch('/static/reference-views.json')
    .then((r) => (r.ok ? r.json() : {}))
    .then((data) => {
      guides = data;
      if (surface.isConnected) options();
    })
    .catch(() => {});
  ears.onchange = options;
  const savedWidth = job?.capture?.temple_width || 0;
  const widthInput = el('templeWidth');
  let overrideWidth = false;
  widthInput.value = String(savedWidth);
  const width = () => Number(widthInput.value);
  const signed = (n) => (n > 0 ? '+' : '') + String(n).replace('-', '−') + ' %';
  const canPreview = !!(job?.capture && job.fit && job.status === 'done' && job.bindings?.[0]);
  let resources,
    paint,
    cycle = 0;
  function previewWidth() {
    el('widthValue').textContent = signed(width());
    el('widthReset').disabled = width() === 0;
    el('widthPair').hidden = !canPreview || items.length > 0;
    el('widthNote').textContent = '';
    cancelAnimationFrame(paint);
    const token = ++cycle;
    if (el('widthPair').hidden || !el('templeEdit').open) return;
    paint = requestAnimationFrame(async () => {
      const current = el('widthSource');
      const output = el('widthPreview');
      if (!current || !output) return;
      const base = '/api/heads/' + job.id;
      const target = width();
      try {
        resources ??= Promise.all([
          fetch(base + '/model?format=cameras').then((r) => r.json()),
          fetch(base + '/temples').then(async (r) => {
            if (!r.ok) throw Error();
            return new Float32Array(await r.arrayBuffer());
          }),
        ]);
        const [cameras, weights] = await resources;
        if (token !== cycle || !current.isConnected) return;
        const show = (canvas, value) =>
          renderFitted(job, 0, canvas, cameras, 0, null, {
            weights,
            current: savedWidth,
            target: value,
          });
        if (current.dataset.ready !== 'true') await show(current, savedWidth);
        if (token !== cycle || !output.isConnected) return;
        await show(output, target);
        if (token === cycle) output.dataset.percent = String(target);
      } catch {
        if (token !== cycle || !output.isConnected) return;
        resources = null;
        el('widthPair').hidden = true;
        el('widthNote').textContent = 'Leveyden esikatselua ei saatu ladattua.';
      }
    });
  }
  el('templeEdit').ontoggle = previewWidth;
  widthInput.oninput = () => {
    overrideWidth = true;
    options();
    previewWidth();
  };
  el('widthReset').onclick = () => {
    widthInput.value = '0';
    widthInput.oninput();
  };
  const photos = () => items.map((x) => ({ image: x.meta.id, crop: x.crop }));
  const chosen = () => (items.length ? photos() : job?.capture?.photos || []);
  let checked,
    preview,
    fixed = false;
  function cameraOptions() {
    const stored = !items.length && job?.capture;
    const guide = !el('surfaceMode').hidden && surface.value === 'guide';
    let focal = stored ? job.capture.focal_length : 'auto';
    if (!stored && el('captureMode').value === 'scan') {
      focal = el('focalMode').value;
      if (focal === 'manual') {
        const mm = el('focalValues')
          .value.trim()
          .split(/\s+/)
          .map((v) => Number(v.replace(',', '.')));
        focal = mm.length === 1 ? mm[0] : mm;
      }
    }
    return {
      fixed_primary: guide || (stored ? !!job.capture.fixed_primary : fixed),
      focal_length: focal ?? 'auto',
    };
  }
  const selectionKey = () => JSON.stringify([chosen(), cameraOptions()]);
  const angleText = (n) => (Math.round(n) > 0 ? '+' : '') + Math.round(n) + '°';
  function showAngles(result, report) {
    const summary = document.createElement('strong');
    summary.textContent =
      'Pääkuva ' +
      (result.primary + 1) +
      ' · Suuntien väli enintään ' +
      Math.round(result.spread) +
      '°';
    const table = document.createElement('table');
    table.setAttribute('aria-label', 'Arvioidut kuvakulmat');
    const header = table.createTHead().insertRow();
    for (const label of ['Kuva', 'Kääntö', 'Kallistus', 'Rajaus']) {
      const col = document.createElement('th');
      col.textContent = label;
      header.append(col);
    }
    const body = table.createTBody();
    result.angles.forEach((angle, i) => {
      const row = body.insertRow();
      const primary = result.primary === i;
      row.classList.toggle('primaryView', primary);
      for (const value of [
        i + 1 + (primary ? ' · Pää' : ''),
        angleText(angle),
        angleText(result.pitch[i]),
        result.pixels[i] + ' px',
      ])
        row.insertCell().textContent = value;
    });
    const advice = document.createElement('span');
    advice.textContent = result.complete
      ? 'Kasvot näkyvät edestä ja molemmilta puolilta.'
      : 'Voit jatkaa. Lisätarkkuutta voi tuoda ' + result.missing.join(' tai ') + '.';
    if (result.repeated?.length)
      advice.textContent +=
        ' Lähes sama suunta kuvissa ' +
        result.repeated.map(([a, b]) => a + 1 + ' ja ' + (b + 1)).join(', ') +
        '. Peilikuva ei tuo uutta havaintoa.';
    const hint = document.createElement('small');
    hint.textContent =
      'Kääntö kuvassa · − vasemmalle, + oikealle. Arviot tarkentuvat 3D-sovituksessa.';
    report.replaceChildren(summary, table, hint, advice);
    report.dataset.coverage = result.complete ? 'complete' : 'partial';
  }
  el('focalValues').oninput = options;
  el('checkViews').onclick = async () => {
    if (busy) return;
    busy = true;
    const selection = chosen();
    const key = selectionKey();
    checked = key;
    options();
    const report = el('angleReport');
    report.textContent = 'Mitataan kuvakulmia…';
    report.dataset.coverage = 'pending';
    try {
      const result = await api('heads/angles', { photos: selection, ...cameraOptions() });
      if (!report.isConnected || key !== selectionKey()) return;
      preview = result;
      showAngles(result, report);
      render();
    } catch (e) {
      if (!report.isConnected || key !== selectionKey()) return;
      report.textContent = e.message;
      report.dataset.coverage = 'partial';
    } finally {
      busy = false;
      if (report.isConnected) options();
    }
  };
  el('refreshLids').onclick = () => rebuild(true);
  el('rebuildHead').onclick = () => rebuild(false);
  async function rebuild(refreshLids) {
    if (busy) return;
    busy = true;
    el('rebuildHead').disabled = true;
    options();
    try {
      let change = width() === savedWidth ? '' : '&temple_width=' + width();
      change += '&engine=' + el('headEngine').value;
      change += '&' + new URLSearchParams(experiments());
      if (refreshLids) change += '&refresh_lids=true';
      if (Number(crown.value) !== savedCrown) change += '&crown_mm=' + crown.value;
      if (lids.checked !== savedLids && el('captureQuality').value !== 'quick')
        change += '&refine_lids=' + lids.checked;
      if (!tone.parentElement.hidden && tone.checked !== savedTone)
        change += '&match_tone=' + tone.checked;
      if (ears.checked !== savedEars) change += '&refine_ears=' + ears.checked;
      if (!el('surfaceMode').hidden && surface.value !== savedSurface)
        change += '&skin_detail=' + surface.value;
      const r = await api(
        'heads/' + job.id + '/rebuild?quality=' + el('captureQuality').value + change,
        {},
      );
      await submit(r.id);
    } catch (e) {
      el('captureError').textContent = e.message;
    } finally {
      busy = false;
      if (el('rebuildHead')) {
        el('rebuildHead').disabled = false;
        options();
      }
    }
  }
  const hq = hqViews(el('reviewHQ'), api, photos,
    value => { busy = value; options(); },
    images => add(images.map(m => ({image:m.id, crop:null})), true));
  function options() {
    hq(busy);
    el('repeatHead').hidden = !job?.capture || job.status !== 'done' || items.length > 0;

    const scan = el('captureMode').value === 'scan';
    const quality = el('captureQuality').value;
    const fa = el('headEngine').value === 'faceanything';
    const sameEngine = el('headEngine').value === (job?.fit?.engine || 'topos');
    el('compact_search').parentElement.hidden = fa;
    const high = quality !== 'quick';
    lids.parentElement.hidden = !high;
    const count = chosen().length;
    el('checkViews').disabled = busy || !count;
    el('checkViews').textContent =
      !items.length && count ? 'Tarkista avoimen työn kuvakulmat' : 'Tarkista kuvakulmat';
    el('rebuildHead').disabled = busy;
    const prior = !el('repeatHead').hidden;
    el('refreshLids').hidden = !(
      prior &&
      high &&
      sameEngine &&
      quality === job.capture.quality &&
      lids.checked &&
      (job.fit?.eyelid_fit || job.fit?.eyes || job.fit?.canthus)
    );
    el('refreshLids').disabled = busy;
    el('captureMode').parentElement.hidden = prior;
    el('scanOptions').hidden = prior || !scan;
    el('usePrior').parentElement.hidden =
      prior || !job?.versions.some((v) => v.seed === seed) || job.status !== 'done';
    const advanced = quality === 'ultra' || quality === 'max';
    const pbr = prior
      ? job.capture.texture === 'pbr' && job.capture.cleanup !== false
      : !scan || el('projection').value === 'clean';
    tone.parentElement.hidden = !pbr;
    el('pigmentNote').hidden = !pbr;
    const first = chosen()[0];
    const area = guides[first?.image]?.area;
    const matches = area && ['x', 'y', 'size'].every((k) => area[k] === first.crop?.[k]);
    surface.querySelector('[value=guide]').hidden = !(
      matches ||
      (prior && savedSurface === 'guide')
    );
    el('surfaceMode').hidden = !advanced || !pbr;
    el('guideNote').hidden = el('surfaceMode').hidden || surface.value !== 'guide';
    if (checked && checked !== selectionKey()) {
      checked = preview = null;
      el('angleReport').replaceChildren();
    }
    const primary = cameraOptions().fixed_primary ? 0 : preview?.primary;
    el('photoStrip')
      .querySelectorAll('button')
      .forEach((b, i) => {
        b.classList.toggle('chosenView', i === primary);
        b.lastChild.textContent = (items[i]?.meta.hqhead ? 'AI · ' : '') + (i === primary ? 'Pää · ' + (i + 1) : String(i + 1));
      });
    el('frontPhoto').textContent = fixed && !active ? 'Valitse autom.' : 'Pääkuvaksi';
    el('frontPhoto').disabled = busy || !el('guideNote').hidden;
    el('removePhoto').disabled = busy;
    el('autoPhoto').disabled = busy;
    el('photoZoom').disabled = busy;
    const trial = experiments();
    const compact = !fa && quality === 'ultra' && trial.compact_search;
    const amount =
      quality === 'quick'
        ? 2
        : quality === 'high' || compact
          ? count
            ? 8 + 4 * Math.min(2, count - 1)
            : '8–16'
          : quality === 'ultra'
            ? count
              ? count > 1
                ? 128
                : 64
              : '64–128'
            : count
              ? count > 1
                ? 256
                : 128
              : '128–256';
    const label = { quick: 'Pika', high: 'Tarkka', ultra: 'Ultra', max: 'Maksimi' }[quality];
    el('planTitle').textContent =
      label +
      (fa ? ' · Face Anything' : ' · ' + amount + ' malliehdokasta') +
      (pbr && high ? (advanced && !trial.color_4k ? ' · 8K-iho' : ' · 4K-iho') : '');
    el('planTitle').parentElement.classList.toggle('advanced', advanced);

    el('mmField').hidden = el('focalMode').value !== 'manual';
    el('usePrior').parentElement.lastChild.textContent =
      scan && el('projection').value !== 'clean'
        ? ' Käytä avoimen työn geometriaa pohjana'
        : ' Käytä avointa päätä ja sen ihoa pohjana';
    el('method').textContent = advanced
      ? 'Vertailee muotoa, perspektiiviä ja valaistusta. Säilyttää parhaan hyväksytyn pinnan. ' +
        (quality === 'max' ? 'Pisin ajo.' : 'Varaa useita minuutteja.') +
        (count && count < 3 ? ' Syvyys jää osin arvioksi.' : '')
      : high
        ? 'Monivaiheinen sovitus tarkentaa silmät, nenän, suun, korvat ja kaulan.'
        : 'Nopea sovitus käyttää suoraa kuvaprojektiota. Peittoon jäävien pintojen väri on arvio.';
    if (fa)
      el('method').textContent =
        'Syvyyskartat sovitetaan yhteiseen 3D-päähän. Piiloon jäävät alueet täydennetään pohjaverkosta.';
    const sameFit =
      prior &&
      sameEngine &&
      quality === job.capture.quality &&
      trial.compact_search === !!job.capture.compact_search &&
      trial.conservative_ears === !!job.capture.conservative_ears;
    const widthOnly = sameFit && width() !== savedWidth;
    if (widthOnly) {
      el('planTitle').textContent = 'Leveys korvien yläpuolella · ' + signed(width());
      el('method').textContent =
        'Kopio säilyttää kasvojen sovituksen ja kamerat. Iho ja ilmeet sovitetaan uuteen muotoon.';
    }
    el('rebuildHead').textContent = widthOnly
      ? 'Tallenna leveys kopiona'
      : 'Sovita avoin työ uudelleen kopiona';
    if (
      sameFit &&
      ((!el('surfaceMode').hidden && surface.value !== savedSurface) ||
        Number(crown.value) !== savedCrown ||
        (high && lids.checked !== savedLids) ||
        (pbr && tone.checked !== savedTone) ||
        ears.checked !== savedEars)
    ) {
      el('planTitle').textContent = 'Kopio nykyisestä sovituksesta';
      el('method').textContent =
        'Kamerat ja rajaukset säilyvät. Iho ja ilmeet lasketaan uudelleen. Leveyden esikatselu näyttää vain ohimosäädön.';
      el('rebuildHead').textContent = 'Tallenna muutokset kopiona';
    }
    const inherited = prior ? 'Peritty valinta ' + savedSurface + ' · ' : '';
    const detail = el('surfaceMode').hidden ? 'classic' : surface.value;
    const pinned = prior ? last?.fill?.pinned : el('usePrior').checked && job?.bindings?.[seed];
    const fill =
      pinned && pbr
        ? 'Avoimen pään sidottu väri · 0 uutta askelta'
        : pbr && high
          ? 'Qwen-Image-Edit-2511 · 6f3ccc0b · TOPOS LoRA · siemen 2 · CFG 1,2 · ' +
            trial.fill_steps +
            ' askelta' +
            (prior ? ' (0 jos sama tarkistettu täyttö on tallessa)' : '')
          : 'Ei Qwen-täyttöä';
    el('effective').textContent =
      (fa ? 'Face Anything · 504 px · ' : 'TOPOS 581ad9e2 · ') +
      inherited +
      'käytössä ' +
      detail +
      ' · sävynsovitus ' +
      yes(pbr && tone.checked) +
      ' · luomet ' +
      yes(high && lids.checked) +
      ' · korvat ' +
      yes(ears.checked) +
      ' · ' +
      fill +
      (compact ? ' · Ultran viimeistely' : '') +
      (trial.overlap_tone && pbr ? ' · yhteisen ihon sävy' : '') +
      (trial.conservative_ears && ears.checked ? ' · varovainen korvarajaus' : '') +
      (advanced && pbr && !trial.color_4k ? ' · 4K jos tarkennus epäonnistuu' : '');
    el('runCapture').hidden = prior;
    el('runCapture').textContent = busy
      ? 'Käsitellään…'
      : 'Luo 3D-pää · ' + label + ' · ' + items.length + ' / 15';
    el('runCapture').disabled = busy || items.length < (scan ? 2 : 1);
    el('clearSet').disabled = !items.length || busy;
    el('dropSet').disabled = el('reuseSet').disabled = busy || items.length >= 15;
  }
  function render() {
    if (items.length && surface.value === 'guide') {
      const area = guides[items[0].meta.id]?.area;
      if (!area || ['x', 'y', 'size'].some((k) => area[k] !== items[0].crop?.[k]))
        surface.value = 'photo';
    }
    previewWidth();
    active = Math.max(0, Math.min(active, items.length - 1));
    el('photoStrip').replaceChildren();
    items.forEach((item, i) => {
      const b = document.createElement('button');
      b.classList.toggle('active', i === active);
      const thumb = document.createElement('canvas');
      thumb.width = thumb.height = 120;
      draw(thumb, item);
      b.append(thumb, document.createElement('span'));
      b.onclick = () => {
        active = i;
        render();
      };
      el('photoStrip').append(b);
    });
    el('tunePhoto').hidden = !items.length;
    if (items.length) {
      const item = current(),
        m = item.meta;
      el('photoName').textContent =
        'Kuva ' + (active + 1) + ' · ' + (item.crop ? item.crop.size + ' px' : 'automaattinen');
      el('photoZoom').value = item.crop ? 1 - item.crop.size / fit(m) : 0;
      draw(canvas, item);
    }
    options();
  }
  async function add(list, stored = false) {
    if (busy) return;
    busy = true;
    options();
    el('captureError').textContent = '';
    try {
      for (const f of list) {
        if (items.length >= 15) throw Error('Työhön voi lisätä enintään 15 kuvaa.');
        const meta = stored
          ? await api('images/' + f.image + '/meta.json')
          : await api('images', f, true);
        const img = new Image();
        img.src = '/api/images/' + meta.id + '/small.png';
        await img.decode();
        if (!items.length && job?.capture) {
          if (!overrideWidth) widthInput.value = '0';
          surface.value = 'photo';
          if (!trialsEdited) loadExperiments(null);
          crown.value = '0';
          ears.checked = true;
          tone.checked = true;
          lids.checked = true;
        }
        items.push({ meta, img, crop: stored ? f.crop : null });
        active = items.length - 1;
        render();
      }
    } catch (e) {
      el('captureError').textContent = e.message;
    } finally {
      busy = false;
      render();
    }
  }
  function move(x, y, n) {
    const a = current(),
      m = a.meta;
    n = Math.max(64, Math.min(fit(m), Math.round(n)));
    a.crop = {
      x: Math.round(Math.max(0, Math.min(m.w - n, x))),
      y: Math.round(Math.max(0, Math.min(m.h - n, y))),
      size: n,
    };
    render();
  }
  el('photoZoom').oninput = (e) => {
    const a = current(),
      m = a.meta,
      s = fit(m) * (1 - e.target.value);
    const c = a.crop || m.crop;
    move(c.x + (c.size - s) / 2, c.y + (c.size - s) / 2, s);
  };
  canvas.onpointerdown = (e) => {
    if (busy) return;
    canvas.setPointerCapture(e.pointerId);
    const { x, y, size } = current().crop || current().meta.crop;
    const scale = size / canvas.getBoundingClientRect().width;
    canvas.onpointermove = (b) =>
      move(x + (e.clientX - b.clientX) * scale, y + (e.clientY - b.clientY) * scale, size);
  };
  canvas.onlostpointercapture = () => (canvas.onpointermove = null);
  el('autoPhoto').onclick = () => {
    current().crop = null;
    render();
  };
  function editFocalList(remove) {
    const field = el('focalValues');
    const values = field.value.trim().split(/\s+/);
    if (values.length !== items.length || values.length < 2) return;
    const [lens] = values.splice(active, 1);
    if (!remove) values.unshift(lens);
    field.value = values.join(' ');
  }
  el('frontPhoto').onclick = () => {
    fixed = !(fixed && !active);
    editFocalList(false);
    items.unshift(items.splice(active, 1)[0]);
    active = 0;
    render();
  };
  function restoreOptions() {
    loadExperiments(job?.capture);
    if (!overrideWidth) widthInput.value = String(savedWidth);
    surface.value = job?.capture ? savedSurface : 'photo';
    crown.value = String(savedCrown);
    ears.checked = job?.capture ? savedEars : true;
    lids.checked = job?.capture ? savedLids : true;
    tone.checked = job?.capture ? savedTone : true;
  }
  el('removePhoto').onclick = () => {
    if (!active) fixed = false;
    editFocalList(true);
    items.splice(active, 1);
    if (!items.length) restoreOptions();
    render();
  };
  el('reuseSet').onclick = async () => {
    if (!items.length)
      el('usePrior').checked =
        !!job?.versions.some((v) => v.seed === seed) && job.status === 'done';
    await add(saved, true);
  };
  el('clearSet').onclick = () => {
    items.length = 0;
    fixed = false;
    restoreOptions();
    el('usePrior').checked = false;
    render();
  };
  el('dropSet').onclick = () => el('multiFiles').click();
  el('multiFiles').onchange = (e) => {
    add([...e.target.files]);
    e.target.value = '';
  };
  el('dropSet').ondragover = (e) => e.preventDefault();
  el('dropSet').ondrop = (e) => {
    e.preventDefault();
    add([...e.dataTransfer.files]);
  };
  host.querySelectorAll('select,input[type=checkbox]').forEach((s) => (s.onchange = options));
  el('runCapture').onclick = async () => {
    if (busy) return;
    const spec = {
      photos: photos(),
      ...experiments(),
      ...cameraOptions(),
      mode: el('captureMode').value,
      engine: el('headEngine').value,
      quality: el('captureQuality').value,
      temple_width: width(),
      crown_mm: Number(crown.value),
      match_tone: tone.checked && !tone.parentElement.hidden,
      refine_ears: ears.checked,
      refine_lids: lids.checked && el('captureQuality').value !== 'quick',
      skin_detail: el('surfaceMode').hidden ? 'classic' : surface.value,
    };
    if (el('usePrior').checked && !el('usePrior').parentElement.hidden)
      Object.assign(spec, { parent: job.id, seed });
    if (spec.mode === 'scan') {
      const tex = el('projection').value;
      if (tex === 'raw') spec.texture = 'raw';
      else spec.cleanup = tex === 'clean';
    }
    busy = true;
    options();
    try {
      const r = await api('heads', spec);
      await submit(r.id);
    } catch (e) {
      el('captureError').textContent = e.message;
    } finally {
      busy = false;
      if (host.querySelector('#runCapture')) options();
    }
  };
  render();
  return add;
}

export function url(job, format, texture = 'png', arkit = false) {
  return (
    '/api/heads/' +
    job.id +
    '/model?format=' +
    format +
    '&texture=' +
    texture +
    (arkit ? '&blendshapes=arkit' : '')
  );
}

export function downloads(host, job) {
  host.innerHTML = `<div class="downloadSet"><p>Lataa tämän sovituksen alkuperäinen tulos. Uudet tiedostomuodot valmistellaan paikallisesti ensimmäisen latauksen yhteydessä.</p>
  <div class="headRow"><label>Materiaali<select id="downloadTex"><option value="png">PNG · häviötön</option><option value="jpg">JPG · kevyt</option><option value="none">Ei tekstuuria</option></select></label>
  <label>GLB-ilmeet<select id="downloadRig"><option value="arkit">51 ARKit-muotoa</option><option value="none">Neutraali pää</option></select></label></div>
  <div class="assets"></div><p>Valitse Blenderiin GLB, jos haluat mukaan silmät ja hampaat. MetaHuman-paketti sisältää pään sovituspinnan. Unrealin tuontiskriptit saat pääsivun Vie Unrealiin -painikkeesta.</p></div>`;
  const hi = job.textures.find((t) => t.enhancedFrom === job.captureTexture && t.status === 'done');
  if (hi) {
    const select = document.createElement('select');
    select.id = 'exportSize';
    select.innerHTML =
      '<option value="8192">8K · tarkennettu</option><option value="4096">4K · alkuperäinen</option>';
    const label = document.createElement('label');
    label.append('Ihon tarkkuus', select);
    host.querySelector('.assets').before(label);
  }
  function update() {
    const links = host.querySelector('.assets');
    links.replaceChildren();
    for (const [kind, title, desc] of [
      ['glb', 'GLB', 'Silmät ja hampaat'],
      ['obj', 'OBJ + MTL', 'Neutraali pinta · ZIP'],
      ['metahuman', 'MetaHuman', 'FBX · ZIP'],
      ['cameras', 'Kamerat', 'JSON'],
      ['fbx', 'Kamerat', 'FBX'],
    ]) {
      const a = document.createElement('a');
      a.href = url(
        job,
        kind,
        host.querySelector('#downloadTex').value,
        kind === 'glb' && host.querySelector('#downloadRig').value === 'arkit',
      );
      if (
        hi &&
        host.querySelector('#exportSize').value === '8192' &&
        !['cameras', 'fbx'].includes(kind)
      )
        a.href += '&resolution=8192';
      a.download = '';
      if (!['cameras', 'fbx'].includes(kind)) {
        const tex =
          hi && host.querySelector('#exportSize').value === '8192'
            ? hi
            : job.textures.find((t) => t.id === job.captureTexture);
        const format = host.querySelector('#downloadTex').value;
        const id = job.versions.find((v) => v.seed === 0)?.sha?.slice(0, 8);
        const color =
          format === 'none'
            ? 'ei väriä'
            : 'face · ' + (tex?.sizes?.face?.join(' × ') || '–') + ' · ' + format.toUpperCase();
        a.textContent = title;
        a.title = 'V01 · ' + id + ' · ' + color;
        a.dataset.info = a.title;
      }
      a.innerHTML = '<b>' + title + '</b><span>' + desc + ' ↓</span>';
      if (a.dataset.info) a.lastChild.textContent = desc + ' · ' + a.dataset.info + ' ↓';
      links.append(a);
    }
  }
  host.querySelectorAll('select').forEach((s) => (s.onchange = update));
  update();
}

export async function expressions51(host, job) {
  host.innerHTML = `<div class="morphs"><div id="faceStage"><span>Valmistellaan 3D-mallia…</span></div>
    <div class="sliders"><div class="headRow"><button id="reset51">Nollaa</button><button id="demo51">Hymy</button><button id="blink51">Räpäytä</button></div>
    <div id="targets"></div></div></div>`;
  const stage = host.querySelector('#faceStage'),
    panel = host.querySelector('#targets'),
    dialog = host.closest('dialog');
  const file = await new GLTFLoader().loadAsync(url(job, 'glb', 'jpg', true));
  if (!dialog.open || !stage.isConnected) return;
  const renderer = new T.WebGLRenderer({ antialias: true, alpha: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 1.5));
  stage.replaceChildren(renderer.domElement);
  const scene = new T.Scene(),
    camera = new T.PerspectiveCamera(26, 1, 0.005, 5);
  camera.position.set(0, 0.054, 0.635);
  const controls = new OrbitControls(camera, renderer.domElement);
  panOrbit(controls);
  controls.target.set(0, 0.054, 0.036);
  controls.minDistance = 0.19;
  controls.maxDistance = 1.6;
  controls.update();
  scene.add(file.scene, new T.HemisphereLight(0xfff8f3, 0xe7eeff, 1.29));
  const key = new T.DirectionalLight(0xfff4e8, 1.72),
    fill = new T.DirectionalLight(0xd0e2ff, 0.68);
  key.position.set(-0.65, 0.91, 1.15);
  fill.position.set(1, 0.26, 0.6);
  scene.add(key, fill);
  const meshes = [];
  file.scene.traverse((m) => {
    if (m.isMesh && m.morphTargetDictionary) meshes.push(m);
  });
  function render() {
    renderer.render(scene, camera);
  }
  const ro = new ResizeObserver(() => {
    camera.aspect = stage.clientWidth / stage.clientHeight;
    camera.updateProjectionMatrix();
    renderer.setSize(stage.clientWidth, stage.clientHeight);
    render();
  });
  ro.observe(stage);
  controls.addEventListener('change', render);
  const sliders = {};
  function apply(name, v) {
    for (const m of meshes) m.morphTargetInfluences[m.morphTargetDictionary[name]] = v;
    sliders[name].value = v;
  }
  for (const name of Object.keys(meshes[0].morphTargetDictionary)) {
    const label = document.createElement('label');
    const input = document.createElement('input');
    input.type = 'range';
    input.min = 0;
    input.max = 1;
    input.step = 0.01;
    input.value = 0;
    input.oninput = () => {
      apply(name, Number(input.value));
      render();
    };
    sliders[name] = input;
    label.append(name, input);
    panel.append(label);
  }
  function reset() {
    for (const name of Object.keys(sliders)) apply(name, 0);
  }
  host.querySelector('#reset51').onclick = () => {
    reset();
    render();
  };
  host.querySelector('#demo51').onclick = () => {
    reset();
    for (const side of ['Left', 'Right']) {
      apply('mouthSmile' + side, 0.61);
      apply('cheekSquint' + side, 0.35);
      apply('eyeSquint' + side, 0.18);
    }
    apply('jawOpen', 0.15);
    render();
  };
  host.querySelector('#blink51').onclick = () => {
    const start = performance.now();
    function blink(now) {
      if (!dialog.open || !stage.isConnected) return;
      const t = (now - start) / 650;
      for (const side of ['Left', 'Right'])
        apply('eyeBlink' + side, Math.max(0, Math.min(1, Math.sin(t * Math.PI) * 1.5)));
      render();
      if (t < 1) requestAnimationFrame(blink);
    }
    requestAnimationFrame(blink);
  };
  dialog.addEventListener(
    'close',
    () => {
      ro.disconnect();
      controls.dispose();
      for (const m of meshes) {
        for (const val of Object.values(m.material))
          if (val?.isTexture) {
            val.dispose();
            val.image?.close?.();
          }
        m.geometry.dispose();
        m.material.dispose();
      }
      renderer.dispose();
      renderer.forceContextLoss();
    },
    { once: true },
  );
}
