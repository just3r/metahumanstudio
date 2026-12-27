import { showReference } from './face/reference.js';
import { renderFitted } from './view.js';

// All layers of one camera use the same pixel frame. Wipe across the actual reference.
export function compareFit(
  host,
  job,
  initial = 0,
  hairless = false,
  neck = false,
  earIndex = 0,
  nose = false,
) {
  host.innerHTML = `<section class="fitCheck">
 <div class="renderTabs" id="viewTabs"></div>
 <div id="viewUse" hidden></div>
 <div id="compareSource" hidden>
   <div role="group" aria-label="Rajaus" id="pairRegion"><button id="faceRegion">Kasvot</button><button id="noseRegion" hidden>Nenä</button><button id="neckRegion">Kaula</button><button id="ear1" hidden>Korva</button><button id="ear2" hidden>Korva 2</button></div>
   <div role="group" aria-label="Vertailukuva" id="pairPhoto"><button id="realReference">Alkuperäinen</button><button id="baldReference">Ilman hiuksia · AI</button></div>
   <small hidden></small>
 </div>
 <div class="linkedPair" hidden>
   <div><strong>Referenssi</strong><canvas class="original" aria-label="Referenssikuva"></canvas></div>
   <div><strong>3D-renderöinti</strong><canvas aria-label="Teksturoitu pinta samasta kuvakulmasta"></canvas></div>
 </div>
 <div id="showPose" hidden><button id="sourcePose">Näytä lähdeilme</button><button id="posePoints" hidden aria-pressed="false">Mittapisteet</button><button id="resetPose" hidden>Nollaa</button><p role="status"></p></div>
 <div class="fitCanvas"><img alt="Lähdekuva" class="under"><img alt="Sovitettu pinta" class="over"><i></i><span>Kuva</span><span class="fitVersion">Malli</span></div>
 <input id="wipe" aria-label="Kuvan ja mallin jakokohta" type="range" min="0" max="100" value="50">
 <div class="renderTabs" id="layerTabs"></div>
 <div id="fitErrors"></div><div class="fitPlan advanced" id="precisionStats" hidden></div><p id="jawStatus" hidden></p>
 <p id="neckStatus" hidden></p>
 <details><summary>Miten tarkkuus mitattiin?</summary>
 <p>Kummassakin mallissa kamera sovitetaan samaan rajaukseen. Luvut ovat näkyvien piirteiden painotettuja etäisyyksiä kuvan pikseleinä. Profiili kertoo ääriviivan vaakapoikkeaman. Leuan alareuna mitataan erikseen pystysuunnassa ennen alapinnan korjausta ja sen jälkeen. Pistekartassa vaalea piste on havainto ja turkoosi mallin projektio. Läheinen pistepari ei takaa oikeaa syvyyttä.</p>
 <p>Sovitusmenetelmän valintaan käytettiin kollaasin kahta viimeistä ruutua. Näissä ruuduissa verrattiin seuraavia virheitä. Lopulliseen malliin käytettiin kaikkia kuvia.</p><div class="validation"></div>
 </details></section>`;
  const get = (q) => host.querySelector(q);
  let frame = initial,
    mode = job.capture ? 'pair' : 'refined';
  let cameraData;
  const linked = get('.linkedPair'),
    canvas = linked.querySelector('canvas:not(.original)'),
    original = linked.querySelector('.original');
  const dialog = host.closest('dialog');
  const save = document.createElement('button');
  save.textContent = 'Lataa kuvapari PNG';
  save.id = 'savePair';
  get('#fitErrors').after(save);
  const picker = get('#compareSource');
  const earViews = job.fit.ears?.detail?.views || [];
  function earRegion(index) {
    const ears = earViews.filter((e) => e.view === index).sort((a, b) => a.box[0] - b.box[0]);
    earIndex = Math.min(ears.length, [1, 2].includes(earIndex) ? earIndex : 0);
    for (const id of [1, 2]) {
      const btn = get('#ear' + id);
      btn.hidden = id > ears.length;
      btn.textContent = ears.length > 1 ? 'Korva ' + id : 'Korva';
      btn.setAttribute('aria-pressed', String(id === earIndex));
      btn.onclick = () => {
        nose = false;
        earIndex = id;
        neck = false;
        update();
      };
    }
    if (!earIndex) return null;
    neck = false;
    const obs = ears[earIndex - 1];
    const [l, t, r, b] = obs.box;
    const size = Math.min(1, (1.55 * Math.max(r - l, b - t)) / 384);
    const start = (mid) => Math.min(1 - size, Math.max(0, mid / 384 - size / 2));
    return { id: earIndex, x: start((l + r) / 2), y: start((t + b) / 2), size, obs };
  }
  function noseRegion(index) {
    const points = job.fit.noseRegions?.[index];
    get('#noseRegion').hidden = points?.length !== 9;
    if (get('#noseRegion').hidden || !nose) return null;
    const [tip, left, , base, , right] = points.slice(3);
    const length = Math.hypot(base[0] - points[0][0], base[1] - points[0][1]);
    const size = Math.min(
      1,
      Math.max(64, length * 1.24, 2.15 * Math.abs(left[0] - right[0])) / 384,
    );
    const start = (mid) => Math.min(1 - size, Math.max(0, mid / 384 - size / 2));
    return { id: 'nose', x: start((tip[0] + base[0]) / 2), y: start(tip[1] - size * 42), size };
  }
  get('#noseRegion').onclick = () => {
    earIndex = 0;
    neck = false;
    nose = true;
    update();
  };
  get('#faceRegion').onclick = () => {
    nose = false;
    earIndex = 0;
    neck = false;
    update();
  };
  get('#neckRegion').onclick = () => {
    nose = false;
    earIndex = 0;
    neck = true;
    update();
  };
  const alternatives = job.capture
    ? fetch('/static/reference-views.json')
        .then((r) => (r.ok ? r.json() : {}))
        .catch(() => ({}))
    : {};
  get('#realReference').onclick = () => {
    hairless = false;
    update();
  };
  get('#baldReference').onclick = () => {
    hairless = true;
    update();
  };
  let request = 0;
  async function renderPair(index) {
    const token = ++request;
    save.disabled = true;
    save.textContent = 'Lataa kuvapari PNG';
    const iid = job.capture.photos[index].image;
    cameraData ??= fetch('/api/heads/' + job.id + '/model?format=cameras').then((r) => r.json());
    const [data, refs, meta] = await Promise.all([
      cameraData,
      alternatives,
      fetch('/api/images/' + iid + '/meta.json').then((r) => r.json()),
    ]);
    if (token !== request || !dialog.open || !host.contains(linked)) return;
    const { crop } = data.items[index];
    if (nose) {
      earIndex = 0;
      neck = false;
    }
    const ear = earRegion(index);
    const region = noseRegion(index) || ear;
    const isNose = region?.id === 'nose';
    // Keep pixel scale and pose. Only pan down within the bounds of the source.
    const room = Math.max(0, meta.h - crop.y - crop.size);
    const offset = neck ? Math.min(Math.round(crop.size * 0.42), room) : 0;
    const view = index + '/' + offset + '/' + (region?.id || 0);
    const sameView = canvas.dataset.fittedView === view && canvas.dataset.ready === 'true';
    if (!sameView) canvas.dataset.ready = 'false';
    canvas.dataset.frame = index;
    canvas.dataset.fittedView = view;
    const alt = refs[iid];
    const available =
      alt && (!alt.area || (!offset && ['x', 'y', 'size'].every((k) => alt.area[k] === crop[k])));
    let edited = !!(available && hairless);
    // Never draw the previous frame while Firefox is switching image sources.
    async function readPhoto(id) {
      const img = new Image();
      img.src = '/api/images/' + id + '/small.png';
      await img.decode();
      return img;
    }
    let photo;
    try {
      photo = await readPhoto(edited ? alt.id : iid);
    } catch (error) {
      if (token !== request) return;
      if (!edited) throw error;
      edited = false;
      photo = await readPhoto(iid);
    }
    if (token !== request || !dialog.open || !host.contains(linked)) return;
    if (!sameView) await renderFitted(job, index, canvas, cameraData, offset, region);
    if (token !== request || !dialog.open || !host.contains(linked)) return;
    const label = edited ? 'Hiukseton · AI' : 'Referenssi';
    original.setAttribute('aria-label', label);
    linked.querySelector('strong').textContent = label;
    const hasEar = !get('#ear1').hidden;
    picker.hidden = !available && !room && !neck && !hasEar && get('#noseRegion').hidden;
    get('#pairPhoto').hidden = !available;
    get('#pairRegion').hidden = !room && !neck && !hasEar && get('#noseRegion').hidden;
    get('#noseRegion').setAttribute('aria-pressed', String(isNose));
    get('#neckRegion').disabled = !room;
    get('#faceRegion').setAttribute('aria-pressed', String(!offset && !region));
    get('#neckRegion').setAttribute('aria-pressed', String(!!offset));
    const note = picker.querySelector('small');
    note.textContent = [
      isNose
        ? 'Sama suurennus molemmissa kuvissa. Sierainten näkyvyys riippuu katselukulmasta.'
        : '',
      ear
        ? 'Korvan 55 pisteen keskivirhe ilman tekstuuria · ' +
          px(region.obs.before) +
          ' → ' +
          px(region.obs.after) +
          ' (384 px).'
        : '',
      neck && !offset ? 'Kuvan alareuna on jo näkyvissä.' : '',
      offset && alt?.area ? 'Kaula näkyy vain alkuperäisessä etukuvassa.' : '',
      edited
        ? 'Tekoäly arvioi hiusten peittämät alueet ja voi muuttaa piirteitä. Mittaukset perustuvat alkuperäiseen kuvaan.'
        : '',
      offset && !job.fit.neck ? 'Tämän version kaulaa ei ole mitattu erikseen.' : '',
    ]
      .filter(Boolean)
      .join(' ');
    note.hidden = !note.textContent;
    get('#realReference').setAttribute('aria-pressed', String(!edited));
    get('#baldReference').setAttribute('aria-pressed', String(edited));
    linked.dataset.edited = String(edited);
    linked.dataset.offset = offset;
    linked.dataset.ear = earIndex;
    linked.dataset.nose = String(isNose);
    original.width = original.height = 1280;
    const ctx = original.getContext('2d');
    if (region) {
      ctx.scale(1 / region.size, 1 / region.size);
      ctx.translate(-1280 * region.x, -1280 * region.y);
    }
    if (edited && alt.area) ctx.drawImage(photo, 0, 0, 1280, 1280);
    else
      ctx.drawImage(
        photo,
        (-crop.x * 1280) / crop.size,
        (-(crop.y + offset) * 1280) / crop.size,
        (meta.w * 1280) / crop.size,
        (meta.h * 1280) / crop.size,
      );
    get('#showPose').hidden = !!(region || edited || offset);
    linked.dataset.ready = 'true';
    save.disabled = false;
  }
  const sourcePose = get('#sourcePose'),
    resetPose = get('#resetPose'),
    status = get('#showPose p');
  let restoreFrame = null,
    poseRequest = 0;
  function clearPose() {
    poseRequest++;
    const points = get('#posePoints');
    if (points.getAttribute('aria-pressed') === 'true') points.click();
    points.hidden = true;
    points.onclick = null;
    linked.querySelector('.restored')?.remove();
    linked.classList.remove('triple');
    linked.children[1].querySelector('strong').textContent = '3D-renderöinti';
    if (restoreFrame)
      canvas.getContext('2d').drawImage(restoreFrame, 0, 0, canvas.width, canvas.height);
    restoreFrame = null;
    resetPose.hidden = true;
    sourcePose.disabled = false;
    save.hidden = mode !== 'pair';
    status.textContent = '';
  }
  resetPose.onclick = clearPose;
  sourcePose.onclick = async () => {
    const token = ++poseRequest;
    const valid = () => token === poseRequest && dialog.open && linked.isConnected;
    sourcePose.disabled = true;
    resetPose.hidden = false;
    status.textContent = 'Sovitetaan paikallisen rigin kopiota…';
    const neutral = document.createElement('canvas'),
      posed = document.createElement('canvas');
    try {
      const data = await showReference(job, frame, await cameraData, [neutral, posed], valid);
      if (!valid() || !data) return;
      restoreFrame = document.createElement('canvas');
      restoreFrame.width = restoreFrame.height = canvas.width;
      restoreFrame.getContext('2d').drawImage(canvas, 0, 0);
      canvas.getContext('2d').drawImage(neutral, 0, 0, canvas.width, canvas.height);
      const panel = document.createElement('div'),
        label = document.createElement('strong');
      label.textContent = 'Palautettu ilme';
      linked.children[1].querySelector('strong').textContent = 'Neutraali';
      panel.className = 'restored';
      panel.append(label, posed);
      panel.dataset.measurements = JSON.stringify(data);
      linked.append(panel);
      linked.classList.add('triple');
      save.hidden = true;
      const points = get('#posePoints');
      points.hidden = false;
      const layers = [original, canvas, posed].map((c, i) => {
        const ctx = c.getContext('2d');
        const clean = ctx.getImageData(0, 0, c.width, c.height);
        return (visible) => {
          ctx.putImageData(clean, 0, 0);
          if (!visible) return;
          ctx.save();
          ctx.setTransform(c.width / 384, 0, 0, c.height / 384, 0, 0);
          for (const [j, id] of [48, 54, 62, 66].entries()) {
            const [x, y] = i ? [data.neutral, data.restored][i - 1].p[id] : data.target[j];
            ctx.beginPath();
            ctx.arc(x, y, 1.35, 0, Math.PI * 2);
            ctx.lineWidth = 0.8;
            ctx.strokeStyle = '#111';
            ctx.stroke();
            ctx.fillStyle = i ? '#3efcff' : '#ffdf40';
            ctx.fill();
          }
          ctx.restore();
        };
      });
      points.onclick = () => {
        const visible = points.getAttribute('aria-pressed') !== 'true';
        points.setAttribute('aria-pressed', String(visible));
        layers.forEach((draw) => draw(visible));
      };
      const row = (k) => [data.goal, data.neutral, data.restored].map((v) => px(v[k])).join(' / ');
      status.textContent =
        '384 px · sisähuulten mittapisteiden väli ' +
        row('gap') +
        ' · leveys ' +
        row('width') +
        '. Sama kamera ja V01 · alkuperäinen face-väri · vain esikatselu.';
    } catch (error) {
      if (valid()) {
        clearPose();
        status.textContent = error.message;
      }
    }
  };
  save.onclick = () => {
    const sheet = document.createElement('canvas');
    sheet.width = 2584;
    sheet.height = 1384;
    const c = sheet.getContext('2d');
    c.fillStyle = '#191d22';
    c.fillRect(0, 0, sheet.width, sheet.height);
    c.font = '500 33px Inter, sans-serif';
    for (const [image, x, label] of [
      [
        original,
        8,
        linked.dataset.edited === 'true'
          ? 'Hiukseton vertailukuva · tekoälyn muokkaama'
          : 'Referenssi',
      ],
      [canvas, 1296, '3D-renderöinti'],
    ]) {
      c.fillStyle = '#f0f3f5';
      const suffix =
        linked.dataset.nose === 'true'
          ? ' · nenä'
          : Number(linked.dataset.ear)
            ? ' · korva ' + linked.dataset.ear
            : Number(linked.dataset.offset)
              ? ' · kaula'
              : '';
      c.fillText(label + suffix, x + 24, 63);
      c.drawImage(image, x, 96);
    }
    const filename =
      'Vertailu-' +
      job.number +
      '-' +
      (frame + 1) +
      (linked.dataset.nose === 'true' ? '-nena' : '') +
      (Number(linked.dataset.offset) ? '-kaula' : '') +
      (Number(linked.dataset.ear) ? '-korva' + linked.dataset.ear : '') +
      (linked.dataset.edited === 'true' ? '-AI' : '') +
      '.png';
    sheet.toBlob((blob) => {
      const a = document.createElement('a');
      a.href = URL.createObjectURL(blob);
      a.download = filename;
      a.click();
      setTimeout(() => URL.revokeObjectURL(a.href), 30000);
    });
  };
  const px = (x) =>
    x.toLocaleString('fi-FI', { minimumFractionDigits: 2, maximumFractionDigits: 2 }) + ' px';
  function update() {
    clearPose();
    get('#showPose').hidden = true;
    const path = '/api/jobs/' + job.id + '/comparison/';
    const pair = mode === 'pair';
    if (!pair) {
      ++request;
      picker.hidden = true;
    }
    linked.hidden = save.hidden = !pair;
    get('.fitCanvas').hidden = get('#wipe').hidden = pair;
    linked.dataset.ready = 'false';
    if (pair)
      renderPair(frame).catch((error) => {
        if (error.name !== 'EncodingError' && linked.isConnected)
          save.textContent = 'Kuvaparin lataus epäonnistui';
      });
    get('.under').src = path + 'source/' + frame;
    get('.over').src = path + (pair ? 'refined' : mode) + '/' + frame;
    const layer = mode.startsWith('before') ? 'before' : 'refined';
    get('.fitVersion').textContent = layer === 'before' ? 'Aiempi' : 'Tarkennettu';
    const data = job.fit.views[frame];
    const metrics = get('#fitErrors');
    metrics.replaceChildren();
    for (const [k, name] of Object.entries({
      px: 'Keskivirhe',
      eyes: 'Silmät',
      nose: 'Nenä',
      mouth: 'Suu',
      chin: 'Leuan kärki',
      profile: 'Profiili',
    })) {
      if (data.refined[k] == null) continue;
      const cell = document.createElement('div');
      cell.innerHTML =
        '<span>' +
        name +
        '</span><b>' +
        px(data[layer][k]) +
        '</b><small>' +
        (layer === 'before' ? 'Uusi ' : 'Aiempi ') +
        px(data[layer === 'before' ? 'refined' : 'before'][k]) +
        '</small>';
      metrics.append(cell);
    }
    const use = job.fit.photo_fit;
    if (use) {
      const info = get('#viewUse');
      const [yaw, pitch] = use.pose[frame];
      const share = (100 * use.shares[frame]).toLocaleString('fi-FI', { maximumFractionDigits: 1 });
      info.hidden = false;
      info.textContent = [
        (frame ? 'Kuva ' : 'Pääkuva ') + (use.order[frame] + 1),
        'Kääntö ' + Math.round(yaw) + '°',
        'Kallistus ' + Math.round(pitch) + '°',
        use.shares[frame] > 0 ? 'Ihon kuvapainosta ' + share + ' %' : 'Ei näkyvää ihonäytettä',
        use.view_coverage ? 'Peitto ' + (100 * use.view_coverage[frame]).toFixed(1) + ' %' : '',
        use.weights ? 'Paino ' + use.weights[frame].toFixed(2) : '',
        use.view_fill?.[frame] != null
          ? 'Täytön paino tästä kulmasta ' + (100 * use.view_fill[frame]).toFixed(1) + ' %'
          : '',
        use.fill_fraction != null
          ? 'Täytön paino koko kartalla ' + (100 * use.fill_fraction).toFixed(1) + ' %'
          : '',
        use.missing?.length ? 'Puuttuu ' + use.missing.join(' tai ') : '',
        (use.pose.length > 1 && use.pose.every((p) => p[0] > -9)) ||
        (use.pose.length > 1 && use.pose.every((p) => p[0] < 9))
          ? 'Kuvat painottuvat samalle puolelle.'
          : '',
        use.ear_masks?.[frame]?.length < 2
          ? 'Korvan raja puuttuu tai jää peittoon. Luotettavia rajauksia ' +
            use.ear_masks[frame].length +
            '/2.'
          : Math.abs(yaw) > 40
            ? 'Kauempi korva jää peittoon.'
            : '',
      ]
        .filter(Boolean)
        .join(' · ');
    }
    const jaw = job.fit.underside;
    const neckStatus = get('#neckStatus');
    const measurement = job.fit.neck?.views.find((item) => item.view === frame);
    neckStatus.hidden = !job.fit.neck || (job.capture && (!pair || !neck));
    if (!neckStatus.hidden) {
      neckStatus.textContent = measurement
        ? (measurement.metric === 'width' ? 'Kaulan leveyden' : 'Kurkun etureunan') +
          ' poikkeama · ' +
          px(measurement.before_px) +
          ' → ' +
          px(measurement.after_px) +
          ' · ' +
          measurement.samples +
          ' mittausriviä' +
          (measurement.partial_hair ? ' · Hiukset peittävät osan reunasta.' : '')
        : 'Tästä kuvakulmasta ei saatu riittävän selvää kaulan mittausta.';
    }
    const j = jaw?.views.indexOf(frame) ?? -1;
    const status = get('#jawStatus');
    status.hidden =
      (!job.capture && !jaw) || (j === -1 && jaw?.views.length > 0 && data.refined.profile == null);
    if (!status.hidden) {
      status.textContent =
        j !== -1
          ? 'Leuan alareuna · ennen korjausta ' +
            px(jaw.before[j]) +
            ' → nyt ' +
            px(jaw.after[j]) +
            ' · ' +
            jaw.samples[j] +
            ' mittauskohtaa'
          : !jaw
            ? 'Tässä versiossa leuan alareunaa ei mitattu. Voit sovittaa työn uudelleen kopiona.'
            : 'Leuan alareunaa ei voitu mitata. Käytä sivukuvaa, jossa leuan ja kaulan raja erottuu taustasta.';
    }
    for (const b of host.querySelectorAll('button[data-view], button[data-mode]')) {
      const active = b.dataset.view === String(frame) || b.dataset.mode === mode;
      b.classList.toggle('active', active);
      b.setAttribute('aria-pressed', String(active));
    }
  }
  const slider = get('#wipe');
  slider.oninput = () => get('.fitCanvas').style.setProperty('--split', slider.value + '%');
  function tab(id, label, attr, value, fn) {
    const btn = document.createElement('button');
    btn.dataset[attr] = value;
    btn.textContent = label;
    btn.onclick = () => {
      fn();
      update();
    };
    get(id).append(btn);
  }
  (job.fit.labels || ['Etukuva', 'Edestä', 'Viisto 1', 'Sivu 1', 'Viisto 2', 'Sivu 2']).forEach(
    (label, i) =>
      tab(
        '#viewTabs',
        job.fit.photo_fit
          ? job.fit.photo_fit.order[i] + 1 + ' · ' + Math.round(job.fit.photo_fit.pose[i][0]) + '°'
          : label,
        'view',
        i,
        () => {
          frame = i;
        },
      ),
  );
  for (const [key, label] of Object.entries({
    ...(job.capture ? { pair: 'Vierekkäin' } : {}),
    before: 'Aiempi',
    refined: 'Tarkennettu',
    'before-points': 'Pisteet · ennen',
    'refined-points': 'Pisteet · nyt',
  })) {
    tab('#layerTabs', label, 'mode', key, () => {
      if (key.includes('points') !== mode.includes('points'))
        slider.value = key.includes('points') ? 0 : 50;
      slider.oninput();
      mode = key;
    });
  }
  if (!job.fit.validation.length) {
    get('.validation').previousElementSibling.textContent =
      'Kaikki kuvat on sovitettu yhdessä. Mittaus käyttää 384 × 384 pikselin rajauksia.';
  }
  if (job.fit.precision && job.fit.search) {
    const { precision: p, search: s } = job.fit;
    const box = get('#precisionStats');
    box.hidden = false;
    const heading = document.createElement('strong');
    const summary = document.createElement('p');
    const name = p.quality === 'max' ? 'Maksimi' : 'Ultra';
    heading.textContent =
      name + ' · ' + s.count + ' ehdokasta · ' + s.solutions.length + ' loppuvertailussa';
    const from = p.previous || p.initial;
    summary.textContent =
      'Kasvopisteet ' +
      px(from.face) +
      ' → ' +
      px(p.final.face) +
      ' · ' +
      p.accepted +
      ' hyväksyttyä pintakorjausta.' +
      (p.directions.complete || !job.fit.photo_fit
        ? ''
        : ' Lisätarkkuutta voi tuoda ' + p.directions.missing.join(' tai ') + '.');
    if (job.versions[0]?.upscale === '4K')
      summary.textContent +=
        ' 8K-tarkennus ei valmistunut. Voit yrittää uudelleen Tekstuuri-välilehdellä.';
    box.append(heading, summary);
    get('.validation').previousElementSibling.textContent =
      'Kamerat ja muoto sovitettiin yhdessä. Pistevirheet ilmoitetaan 384 pikselin vertailukoossa. Näkyvä iho tarkistettiin ' +
      p.grid +
      ' × ' +
      p.grid +
      ' pikselin ruudukolla. Lähdekuvien pikselimäärä rajaa tarkkuutta. Alustavissa sovituksissa tehtiin ' +
      s.iterations +
      ' kierrosta. Virhe mittaa kohdistusta samoihin kuviin.';
  }
  if (job.fit.temples) {
    const t = job.fit.temples;
    const box = get('#precisionStats');
    box.hidden = false;
    if (t.only) box.replaceChildren();
    const line = document.createElement('p');
    const cm = (mm) => (mm / 10).toFixed(1).replace('.', ',');
    line.textContent =
      'Leveys korvien yläpuolella ' +
      cm(t.before_mm) +
      ' → ' +
      cm(t.after_mm) +
      ' cm · Säätö ' +
      (t.percent > 0 ? '+' : '') +
      String(t.percent).replace('-', '−') +
      ' %';
    if (t.crown_mm) line.textContent += ' · Päälaki −' + t.crown_mm + ' mm';
    if (
      job.capture?.skin_detail === 'guide' &&
      ['max', 'ultra'].includes(job.capture.quality) &&
      job.capture.texture === 'pbr' &&
      job.capture.cleanup !== false
    )
      line.textContent += ' · Pintayksityiskohdat hiuksettomasta AI-kuvasta';
    box.append(line);
    if (t.only)
      get('.validation').previousElementSibling.textContent =
        'Leveys on mallin mitta. Vertailu käyttää aiemman työn kameroita ja samoja 384 pikselin rajauksia.';
  }
  if (job.fit.photo_fit) {
    const info = document.createElement('p');
    info.textContent =
      'Kuvan numero vastaa syöttöjärjestystä. Kaikkien kuvien näkyvät kasvopisteet osallistuvat muodon sovitukseen. Ihon kuvapaino kertoo osuuden värinäytteiden yhteispainosta ennen täyttöä. Se riippuu näkyvyydestä, tarkkuudesta ja muista kuvakulmista.';
    get('.validation').before(info);
  }
  if (job.fit.eyelid_fit) {
    const fit = job.fit.eyelid_fit;
    const message = document.createElement('p');
    const pct = (value) => (value * 100).toFixed(1).replace('.', ',');
    message.textContent =
      'Luomien rajaus · silmäaukkojen yhteinen osuus kuvassa ja mallissa (IoU) ' +
      pct(fit.before) +
      ' % → ' +
      pct(job.fit.lid_margin?.iou_after ?? job.fit.canthus?.iou_after ?? fit.after) +
      ' % · ' +
      fit.views +
      ' havaintoa';
    get('#precisionStats').append(message);
  }
  if (job.fit.ear_outline || job.fit.canthus) {
    const box = get('#precisionStats');
    box.hidden = false;
    const message = document.createElement('p');
    const notes = [];
    if (job.fit.canthus) notes.push('Silmien sisänurkat sovitettu');
    if (job.fit.ear_outline) {
      const ears = job.fit.ear_outline.outlines ?? job.fit.ear_outline;
      const mean = (key) => px(ears.reduce((sum, e) => sum + e[key], 0) / ears.length);
      notes.push('Korvien ulkoreunan poikkeama ' + mean('before') + ' → ' + mean('after'));
    }
    message.textContent = notes.join(' · ');
    box.append(message);
  }
  if (job.fit.ears) {
    const ear = job.fit.ears;
    const message = document.createElement('p');
    message.textContent = ear.views.length
      ? 'Korvien rajojen keskimääräinen poikkeama alustavassa sovituksessa ' +
        px(ear.before_px) +
        ' → ' +
        px(ear.target_px) +
        '. ' +
        (ear.profiles.length
          ? 'Sivukuvia käytössä ' +
            ear.profiles.length +
            '. Syvyys ja mittasuhteet ovat yhteisiä molemmille korville.'
          : 'Korvien syvyys säilyi pohjamallista, sillä sopivaa profiilikuvaa ei löytynyt.')
      : 'Alustavaan sovitukseen ei saatu riittävän selvää korvan ääriviivaa.';
    if (earViews.length) {
      message.textContent +=
        ' Tämän jälkeen kummankin korvan näkyviä osia sovitetaan erikseen. ' +
        'Vertailu käyttää 55 pistettä alkuperäisestä kuvasta ja teksturoimattoman mallin renderöinnistä. ' +
        'Saman puolen profiilit eivät kerro vastakkaisen korvan syvyyttä.';
    }
    get('details').append(message);
  }
  if (job.fit.neck) {
    const message = document.createElement('p');
    message.textContent =
      'Kaula mitataan alkuperäisestä kuvasta. Suorassa etukuvassa verrataan leveyttä ja profiilissa kurkun etureunaa. Luvut ovat keskimääräisiä vaakapoikkeamia ennen kaulan sovitusta ja sen jälkeen 384 pikselin levyisessä kuvassa. Pienempi luku tarkoittaa tarkempaa osumaa näillä riveillä. Niskaa ja vartalon liitosta ei mitata.';
    get('details').append(message);
  }
  if (job.fit.experts) {
    const data = job.fit.experts;
    const note = document.createElement('p');
    const parts = [];
    if (job.fit.baseline) parts.push('Aiempi näyttää kopioinnin lähtötyön.');
    if (data.cameras?.length)
      parts.push(
        'Pinnan sovitus käytti ' +
          data.cameras.length +
          ' kuvaa ja ' +
          data.tracks +
          ' paikallista havaintoa.',
      );
    const eye = data.aperture;
    if (eye?.scale) {
      const percent = (value) => (100 * value).toFixed(1).replace('.', ',') + ' %';
      parts.push(
        'Silmäaukon ja valokuvasta mitatun alueen päällekkäisyys ennen luomien tarkennusta ja sen jälkeen oli ' +
          percent(eye.iou_before) +
          ' → ' +
          percent(eye.iou_after) +
          '.',
      );
    }
    if (data.parallax?.nose?.scale)
      parts.push(
        'Nenän sivuilla pisteiden poikkeama pieneni ' +
          px(data.parallax.nose.before_px) +
          ' → ' +
          px(data.parallax.nose.after_px) +
          '.',
      );
    note.textContent = parts.join(' ');
    get('details').append(note);
  }
  if (job.fit.dense) {
    const fit = job.fit,
      d = fit.dense;
    const message = document.createElement('p');
    message.textContent =
      'Vertailussa oli ' +
      Object.keys(fit.candidates).length +
      ' pääehdokasta. ' +
      (d.mode === 'parallax'
        ? 'Pinnan lisäsovitus käytti ' +
          d.points +
          ' pistettä. Viistokuvien poikkeama ennen sovitusta oli ' +
          px(d.before) +
          ' ja sen jälkeen ' +
          px(d.after) +
          '.'
        : d.mode === 'relative-depth'
          ? 'Syvyys perustuu yhden kuvan arvioon.'
          : 'Syvyyden mittaamiseen ei ollut riittävän erilaisia kuvakulmia.');
    get('details').append(message);
  }
  get('.validation').textContent = job.fit.validation
    .map((x) => x.name + ' ' + px(x.error))
    .join('  ·  ');
  update();
}
