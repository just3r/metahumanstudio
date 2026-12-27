import { renderFitted } from './view.js';

function summary(measurements) {
  const regions = { eyes: 'silmien', nose: 'nenän', mouth: 'suun', chin: 'leuan kärjen' };
  const keys = Object.keys(regions)
    .filter((k) => Number.isFinite(measurements[k]))
    .sort((a, b) => measurements[a] - measurements[b]);
  const first = keys[0],
    last = keys.at(-1);
  if (keys.length < 2 || measurements[first] === measurements[last]) return '';
  return (
    'Tässä kuvassa pisteet osuvat lähimmäksi toisiaan ' +
    regions[first] +
    ' kohdalla. Suurin ero on ' +
    regions[last] +
    ' kohdalla.'
  );
}

export function basicCompare(host, job, api) {
  host.innerHTML = `<section class="simpleFit">
    <div class="seg fitPhotos" role="group" aria-label="Lähdekuva"></div>
    <div class="seg fitModes" role="group" aria-label="Näkymä">
      <button data-fit="photo">Valokuva</button><button data-fit="model">3D-malli</button>
      <button data-fit="compare">Vertailu</button><button data-fit="points">Tarkkuus</button>
    </div>
    <div class="fitDisplay">
      <figure><img alt="Rajattu valokuva"><figcaption>Valokuva</figcaption></figure>
      <figure><canvas aria-label="Teksturoitu 3D-malli valokuvan kuvakulmasta"></canvas><figcaption>3D-malli</figcaption></figure>
      <img class="fitPoints" alt="Valokuvan ja mallin kasvopisteet" hidden>
    </div>
    <div role="status" class="fitMessage"></div>
    <div class="seg fitLayout" role="group" aria-label="Vertailutapa">
      <button data-layout="pair">Vierekkäin</button><button data-layout="overlay">Päällekkäin</button>
    </div>
    <label class="fitBlend" hidden>Valokuva<input type="range" min="0" max="100" value="50" aria-label="3D-mallin näkyvyys">3D-malli</label>
    <div class="fitGuide" hidden>
      <div><span>Valokuvan piste</span><span>Mallin piste</span></div>
      <p>Mitä lyhyempi keltainen viiva, sitä lähempänä pisteet ovat toisiaan.</p>
      <strong></strong>
    </div>
  </section>`;
  const root = host.querySelector('.simpleFit');
  const get = (q) => root.querySelector(q);
  const display = get('.fitDisplay'),
    photo = get('figure img'),
    model = get('canvas'),
    points = get('.fitPoints');
  const blend = get('input'),
    note = get('.fitMessage');
  let frame = 0,
    mode = 'compare',
    layout = 'pair',
    revision = 0,
    cameras;
  const order = job.fit.photo_fit?.order;
  job.fit.views.forEach((_, i) => {
    const b = document.createElement('button');
    b.dataset.frame = i;
    b.textContent = 'Kuva ' + ((order?.[i] ?? i) + 1);
    get('.fitPhotos').append(b);
  });
  function visibility() {
    blend.style.setProperty('--amount', blend.value + '%');
    model.style.opacity = mode === 'compare' && layout === 'overlay' ? blend.value / 100 : 1;
  }
  blend.oninput = visibility;
  async function render(index) {
    const view = index + '/0/0';
    if (model.dataset.fittedView === view && model.dataset.ready === 'true') return;
    model.dataset.fittedView = view;
    model.dataset.ready = 'false';
    cameras ??= api('heads/' + job.id + '/model?format=cameras').catch((error) => {
      cameras = null;
      throw error;
    });
    await renderFitted(job, index, model, cameras);
  }
  async function update() {
    const token = ++revision;
    const compare = mode === 'compare';
    const overlay = compare && layout === 'overlay';
    for (const button of root.querySelectorAll('button')) {
      const on =
        button.dataset.frame === String(frame) ||
        button.dataset.fit === mode ||
        button.dataset.layout === layout;
      button.setAttribute('aria-pressed', String(on));
      button.classList.toggle('active', on);
    }
    get('.fitLayout').hidden = !compare;
    get('.fitBlend').hidden = !overlay;
    get('.fitGuide').hidden = mode !== 'points';
    display.dataset.layout = compare ? layout : 'single';
    photo.parentElement.hidden = !compare && mode !== 'photo';
    model.parentElement.hidden = !compare && mode !== 'model';
    points.hidden = mode !== 'points';
    visibility();
    display.dataset.ready = 'false';
    note.textContent = 'Ladataan…';
    const tasks = [];
    const path = '/api/jobs/' + job.id + '/comparison/';
    if (mode !== 'model') {
      const image = mode === 'points' ? points : photo;
      const src = path + (mode === 'points' ? 'refined-points' : 'source') + '/' + frame;
      if (image.getAttribute('src') !== src) image.src = src;
      tasks.push(image.decode());
    }
    if (mode === 'points')
      get('.fitGuide strong').textContent = summary(job.fit.views[frame].refined);
    if (compare || mode === 'model') tasks.push(render(frame));
    try {
      await Promise.all(tasks);
      if (token !== revision) return;
      note.textContent = '';
      display.dataset.ready = 'true';
    } catch {
      if (token === revision)
        note.textContent = 'Kuvan lataus epäonnistui. Valitse kuva uudelleen.';
    }
  }
  root.onclick = (e) => {
    const button = e.target.closest('button');
    if (!button) return;
    const data = button.dataset;
    if (data.frame !== undefined) frame = Number(data.frame);
    if (data.fit) mode = data.fit;
    if (data.layout) layout = data.layout;
    update();
  };
  update();
}
