const labels = {
  left90: 'Vasen profiili', right90: 'Oikea profiili',
  left45: 'Vasen viisto', right45: 'Oikea viisto',
};

export function hqViews(host, api, photos, setBusy, append, basic = false) {
  host.className = 'hqViews';
  host.innerHTML = `
    <button type="button" class="quiet">Luo puuttuvat ${basic ? 'sivuprofiilit' : 'kuvakulmat'} · HQ-Head</button>
    <div role="status" aria-live="polite"></div>
    <section hidden>
      <strong>Valitse yksi kuva kustakin suunnasta</strong>
      <p>Avaa kuva täysikokoisena napsauttamalla. Tarkista erityisesti huulet, nenä ja leuka.
      Ensimmäisenä on mittasuhteiden ja kulman perusteella parhaiten sopiva arvio.
      Voit myös käyttää omaa kuvaa tai ohittaa suunnan.</p>
      <div class="hqGroups"></div>
      <div class="hqActions"><button type="button" class="primary">Lisää valitut</button>
      <button type="button">Hylkää kaikki</button></div>
    </section>`;
  const [start, save, cancel] = host.querySelectorAll('button');
  const status = host.querySelector('[role=status]');
  const panel = host.querySelector('section');
  const groups = host.querySelector('.hqGroups');
  const drafts = new Map(), tokens = new Set();
  const remaining = () => (basic ? 3 : 15) - photos().length;
  const selected = () => [...drafts.values()].filter(d => d.choice);
  function refresh(busy) {
    if (!photos().length) status.textContent = '';
    host.hidden = !photos().length || (!remaining() && !drafts.size);
    start.disabled = busy || !!drafts.size;
    panel.hidden = !drafts.size;
    const count = selected().length;
    save.disabled = !count || count > remaining() ||
      [...drafts.values()].some(d => d.choice === undefined);
    save.textContent = 'Lisää valitut (' + count + ')';
  }
  function show(key, token, views) {
    const group = document.createElement('fieldset');
    group.innerHTML = '<legend></legend><div class="hqGrid"></div><div class="hqActions"><button type="button">Luo uudet vaihtoehdot</button><button type="button">Käytä omaa kuvaa</button><label><input type="radio"> Ohita suunta</label></div>';
    group.querySelector('legend').textContent = labels[key] + ' · ' + views.length + (views.length === 1 ? ' vaihtoehto' : ' vaihtoehtoa');
    const grid = group.querySelector('.hqGrid');
    const [retry, replace] = group.querySelectorAll('button');
    const draft = {group, token, key};
    const name = host.id + '-' + key;
    function bind(input, choice) {
      input.name = name;
      input.onchange = () => { draft.choice = choice; refresh(true); };
    }
    bind(group.querySelector('input'), null);
    function card(choice, src, label, warning) {
      const div = document.createElement('div');
      div.innerHTML = '<a target="_blank" rel="noopener noreferrer"><img></a><label><input type="radio"><span></span></label>';
      const img = div.querySelector('img');
      img.alt = label;
      img.src = div.firstChild.href = src;
      div.querySelector('span').textContent = label;
      if (warning) {
        const note = document.createElement('small');
        note.textContent = warning;
        div.append(note);
      }
      const input = div.querySelector('input');
      bind(input, choice);
      grid.append(div);
      return input;
    }
    for (const v of views) {
      card(v, '/api/hqhead/' + token + '/' + key + '/' + v.candidate + '.png',
        (v.candidate + 1) + ' · ' + Math.abs(v.yaw) + '° · 1024 px', v.warning);
    }
    retry.onclick = () => generate(key);
    replace.onclick = () => {
      const field = document.createElement('input');
      field.type = 'file';
      field.accept = 'image/jpeg,image/png,image/webp';
      field.onchange = async () => {
        if (!field.files.length || !group.isConnected) return;
        panel.inert = true;
        try {
          const original = await api('images', field.files[0], true);
          original.slotKey = key;
          const replacement = card({original}, '/api/images/' + original.id + '/small.png', 'Oma kuva');
          replacement.checked = true;
          replacement.onchange();
        } catch (e) { status.textContent = e.message; }
        finally { panel.inert = false; }
      };
      field.click();
    };
    drafts.get(key)?.group.remove();
    drafts.set(key, draft);
    for (const k of Object.keys(labels)) if (drafts.has(k)) groups.append(drafts.get(k).group);
  }
  async function generate(key) {
    const snapshot = JSON.stringify(photos());
    setBusy(true);
    panel.inert = true;
    status.textContent = 'HQ-Head luo enintään neljä vaihtoehtoa suuntaa kohti. Varaa noin 10–16 minuuttia ja pidä sivu auki.';
    try {
      const result = await api('hqhead/generate', { photos: photos(), basic,
        targets: key ? [key] : basic ? ['left90','right90'] : null });
      if (!host.isConnected || snapshot !== JSON.stringify(photos())) throw Error('Kuvavalinta muuttui.');
      if (!result.views.length) throw Error('Tarvittavat kuvakulmat löytyvät jo.');
      tokens.add(result.token);
      for (const k of Object.keys(labels)) {
        const options = result.views.filter(v => v.key === k);
        if (options.length) show(k, result.token, options);
      }
      status.textContent = result.missing?.length
        ? 'Sopivaa kuvaa ei löytynyt kaikista suunnista. Voit lisätä oman kuvan.'
        : 'Sama numero tarkoittaa samaa generointikierrosta. Mitään kuvaa ei ole esivalittu.';
      panel.scrollIntoView({block:'nearest'});
    } catch (e) { status.textContent = e.message; }
    finally {
      panel.inert = false;
      if (host.isConnected) { setBusy(!!drafts.size); refresh(!!drafts.size); }
    }
  }
  async function finish(accept) {
    if (panel.inert || (accept && save.disabled)) return;
    panel.inert = true;
    const picked = accept ? selected() : [];
    const images = [];
    let complete = false;
    try {
      for (const token of tokens) {
        const choices = Object.fromEntries(picked.filter(d => !d.choice.original && d.token === token)
          .map(d => [d.key, d.choice.candidate]));
        const r = await api('hqhead/' + token + '/approve', {choices});
        images.push(...r.images);
        tokens.delete(token);
      }
      images.push(...picked.filter(d => d.choice.original).map(d => d.choice.original));
      complete = true;
      status.textContent = images.length ? 'Kuvat lisätty. Aloita 3D-mallinnus erikseen.' : '';
    } catch (e) { status.textContent = e.message; }
    finally {
      panel.inert = false;
      if (complete || !accept || images.length) {
        drafts.clear(); tokens.clear(); groups.replaceChildren();
        if (host.isConnected) {
          setBusy(false);
          if (images.length) await append(images);
          refresh(false);
        }
      }
    }
  }
  start.onclick = () => generate();
  save.onclick = () => finish(true);
  cancel.onclick = () => finish(false);
  refresh(false);
  return refresh;
}
