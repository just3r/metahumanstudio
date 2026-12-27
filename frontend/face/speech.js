// Uploaded files are decoded in the tab. Only a short mono PCM stream goes
// over the same-origin API. Playback uses the original decoded sound.
export const speechPanel = `
  <section class="moVoice" aria-labelledby="moVoiceTitle">
    <h3 id="moVoiceTitle">Puhe äänestä <span>Audio2Face 3D</span></h3>
    <input id="moAudioFile" type="file" accept="audio/*,.wav,.mp3,.m4a,.flac,.ogg" hidden>
    <div class="moSplit">
      <button id="moBrowse">Valitse ääni…</button>
      <button id="moDemo">Kokeile esimerkkiä</button>
    </div>
    <div id="moAudioName">WAV, MP3 tai muu selaimen tukema ääni · enintään 36 s</div>
    <div class="moSplit">
      <label>Liikeprofiili<select id="moProfile"><option>Claire</option><option>James</option><option>Mark</option></select></label>
      <label>Ilme<select id="moStyle"><option value="auto">Automaattinen</option><option value="neutral">Neutraali</option><option value="warm">Iloinen</option></select></label>
    </div>
    <button id="moGenerate" disabled>Luo puheanimaatio</button>
    <div id="moAudioStatus" role="status" aria-live="polite">Automaattinen ilme käyttää Audio2Emotionia.</div>
    <div id="moAudioResult" hidden>
      <small id="moPlaying"></small>
      <canvas id="moWave" width="528" height="74" aria-label="Äänen aaltomuoto"></canvas>
      <div class="moSplit"><button id="moListen">Toista puhe</button><button id="moSound">Lataa ääni</button></div>
      <small>Vie liike erikseen GLB- tai JSON-tiedostona. Ääni säilyy vain tässä näkymässä.</small>
    </div>
  </section>`;

async function pcm16(buffer) {
  const count = Math.round(buffer.duration * 16000);
  if (count < 4000 || count > 576000) throw Error('Valitse 0,25–36 sekuntia pitkä äänite.');
  const offline = new OfflineAudioContext(1, count, 16000);
  const input = offline.createBufferSource();
  input.buffer = buffer;
  input.connect(offline.destination);
  input.start();
  const data = (await offline.startRendering()).getChannelData(0);
  const pcm = new DataView(new ArrayBuffer(data.length * 2));
  for (let i = 0; i < data.length; i++)
    pcm.setInt16(i * 2, Math.round(32767 * Math.min(1, Math.max(-1, data[i]))), true);
  return pcm.buffer;
}

export function speechPlayer(el, job, signal, { select, stop, seek, save }) {
  let context,
    source,
    selected,
    result,
    epoch = 0,
    pending = false;
  const wave = el('Wave');
  const paint = wave.getContext('2d');
  const status = (text, error = false) => {
    el('AudioStatus').textContent = text;
    el('AudioStatus').classList.toggle('moError', error);
  };
  function choose(file) {
    selected = file;
    el('AudioName').textContent = file.name;
    el('Generate').disabled = pending;
    status('Käsittely tapahtuu Studio-koneella. Äänitettä ei tallenneta palvelimelle.');
  }
  function peaks(samples) {
    const bars = [];
    for (let i = 0; i < 105; i++) {
      let m = 0;
      for (
        let j = Math.floor((i * samples.length) / 105);
        j < ((i + 1) * samples.length) / 105;
        j++
      )
        m = Math.max(m, Math.abs(samples[j]));
      bars.push(m);
    }
    const max = Math.max(0.001, ...bars);
    return bars.map((x) => Math.max(3, (68 * x) / max));
  }
  function progress(t) {
    if (!result) return;
    const frac = t / result.duration;
    paint.clearRect(0, 0, wave.width, wave.height);
    result.bars.forEach((h, i) => {
      paint.fillStyle = i / 105 < frac ? '#8aead6' : '#547378';
      paint.fillRect(2 + i * 5, 37 - h / 2, 3, h);
    });
  }
  function halt() {
    if (source) {
      source.stop();
      source.disconnect();
      source = null;
    }
  }
  function start(t) {
    halt();
    context.resume().catch(() => status('Salli ääni selaimessa ja paina Toista puhe.', true));
    source = context.createBufferSource();
    source.buffer = result.buffer;
    source.connect(context.destination);
    const when = context.currentTime + 0.025;
    epoch = when - t;
    source.start(when, t);
    let last = context.currentTime;
    let advanced = performance.now();
    let silentAt;
    return () => {
      const now = performance.now();
      if (context.currentTime !== last) {
        advanced = now;
        last = context.currentTime;
      }
      // A suspended tab or a missing output device can leave resume() pending
      // indefinitely. Keep the silent preview and export usable in that case.
      if (silentAt === undefined && now - advanced > 500) {
        halt();
        silentAt = Math.max(t, last - epoch) - now / 1000;
        status('Ääni ei käynnistynyt. Salli ääni selaimessa ja paina Toista puhe.', true);
      }
      if (silentAt !== undefined) return silentAt + now / 1000;
      const stamp = context.getOutputTimestamp?.();
      const clock =
        stamp?.contextTime > 0 && context.currentTime - stamp.contextTime < 0.25
          ? stamp.contextTime
          : context.currentTime;
      return Math.max(t, clock - epoch);
    };
  }
  function busy(value) {
    pending = value;
    for (const key of ['Browse', 'Demo', 'Profile', 'Style', 'Generate', 'Listen'])
      el(key).disabled = value;
    el('Generate').disabled = value || !selected;
    el('Generate').textContent = value ? 'Luodaan liikettä…' : 'Luo puheanimaatio';
  }
  async function generate(demo) {
    if (pending) return;
    stop();
    busy(true);
    try {
      context ??= new AudioContext();
      context.resume().catch(() => {});
      if (demo) {
        const res = await fetch('/static/bridge.wav', { signal });
        if (!res.ok) throw Error('Esimerkin lataus epäonnistui.');
        choose(new File([await res.blob()], 'Bridge · kaksi lausetta.wav', { type: 'audio/wav' }));
      }
      if (!selected || !selected.size || selected.size > 32 * 1024 * 1024)
        throw Error('Valitse enintään 32 Mt:n äänitiedosto.');
      status('Luetaan äänitettä…');
      const buffer = await context.decodeAudioData(await selected.arrayBuffer()).catch(() => null);
      if (!buffer)
        throw Error('Selain ei voi lukea tätä tiedostoa. Kokeile WAV- tai MP3-tiedostoa.');
      const pcm = await pcm16(buffer);
      const opts = new URLSearchParams({ profile: el('Profile').value, mood: el('Style').value });
      status('Audio2Face laskee kasvojen liikettä…');
      const res = await fetch('/api/heads/' + job.id + '/speech?' + opts, {
        method: 'POST',
        headers: { 'X-Studio': '1', 'Content-Type': 'application/octet-stream' },
        body: pcm,
        signal,
      });
      const doc = await res.json().catch(() => null);
      if (!res.ok || !doc?.frames?.length)
        throw Error(
          typeof doc?.detail === 'string' ? doc.detail : 'Puheanimaation luominen epäonnistui.',
        );
      if (signal.aborted) return;
      const keys = doc.frames.map((p, i) => [i / doc.fps, p]);
      keys.push([doc.seconds, {}]);
      const { frames, ...info } = doc;
      result = {
        buffer,
        duration: doc.seconds,
        file: selected,
        bars: peaks(new Int16Array(pcm)),
        clip: ['Audio2Face', keys],
        info,
      };
      el('Playing').textContent = 'Valmis liike · ' + result.file.name;
      el('AudioResult').hidden = false;
      el('AudioResult').dataset.ready = 'true';
      el('AudioResult').dataset.source = doc.model;
      status(
        doc.profile +
          ' · ' +
          doc.device +
          ' · ' +
          doc.seconds.toFixed(2).replace('.', ',') +
          ' s ääntä · luotu ' +
          doc.elapsed.toFixed(1).replace('.', ',') +
          ' s',
      );
      select();
    } catch (e) {
      if (!signal.aborted) status(e.message, true);
    } finally {
      if (!signal.aborted) busy(false);
    }
  }
  el('Browse').onclick = () => el('AudioFile').click();
  el('AudioFile').onchange = (e) => {
    const f = e.target.files[0];
    e.target.value = '';
    if (f && !pending) choose(f);
  };
  el('Demo').onclick = () => generate(true);
  el('Generate').onclick = () => generate(false);
  el('Listen').onclick = () => select();
  el('Sound').onclick = () => {
    const file = result.file;
    const ext = file.name.split('.').pop().toLowerCase();
    save(
      file,
      'Audio2Face',
      /^(wav|mp3|mp4|m4a|flac|ogg|oga|webm|aac|opus|aif|aiff)$/.test(ext) ? ext : 'audio',
    );
  };
  wave.onclick = (e) => {
    const rect = wave.getBoundingClientRect();
    seek(Math.min(1, Math.max(0, (e.clientX - rect.x) / rect.width)) * result.duration);
  };
  signal.addEventListener(
    'abort',
    () => {
      halt();
      context?.close();
      result = selected = null;
    },
    { once: true },
  );
  return { start, halt, progress, clip: () => result.clip, metadata: () => result.info };
}
