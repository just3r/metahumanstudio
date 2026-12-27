import fs from 'node:fs';
import { once } from 'node:events';
import { spawn } from 'node:child_process';
import assert from 'node:assert/strict';
import { chromium, firefox } from 'playwright';
const {
  STUDIO_URL = 'http://127.0.0.1:7876',
  JOB = fs.readFileSync('reports/phase4/final/final-id', 'utf8').trim(),
  OUT = 'reports/a2f/candidate',
  FIREFOX,
  FILM,
  UPLOAD,
  PROFILE = 'Claire',
} = process.env;
fs.mkdirSync(OUT, { recursive: true });
const browser = FIREFOX
  ? await firefox.launch({ headless: false, firefoxUserPrefs: { 'webgl.force-enabled': true } })
  : await chromium.launch({
      executablePath:
        process.env.HOME + '/.cache/ms-playwright/chromium-1243/chrome-linux64/chrome',
      args: ['--enable-unsafe-swiftshader', '--use-angle=swiftshader'],
    });
const page = await browser.newPage({ viewport: { width: 1440, height: 960 } });
const errors = [];
page.on('pageerror', (e) => {
  errors.push(e.message);
  console.error(e.message);
});
const shot = (name) => page.screenshot({ path: OUT + '/' + name + '.png' });
const pose = () => page.locator('.motion').evaluate((e) => JSON.parse(e.dataset.pose));
const seek = (t) => page.fill('#moTime', String(t));
const getTime = () => page.locator('#moTime').evaluate((e) => Number(e.value));
const download = async (id, file) => {
  const event = page.waitForEvent('download');
  await page.click('#mo' + id);
  await (await event).saveAs(OUT + '/' + file);
};
let pipe;
try {
  if (FILM)
    await page.addInitScript(() => {
      const get = HTMLCanvasElement.prototype.getContext;
      HTMLCanvasElement.prototype.getContext = function (type, opts) {
        return get.call(
          this,
          type,
          type.startsWith('webgl') ? { ...opts, preserveDrawingBuffer: true } : opts,
        );
      };
    });
  await page.goto(STUDIO_URL + '/?tyo=' + JOB + '&animointi=1');
  await page.waitForSelector('.motion[data-ready=true]', { timeout: 80000 });
  await shot('start');
  await page.selectOption('#moProfile', PROFILE);
  const event = page.waitForResponse((r) => r.url().includes('/speech?'), { timeout: 60000 });
  if (UPLOAD) {
    await page.setInputFiles('#moAudioFile', UPLOAD);
    await page.click('#moGenerate');
  } else await page.click('#moDemo');

  const res = await event;
  const doc = await res.json();
  assert.ok(res.ok(), JSON.stringify(doc).slice(0, 200));
  const { frames, ...info } = doc;
  console.log('Audio2Face', JSON.stringify(info), frames.length);
  assert.equal(doc.profile, PROFILE);
  assert.equal(doc.device, 'CUDA');
  assert.equal(doc.conditioning, 'Audio2Emotion v2.2');
  assert.equal(frames.length, Math.ceil(doc.seconds * 60));
  fs.writeFileSync(OUT + '/raw.json', JSON.stringify(doc));
  await page.waitForSelector('#moAudioResult[data-ready=true]');
  await page.waitForFunction(() => Number(document.querySelector('#moTime').value) > 0.22, null, {
    timeout: 7500,
  });
  console.log('Playback status', await page.locator('#moAudioStatus').textContent());
  if (!FIREFOX || process.env.LISTEN)
    assert.equal(await page.locator('#moAudioStatus.moError').count(), 0);
  if (process.env.LISTEN) {
    await page.waitForFunction(() => document.querySelector('#moPlay').title === 'Toista', null, {
      timeout: 11000,
    });
    assert.ok(Math.abs((await getTime()) - doc.seconds) < 0.02);
    assert.equal(await page.locator('#moAudioStatus.moError').count(), 0);
    console.log('PASS full playback', await getTime());
    await page.click('#moListen');
    await page.waitForFunction(() => Number(document.querySelector('#moTime').value) > 0.25, null, {
      timeout: 3000,
    });
  }
  await page.click('#moPlay');
  const paused = await getTime();
  await page.waitForTimeout(140);
  assert.equal(await getTime(), paused);
  await page.click('#moPlay');
  const resumedAt = Date.now();
  await page.waitForFunction(
    (t) => Number(document.querySelector('#moTime').value) > t + 0.12,
    paused,
    { timeout: 2500 },
  );
  console.log(
    'Resume at',
    paused,
    'observed',
    await getTime(),
    'after',
    Date.now() - resumedAt,
    'ms',
  );
  assert.ok((await getTime()) > paused + 0.12);
  await seek(0.4);
  const first = await pose();
  await shot('voice');
  await seek(0.1);
  assert.notDeepEqual(first, await pose());
  await seek(0.4);
  assert.deepEqual(first, await pose());
  await download('Sound', 'audio.wav');
  assert.ok(
    fs.readFileSync(OUT + '/audio.wav').equals(fs.readFileSync(UPLOAD || 'reports/a2f/bridge.wav')),
  );
  await page.click('#moLife');
  await page.fill('#moLife', '85');
  await page.click('#moNext');
  await seek(0.4);
  assert.notDeepEqual(first, await pose());
  await page.click('#moBack');
  await seek(0.4);
  assert.deepEqual(first, await pose());
  console.log('PASS start, pause, resume, scrub, download original audio, variations');
  await download('RigFile', 'speech.glb');
  await page.click('.moFormats summary');
  await download('JSON', 'motion.json');
  const track = JSON.parse(fs.readFileSync(OUT + '/motion.json'));
  assert.equal(track.audio.profile, PROFILE);
  assert.equal(track.frames.length, Math.ceil(doc.seconds * 30) + 1);
  assert.deepEqual(track.frames[12], first);
  assert.ok(track.frames.some((x) => x.jawOpen > 0.12));
  assert.ok(track.frames.some((x) => x.mouthClose > 0.9));
  const bytes = fs.readFileSync(OUT + '/speech.glb');
  const gltf = JSON.parse(bytes.subarray(20, 20 + bytes.readUInt32LE(12)).toString());
  assert.equal(gltf.animations[0].name, 'Audio2Face');
  assert.equal(gltf.accessors[gltf.animations[0].samplers[0].input].count, track.frames.length);
  console.log('PASS GLB and JSON timing', track.frames.length);
  await page.click('[data-clip="5"]');
  await seek(0.45);
  assert.equal(await page.locator('#moListen').getAttribute('aria-pressed'), 'false');
  await page.click('#moListen');
  await seek(0.4);
  assert.deepEqual(await pose(), first);
  await page.locator('#moWave').click();
  assert.ok(Math.abs((await getTime()) - doc.seconds * 0.5) < 0.055);
  if (FILM) {
    const stage = await page.locator('.moStage canvas').boundingBox();
    await page.mouse.move(stage.x + stage.width / 2, stage.y + stage.height / 2);
    await page.mouse.wheel(0, 170);
    await page.waitForTimeout(180);
    pipe = spawn(
      'ffmpeg',
      [
        '-v',
        'error',
        '-y',
        '-f',
        'image2pipe',
        '-vcodec',
        'mjpeg',
        '-framerate',
        '30',
        '-i',
        'pipe:0',
        '-i',
        OUT + '/audio.wav',
        '-c:v',
        'libx264',
        '-crf',
        '15',
        '-preset',
        'fast',
        '-threads',
        '4',
        '-pix_fmt',
        'yuv420p',
        '-c:a',
        'aac',
        '-b:a',
        '160k',
        '-movflags',
        '+faststart',
        OUT + '/Audio2Face.mp4',
      ],
      { stdio: ['pipe', 'ignore', 'inherit'] },
    );
    for (let i = 0; i < track.frames.length - 1; i++) {
      const frame = await page.evaluate(
        ([i, name]) => {
          const slider = document.querySelector('#moTime');
          slider.value = i / 30;
          slider.dispatchEvent(new Event('input', { bubbles: true }));
          const src = document.querySelector('.moStage canvas');
          const output = document.createElement('canvas');
          output.width = 776;
          output.height = 804;
          const g = output.getContext('2d');
          g.fillStyle = '#28323b';
          g.fillRect(0, 0, 776, 804);
          g.drawImage(src, 0, 0, 776, 718);
          g.fillStyle = '#111923';
          g.fillRect(0, 718, 776, 86);
          g.font = '600 20px Inter, sans-serif';
          g.fillStyle = 'white';
          g.fillText('Audio2Face 3D', 22, 752);
          g.font = '15px Inter, sans-serif';
          g.fillStyle = '#99e7d2';
          g.fillText(name + '    /    Studio', 22, 780);
          g.drawImage(document.querySelector('#moWave'), 228, 731, 520, 57);
          return output.toDataURL('image/jpeg', 0.978).split(',')[1];
        },
        [i, PROFILE],
      );
      if (!pipe.stdin.write(Buffer.from(frame, 'base64'))) await once(pipe.stdin, 'drain');
    }
    pipe.stdin.end();
    assert.equal((await once(pipe, 'close'))[0], 0);
    pipe = null;
    console.log('PASS film');
  }
  await page.setViewportSize({ width: 390, height: 844 });
  await page.locator('#moGenerate').scrollIntoViewIfNeeded();
  await shot('mobile');
  assert.ok(await page.locator('.moControls').evaluate((e) => e.scrollWidth <= e.clientWidth));
  await page.click('#moListen');
  await page.click('#close');
  await page.waitForTimeout(200);
  assert.deepEqual(errors, []);
  console.log('PASS mobile, close and no page errors');
} finally {
  if (pipe) pipe.stdin.end();
  await browser.close();
}
