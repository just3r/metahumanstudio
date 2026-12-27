import { candidate } from './phase4-candidate.mjs';
import fs from 'node:fs';
import { spawn } from 'node:child_process';
import assert from 'node:assert/strict';
import { once } from 'node:events';
import { chromium } from 'playwright';
const {
  STUDIO_URL = 'http://127.0.0.1:7865',
  JOB,
  OUT = 'reports/phase4/before',
  TITLE = 'Lähtötilanne',
  CANDIDATE,
} = process.env;
if (!JOB) throw new Error('Set JOB for the test fixture.');
const fps = 24;
fs.mkdirSync(OUT, { recursive: true });
const browser = await chromium.launch({
  executablePath:
    process.env.CHROME ||
    process.env.HOME + '/.cache/ms-playwright/chromium-1243/chrome-linux64/chrome',
  args: ['--enable-unsafe-swiftshader', '--use-angle=swiftshader'],
});
const page = await browser.newPage({ viewport: { width: 1440, height: 960 } });
const errors = [];
page.on('pageerror', (e) => {
  errors.push(e.message);
  console.error(e.message);
});
page.on('response', (r) => {
  if (r.status() >= 400) errors.push([r.status(), r.url()]);
});
page.on('console', (e) => {
  if (e.type() === 'error') console.error(e.text());
});
await candidate(page, CANDIDATE);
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
let pipe,
  n = 0;
try {
  await page.goto(STUDIO_URL + '/?tyo=' + JOB + '&animointi=1');
  await page.waitForSelector('.motion[data-ready=true]', { timeout: 80000 });
  const canvas = page.locator('.moStage canvas');
  const box = await canvas.boundingBox();
  console.log(box, await page.locator('.motion').evaluate((e) => ({ ...e.dataset })));
  if (process.env.TAKE) {
    for (let n = 1; n < Number(process.env.TAKE); n++) await page.click('#moNext');
    await page.fill('#moTime', '0');
    assert.equal(await page.textContent('#moTake'), 'Otto ' + process.env.TAKE);
  }
  await page.screenshot({ path: OUT + '/studio.png' });
  if (process.env.STILL) process.exitCode = 0;
  else {
    pipe = spawn(
      'ffmpeg',
      [
        '-hide_banner',
        '-loglevel',
        'error',
        '-y',
        '-f',
        'image2pipe',
        '-vcodec',
        'mjpeg',
        '-framerate',
        String(fps),
        '-i',
        'pipe:0',
        '-an',
        '-vcodec',
        'libx264',
        '-preset',
        'veryfast',
        '-crf',
        '16',
        '-pix_fmt',
        'yuv420p',
        '-movflags',
        '+faststart',
        OUT + '/testi.mp4',
      ],
      { stdio: ['pipe', 'ignore', 'inherit'] },
    );
    const frame = async (label, t, shot) => {
      const url = await page.evaluate(
        ([label, t, title]) => {
          if (t != null) {
            const slider = document.querySelector('#moTime');
            slider.value = t;
            slider.dispatchEvent(new Event('input', { bubbles: true }));
          }
          const src = document.querySelector('.moStage canvas'),
            out = document.createElement('canvas');
          out.width = 800;
          out.height = 880;
          const g = out.getContext('2d');
          g.fillStyle = '#19202a';
          g.fillRect(0, 0, 800, 880);
          const ratio = 800 / src.height;
          g.drawImage(src, 400 - (src.width * ratio) / 2, 0, src.width * ratio, 800);
          g.fillStyle = '#10141d';
          g.fillRect(0, 800, 800, 80);
          g.font = '600 25px Inter, sans-serif';
          g.fillStyle = '#f0f3fa';
          g.fillText(label, 26, 850);
          g.textAlign = 'right';
          g.font = '20px Inter, sans-serif';
          g.fillStyle = '#99e7d2';
          g.fillText(title, 772, 850);
          return out.toDataURL('image/jpeg', 0.965);
        },
        [label, t, TITLE],
      );
      const buf = Buffer.from(url.split(',')[1], 'base64');
      if (shot) fs.writeFileSync(OUT + '/' + shot + '.jpg', buf);
      if (!pipe.stdin.write(buf)) await once(pipe.stdin, 'drain');
      ++n;
    };
    const drag = async (label, x, y, dx, dy, shot) => {
      await page.click('#moReset');
      const X = box.x + x * box.width,
        Y = box.y + y * box.height;
      await page.mouse.move(X, Y);
      await page.mouse.down();
      for (let i = 0; i <= 36; i++) {
        const w = Math.min(1, 1.22 * Math.sin((Math.PI * i) / 36) ** 2);
        await page.mouse.move(X + w * dx, Y + w * dy);
        await frame(label, null, i === 18 ? shot : null);
        if (i === 18)
          console.log(
            label,
            await page.locator('#moRegion').textContent(),
            await page.locator('.motion').getAttribute('data-pose'),
          );
      }
      await page.mouse.up();
    };
    if (process.env.EYES) {
      assert.equal(await page.locator('.motion').getAttribute('data-engine'), 'OpenRigLogic');
      await page.click('[data-clip="1"]');
      await page.check('#moOrbit');
      // Record paired WebGL frames with exactly the same camera and clip time.
      for (const deg of [0, 30, -30]) {
        await page.click('#moHome');
        if (deg) {
          await page.mouse.move(box.x + box.width * 0.5, box.y + box.height * 0.55);
          await page.mouse.down();
          await page.mouse.move(
            box.x + box.width * 0.5 + (box.height * deg) / 360,
            box.y + box.height * 0.55,
            { steps: 5 },
          );
          await page.mouse.up();
        }
        for (const i of process.env.FAST
          ? [0, 14, 22, 32]
          : Array.from({ length: 60 }, (_, i) => i)) {
          const url = await page.evaluate(
            ([i, deg]) => {
              const src = document.querySelector('.moStage canvas'),
                out = document.createElement('canvas');
              const slider = document.querySelector('#moTime');
              slider.value = 0.115 + i / 96;
              slider.dispatchEvent(new Event('input', { bubbles: true }));
              out.width = 1080;
              out.height = 776;
              const g = out.getContext('2d');
              g.fillStyle = '#19202a';
              g.fillRect(0, 0, out.width, out.height);
              const draw = (y, name, highlight) => {
                const width = src.height * 0.554;
                g.drawImage(
                  src,
                  src.width * 0.5 - width * 0.5,
                  src.height * 0.283,
                  width,
                  (width * 312) / 1080,
                  0,
                  y,
                  1080,
                  312,
                );
                g.fillStyle = '#0f1922';
                g.fillRect(12, y + 10, 156, 38);
                g.fillStyle = highlight ? '#92edce' : '#eeeeee';
                g.font = '600 19px Inter, sans-serif';
                g.textAlign = 'left';
                g.fillText(name, 25, y + 36);
              };
              g.fillStyle = '#11151c';
              g.fillRect(0, 0, 1080, 76);
              g.fillRect(0, 700, 1080, 76);
              g.fillStyle = '#eff5fa';
              g.font = '600 27px Inter, sans-serif';
              g.fillText('Räpäytys', 24, 48);
              g.textAlign = 'right';
              g.font = '22px Inter, sans-serif';
              g.fillStyle = '#9ce1d2';
              g.fillText(deg ? 'Viistosta · ' + deg + '°' : 'Edestä', 1056, 48);
              draw(388, 'Uusi luomi', true);
              document.querySelector('#moCompare').click();
              draw(76, 'Aiempi', false);
              document.querySelector('#moCompare').click();
              g.textAlign = 'left';
              g.font = '22px Inter, sans-serif';
              g.fillStyle = '#c7d0de';
              g.fillText('Luomet     /     4× hidastus', 24, 748);
              g.fillStyle = '#3b434f';
              g.fillRect(430, 733, 615, 5);
              g.fillStyle = '#92edce';
              g.fillRect(430, 733, (615 * i) / 59, 5);
              return out.toDataURL('image/jpeg', 0.97);
            },
            [i, deg],
          );
          const buf = Buffer.from(url.split(',')[1], 'base64');
          if ([0, 14, 22, 32].includes(i))
            fs.writeFileSync(OUT + '/' + deg + '-' + i + '.jpg', buf);
          if (!pipe.stdin.write(buf)) await once(pipe.stdin, 'drain');
          n++;
        }
        console.log('PASS blink', deg, n);
      }
    } else {
      if (!process.env.CLIPS) {
        await drag('Suupielen sivuveto', 0.6, 0.679, 37, 0, 'corner');
        await drag('Alaleuan avaus', 0.5, 0.79, 0, 54, 'jaw');
      }
      for (const i of (process.env.CLIPS || '0,1,4,5').split(',').map(Number)) {
        const item = page.locator('[data-clip="' + i + '"]');
        await item.click();
        const name = await item.textContent();
        const total = Number(await page.locator('#moTime').getAttribute('max'));
        for (let k = 0; k <= Math.ceil(total * fps); k++)
          await frame(
            name,
            k / fps,
            k === Math.round((i === 1 ? 0.34 : i === 0 ? 0.93 : total * 0.4) * fps)
              ? 'clip-' + i
              : null,
          );
        console.log(name, n);
      }
    }
    assert.deepEqual(errors, []);
  }
} finally {
  if (pipe) {
    pipe.stdin.end();
    assert.equal((await once(pipe, 'close'))[0], 0);
  }
  await browser.close();
}
