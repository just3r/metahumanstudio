import { chromium } from 'playwright';
import fs from 'node:fs';
import assert from 'node:assert/strict';
assert.match(process.env.JOB || '', /^[0-9a-f]{32}$/, 'Set JOB for the test fixture.');
const path =
  process.env.CHROME ||
  process.env.HOME + '/.cache/ms-playwright/chromium-1243/chrome-linux64/chrome';
const browser = await chromium.launch({
  executablePath: fs.existsSync(path) ? path : undefined,
  args: ['--enable-unsafe-swiftshader', '--use-angle=swiftshader'],
});
const page = await browser.newPage({ viewport: { width: 1440, height: 920 } });
const errors = [];
const job = process.env.JOB;
const steps = process.argv[2] || '20';
const prefix = 'reports/texture/' + (process.env.TAG || (steps === '20' ? 'preview' : 'warm'));
const url = process.env.STUDIO_URL||'http://127.0.0.1:7876';
page.on('pageerror', (e) => errors.push(String(e)));
page.on('console', (m) => {
  if (m.type() === 'error') errors.push(m.text());
});
page.on('response', (r) => {
  if (r.status() >= 400) errors.push([r.status(), r.url()]);
});
const state = async () =>
  (await (await page.request.get(url + '/api/state')).json()).jobs.find((j) => j.id === job);
try {
  await page.goto(url + '/?tyo=' + job);
  await page.waitForSelector('#render[data-ready=true]');
  if ((await state()).selected === null) {
    await page.click('[data-seed="2"]');
    await page.click('#select');
    await page.waitForSelector('#select.chosen');
  }
  await page.click('#skinTab');
  await page.waitForSelector('#createSkin:enabled');
  assert.equal((await state()).selected, 2);
  await page.selectOption('#quality', steps);
  await page.fill('#noise', '42');
  const retry = !!process.env.RETRY;
  const response = page.waitForResponse(
    (r) => r.url().endsWith(retry ? '/retry' : '/textures') && r.request().method() === 'POST',
  );
  if (retry) {
    const t = (await state()).textures[0];
    assert.equal(t.id, fs.readFileSync('reports/texture/broken-id', 'utf8'));
    assert.equal(t.status, 'failed');
    assert.match(t.error, /tarkistussumma/);
    await page.screenshot({ path: prefix + '-error.png' });
    await page.click('#taskAction');
  } else await page.click('#createSkin');
  const { id } = await (await response).json();
  assert.ok(id);
  fs.writeFileSync(prefix + '-id', id);
  let progress = false;
  for (let i = 0; i < 600; i++) {
    const t = (await state()).textures.find((t) => t.id === id);
    if (i % 10 === 0 || t.status !== 'running')
      console.log(t.status, t.duration, t.progress.stage, t.progress.step, t.error);
    if (t.progress.step >= 1 && !progress) {
      await page.screenshot({ path: prefix + '-progress.png' });
      progress = true;
    }
    if (t.status === 'done') break;
    assert.ok(['queued', 'running'].includes(t.status), JSON.stringify(t));
    await page.waitForTimeout(2000);
  }
  assert.equal((await state()).textures.find((t) => t.id === id).status, 'done');
  await page.waitForSelector('[data-texture="' + id + '"].active', { timeout: 15000 });
  await page.waitForSelector('#render[data-ready=true]');
  await page.click('[data-angle="0"]');
  await page.waitForTimeout(400);
  await page.screenshot({ path: prefix + '-front.png' });
  assert.deepEqual(errors, []);
  console.log('PASS', id, steps);
} finally {
  console.log('errors', errors);
  await browser.close();
}
