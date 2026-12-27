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
page.on('pageerror', (e) => errors.push(String(e)));
const url = 'http://127.0.0.1:7876',
  job = process.env.JOB;
try {
  await page.goto(url + '/?tyo=' + job);
  await page.waitForSelector('#render[data-ready=true]');
  await page.click('#skinTab');
  const res = page.waitForResponse(
    (r) => r.url().endsWith('/textures') && r.request().method() === 'POST',
  );
  await page.click('#createSkin');
  const { id } = await (await res).json();
  const read = async () =>
    (await (await page.request.get(url + '/api/state')).json()).jobs
      .find((j) => j.id === job)
      .textures.find((t) => t.id === id);
  await page.waitForFunction(
    () => document.querySelector('#skinStage').textContent !== 'Jonossa',
    null,
    { timeout: 210000 },
  );
  for (let i = 0; i < 460; i++) {
    const t = await read();
    if (t.status === 'running' && t.progress.step > 0) break;
    await page.waitForTimeout(500);
  }
  const task = await read();
  console.log(task.status, task.progress);
  assert.equal(task.status, 'running');
  assert.ok(task.progress.step > 0);
  await page.click('#taskAction');
  await page.waitForFunction(
    () => document.querySelector('#skinStage').textContent === 'Peruutettu',
  );
  assert.equal((await read()).status, 'cancelled');
  assert.deepEqual(errors, []);
  console.log('PASS cancel', id);
} finally {
  await browser.close();
}
