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
const folder = 'reports/texture/',
  port = process.env.PORT || '7876',
  url = 'http://127.0.0.1:' + port;
const full = fs.readFileSync(folder + 'full-id', 'utf8'),
  preview = fs.readFileSync(folder + 'preview-id', 'utf8');
const id = process.env.JOB;
const state = async () =>
  (await (await page.request.get(url + '/api/state')).json()).jobs.find((j) => j.id === id);
page.on('pageerror', (e) => errors.push(String(e)));
page.on('console', (m) => {
  if (['warning', 'error'].includes(m.type())) errors.push(m.text());
});
page.on('response', (r) => {
  if (r.status() >= 400) errors.push([r.status(), r.url()]);
});
async function choose(t) {
  await page.click('[data-texture="' + t + '"]');
  await page.waitForSelector('#render[data-ready=true]');
}
async function bind(t, s = 2, variant = 'face') {
  if (await page.isEnabled('#bind')) await page.click('#bind');
  await page.waitForSelector('#bind.chosen:disabled');
  const b = (await state()).bindings[s];
  assert.ok(b);
  assert.equal(b.texture, t);
  assert.equal(b.variant, variant);
}
async function download(button, name) {
  await page.waitForSelector(button + ':enabled');
  const event = page.waitForEvent('download', { timeout: 45000 });
  await page.click(button);
  await (await event).saveAs(folder + name);
}
async function restore() {
  const response = page.waitForResponse(
    (r) => r.url().endsWith('/binding') && r.request().method() === 'POST',
  );
  await page.click('#restore');
  assert.equal((await response).status(), 200);
  await page.waitForSelector('#bind:not(.chosen)');
  await page.waitForSelector('#restore:disabled');
}
try {
  await page.goto(url + '/?tyo=' + id);
  await page.waitForSelector('#render[data-ready=true]');
  await page.click('#skinTab');
  if (port === '7876') {
    await choose(preview);
    await bind(preview);
    await page.click('#rawMap');
    await page.waitForSelector('#render[data-ready=true]');
    assert.equal(await page.isDisabled('#export'), true);
    await bind(preview, 2, 'raw');
    await page.reload();
    await page.waitForSelector('#rawMap.active');
    await page.waitForSelector('#render[data-ready=true]');
    await restore();
    assert.ok(!(await state()).bindings[2]);
    await download('#export', 'geometry-only.zip');
    await page.click('[data-seed="1"]');
    await choose(full);
    await bind(full, 1);
    await page.screenshot({ path: folder + 'sibling.png' });
    await restore();
    await page.click('[data-seed="2"]');
  }
  await choose(full);
  await page.click('#faceMap');
  await bind(full);
  await page.reload();
  await page.waitForSelector('#render[data-ready=true]');
  await page.waitForSelector('[data-texture="' + full + '"].active');
  await page.waitForSelector('#bind.chosen');
  await page.click('#wire');
  await page.screenshot({ path: folder + 'wire.png' });
  await page.click('#solid');
  await page.click('[data-angle="0"]');
  await download('#png', 'Skin.png');
  await download('#export', 'MetaHuman-Skin.zip');
  await page.waitForSelector('#export:enabled');
  await page.click('#steps');
  await page.getByText('Lataa tarkistettu ZIP').waitFor();
  await page.screenshot({ path: folder + 'unreal.png' });
  const j = await state();
  const eid = j.versions[2].export;
  const zip = await page.request.get(url + '/api/exports/' + eid);
  assert.ok((await zip.body()).equals(fs.readFileSync(folder + 'MetaHuman-Skin.zip')));
  assert.equal(j.selected, 2);
  assert.equal(j.bindings[2].texture, full);
  fs.writeFileSync(folder + 'selection.json', JSON.stringify(j, null, 2));
  assert.deepEqual(errors, []);
  console.log('PASS', eid, full);
} finally {
  console.log('errors', errors);
  await browser.close();
}
