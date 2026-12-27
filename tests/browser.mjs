import { chromium } from 'playwright';
import fs from 'node:fs';
import assert from 'node:assert/strict';
const path =
  process.env.CHROME || process.env.HOME + '/.cache/ms-playwright/chromium-1243/chrome-linux64/chrome';
const browser = await chromium.launch({
  executablePath: fs.existsSync(path) ? path : undefined,
  args: ['--enable-unsafe-swiftshader', '--use-angle=swiftshader'],
});
const page = await browser.newPage({ viewport: { width: 1440, height: 920 } });
const errors = [];
const seed = Number(process.argv[2] || 2);
const id = fs.readFileSync('reports/last-id', 'utf8');
page.on('pageerror', (e) => errors.push(String(e)));
page.on('console', (m) => {
  if (m.type() === 'error') errors.push(m.text());
});
page.on('response', (r) => {
  if (r.status() >= 400) errors.push([r.status(), r.url()]);
});
const url = 'http://127.0.0.1:' + fs.readFileSync('state/port', 'utf8').trim();
async function capture(name, fullPage = false) {
  await page.waitForTimeout(620);
  await page.screenshot({ path: 'reports/' + name + '.png', fullPage });
}
try {
  await page.goto(url + '/?mode=advanced');
  await page.waitForSelector('#render[data-ready=true]');
  assert.equal(await page.locator('#cards button').count(), 4);
  await page.click('[data-seed="' + seed + '"]');
  await page.click('#compare');
  await page.click('[data-angle="0"]');
  await capture('photo-compare');
  await page.selectOption('#left', seed === 0 ? '1' : '0');
  await page.click('[data-angle="-45"]');
  await capture('compare');
  await page.click('[data-angle="-90"]');
  await page.click('#wire');
  await capture('wire');
  await page.click('#solid');
  await page.click('#compare');
  await page.click('#full');
  const box = await page.locator('#render').boundingBox();
  await page.mouse.move(box.width / 2, box.height / 2);
  await page.mouse.down();
  await page.mouse.move(box.width / 2 + 110, box.height / 2 - 12, { steps: 5 });
  await page.mouse.up();
  await page.mouse.wheel(0, -195);
  await capture('rotate');
  await page.keyboard.press('Escape');
  await page.click('#reset');
  if (await page.isEnabled('#select')) await page.click('#select');
  await page.waitForSelector('#export:enabled');
  const event = page.waitForEvent('download', { timeout: 35000 });
  await page.click('#export');
  const download = await event;
  await download.saveAs('reports/MetaHuman.zip');
  await page.waitForSelector('#export:enabled');
  const state = await page.evaluate(() => fetch('/api/state').then((r) => r.json()));
  const j = state.jobs.find((j) => j.id === id);
  assert.equal(j.selected, seed);
  assert.ok(j.versions[seed].export);
  fs.writeFileSync('reports/selected.json', JSON.stringify(j, null, 2));
  await page.reload();
  await page.waitForSelector('#render[data-ready=true]');
  await page.waitForSelector('#cards .chosen.active');
  assert.equal(Number(await page.locator('#cards .chosen').getAttribute('data-seed')), seed);
  await capture('desktop');
  await page.click('#steps');
  await capture('unreal-status');
  await page.click('#close');
  await page.click('#history');
  await page.waitForSelector('dialog .entry');
  await page.click('#close');
  await page.setViewportSize({ width: 1280, height: 720 });
  await capture('laptop');
  await page.setViewportSize({ width: 390, height: 844 });
  await capture('mobile', true);
  assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), 390);
  await page.click('[data-seed="1"]');
  await page.click('#compare');
  await capture('mobile-compare', true);
  await page.setViewportSize({ width: 340, height: 750 });
  assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), 340);
  console.log({ id, seed, browser: browser.version(), download: download.suggestedFilename(), errors });
  assert.deepEqual(errors, []);
} finally {
  await browser.close();
}
