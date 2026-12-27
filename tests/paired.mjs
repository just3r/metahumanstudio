import fs from 'node:fs';
import assert from 'node:assert/strict';
import { chromium } from 'playwright';
const browser = await chromium.launch({
  executablePath: process.env.HOME + '/.cache/ms-playwright/chromium-1243/chrome-linux64/chrome',
  args: ['--enable-unsafe-swiftshader', '--use-angle=swiftshader'],
});
const page = await browser.newPage({ viewport: { width: 1570, height: 1160 } });
const out = process.env.OUT || 'reports/local/pairs/';
fs.mkdirSync(out, { recursive: true });
const id = process.env.JOB || fs.readFileSync('reports/local/id', 'utf8').trim();
const errors = [];
page.on('pageerror', (e) => {
  errors.push(e.message);
  console.log(e.message);
});
page.on('response', (r) => {
  if (r.status() >= 400) errors.push([r.status(), r.url()]);
});
try {
  await page.goto(
    (process.env.STUDIO_URL || 'http://127.0.0.1:7876') +
      '/?tyo=' +
      id +
      (process.env.DIRECT ? '&pari=1' : '') +
      (process.env.EDITED ? '&hiukset=0' : '') +
      (process.env.NECK ? '&kaula=1' : ''),
  );
  await page.waitForSelector('#render[data-ready=true]', { timeout: 60000 });
  if (!process.env.DIRECT) await page.click('#fitCheck');
  for (const [index, name] of [
    [0, 'front'],
    [1, 'front2'],
    [2, 'angle'],
    [3, 'side'],
    [4, 'angle2'],
    [5, 'side2'],
  ]) {
    if (index >= Number(process.env.COUNT || 6)) break;
    if (index) await page.click('[data-view="' + index + '"]');
    await page.waitForSelector('.linkedPair[data-ready=true]');
    const edited = !!process.env.EDITED && !(process.env.NECK && index === 0);
    assert.equal(await page.locator('.linkedPair').getAttribute('data-edited'), String(edited));
    assert.equal(
      Number(await page.locator('.linkedPair').getAttribute('data-offset')) > 0,
      !!process.env.NECK,
    );
    await page.locator('.linkedPair').screenshot({ path: out + name + '.png' });
    const ev = page.waitForEvent('download');
    await page.click('#savePair');
    const download = await ev;
    assert.equal(download.suggestedFilename().endsWith('-AI.png'), edited);
    assert.equal(download.suggestedFilename().includes('-kaula'), !!process.env.NECK);
    await download.saveAs(out + name + '-full.png');
    if (!index) await page.screenshot({ path: out + 'dialog.png' });
    console.log('PASS', name);
  }
  if (process.env.NECK) {
    await page.click('#faceRegion');
    await page.waitForSelector('.linkedPair[data-ready=true][data-offset="0"]');
    await page.locator('.linkedPair').screenshot({ path: out + 'pan-back.png' });
    await page.click('#neckRegion');
    await page.waitForSelector('.linkedPair[data-ready=true]:not([data-offset="0"])');
  }
  if (process.env.EDITED && (await page.locator('#realReference').isVisible())) {
    await page.click('#realReference');
    await page.waitForSelector('.linkedPair[data-ready=true][data-edited=false]');
    await page.locator('.linkedPair').screenshot({ path: out + 'restored.png' });
    await page.click('#baldReference');
    await page.waitForSelector('.linkedPair[data-ready=true][data-edited=true]');
  }
  await page.click('[data-mode=refined]');
  assert(await page.locator('#wipe').isVisible());
  await page.click('[data-mode=pair]');
  await page.waitForSelector('.linkedPair[data-ready=true]');
  await page.click('#close');
  assert.deepEqual(errors, []);
} finally {
  await page.screenshot({ path: out + 'last.png' });
  console.log(errors);
  await browser.close();
}
