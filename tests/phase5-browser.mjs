import fs from 'node:fs';
import assert from 'node:assert/strict';
import { chromium, firefox } from 'playwright';
const {
  STUDIO_URL = 'http://127.0.0.1:7876',
  JOB,
  OUT = 'reports/phase5/browser',
  FIREFOX,
  RESULT,
  REBUILD,
  NOSE,
} = process.env;
if (!JOB) throw new Error('Set JOB for the test fixture.');
const browser = FIREFOX
  ? await firefox.launch({ headless: false, firefoxUserPrefs: { 'webgl.force-enabled': true } })
  : await chromium.launch({
      executablePath:
        process.env.HOME + '/.cache/ms-playwright/chromium-1243/chrome-linux64/chrome',
      args: ['--enable-unsafe-swiftshader', '--use-angle=swiftshader'],
    });
const page = await browser.newPage({ viewport: { width: 1440, height: 960 } });
fs.mkdirSync(OUT, { recursive: true });
const errors = [];
page.on('pageerror', (err) => {
  errors.push(err.message);
  console.log(String(err));
});
const shot = async (n) => page.screenshot({ path: OUT + '/' + n + '.png' });
try {
  await page.goto(
    STUDIO_URL + '/?tyo=' + JOB + (NOSE ? '&pari=6&nena=1' : RESULT ? '&pari=1' : ''),
  );
  if (RESULT || NOSE) {
    await page.waitForSelector('.linkedPair[data-ready=true]', { timeout: 80000 });
    if (NOSE) {
      await page.waitForSelector('.linkedPair[data-nose=true][data-ready=true]');
      await page.click('#faceRegion');
      await page.waitForSelector('.linkedPair[data-nose=false][data-ready=true]');
    }
    assert.ok((await page.locator('#precisionStats').textContent()).includes('ehdokasta'));
    for (const i of [0, 4, 5]) {
      await page.click('[data-view="' + i + '"]');
      await page.waitForSelector('.linkedPair[data-ready=true]', { timeout: 50000 });
      await page.waitForTimeout(300);
      await page.locator('.linkedPair').screenshot({ path: OUT + '/pair' + i + '.png' });
      if (!i) await shot('result');
    }
    await page.click('#noseRegion');
    for (const i of [5, 4, 0]) {
      await page.click('[data-view="' + i + '"]');
      await page.waitForSelector('.linkedPair[data-nose=true][data-ready=true]');
      await page.locator('.linkedPair').screenshot({ path: OUT + '/nose' + i + '.png' });
    }
    const save = page.waitForEvent('download');
    await page.click('#savePair');
    const download = await save;
    assert.ok(download.suggestedFilename().endsWith('-nena.png'));
    await download.saveAs(OUT + '/nose-export.png');
    await page.click('#ear1');
    await page.waitForSelector('.linkedPair[data-nose=false][data-ear="1"][data-ready=true]');
    await page.click('#close');
  }
  await page.waitForSelector('#render[data-ready=true]', { timeout: 80000 });
  await page.click('#capture');
  assert.equal(await page.locator('#captureQuality option').count(), 4);
  await page.selectOption('#captureQuality', 'max');
  assert.match(await page.textContent('#planTitle'), /256/);
  assert.match(await page.textContent('.viewGuide'), /Vapaat kuvakulmat/);
  const event = page.waitForResponse((r) => r.url().endsWith('/heads/angles'), { timeout: 65000 });
  await page.click('#checkViews');
  const res = await event;
  console.log(res.status(), await res.text());
  assert.equal(res.status(), 200);
  await page.waitForSelector('#angleReport[data-coverage=partial]');
  assert.match(await page.textContent('#angleReport'), /vastakkaiselta/);
  await shot('capture');
  await page.setViewportSize({ width: 390, height: 844 });
  await shot('mobile');
  assert.ok(await page.locator('.capture').evaluate((e) => e.scrollWidth <= e.clientWidth));
  await page.setViewportSize({ width: 1440, height: 960 });
  if (REBUILD) {
    assert.equal(STUDIO_URL, 'http://127.0.0.1:7876');
    await page.selectOption('#captureQuality', 'ultra');
    const sent = page.waitForResponse((r) => {
      const url = new URL(r.url());
      return url.pathname.endsWith('/rebuild') && url.searchParams.get('quality') === 'ultra';
    });
    await page.click('#rebuildHead');
    const response = await sent;
    assert.equal(response.status(), 202);
    const { id } = await response.json();
    fs.writeFileSync(OUT + '/ultra-id', id);
    console.log('Rebuild', id);
  } else {
    await page.selectOption('#captureQuality', 'ultra');
    await page.click('#reuseSet');
    const count = (await res.json()).angles.length;
    await page.waitForFunction(
      (n) => document.querySelectorAll('#photoStrip button').length === n,
      count,
    );
    await page.waitForSelector('#runCapture:enabled');
    assert.match(await page.textContent('#planTitle'), /128/);
    await shot('reuse');
    for (let i = 0; i < count - 1; i++) await page.click('#removePhoto');
    assert.match(await page.textContent('#planTitle'), /64/);
    assert.ok(await page.isEnabled('#runCapture'));
    await page.selectOption('#captureQuality', 'quick');
    assert.match(await page.textContent('#planTitle'), /Pika/);
  }
  assert.deepEqual(errors, []);
  console.log('PASS');
} catch (e) {
  await shot('error');
  throw e;
} finally {
  await browser.close();
}
