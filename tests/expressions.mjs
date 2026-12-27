import { chromium } from 'playwright';
import fs from 'node:fs';
import assert from 'node:assert/strict';
const path =
  process.env.CHROME ||
  process.env.HOME + '/.cache/ms-playwright/chromium-1243/chrome-linux64/chrome';
const browser = await chromium.launch({
  executablePath: fs.existsSync(path) ? path : undefined,
  args: ['--enable-unsafe-swiftshader', '--use-angle=swiftshader'],
});
const page = await browser.newPage({ viewport: { width: 1480, height: 1040 } });
const url = process.env.STUDIO_URL || 'http://127.0.0.1:7876',
  dir = process.env.OUT || (process.env.PHASE3 ? 'reports/phase3/' : 'reports/texture/collage/');
const job = fs.readFileSync(dir + 'job-id', 'utf8').trim();
const errors = [];
page.on('pageerror', (e) => {
  errors.push(String(e));
  console.log(e);
});
page.on('console', (m) => {
  if (['warning', 'error'].includes(m.type())) {
    console.log(m.text());
    if (m.type() === 'error') errors.push(m.text());
  }
});
page.on('response', (r) => {
  if (r.status() >= 400) errors.push([r.status(), r.url()]);
});
try {
  await page.goto(url + '/?tyo=' + job);
  if (JSON.parse(fs.readFileSync('frontend/features.json')).hair) {
    await page.waitForSelector('#render[data-hair=on]');
    await page.click('#portraits', { timeout: 6000 });
    for (const name of ['Edestä', 'Viisto', 'Sivulta', 'Vasen', 'Takaa']) {
      await page.getByRole('dialog').getByRole('button', { name }).click();
      await page.waitForFunction(
        () => document.querySelector('.rayPortrait')?.naturalWidth === 1120,
      );
      if (name === 'Viisto') await page.screenshot({ path: dir + 'groom-view.png' });
    }
    await page.click('#close');
  } else {
    await page.waitForSelector('#render[data-ready=true]');
    for (const id of ['hair', 'portraits', 'sway', 'hairDownload'])
      assert(!(await page.locator('#' + id).isVisible()));
    await page.screenshot({ path: dir + 'paused.png' });
  }
  await page.click('#expressions');
  await page.waitForSelector('#performance canvas', { timeout: 30000 });
  await page.waitForFunction(() => Number(document.querySelector('#scrub').value) > 0.1);
  await page.click('#play');
  const ev = page.waitForEvent('download');
  await page.click('.playback a');
  await (await ev).saveAs(dir + 'Studio-Ilmeet.glb');
  for (const time of [0, 0.73, 1.22, 2.9, 4.35, 6.76, 10.18]) {
    await page.fill('#scrub', String(time));
    await page.waitForTimeout(240);
    const shot = await page
      .locator('#performance')
      .screenshot({ path: dir + 'expression-' + time + '.png' });
    assert(shot.length > 30000);
    console.log(time, shot.length);
  }
  await page.click('#play');
  await page.setViewportSize({ width: 390, height: 844 });
  await page.waitForTimeout(400);
  await page.screenshot({ path: dir + 'expression-mobile.png' });
  await page.click('#close');
  await page.waitForTimeout(150);
  assert.deepEqual(errors, []);
  console.log('PASS');
} catch (e) {
  await page.screenshot({ path: dir + 'rig-failure.png' });
  throw e;
} finally {
  await browser.close();
}
