import fs from 'node:fs';
import assert from 'node:assert/strict';
import { chromium, firefox } from 'playwright';
const {
  STUDIO_URL = 'http://127.0.0.1:7876',
  JOB,
  OUT = 'reports/temple/browser',
  FIREFOX,
  RESTORE,
} = process.env;
const browser = FIREFOX
  ? await firefox.launch({ headless: false, firefoxUserPrefs: { 'webgl.force-enabled': true } })
  : await chromium.launch({
      executablePath:
        process.env.HOME + '/.cache/ms-playwright/chromium-1243/chrome-linux64/chrome',
      args: ['--enable-unsafe-swiftshader', '--use-angle=swiftshader'],
    });
const page = await browser.newPage({ viewport: { width: 1440, height: 980 } });
fs.mkdirSync(OUT, { recursive: true });
const errors = [];
page.on('pageerror', (err) => {
  errors.push(err.message);
  console.log(String(err));
});
const shot = async (name) => page.screenshot({ path: OUT + '/' + name + '.png' });
try {
  await page.goto(STUDIO_URL + '/?tyo=' + JOB + '&pari=1');
  await page.waitForSelector('.linkedPair[data-ready=true]', { timeout: 80000 });
  assert.match(await page.textContent('#precisionStats'), /17,0 → 15,9 cm · Säätö −8 %/);
  for (const i of [0, 4, 5]) {
    await page.click('[data-view="' + i + '"]');
    await page.waitForSelector('.linkedPair[data-ready=true]', { timeout: 45000 });
    await page.locator('.linkedPair').screenshot({ path: OUT + '/pair' + i + '.png' });
  }
  await page.click('#close');
  await page.waitForSelector('#render[data-ready=true]');
  await page.click('#capture');
  assert.equal(await page.inputValue('#templeWidth'), '-8');
  await page.click('#reuseSet');
  await page.waitForSelector('#clearSet:enabled');
  assert.equal(await page.inputValue('#templeWidth'), '0');
  await page.click('#clearSet');
  assert.equal(await page.inputValue('#templeWidth'), '-8');
  await page.click('#templeEdit summary');
  const ready = (n) =>
    page.waitForSelector('#widthPreview[data-percent="' + n + '"]', { timeout: 20000 });
  await ready(-8);
  const same = () =>
    page.evaluate(
      () =>
        document.querySelector('#widthSource').toDataURL() ===
        document.querySelector('#widthPreview').toDataURL(),
    );
  assert.ok(await same());
  await page.click('#widthReset');
  await ready(0);
  assert.ok(!(await same()));
  assert.equal(await page.textContent('#rebuildHead'), 'Tallenna leveys kopiona');
  await page.locator('#widthPreview').scrollIntoViewIfNeeded();
  await shot('preview');
  await page.setViewportSize({ width: 390, height: 844 });
  await page.locator('#templeWidth').focus();
  await page.keyboard.press('Home');
  await ready(-10);
  await page.locator('#widthPair').scrollIntoViewIfNeeded();
  await shot('mobile');
  assert.ok(await page.locator('.capture').evaluate((e) => e.scrollWidth <= e.clientWidth));
  await page.setViewportSize({ width: 1440, height: 980 });
  await page.click('#widthReset');
  await ready(0);
  if (RESTORE) {
    assert.equal(STUDIO_URL, 'http://127.0.0.1:7876');
    const sent = page.waitForResponse((r) =>
      r.url().endsWith('/rebuild?quality=max&temple_width=0'),
    );
    await page.click('#rebuildHead');
    const response = await sent;
    assert.equal(response.status(), 202);
    const { id } = await response.json();
    fs.writeFileSync(OUT + '/restored-id', id);
    console.log('Rebuild', id);
  }
  assert.deepEqual(errors, []);
  console.log('PASS');
} catch (e) {
  await shot('error');
  throw e;
} finally {
  await browser.close();
}
