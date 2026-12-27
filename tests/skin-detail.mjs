import fs from 'node:fs';
import { chromium } from 'playwright';
import assert from 'node:assert/strict';
const root = process.env.REPORT_ROOT || 'reports/skin';
const id = fs.readFileSync(root + '/final-id', 'utf8').trim();
const base = process.env.STUDIO_URL || 'http://127.0.0.1:7876',
  out = root + '/' + (process.env.OUT || 'candidate');
fs.mkdirSync(out, { recursive: true });
const browser = await chromium.launch({
  executablePath: process.env.HOME + '/.cache/ms-playwright/chromium-1243/chrome-linux64/chrome',
  args: ['--enable-unsafe-swiftshader', '--use-angle=swiftshader'],
});
const page = await browser.newPage({ viewport: { width: 1440, height: 960 } });
const errors = [];
page.on('pageerror', (e) => errors.push(String(e)));
try {
  await page.goto(base + '/?tyo=' + id + '&pari=1&hiukset=0');
  const pair = page.locator('.linkedPair[data-edited=true][data-ready=true]');
  await pair.waitFor({ timeout: 50000 });
  await pair.screenshot({ path: out + '/bald.png' });
  console.log(await page.textContent('#precisionStats'));
  assert.match(await page.textContent('#precisionStats'), /Päälaki −5 mm/);
  if (['reports/lids', 'reports/match'].includes(root))
    assert.match(await page.textContent('#precisionStats'), /Luomien rajaus/);
  if (root === 'reports/match') {
    assert.match(await page.textContent('#precisionStats'), /Silmien sisänurkat sovitettu/);
    assert.match(await page.textContent('#precisionStats'), /Korvien ulkoreunan poikkeama/);
  }
  const saved = page.waitForEvent('download');
  await page.click('#savePair');
  await (await saved).saveAs(out + '/studio.png');
  await page.click('#realReference');
  for (const i of [0, 4, 5]) {
    await page.click('[data-view="' + i + '"]');
    await page.waitForSelector('.linkedPair[data-edited=false][data-ready=true]');
    await page.locator('.linkedPair').screenshot({ path: out + '/pair' + i + '.png' });
  }
  await page.click('#ear1');
  await page.waitForSelector('.linkedPair[data-ear="1"][data-ready=true]');
  await page.locator('.linkedPair').screenshot({ path: out + '/ear.png' });
  await page.click('#close');
  await page.waitForSelector('#render[data-ready=true]');
  await page.click('#capture');
  assert.equal(await page.inputValue('#skinDetail'), 'guide');
  assert.equal(await page.inputValue('#crownMm'), '5');
  assert.equal(await page.isChecked('#refineEars'), true);
  if (['reports/lids', 'reports/match'].includes(root)) {
    assert.equal(await page.isChecked('#refineLids'), true);
    await page.uncheck('#refineLids');
    assert.equal(await page.textContent('#rebuildHead'), 'Tallenna muutokset kopiona');
    await page.check('#refineLids');
  }
  if (root === 'reports/match') {
    assert.equal(await page.isChecked('#matchTone'), true);
    await page.uncheck('#matchTone');
    assert.equal(await page.textContent('#rebuildHead'), 'Tallenna muutokset kopiona');
    await page.check('#matchTone');
  }
  await page.selectOption('#skinDetail', 'photo');
  assert.equal(await page.textContent('#rebuildHead'), 'Tallenna muutokset kopiona');
  await page.selectOption('#skinDetail', 'guide');
  await page.locator('#guideNote').scrollIntoViewIfNeeded();
  await page.screenshot({ path: out + '/detail.png' });
  await page.setViewportSize({ width: 390, height: 844 });
  await page.locator('#guideNote').scrollIntoViewIfNeeded();
  await page.screenshot({ path: out + '/small.png' });
  assert.ok(await page.locator('.capture').evaluate((e) => e.scrollWidth <= e.clientWidth));
  assert.deepEqual(errors, []);
  console.log('PASS');
} catch (e) {
  await page.screenshot({ path: out + '/error.png' });
  throw e;
} finally {
  await browser.close();
}
