import { chromium } from 'playwright';
import fs from 'node:fs';
import assert from 'node:assert/strict';

const url = process.env.STUDIO_URL || 'http://127.0.0.1:7876';
const id = process.env.JOB || fs.readFileSync('reports/local/id', 'utf8').trim();
const out = process.env.OUT || 'reports/local/';
const path = process.env.HOME + '/.cache/ms-playwright/chromium-1243/chrome-linux64/chrome';
const browser = await chromium.launch({
  executablePath: fs.existsSync(path) ? path : undefined,
  args: ['--enable-unsafe-swiftshader', '--use-angle=swiftshader'],
});
const page = await browser.newPage({ viewport: { width: 1440, height: 960 } });
const errors = [];
const shot = async (name) => {
  await page.waitForTimeout(540);
  await page.screenshot({ path: out + name + '.png' });
};
page.on('pageerror', (err) => {
  errors.push(err.message);
  console.log(err.message);
});
page.on('console', (m) => {
  if (m.type() === 'error') {
    errors.push(m.text());
    console.log(m.text().slice(0, 320));
  }
});
page.on('request', (req) => {
  if (req.url().includes('locks.png')) errors.push('hair');
});
try {
  await page.addInitScript(() => localStorage.setItem('mh.hair', 'on'));
  await page.goto(url + '/?tyo=' + id);
  await page.waitForSelector('#render[data-ready=true]');
  await page.click('#skinTab');
  for (const name of ['hair', 'portraits', 'sway', 'hairDownload'])
    assert(!(await page.locator('#' + name).isVisible()));
  for (const angle of [0, -45, -90]) {
    await page.click('[data-angle="' + angle + '"]');
    await shot('angle' + angle);
  }
  await page.click('#geoTab');
  await shot('shape');
  await page.click('#fitCheck');
  await page.locator('#viewTabs button').last().click();
  await shot('comparison');
  await page.click('#close');
  await page.click('#capture');
  await page.click('#reuseSet');
  await page.waitForFunction(() => document.querySelector('#runCapture:enabled'));
  await page.selectOption('#captureMode', 'scan');
  await page.selectOption('#focalMode', 'manual');
  await shot('create');
  await page.click('#clearSet');
  await page.setInputFiles('#multiFiles', [
    'reports/phase3/source0.png',
    'reports/phase3/source2.png',
  ]);
  await page.waitForSelector('#runCapture:enabled');
  assert.equal(await page.locator('#photoStrip button').count(), 2);
  await page.fill('#photoZoom', '.13');
  await page.click('#removePhoto');
  assert(await page.locator('#runCapture').isDisabled());
  await page.setViewportSize({ width: 390, height: 844 });
  await shot('create-mobile');
  await page.click('#close');
  await page.setViewportSize({ width: 1440, height: 960 });
  await page.click('#downloadHead');
  await shot('download');
  await page.click('#close');
  await page.click('#animateHead');
  await page.waitForSelector('#faceStage canvas', { timeout: 65000 });
  assert.equal(await page.locator('#targets input').count(), 51);
  await shot('eyes');
  await page.click('#demo51');
  await shot('smile');
  await page.click('#reset51');
  for (const side of ['Left', 'Right'])
    await page.getByLabel('eyeBlink' + side, { exact: true }).fill('1');
  await shot('blink');
  await page.click('#reset51');
  await page.getByLabel('jawOpen', { exact: true }).fill('.7');
  await shot('jaw');
  await page.setViewportSize({ width: 390, height: 844 });
  await page.click('#reset51');
  await shot('morph-mobile');
  await page.click('#close');
  await shot('mobile');
  assert.deepEqual(errors, []);
  console.log('PASS', id, browser.version());
} catch (e) {
  await shot('failure');
  throw e;
} finally {
  await browser.close();
}
