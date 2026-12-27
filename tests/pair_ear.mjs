import fs from 'node:fs';
import assert from 'node:assert/strict';
import { chromium } from 'playwright';

const url = process.env.STUDIO_URL || 'http://127.0.0.1:7876';
const out = process.env.OUT || 'reports/local/ear-fit/browser/';
const id = process.env.JOB || fs.readFileSync(out + 'job-id', 'utf8').trim();
const browser = await chromium.launch({
  executablePath: process.env.HOME + '/.cache/ms-playwright/chromium-1243/chrome-linux64/chrome',
  args: ['--enable-unsafe-swiftshader', '--use-angle=swiftshader'],
});
const page = await browser.newPage({ viewport: { width: 1400, height: 980 } });
const errors = [];
page.on('pageerror', (err) => errors.push(err.message));
page.on('response', (res) => { if (res.status() >= 400) errors.push(res.status()); });
const ready = (ear) => page.waitForSelector(
  '.linkedPair[data-ready="true"][data-ear="' + ear + '"]', { timeout: 60000 },
);
const hash = () => page.locator('.linkedPair canvas[data-frame]').evaluate((canvas) => {
  const data = canvas.getContext('2d').getImageData(0, 0, 1280, 1280).data;
  let result = 0;
  for (let k = 0; k < data.length; k += 212) result = (result * 31 + data[k]) >>> 0;
  return result;
});
try {
  await page.goto(url + '/?tyo=' + id + '&pari=6&korva=1');
  await ready(1);
  assert.match(await page.locator('#compareSource small').innerText(), /55 pisteen/);
  assert.equal(await page.locator('#ear2').isVisible(), false);
  await page.screenshot({path: out + 'profile.png'});
  const download = page.waitForEvent('download');
  await page.click('#savePair');
  const file = await download;
  assert.match(file.suggestedFilename(), /-6-korva1\.png$/);
  await file.saveAs(out + 'ear-profile.png');
  await page.click('[data-view="0"]');
  await ready(1);
  const a = await hash();
  await page.click('#ear2');
  await ready(2);
  assert.notEqual(await hash(), a);
  await page.setViewportSize({width: 390, height: 844});
  await page.screenshot({path: out + 'ear-mobile.png'});
  assert(await page.locator('#pairRegion').evaluate((el) => el.scrollWidth <= el.clientWidth + 1));
  await page.click('#faceRegion');
  await ready(0);
  assert.notEqual(await hash(), a);
  await page.click('#ear1');
  await ready(1);
  assert.equal(await hash(), a);
  await page.click('#neckRegion');
  await ready(0);
  assert.equal(await page.locator('.linkedPair').getAttribute('data-offset'), '232');
  assert.deepEqual(errors, []);
  console.log('PASS profile · both ears · PNG · mobile · face · neck');
} finally {
  await browser.close();
}
