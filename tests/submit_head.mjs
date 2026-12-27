// Run only against the isolated candidate service.
import { chromium } from 'playwright';
import assert from 'node:assert/strict';
const url = 'http://127.0.0.1:7876';
const browser = await chromium.launch({
  executablePath: process.env.HOME + '/.cache/ms-playwright/chromium-1243/chrome-linux64/chrome',
  args: ['--enable-unsafe-swiftshader', '--use-angle=swiftshader'],
});
const page = await browser.newPage({ viewport: { width: 1370, height: 910 } });
const errors = [];
page.on('pageerror', (e) => errors.push(String(e)));
try {
  await page.goto(url + '/?mode=advanced');
  await page.waitForSelector('#render[data-ready=true]', { timeout: 60000 });
  await page.click('#capture');
  await page.setInputFiles('#multiFiles', [
    'reports/phase3/source0.png',
    'reports/phase3/source2.png',
  ]);
  await page.selectOption('#captureMode', 'scan');
  await page.selectOption('#captureQuality', 'quick');
  await page.selectOption('#projection', 'pbr');
  await page.waitForSelector('#runCapture:enabled');
  assert.equal(await page.locator('#photoStrip button').count(), 2);
  const event = page.waitForResponse(
    (r) => r.url() === url + '/api/heads' && r.request().method() === 'POST',
  );
  await page.click('#runCapture');
  const response = await event;
  assert.equal(response.status(), 202);
  const { id } = await response.json();
  console.log(id);
  await page.waitForSelector('#progress');
  await page.waitForSelector('#headTools', { timeout: 140000 });
  await page.waitForSelector('#render[data-ready=true]', { timeout: 40000 });
  const result = await (await page.request.get(url + '/api/heads/' + id)).json();
  assert.equal(result.status, 'done');
  assert.equal(result.capture.cleanup, false);
  assert.equal(result.fit.views.length, 2);
  assert.deepEqual(errors, []);
  console.log('PASS', id, result.duration, result.ram, result.vram);
} finally {
  await page.screenshot({ path: 'reports/local/submit.png' });
  await browser.close();
}
