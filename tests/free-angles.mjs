import fs from 'node:fs';
import assert from 'node:assert/strict';
import { chromium, firefox } from 'playwright';
const {
  JOB,
  STUDIO_URL = 'http://127.0.0.1:7876',
  OUT = 'reports/free/browser',
  FIREFOX,
  UPLOAD,
} = process.env;
assert.ok(JOB);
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
  await page.goto(STUDIO_URL + '/?tyo=' + JOB + '&pari=1');
  await page.waitForSelector('.linkedPair[data-ready=true]', { timeout: 80000 });
  const result = await (await page.request.get(STUDIO_URL + '/api/heads/' + JOB)).json();
  const use = result.fit.photo_fit;
  assert.equal(use.order[0], 5);
  assert.equal(use.shares.length, 6);
  assert.ok(
    use.shares.every((w) => w > 0) && Math.abs(use.shares.reduce((a, b) => a + b) - 1) < 1e-6,
  );
  for (const [i, n] of use.order.entries()) {
    await page.click('[data-view="' + i + '"]');
    await page.waitForSelector(
      '.linkedPair[data-ready=true] canvas[data-frame="' + i + '"][data-ready=true]',
      { timeout: 50000 },
    );
    const text = await page.textContent('#viewUse');
    assert.ok(text.startsWith((i ? 'Kuva ' : 'Pääkuva ') + (n + 1)));
    assert.ok(text.includes('Kääntö ' + Math.round(use.pose[i][0]) + '°'));
    assert.match(text, /Ihon kuvapainosta/);
    console.log(text);
    if (i < 3) await shot('angle-' + i);
  }
  await page.click('#close');
  await page.waitForSelector('#render[data-ready=true]');
  await page.click('#capture');
  await page.selectOption('#captureQuality', result.capture.quality);
  if (result.fit.eyelid_fit) await page.waitForSelector('#refreshLids');
  if (UPLOAD) {
    assert.equal(STUDIO_URL, 'http://127.0.0.1:7876');
    await page.setInputFiles(
      '#multiFiles',
      [3, 2, 0].map((i) => UPLOAD + '/image' + i + '.png'),
    );
    await page.waitForSelector('#photoStrip button:nth-child(3)');
    const response = page.waitForResponse((r) => r.url().endsWith('/heads/angles'), {
      timeout: 80000,
    });
    await page.click('#checkViews');
    const data = await response;
    const obs = await data.json();
    console.log('Uploaded', data.status(), obs);
    assert.equal(data.status(), 200);
    assert.equal(obs.primary, 2);
    await page.waitForSelector('#angleReport table');
    assert.equal(await page.locator('#angleReport tbody tr').count(), 3);
    await shot('uploads');
    await page.setViewportSize({ width: 390, height: 844 });
    assert.ok(await page.locator('.capture').evaluate((e) => e.scrollWidth <= e.clientWidth));
    await shot('mobile');
    await page.setViewportSize({ width: 1440, height: 960 });
    await page.selectOption('#captureMode', 'scan');
    await page.selectOption('#focalMode', 'manual');
    await page.fill('#focalValues', '48 75 82');
    await page.click('#photoStrip button:nth-child(2)');
    await page.click('#frontPhoto');
    assert.equal(await page.inputValue('#focalValues'), '75 48 82');
    assert.equal(await page.textContent('#angleReport'), '');
    assert.equal(await page.textContent('#frontPhoto'), 'Valitse autom.');
    await page.click('#frontPhoto');
    assert.equal(await page.textContent('#frontPhoto'), 'Pääkuvaksi');
  }
  assert.deepEqual(errors, []);
  console.log('PASS', FIREFOX ? 'Firefox' : 'Chromium', JOB);
} finally {
  await browser.close();
}
