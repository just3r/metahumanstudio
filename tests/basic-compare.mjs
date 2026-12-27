import { chromium } from 'playwright';
import assert from 'node:assert/strict';
const {
  STUDIO_URL = 'http://127.0.0.1:7865',
  JOB,
  CANDIDATE,
  OUT,
} = process.env;
if (!JOB) throw new Error('Set JOB for the test fixture.');
const browser = await chromium.launch({
  executablePath:
    process.env.CHROME ||
    process.env.HOME + '/.cache/ms-playwright/chromium-1243/chrome-linux64/chrome',
  args: ['--enable-unsafe-swiftshader', '--use-angle=swiftshader'],
});
const page = await browser.newPage({ viewport: { width: 1366, height: 830 } });
const errors = [],
  requests = [];
page.on('pageerror', (err) => errors.push(String(err)));
page.on('request', (req) => requests.push(req.url()));
page.on('response', (r) => {
  if (r.status() >= 400) errors.push(r.url());
});
page.on('console', (m) => {
  if (m.type() === 'error') errors.push(m.text());
});
const shot = async (n) => {
  if (OUT) {
    await page.waitForTimeout(200);
    await page.screenshot({ path: OUT + '/' + n + '.png' });
  }
};
const ready = async () => {
  await page.waitForSelector('.fitDisplay[data-ready=true]');
  assert(
    await page.locator('dialog').evaluate((e) => e.scrollWidth <= e.clientWidth + 1),
    'dialog overflow',
  );
};
try {
  if (CANDIDATE)
    for (const file of ['app.js', 'basic.css'])
      await page.route('**/static/' + file, (r) => r.fulfill({ path: CANDIDATE + '/' + file }));
  await page.goto(STUDIO_URL + '/?mode=basic&tyo=' + JOB);
  await page.waitForSelector('#render[data-ready=true]');
  assert.deepEqual(await page.locator('.basicActions .seg button').allTextContents(), [
    'Geometria',
    'Tekstuuri',
    'Vertaa kuviin',
  ]);
  await page.click('#basicCompare');
  await ready();
  assert.deepEqual(await page.locator('.fitModes button').allTextContents(), [
    'Valokuva',
    '3D-malli',
    'Vertailu',
    'Tarkkuus',
  ]);
  assert(
    !/aiempi|ennen|ehdokas|tarkennettu|keskivirhe|px/i.test(
      await page.locator('dialog').innerText(),
    ),
  );
  await shot('pair');
  await page.click('[data-layout=overlay]:is(button)');
  await ready();
  await page.locator('.fitBlend input').fill('72');
  assert.equal(await page.locator('.fitDisplay canvas').evaluate((c) => c.style.opacity), '0.72');
  await shot('overlay');
  for (const [i, width] of [1366, 390, 320].entries()) {
    await page.setViewportSize({ width, height: 820 });
    await page.click('button[data-frame="' + i + '"]');
    await ready();
    for (const mode of ['photo', 'model', 'points', 'compare']) {
      await page.click('[data-fit="' + mode + '"]');
      await ready();
      if (mode === 'points') {
        assert((await page.getAttribute('.fitPoints', 'src')).endsWith('/refined-points/' + i));
        assert(await page.isVisible('.fitGuide strong'));
        await shot('points-' + width);
      }
      if (mode === 'model') {
        assert.equal(await page.getAttribute('.fitDisplay canvas', 'data-fitted-view'), i + '/0/0');
        assert(await page.isHidden('.fitDisplay figure img'));
      }
      if (mode === 'photo') assert(await page.isHidden('.fitDisplay canvas'));
    }
    await page.click('button[data-layout=pair]');
    await ready();
    if (i === 1) await shot('mobile');
  }
  assert(!requests.some((r) => r.includes('/comparison/before')));
  await page.click('#close');
  await page.setViewportSize({ width: 1400, height: 940 });
  await page.click('#basicEdit');
  await page.click('#fitCheck');
  await page.waitForSelector('.linkedPair[data-ready=true]');
  for (const mode of ['before', 'refined', 'before-points', 'refined-points']) {
    await page.click('[data-mode="' + mode + '"]');
    assert(await page.isVisible('#fitErrors'));
    assert((await page.getAttribute('.fitCanvas .over', 'src')).includes('/' + mode + '/'));
  }
  assert(await page.isVisible('#precisionStats'));
  assert.deepEqual(errors, []);
  console.log(
    'PASS',
    STUDIO_URL,
    'Basic (3 views, 4 tabs, 2 layouts), Advanced (pair, all layers, metrics)',
  );
} finally {
  await browser.close();
}
