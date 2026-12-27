import { firefox } from 'playwright';
import fs from 'node:fs';
import assert from 'node:assert/strict';
const dir = process.env.OUT || 'reports/local/ear/live/';
const id = fs.readFileSync(dir + 'job-id', 'utf8').trim();
const browser = await firefox.launch({
  headless: false,
  firefoxUserPrefs: { 'webgl.force-enabled': true, 'webgl.disabled': false },
});
const page = await browser.newPage({ viewport: { width: 1480, height: 1030 } });
const errors = [];
page.on('pageerror', (err) => errors.push(String(err)));
try {
  await page.goto(
    (process.env.STUDIO_URL || 'http://127.0.0.1:7876') +
      '/?tyo=' +
      id +
      '&pari=6' +
      (process.env.NECK ? '&kaula=1' : '') +
      (process.env.EDITED ? '&hiukset=0' : ''),
  );
  await page.waitForSelector('.linkedPair[data-ready="true"]', { timeout: 60000 });
  assert.equal(
    await page.locator('.linkedPair canvas[data-frame]').getAttribute('data-frame'),
    '5',
  );
  if (process.env.EDITED) {
    assert.equal(await page.locator('.linkedPair').getAttribute('data-edited'), 'true');
    await page.click('#realReference');
    await page.waitForSelector('.linkedPair[data-ready="true"][data-edited="false"]');
    await page.click('#baldReference');
    await page.waitForSelector('.linkedPair[data-ready="true"][data-edited="true"]');
  }
  await page.click('.fitCheck summary');
  assert.match(await page.locator('.fitCheck details').textContent(), /Korvien rajojen/);
  await page.screenshot({ path: dir + 'linked-firefox.png' });
  await page.setViewportSize({ width: 390, height: 844 });
  if (process.env.NECK) {
    if (process.env.CHECK_NECK) {
      assert.match(await page.locator('#neckStatus').innerText(), /Kurkun etureunan poikkeama/);
    }
    await page.waitForSelector('.linkedPair[data-ready="true"][data-offset="128"]');
    await page.screenshot({ path: dir + 'linked-neck-mobile.png' });
    await page.click('[data-view="0"]');
    await page.waitForSelector(
      '.linkedPair[data-ready="true"][data-offset="232"][data-edited="false"]',
    );
    assert(!(await page.locator('#pairPhoto').isVisible()));
    await page.click('#faceRegion');
    await page.waitForSelector('.linkedPair[data-ready="true"][data-offset="0"]');
  }
  await page.click('[data-view="0"]');
  await page.waitForSelector('.linkedPair[data-ready="true"]', { timeout: 60000 });
  await page.screenshot({ path: dir + 'linked-mobile.png' });
  if (process.env.EDITED) {
    // Verify the actual pixels after switching from a cropped strip to the single portrait.
    const matchesPortrait = await page.evaluate(async () => {
      const refs = await (await fetch('/static/reference-views.json')).json();
      const portrait = Object.values(refs).find((ref) => ref.area);
      const img = new Image();
      img.src = '/api/images/' + portrait.id + '/small.png';
      await img.decode();
      const actual = document.querySelector('.linkedPair .original');
      const expected = document.createElement('canvas');
      expected.width = actual.width;
      expected.height = actual.height;
      expected.getContext('2d').drawImage(img, 0, 0, expected.width, expected.height);
      return actual.toDataURL() === expected.toDataURL();
    });
    assert(matchesPortrait, 'Switching to frame 1 should show the single portrait');
  }
  assert(
    await page.evaluate(
      () => document.querySelector('.linkedPair').getBoundingClientRect().right <= 390,
    ),
  );
  assert.deepEqual(errors, []);
  console.log('PASS', browser.version(), id);
} finally {
  await browser.close();
}
