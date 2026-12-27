import { chromium } from 'playwright';
import fs from 'node:fs';
import assert from 'node:assert/strict';
const browser = await chromium.launch({
  executablePath: process.env.HOME + '/.cache/ms-playwright/chromium-1243/chrome-linux64/chrome',
  args: ['--enable-unsafe-swiftshader', '--use-angle=swiftshader'],
});
const page = await browser.newPage({ viewport: { width: 1510, height: 1090 } });
const out = 'reports/local/jaw/';
const errors = [];
page.on('pageerror', (err) => errors.push(String(err)));
try {
  for (const [which, dir] of [
    ['before', 'ear'],
    ['after', 'jaw'],
  ]) {
    const job = fs.readFileSync('reports/local/' + dir + '/final-id', 'utf8').trim();
    await page.goto((process.env.STUDIO_URL || 'http://127.0.0.1:7876') + '/?tyo=' + job);
    const render = page.locator('#render');
    await page.waitForSelector('#render[data-ready=true]', { timeout: 60000 });
    for (const [name, yaw, pitch] of [
      ['under', 36, -31],
      ['throat', 76, -14],
      ['side', 90, 0],
      ['other', -74, -18],
    ]) {
      await page.click('[data-angle="0"]');
      const box = await render.boundingBox();
      const x = box.x + box.width * 0.5,
        y = box.y + box.height * 0.52;
      await page.mouse.move(x, y);
      await page.mouse.down();
      await page.mouse.move(x + yaw / 0.46, y + pitch / 0.4, { steps: 4 });
      await page.mouse.up();
      await page.mouse.wheel(0, -510);
      await page.waitForTimeout(500);
      await render.screenshot({ path: out + which + '-' + name + '.png' });
      if (name === 'under') {
        await page.click('#wire');
        await render.screenshot({ path: out + which + '-wire.png' });
        await page.click('#solid');
      }
    }
    console.log('PASS', which, job);
  }
  assert.deepEqual(errors, []);
} finally {
  await browser.close();
}
