import { chromium } from 'playwright';
import fs from 'node:fs';
import assert from 'node:assert/strict';
const url = process.env.STUDIO_URL || 'http://127.0.0.1:7876';
const id = process.env.JOB || fs.readFileSync('reports/local/id', 'utf8').trim();
const out = process.env.OUT || 'reports/local/';
const browser = await chromium.launch({
  executablePath: process.env.HOME + '/.cache/ms-playwright/chromium-1243/chrome-linux64/chrome',
  args: ['--enable-unsafe-swiftshader', '--use-angle=swiftshader'],
});
const page = await browser.newPage({ viewport: { width: 1540, height: 1040 } });
const errors = [];
page.on('pageerror', (e) => errors.push(e.message));
page.on('response', (r) => {
  if (r.status() >= 400) errors.push([r.status(), r.url()]);
});
async function shot(name) {
  await page.waitForTimeout(1400);
  await page.screenshot({ path: out + name + '.png' });
}
try {
  await page.goto(url + '/?tyo=' + id);
  await page.waitForSelector('#render[data-ready=true]', { timeout: 60000 });
  await page.click('#skinTab');
  await page.click('[data-angle="0"]');
  await shot('front');
  await page.mouse.move(930, 372);
  await page.mouse.wheel(0, -820);
  await shot('closeup');
  if (!process.env.SINGLE) {
    const high = page.locator('#maps button').filter({ hasText: '8K' }).first();
    if (!(await high.evaluate((b) => b.classList.contains('active')))) await high.click();
    await page.waitForSelector('#render[data-ready=true]', { timeout: 60000 });
    await shot('closeup8k');
    await page.click('#seeUV');
    await page.waitForFunction(
      () => document.querySelector('.uvMap')?.naturalWidth === 8192,
      null,
      { timeout: 60000 },
    );
    await shot('map8k');
    await page.click('#close');
    if (process.env.BIND === 'yes') {
      if (!(await page.locator('#bind').isDisabled())) await page.click('#bind');
      await page.waitForSelector('#bind.chosen', { timeout: 60000 });
      assert.equal(
        (await (await page.request.get(url + '/api/heads/' + id)).json()).bindings[0].texture,
        await high.getAttribute('data-texture'),
      );
    }
    await page.click('#downloadHead');
    assert.equal(await page.locator('#exportSize').inputValue(), '8192');
    assert(
      (await page.locator('.assets a').first().getAttribute('href')).includes('resolution=8192'),
    );
    await page.selectOption('#exportSize', '4096');
    assert(
      !(await page.locator('.assets a').first().getAttribute('href')).includes('resolution=8192'),
    );
    await page.click('#close');
  }
  assert.deepEqual(errors, []);
  console.log('PASS', id);
} catch (e) {
  console.log(errors);
  await shot('failed');
  throw e;
} finally {
  await browser.close();
}
