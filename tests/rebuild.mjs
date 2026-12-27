import { chromium } from 'playwright';
import fs from 'node:fs';
import assert from 'node:assert/strict';
const dir = 'reports/local/ear/';
const job = fs.readFileSync('reports/local/id', 'utf8').trim();
const browser = await chromium.launch({
  executablePath: process.env.HOME + '/.cache/ms-playwright/chromium-1243/chrome-linux64/chrome',
  args: ['--enable-unsafe-swiftshader', '--use-angle=swiftshader'],
});
const page = await browser.newPage({ viewport: { width: 1540, height: 1040 } });
const errors = [];
page.on('pageerror', (e) => errors.push(String(e)));
try {
  await page.goto('http://127.0.0.1:7876/?tyo=' + job);
  await page.waitForSelector('#render[data-ready=true]', { timeout: 60000 });
  await page.click('#capture');
  await page.screenshot({ path: dir + 'rebuild.png' });
  const response = page.waitForResponse((r) => r.url().endsWith('/api/heads/' + job + '/rebuild'));
  await page.click('#rebuildHead');
  const res = await response;
  assert.equal(res.status(), 202, await res.text());
  const id = (await res.json()).id;
  assert.notEqual(job, id);
  fs.writeFileSync(dir + 'final-id', id + '\n');
  await page.waitForSelector('#progress:not([hidden])');
  assert.deepEqual(errors, []);
  console.log('PASS', id);
} finally {
  await page.screenshot({ path: dir + 'rebuild-status.png' });
  await browser.close();
}
