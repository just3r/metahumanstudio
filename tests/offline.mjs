import { chromium } from 'playwright';
import fs from 'node:fs';
import assert from 'node:assert/strict';
const path =
  process.env.CHROME ||
  process.env.HOME + '/.cache/ms-playwright/chromium-1243/chrome-linux64/chrome';
const browser = await chromium.launch({
  executablePath: fs.existsSync(path) ? path : undefined,
  args: ['--enable-unsafe-swiftshader', '--use-angle=swiftshader'],
});
const page = await browser.newPage({ viewport: { width: 1440, height: 920 } });
const errors = [];
import { pathToFileURL } from 'node:url';
const port = process.env.PORT || '7876',
  out = 'reports/texture/MetaHuman-V03.html';
function listen(p) {
  p.on('pageerror', (err) => errors.push(String(err)));
  p.on('console', (m) => {
    if (m.type() === 'error') errors.push(m.text());
  });
}
listen(page);
try {
  await page.goto('http://localhost:' + port);
  await page.waitForSelector('#render[data-ready=true]');
  if (port === '7876') {
    const tid = fs.readFileSync('reports/texture/preview-id', 'utf8');
    await page.click('#skinTab');
    await page.click('[data-texture="' + tid + '"]');
    await page.waitForSelector('#render[data-ready=true]');
    if (await page.isEnabled('#bind')) await page.click('#bind');
    await page.waitForSelector('#bind.chosen');
  }
  await page.waitForSelector('#offline:enabled');
  const ev = page.waitForEvent('download');
  await page.click('#offline');
  await (await ev).saveAs(out);
  const c = await browser.newContext({ offline: true, viewport: { width: 1180, height: 840 } });
  const file = await c.newPage();
  listen(file);
  file.on('request', (r) => {
    if (/^https?:/.test(r.url())) errors.push(r.url());
  });
  await file.goto(pathToFileURL(out).href);
  await file.waitForSelector('#render[data-ready=true]', { timeout: 10000 });
  await file.click('#eyes');
  await file.selectOption('#lighting', 'oblique');
  await file.click('[data-angle="-45"]');
  await file.waitForTimeout(500);
  await file.screenshot({ path: 'reports/texture/offline.png' });
  await file.click('#wire');
  await file.click('#reset');
  await file.click('#solid');
  await file.close();
  assert.deepEqual(errors, []);
  console.log('PASS', port, fs.statSync(out).size, 'bytes');
} finally {
  await browser.close();
  console.log(errors);
}
