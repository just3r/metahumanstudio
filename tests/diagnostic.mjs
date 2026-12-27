import { chromium } from 'playwright';
import fs from 'node:fs';
const path =
  process.env.CHROME ||
  process.env.HOME + '/.cache/ms-playwright/chromium-1243/chrome-linux64/chrome';
const browser = await chromium.launch({
  executablePath: fs.existsSync(path) ? path : undefined,
  args: ['--enable-unsafe-swiftshader', '--use-angle=swiftshader'],
});
const page = await browser.newPage({ viewport: { width: 1440, height: 920 } });
page.on('pageerror', (e) => console.log('Error', e));
page.on('console', (m) => {
  if (['warning', 'error'].includes(m.type())) console.log(m.text());
});
page.on('response', (r) => {
  if (r.status() > 399) console.log(r.url(), r.status());
});
let hits = 0;
await page.route('**/files/2/*', (r) => {
  const name = r.request().url().split('/').pop();
  if (!['preview.glb', 'edges.bin'].includes(name)) return r.continue();
  hits++;
  return r.fulfill({ path: 'reports/texture/diagnostic/' + name });
});
await page.goto('http://127.0.0.1:7876/?mode=advanced');
await page.waitForSelector('#render[data-ready=true]', { timeout: 10000 });
await page.click('#skinTab');
await page.click('[data-angle="0"]');
await page.waitForTimeout(500);
await page.screenshot({ path: 'reports/texture/diagnostic/test.png' });
await browser.close();
console.log({ hits });
if (hits !== 2) process.exit(1);
