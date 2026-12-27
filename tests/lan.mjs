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
const url = process.env.STUDIO_URL || 'http://127.0.0.1:7876';
await page.goto(url + '/?mode=advanced');
await page.waitForSelector('#render[data-ready=true]', { timeout: 10000 });
await page.screenshot({ path: 'reports/texture/lan.png' });
console.log(
  await page.title(),
  page.url(),
  await page.textContent('#version'),
  await page.textContent('#bind'),
);
await browser.close();
