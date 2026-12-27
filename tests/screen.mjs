import { chromium } from 'playwright';
import fs from 'node:fs';
const path =
  process.env.CHROME || process.env.HOME + '/.cache/ms-playwright/chromium-1243/chrome-linux64/chrome';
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
await page.goto('http://127.0.0.1:' + fs.readFileSync('state/port', 'utf8').trim());
await page.waitForTimeout(1700);
await page.screenshot({ path: 'reports/current.png' });
await page.setViewportSize({ width: 390, height: 844 });
await page.waitForTimeout(700);
await page.screenshot({ path: 'reports/current-mobile.png', fullPage: true });
await browser.close();
