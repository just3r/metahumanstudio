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
const port = process.env.PORT || '7876',
  prefix = process.argv[2] || 'full';
const tid = fs.readFileSync('reports/texture/' + prefix + '-id', 'utf8').trim();
const folder = 'reports/texture/' + prefix;
fs.mkdirSync(folder, { recursive: true });
page.on('pageerror', (e) => errors.push(String(e)));
page.on('console', (m) => {
  if (['warning', 'error'].includes(m.type())) errors.push(m.text());
});
page.on('response', (r) => {
  if (r.status() >= 400) errors.push([r.status(), r.url()]);
});
const ready = () => page.waitForSelector('#render[data-ready=true]');
async function shot(name, fullPage = false) {
  await ready();
  await page.waitForTimeout(380);
  await page.screenshot({ path: folder + '/' + name + '.png', fullPage });
}
try {
  await page.goto('http://127.0.0.1:' + port + '/?mode=advanced');
  await ready();
  await page.click('#skinTab');
  await page.click('[data-texture="' + tid + '"]');
  await ready();
  await page.selectOption('#lighting', 'front');
  await page.click('[data-angle="0"]');
  await shot('front');
  await page.click('#seeUV');
  await page.waitForFunction(() => document.querySelector('.uvMap')?.naturalWidth === 1024);
  await shot('uv');
  await page.click('#close');
  await page.click('#surfacePair');
  for (const angle of [0, -45, -90]) {
    await page.click('[data-angle="' + angle + '"]');
    await shot('pair' + Math.abs(angle));
  }
  await page.click('#surfacePair');
  await page.click('#compare');
  await shot('reference');
  await page.click('#compare');
  await page.click('#full');
  for (const name of ['front', 'oblique', 'side']) {
    await page.selectOption('#lighting', name);
    await shot(name + '-light');
  }
  await page.selectOption('#lighting', 'front');
  await page.mouse.move(930, 350);
  await page.mouse.wheel(0, -355);
  await shot('close');
  await page.click('#reset');
  await page.keyboard.press('Escape');
  await page.setViewportSize({ width: 390, height: 844 });
  await shot('mobile', true);
  assert.deepEqual(errors, []);
  console.log('PASS', tid);
} finally {
  console.log('errors', errors);
  await browser.close();
}
