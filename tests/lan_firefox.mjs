import { firefox } from 'playwright';
import fs from 'node:fs';
import assert from 'node:assert/strict';
const executablePath = [
  firefox.executablePath(),
  ...['1543', '1538'].map(
    (n) => process.env.HOME + '/.cache/ms-playwright/firefox-' + n + '/firefox/firefox',
  ),
].find((p) => fs.existsSync(p));
const browser = await firefox.launch({
  headless: false,
  executablePath,
  firefoxUserPrefs: { 'webgl.force-enabled': true, 'webgl.disabled': false },
});
const page = await browser.newPage({ viewport: { width: 1440, height: 920 } });
const errors = [];
const folder = process.env.OUT || (process.env.PHASE3 ? 'reports/phase3/' : 'reports/texture/');
const idfile = folder + (process.env.PHASE3 ? 'job-id' : 'collage/job-id');
page.on('pageerror', (err) => errors.push(String(err)));
page.on('console', (m) => {
  if (m.type() === 'error') errors.push(m.text());
});
try {
  const portrait = fs.existsSync(idfile);
  const id = portrait ? fs.readFileSync(idfile, 'utf8').trim() : '';
  const response = await page.goto(
    (process.env.STUDIO_URL || 'http://127.0.0.1:7876') + '/?tyo=' + id,
  );
  console.log('Firefox', browser.version(), response.status(), await page.title());
  await page.waitForSelector('#render[data-ready=true]', { timeout: 12000 });
  await page.click('#skinTab');
  if (portrait && JSON.parse(fs.readFileSync('frontend/features.json')).hair)
    await page.waitForSelector('#render[data-hair=on]');
  await page.click('[data-angle="0"]');
  await page.waitForTimeout(500);
  await page.screenshot({ path: folder + 'firefox.png' });
  await page.click('#seeUV');
  await page.waitForSelector('img.uvMap');
  await page.click('#close');
  await page.click('#surfacePair');
  await page.click('[data-angle="45"], [data-angle="-45"]');
  if (portrait && JSON.parse(fs.readFileSync('frontend/features.json')).hair)
    await page.waitForSelector('#render[data-sway="0"]');
  await page.waitForTimeout(500);
  await page.screenshot({ path: folder + 'firefox-compare.png' });
  assert.deepEqual(errors, []);
  console.log('PASS');
} finally {
  await browser.close();
  console.log(errors);
}
