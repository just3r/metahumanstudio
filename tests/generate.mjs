import { chromium } from 'playwright';
import fs from 'node:fs';
import { portraitFixture } from '../tools/portrait_fixture.mjs';
import assert from 'node:assert/strict';
const path =
  process.env.CHROME || process.env.HOME + '/.cache/ms-playwright/chromium-1243/chrome-linux64/chrome';
const browser = await chromium.launch({
  executablePath: fs.existsSync(path) ? path : undefined,
  args: ['--enable-unsafe-swiftshader', '--use-angle=swiftshader'],
});
const page = await browser.newPage({ viewport: { width: 1440, height: 920 } });
const errors = [];
page.on('pageerror', (e) => errors.push(String(e)));
page.on('console', (m) => {
  if (m.type() === 'error') errors.push(m.text());
});
const url = 'http://127.0.0.1:' + fs.readFileSync('state/port', 'utf8').trim();
try {
  await page.goto(url + '/?mode=advanced');
  await page.waitForFunction(() => document.querySelector('#render').dataset.ready !== undefined);
  await page.setInputFiles('#file', process.argv[2] || 'reports/reference.png');
  await page.waitForSelector('#cards p');
  await page.locator('#zoom').fill('1.1');
  await page.locator('#resetCrop').click();
  if (process.argv[2] && fs.existsSync('.fixtures/portrait.json')) {
    const tight = process.env.CROP === 'tight';
    if (tight) await page.locator('#zoom').fill('1.07');
    const rect = await page.locator('#crop').boundingBox();
    const x = rect.x + rect.width * 0.5,
      y = rect.y + rect.height * 0.25;
    await page.mouse.move(x, y);
    await page.mouse.down();
    const [size, dx, dy] = portraitFixture().drag[tight ? 'tight' : 'normal'];
    const scale = (rect.width - 2) / size;
    await page.mouse.move(x + dx * scale, y + dy * scale, { steps: 10 });
    await page.mouse.up();
  }
  await page.mouse.move(30, 40);
  await page.screenshot({ path: 'reports/crop.png' });
  const request = page.waitForResponse(
    (r) => r.url().endsWith('/api/jobs') && r.request().method() === 'POST',
  );
  await page.click('#generate');
  const response = await request;
  console.log(response.status(), await response.text());
  const { id } = await response.json();
  fs.writeFileSync('reports/last-id', id);
  await page.waitForSelector('#progress');
  await page.waitForTimeout(3300);
  await page.screenshot({ path: 'reports/generating.png' });
  await page.waitForFunction(
    () =>
      document.querySelectorAll('#cards button').length === 4 &&
      document.querySelector('#progress').hidden,
    null,
    { timeout: 145000 },
  );
  const data = await page.evaluate(() => fetch('/api/state').then((r) => r.json()));
  const j = data.jobs.find((j) => j.id === id);
  fs.writeFileSync('reports/' + id + '.json', JSON.stringify(j, null, 2));
  console.log(JSON.stringify(j));
  assert.equal(j.status, 'done');
  for (const s of [0, 1, 2, 3]) {
    await page.click('[data-seed="' + s + '"]');
    await page.click('[data-angle="0"]');
    await page.waitForTimeout(550);
    await page.locator('#viewport').screenshot({ path: 'reports/seed' + s + '.png' });
  }
  await page.screenshot({ path: 'reports/four.png' });
  assert.deepEqual(errors, []);
} finally {
  console.log({ errors });
  await browser.close();
}
