import fs from 'node:fs';
import { portraitFixture, stripCrops } from '../tools/portrait_fixture.mjs';
import { chromium } from 'playwright';
import assert from 'node:assert/strict';

const fixture = portraitFixture();
const executablePath =
  process.env.CHROME ||
  process.env.HOME + '/.cache/ms-playwright/chromium-1243/chrome-linux64/chrome';
const browser = await chromium.launch({
  executablePath,
  args: ['--enable-unsafe-swiftshader', '--use-angle=swiftshader'],
});
const page = await browser.newPage({ viewport: { width: 1440, height: 920 } });
const errors = [];
const dst = 'reports/texture/collage/';
page.on('pageerror', (m) => errors.push(String(m)));
page.on('console', (m) => {
  if (m.type() === 'error') errors.push(m.text());
});
try {
  const url = process.env.STUDIO_URL || 'http://127.0.0.1:7876';
  await page.goto(url + '/?mode=advanced');
  await page.waitForSelector('#render[data-ready=true]');
  let m;
  if (process.env.PHOTO) {
    m = await page.evaluate(
      async (id) => await (await fetch('/api/images/' + id + '/meta.json')).json(),
      process.env.PHOTO,
    );
  } else {
    const event = page.waitForResponse(
      (r) => r.url().endsWith('/api/images') && r.request().method() === 'POST',
    );
    await page.setInputFiles('#file', process.argv[2]);
    m = await (await event).json();
  }
  const crops = stripCrops(fixture, m.w, m.h);
  fs.mkdirSync(dst, { recursive: true });
  const job = await page.evaluate(
    async (data) =>
      await (
        await fetch('/api/jobs', {
          method: 'POST',
          headers: { 'X-Studio': '1', 'Content-Type': 'application/json' },
          body: JSON.stringify(data),
        })
      ).json(),
    { image: m.id, crops, count: 4 },
  );
  assert.ok(job.id);
  console.log(job);
  fs.writeFileSync(dst + 'job-id', job.id);
  await page.evaluate((id) => localStorage.setItem('mh.job', id), job.id);
  await page.reload();
  await page.waitForSelector('#progress');
  await page.waitForTimeout(1000);
  await page.screenshot({ path: dst + 'crop.png' });
  await page.waitForFunction(
    () =>
      document.querySelectorAll('#cards button').length === 4 &&
      document.querySelector('#progress').hidden,
    null,
    { timeout: 200000 },
  );
  await page.click('[data-angle="0"]');
  await page.click('#compare');
  for (const seed of [0, 1, 2, 3]) {
    await page.click('[data-seed="' + seed + '"]');
    for (const dir of ['input', 'side']) {
      await page.selectOption('#left', dir);
      await page.waitForSelector('#render[data-ready=true]');
      await page.waitForTimeout(450);
      await page.screenshot({ path: dst + dir + seed + '.png' });
    }
  }
  assert.deepEqual(errors, []);
  console.log('PASS');
} finally {
  console.log(errors);
  await browser.close();
}
