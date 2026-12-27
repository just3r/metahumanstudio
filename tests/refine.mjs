// Candidate-only write test, never creates jobs on the production server.
import { chromium } from 'playwright';
import fs from 'node:fs';
import assert from 'node:assert/strict';
const executablePath =
  process.env.CHROME ||
  process.env.HOME + '/.cache/ms-playwright/chromium-1243/chrome-linux64/chrome';
const browser = await chromium.launch({
  executablePath,
  args: ['--enable-unsafe-swiftshader', '--use-angle=swiftshader'],
});
const page = await browser.newPage({ viewport: { width: 1450, height: 975 } });
const errors = [];
const dir = 'reports/phase3/';
const base = 'http://127.0.0.1:7876';
page.on('pageerror', (e) => errors.push(String(e)));
page.on('console', (m) => {
  if (m.type() === 'error') errors.push(m.text());
});
try {
  const original = fs.readFileSync('reports/texture/collage/job-id', 'utf8').trim();
  const before = (await (await page.request.get(base + '/api/state')).json()).jobs.find(
    (x) => x.id === original,
  );
  await page.goto(base + '/?tyo=' + original);
  await page.waitForSelector('#render[data-ready=true]');
  await page.click('#geoTab');
  await page.click('#refine');
  await page.setInputFiles(
    '#additional',
    [0, 4, 5].map((i) => dir + 'source' + i + '.png'),
  );
  await page.screenshot({ path: dir + 'fit-start.png' });
  const response = page.waitForResponse((r) => r.url().endsWith('/refine'));
  await page.click('#fitStart');
  const r = await response;
  assert.equal(r.status(), 200);
  const id = (await r.json()).id;
  console.log(id);
  fs.writeFileSync(dir + 'derived-id', id);
  for (let i = 0; i < 60; i++) {
    const jobs = (await (await page.request.get(base + '/api/state')).json()).jobs;
    const job = jobs.find((j) => j.id === id);
    if (job.status === 'failed') throw Error(job.error);
    if (job.status === 'done') {
      assert.deepEqual(
        jobs.find((x) => x.id === original),
        before,
      );
      assert.equal(job.fit.views.length, 6);
      assert.equal(job.versions.length, 1);
      console.log(
        job.duration,
        job.ram,
        job.fit.max_change_mm,
        job.fit.views.map((v) => [v.before.px, v.refined.px]),
      );
      break;
    }
    await page.waitForTimeout(500);
  }
  await page.click('#fitCheck', { timeout: 10000 });
  await page.click('[data-view="2"]');
  await page.waitForFunction(
    () =>
      document.querySelector('.over')?.currentSrc.endsWith('/refined/2') &&
      document.querySelector('.over').naturalWidth === 768,
  );
  await page.screenshot({ path: dir + 'fit-live.png' });
  await page.click('#close');
  await page.click('#select');
  await page.waitForSelector('#export:enabled');
  const ev = page.waitForEvent('download');
  await page.click('#export');
  await (await ev).saveAs(dir + 'generic.zip');
  assert.deepEqual(errors, []);
  console.log('PASS');
} finally {
  await browser.close();
}
