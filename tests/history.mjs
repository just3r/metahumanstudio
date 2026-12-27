import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { readFileSync } from 'node:fs';
import { chromium } from 'playwright';

// Destructive regression test. The launcher checks the same disposable root.
assert.equal(readFileSync('state/.trial', 'utf8').trim(), process.cwd());
const trialPid = execFileSync('systemctl', [
  '--user',
  'show',
  '-p',
  'MainPID',
  '--value',
  'metahuman-studio-trial.service',
])
  .toString()
  .trim();
assert.ok(Number(trialPid) > 0);
assert.equal(readFileSync('test.pid', 'utf8').trim(), trialPid);
assert.equal(readFileSync('state/port', 'utf8').trim(), '7876');
const url = 'http://127.0.0.1:7876';
const browser = await chromium.launch({
  executablePath:
    process.env.CHROME ||
    process.env.HOME + '/.cache/ms-playwright/chromium-1243/chrome-linux64/chrome',
  args: ['--enable-unsafe-swiftshader', '--use-angle=swiftshader'],
});
try {
  const page = await browser.newPage();
  const errors = [];
  page.on('pageerror', (e) => errors.push(e.message));
  const read = async () => (await (await page.request.get(url + '/api/state')).json()).jobs;
  const [job] = await read();
  assert.equal(job.status, 'done');
  assert.equal(job.capture.photos.length, 3);
  assert.equal(job.capture.quality, 'max');
  const ready = page.waitForResponse(url + '/api/state');
  await page.goto(url);
  await ready;
  await page.click('#history');
  const row = page.locator('.historyRow').first();
  const remove = row.locator('.deleteProject');
  await row.waitFor();
  await page.evaluate(() => document.fonts.ready);
  for (const width of [1280, 575, 390, 320]) {
    await page.setViewportSize({ width, height: 780 });
    assert(
      await row.evaluate((el) => {
        const rect = (selector) => el.querySelector(selector).getBoundingClientRect();
        const dialog = el.closest('dialog');
        return (
          dialog.scrollWidth <= dialog.clientWidth &&
          rect('b').bottom <= rect('small').top &&
          rect('.entry').right <= rect('.deleteProject').left &&
          rect('small').bottom <= rect('.entry').bottom
        );
      }),
      'History overflow at ' + width,
    );
  }
  await remove.click();
  await page.getByRole('button', { name: 'Peruuta', exact: true }).click();
  assert.equal((await read())[0].id, job.id);
  await row.locator('.entry').click();
  await page.waitForSelector('#render[data-ready=true]');
  await page.click('#history');
  await remove.click();
  const confirm = page.locator('.deleteActions button:last-child');
  await page.route(
    '**/api/jobs/*/delete',
    (route) => route.fulfill({ status: 409, json: { detail: 'Projekti on käytössä.' } }),
    { times: 1 },
  );
  await confirm.click();
  await page.getByText('Projekti on käytössä.').waitFor();
  assert.equal((await read())[0].id, job.id);
  await confirm.click();
  await page.waitForSelector('body.basicInput');
  assert(!(await read()).some((j) => j.id === job.id));
  assert.deepEqual(
    await page.evaluate(() => [
      localStorage.getItem('mh.job'),
      sessionStorage.getItem('mh.basic.job'),
    ]),
    [null, null],
  );
  await page.reload();
  await page.waitForSelector('#basicStart');
  assert.deepEqual(errors, []);
  console.log('History layout, cancel, open, failed request, delete and reload passed');
} finally {
  await browser.close();
}
