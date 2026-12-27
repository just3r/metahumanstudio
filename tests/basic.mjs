// Browser regression checks. Only the optional export run writes to the isolated trial.
import { chromium } from 'playwright';
import assert from 'node:assert/strict';
import fs from 'node:fs';
const url = process.env.STUDIO_URL || 'http://127.0.0.1:7876';
const browser = await chromium.launch({
  executablePath:
    process.env.CHROME ||
    process.env.HOME + '/.cache/ms-playwright/chromium-1243/chrome-linux64/chrome',
  args: ['--enable-unsafe-swiftshader', '--use-angle=swiftshader'],
});
const page = await browser.newPage();
const errors = [];
page.on('pageerror', (e) => errors.push(String(e)));
page.on('console', (m) => {
  if (m.type() === 'error') errors.push(m.text());
});
const shot = async (n) => {
  if (process.env.OUT)
    await page.screenshot({ path: process.env.OUT + '/' + n + '.png', fullPage: true });
};
const resize = async (width) => {
  await page.setViewportSize({ width, height: 820 });
  assert(
    await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth),
    'overflow ' + width,
  );
};
try {
  await page.goto(url);
  await page.waitForSelector('#basicStart');
  assert(await page.isHidden('aside'));
  assert(await page.isDisabled('#buildBasic'));
  for (const w of [320, 390, 680, 850, 1024, 1440]) {
    await resize(w);
    if ([390, 1440].includes(w)) await shot('start-' + w);
  }
  const { jobs } = await (await page.request.get(url + '/api/state')).json();
  const job = jobs.find((j) => j.capture?.quality === 'max' && j.capture.photos.length === 3);
  await page.click('#advancedMode');
  await page.waitForSelector('#capture');
  for (const w of [320, 390, 680, 850, 1024, 1440]) await resize(w);
  await page.reload();
  await page.waitForSelector('#capture');
  await page.click('#basicMode');
  await page.waitForSelector('#basicStart');
  assert.equal(new URL(page.url()).search, '');
  const photo = {
    name: 'face.png',
    mimeType: 'image/png',
    buffer: Buffer.from(
      'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=',
      'base64',
    ),
  };
  let uploads = 0,
    requests = 0;
  await page.route('**/api/images', (route) =>
    route.fulfill({ json: { id: String(++uploads).padStart(32, '0') } }),
  );
  await page.route('**/api/images/*/small.png', (route) =>
    route.fulfill({ contentType: 'image/png', body: photo.buffer }),
  );
  let complete = false;
  await page.route('**/api/heads/angles', (r) =>
    r.fulfill({
      json: {
        complete,
        angles: [0, 28, 58],
        missing: ['kuva vastakkaiselta puolelta'],
        repeated: [],
      },
    }),
  );
  await page.route('**/api/heads', (r) => {
    requests++;
    const spec = r.request().postDataJSON();
    assert.equal(spec.quality, 'max');
    assert.equal(spec.photos.length, 3);
    assert.equal(spec.skin_detail, 'photo');
    assert.equal(spec.cleanup, true);
    return r.fulfill({ json: { id: job?.id || 'test' } });
  });
  await page.setInputFiles('#basicFiles', Array(4).fill(photo));
  assert.equal(uploads, 0);
  await page.setInputFiles('#basicFiles', [photo, photo]);
  await page.waitForSelector('#chooseThree:enabled');
  assert(await page.isDisabled('#buildBasic'));
  const pastePhoto = () =>
    page.evaluate((png) => {
      const data = new DataTransfer();
      const bytes = Uint8Array.from(atob(png), (c) => c.charCodeAt(0));
      data.items.add(new File([bytes], 'image.png', { type: 'image/png' }));
      document.body.dispatchEvent(
        new ClipboardEvent('paste', { clipboardData: data, bubbles: true, cancelable: true }),
      );
    }, photo.buffer.toString('base64'));
  await page.click('#history');
  await pastePhoto();
  await page.click('#close');
  assert.equal(uploads, 2);
  await pastePhoto();
  await page.waitForSelector('#buildBasic:enabled');
  assert.equal(uploads, 3);
  assert.equal(await page.locator('#photoSlots img:visible').count(), 3);
  await pastePhoto();
  await page.waitForSelector('#basicNote:text("vaihda yksittäinen")');
  assert.equal(uploads, 3);
  await page.setInputFiles('#basicFiles', [photo, photo, photo]);
  await page.click('#buildBasic');
  await page.waitForSelector('#basicNote:text("vastakkaiselta")');
  assert.equal(requests, 0);
  if (job) {
    complete = true;
    await page.click('#buildBasic');
    await page.waitForSelector('body.basic:not(.basicInput)');
    await page.waitForSelector('#advancedMode:enabled');
    assert.equal(requests, 1);
    await page.reload();
    await page.waitForSelector('body.basic:not(.basicInput)');
    if (job.status === 'done') {
      await page.waitForSelector('#render[data-ready=true]', { timeout: 60000 });
      await page.waitForSelector('#basicGlb');
      for (const width of [1440, 390, 320]) {
        await resize(width);
        await shot('ready-' + width);
      }
      await resize(1440);
      await page.click('#plainView');
      await page.waitForSelector('#render[data-ready=true]');
      await page.click('#skinView');
      await page.waitForSelector('#render[data-ready=true]');
      await page.click('#basicCompare');
      await page.waitForSelector('dialog[open]');
      await page.click('#close');
      if (process.env.EXPORT_DIR) {
        assert.equal(url, 'http://127.0.0.1:7876');
        for (const id of ['basicObj', 'basicGlb', 'basicUE']) {
          const pending = page.waitForEvent('download', { timeout: 240000 });
          await page.click('#' + id);
          const file = await pending;
          const dst = process.env.EXPORT_DIR + '/' + id;
          await file.saveAs(dst);
          assert(fs.statSync(dst).size > 100000);
          console.log(id, file.suggestedFilename(), fs.statSync(dst).size);
        }
      }
      await page.click('#basicEdit');
      await page.waitForSelector('#headTools');
      await page.click('#basicMode');
      await page.waitForSelector('#basicResult');
      await page.click('#basicNew');
      await page.waitForSelector('#basicStart');
      assert(await page.isDisabled('#buildBasic'));
    } else if (['running', 'queued'].includes(job.status)) {
      await page.waitForSelector('#progress');
      await shot('running');
    } else throw Error(job.error || job.status);
  }
  assert.deepEqual(errors, []);
  console.log('Basic OK', job?.status || 'input');
} finally {
  await browser.close();
}
