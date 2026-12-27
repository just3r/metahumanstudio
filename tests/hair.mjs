import { chromium } from 'playwright';
import fs from 'node:fs';
import assert from 'node:assert/strict';
import { pathToFileURL } from 'node:url';
if (!JSON.parse(fs.readFileSync('frontend/features.json')).hair) {
  console.log('SKIP · Hiukset tauolla');
  process.exit(0);
}
const chrome =
  process.env.CHROME ||
  process.env.HOME + '/.cache/ms-playwright/chromium-1243/chrome-linux64/chrome';
const browser = await chromium.launch({
  executablePath: fs.existsSync(chrome) ? chrome : undefined,
  args: ['--enable-unsafe-swiftshader', '--use-angle=swiftshader'],
});
const page = await browser.newPage({ viewport: { width: 1500, height: 1010 } });
const url = process.env.STUDIO_URL || 'http://127.0.0.1:7876',
  dir = process.env.PHASE3 ? 'reports/phase3/' : 'reports/texture/collage/';
const job = fs.readFileSync(dir + 'job-id', 'utf8').trim();
const texture = fs.readFileSync(dir + 'skin-id', 'utf8').trim();
const errors = [];
page.on('pageerror', (e) => {
  errors.push(String(e));
  console.log(e);
});
page.on('console', (m) => {
  if (['warning', 'error'].includes(m.type())) {
    errors.push(m.text());
    console.log(m.text());
  }
});
page.on('response', (r) => {
  if (r.status() >= 400) errors.push([r.status(), r.url()]);
});
const wait = async () => {
  await page.waitForSelector('#render[data-ready=true]');
  await page.waitForFunction(
    () => Number(document.querySelector('#render').dataset.sway || 0) === 0,
  );
  await page.waitForTimeout(170);
};
async function shot(name) {
  await wait();
  await page.screenshot({ path: dir + name + '.png' });
}
async function download(id, name) {
  await page.waitForSelector(id + ':enabled');
  const event = page.waitForEvent('download', { timeout: 45000 });
  await page.click(id);
  await (await event).saveAs(dir + name);
}
const turn = async (a) => page.click('[data-angle="' + a + '"]');
const arg = process.argv[2] || 'preview';
try {
  // Exercise job selection from the link in a fresh browser.
  await page.goto(url + '?tyo=' + job);
  await page.waitForSelector('#render[data-ready=true]');
  await page.click('#skinTab');
  await page.click('[data-texture="' + texture + '"]');
  await page.waitForSelector('#render[data-hair=on]');
  if (arg === 'final' && (await page.isEnabled('#bind'))) await page.click('#bind');
  if (arg === 'final') await page.waitForSelector('#bind.chosen');
  await turn(0);
  await shot('portrait');
  if (process.env.PHASE3) {
    await page.click('#fitCheck');
    for (let i = 0; i < 6; i++) {
      await page.click('[data-view="' + i + '"]');
      await page.waitForFunction(
        (i) =>
          document.querySelector('.over')?.currentSrc.endsWith('/' + i) &&
          document.querySelector('.over').naturalWidth === 768,
        i,
      );
      if (i === 3) await shot('fit-side');
    }
    await page.click('[data-mode="refined-points"]');
    await page.fill('#wipe', '15');
    await shot('fit-points');
    await page.click('[data-mode="before"]');
    await page.click('#close');
  }
  await page.click('#compare');
  for (const name of ['input', 'angle', 'side']) {
    await page.selectOption('#left', name);
    await shot('ref-' + name);
  }
  await page.click('#compare');
  await page.click('#full');
  await turn(0);
  await shot('front');
  const rect = await page.locator('#render').boundingBox();
  const x = rect.x + rect.width / 2,
    y = rect.y + rect.height / 2;
  await page.mouse.move(x, y);
  await page.evaluate(() => {
    const view = document.querySelector('#render');
    window.maxSwing = 0;
    new MutationObserver(() => {
      window.maxSwing = Math.max(window.maxSwing, Number(view.dataset.sway) || 0);
    }).observe(view, { attributes: true, attributeFilter: ['data-sway'] });
  });
  await page.mouse.down();
  await page.mouse.move(x + 391, y + 4, { steps: 5 });
  const sway = await page.evaluate(() => window.maxSwing);
  await page.mouse.up();
  console.log('sway', sway);
  assert.ok(sway > 0 && sway <= 0.084);
  await shot('back');
  await turn(45);
  await shot('oblique');
  await turn(90);
  await shot('side');
  await page.keyboard.press('Escape');
  if (arg !== 'preview') {
    await page.click('#sway');
    await turn(0);
    assert.equal(await page.getAttribute('#render', 'data-sway'), '0');
    await page.click('#sway');
    await page.click('#hair');
    await page.waitForSelector('#render[data-hair=off]');
    await page.click('#eyes');
    await page.click('#surfacePair');
    for (const a of [0, 45, 90]) {
      await turn(a);
      await shot('pair' + a);
    }
    await page.click('#surfacePair');
    await page.click('#seeUV');
    await page.waitForFunction(
      (w) => document.querySelector('.uvMap')?.naturalWidth === w,
      process.env.PHASE3 ? 4096 : 1024,
    );
    await shot('uv');
    await page.click('#close');
    await page.click('#eyes');
    await page.click('#hair');
    await page.waitForSelector('#render[data-hair=on]');
    await turn(0);
    await wait();
    await page.reload();
    await page.waitForSelector('#render[data-hair=on]');
    await page.waitForSelector('#bind.chosen');
    if (arg === 'final') {
      await download('#png', 'Skin.png');
      await download('#export', 'MetaHuman-Skin.zip');
      await download('#hairDownload', 'Groom.zip');
      const j = (await (await page.request.get(url + '/api/state')).json()).jobs.find(
        (j) => j.id === job,
      );
      assert.equal(j.selected, 2);
      assert.equal(j.bindings[2].texture, texture);
      fs.writeFileSync(dir + 'selection.json', JSON.stringify(j, null, 2));
      console.log(j.versions[2].export);
    }
    await download('#offline', 'MetaHuman-V03.html');
    await page.setViewportSize({ width: 390, height: 844 });
    await page.waitForSelector('#toast', { state: 'hidden' });
    await shot('mobile');
    await page.setViewportSize({ width: 1440, height: 980 });
    await page.context().setOffline(true);
    await page.goto(pathToFileURL(dir + 'MetaHuman-V03.html').href);
    await page.waitForSelector('#render[data-hair=on]');
    await shot('offline');
    await turn(45);
    await shot('offline45');
  }
  assert.deepEqual(errors, []);
  console.log('PASS', arg);
} catch (e) {
  await page.screenshot({ path: dir + 'failure.png' });
  throw e;
} finally {
  await browser.close();
}
