import { candidate } from './phase4-candidate.mjs';
import fs from 'node:fs';
import assert from 'node:assert/strict';
import { chromium, firefox } from 'playwright';
const browser = process.env.FIREFOX
  ? await firefox.launch({
      headless: false,
      firefoxUserPrefs: { 'webgl.force-enabled': true, 'webgl.disabled': false },
    })
  : await chromium.launch({
      executablePath:
        process.env.HOME + '/.cache/ms-playwright/chromium-1243/chrome-linux64/chrome',
      args: ['--enable-unsafe-swiftshader', '--use-angle=swiftshader'],
    });
const page = await browser.newPage({ viewport: { width: 1440, height: 960 } });
const errors = [];
page.on('pageerror', (e) => {
  errors.push(e.message);
  console.log(e.message);
});
page.on('response', (r) => {
  if (r.status() >= 400) errors.push([r.url(), r.status()]);
});
const out = process.env.OUT;
fs.mkdirSync(out, { recursive: true });
try {
  await candidate(page);
  await page.goto(process.env.STUDIO_URL + '/?tyo=' + process.env.JOB + '&animointi=1');
  const root = page.locator('.motion'),
    view = page.locator('.moStage canvas');
  await page.waitForSelector('.motion[data-ready=true]', { timeout: 80000 });
  const rect = await view.boundingBox();
  const shot = async (name) => page.screenshot({ path: out + name + '.png' });
  const pose = async () => JSON.parse(await root.getAttribute('data-pose'));
  const drag = async (x, y, dx, dy, button = 'left') => {
    await page.mouse.move(rect.x + x * rect.width, rect.y + rect.height * y);
    await page.mouse.down({ button });
    await page.mouse.move(rect.x + x * rect.width + dx, rect.y + rect.height * y + dy, {
      steps: 2,
    });
    await page.mouse.up({ button });
    console.log(await page.locator('#moRegion').textContent(), await pose());
  };
  await shot('motion');
  assert.equal(await root.getAttribute('data-engine'), 'OpenRigLogic');
  const dnaEvent = page.waitForEvent('download');
  await page.click('#moDNA');
  await (await dnaEvent).saveAs(out + 'face.dna');
  const dna = fs.readFileSync(out + 'face.dna');
  assert.ok(dna.length > 1e6 && dna.subarray(0, 3).toString() === 'DNA');
  await page.click('#moCompare');
  assert.equal(await root.getAttribute('data-engine'), 'legacy');
  await page.click('#moCompare');
  await drag(0.6, 0.679, 37, 0);
  assert.ok((await pose()).mouthStretchLeft > 0.38);
  assert.ok((await pose()).cheekSquintLeft > 0);
  assert.ok(!(await pose()).mouthFrownLeft);
  await page.click('#moReset');
  await drag(0.6, 0.679, -22, 0);
  assert.ok((await pose()).mouthPucker > 0);
  await page.click('#moReset');
  await drag(0.5, 0.79, 0, -94);
  assert.equal((await pose()).jawOpen, 0);
  await page.click('#moKey');
  await drag(0.5, 0.79, 0, 152);
  assert.equal((await pose()).jawOpen, 0.54);
  await shot('open');
  await page.click('#moKey');
  console.log('PASS jaw');
  await page.click('#moReset');
  // A fixed screen coordinate may land on the cornea of another face.
  async function dragRegion(label, x, y, dx, dy) {
    for (const delta of [0, -0.01, 0.01, -0.02, 0.02, -0.03, 0.03, -0.04, 0.04]) {
      await page.mouse.move(rect.x + x * rect.width, rect.y + rect.height * (y + delta));
      if ((await page.locator('#moRegion').textContent()) === label)
        return drag(x, y + delta, dx, dy);
    }
    assert.fail('Region missing · ' + label);
  }
  await dragRegion('Yläluomi', 0.61, 0.377, 0, 65);
  assert.equal((await pose()).eyeBlinkLeft, 1);
  assert.equal((await pose()).eyeBlinkRight || 0, 0);
  await shot('lid');
  await page.click('#moUndo');
  assert.equal((await pose()).eyeBlinkLeft || 0, 0);
  await page.check('#moMirror');
  await dragRegion('Ylähuuli', 0.51, 0.662, 0, -26);
  assert.ok((await pose()).mouthUpperUpRight > 0.4);
  await page.click('#moReset');
  await dragRegion('Alahuuli', 0.51, 0.706, 0, 28);
  assert.ok((await pose()).mouthLowerDownLeft > 0.4);
  await page.click('#moReset');
  await drag(0.6, 0.679, 12, -32);
  assert.ok((await pose()).mouthSmileLeft > 0.4);
  await shot('smile');
  console.log('PASS lips lids');
  await page.click('#moReset');
  const center = await view.screenshot();
  await drag(0.5, 0.79, 94, -37, 'right');
  assert.equal((await pose()).jawOpen, 0);
  assert.ok(!center.equals(await view.screenshot()));
  await page.click('#moHome');
  await page.keyboard.down('Control');
  await drag(0.5, 0.79, 72, 48);
  await page.keyboard.up('Control');
  assert.equal((await pose()).jawOpen, 0);
  assert.ok(!center.equals(await view.screenshot()));
  await page.click('#moHome');
  console.log('PASS camera');
  const skinned = page.waitForEvent('download');
  await page.click('#moRigFile');
  await (await skinned).saveAs(out + 'bones.glb');
  await page.click('.moFormats summary');
  const curves = page.waitForEvent('download');
  await page.click('#moJSON');
  await (await curves).saveAs(out + 'keys.json');
  assert.equal(JSON.parse(fs.readFileSync(out + 'keys.json')).frames.length, 19);
  const download = page.waitForEvent('download');
  await page.click('#moFile');
  await (await download).saveAs(out + 'custom.glb');
  const buf = fs.readFileSync(out + 'custom.glb');
  const doc = JSON.parse(buf.subarray(20, 20 + buf.readUInt32LE(12)).toString());
  assert.equal(buf.readUInt32LE(8), buf.length);
  assert.equal(doc.animations[0].name, 'Oma liike');
  const { input, output } = doc.animations[0].samplers[0];
  assert.equal(doc.accessors[input].count, 19);
  assert.equal(doc.accessors[output].count, 19 * 51);
  const bytes =
    28 + buf.readUInt32LE(12) + doc.bufferViews[doc.accessors[output].bufferView].byteOffset;
  const jaw = doc.meshes[0].extras.targetNames.indexOf('jawOpen');
  assert.ok(Math.abs(buf.readFloatLE(bytes + 4 * (51 * 18 + jaw)) - 0.54) < 0.001);
  for (let i = 0; i < 9; i++) {
    await page.click('[data-clip="' + i + '"]');
    await page.fill('#moTime', i === 1 ? '.34' : '.6');
    assert.ok(Object.values(await pose()).some((x) => x > 0));
  }
  console.log('PASS GLB presets');
  await page.click('[data-clip="5"]');
  await page.fill('#moTime', '0.9');
  const firstTake = await pose();
  assert.ok(Math.abs(firstTake.mouthStretchLeft - firstTake.mouthStretchRight) > 0.01);
  await page.fill('#moLife', '0');
  const original = await pose();
  assert.equal(original.mouthStretchLeft, original.mouthStretchRight);
  assert.equal(await page.isDisabled('#moNext'), true);
  await page.fill('#moLife', '85');
  assert.deepEqual(await pose(), firstTake);
  await page.click('#moNext');
  await page.fill('#moTime', '0.9');
  const secondTake = await pose();
  assert.notDeepEqual(firstTake, secondTake);
  assert.equal(await page.textContent('#moTake'), 'Otto 2');
  const varied = page.waitForEvent('download');
  await page.click('#moJSON');
  await (await varied).saveAs(out + 'speech-take2.json');
  const take = JSON.parse(fs.readFileSync(out + 'speech-take2.json'));
  assert.equal(take.take, 2);
  assert.equal(take.life, 85);
  assert.deepEqual(take.frames[27], secondTake);
  await page.click('#moBack');
  await page.fill('#moTime', '0.9');
  assert.deepEqual(await pose(), firstTake);
  await page.fill('#moTime', '0.53');
  assert.ok((await pose()).mouthClose > 0.999);
  console.log('PASS seeded takes, 0%, seek, back, JSON, lip seal');
  await page.setViewportSize({ width: 390, height: 844 });
  await page.locator('#moLife').scrollIntoViewIfNeeded();
  assert.ok(await page.locator('.moControls').evaluate((e) => e.scrollWidth <= e.clientWidth));
  await page.waitForTimeout(300);
  await shot('motion-mobile');
  await page.click('#close');
  await page.setViewportSize({ width: 1440, height: 960 });
  await page.waitForSelector('#render[data-ready=true]');
  const main = page.locator('#render canvas').first(),
    r = await main.boundingBox();
  await shot('main');
  const start = [r.x + r.width * 0.5, r.y + r.height * 0.5];
  const faceShot = () =>
    page.screenshot({
      clip: { x: r.x + r.width * 0.5 - 72, y: r.y + r.height * 0.31, width: 144, height: 122 },
    });
  await page.mouse.move(...start);
  await page.waitForTimeout(450);
  const before = await faceShot();
  await page.mouse.move(...start);
  await page.mouse.down({ button: 'right' });
  await page.mouse.move(start[0] + 85, start[1]);
  await page.mouse.up({ button: 'right' });
  assert.ok(before.equals(await faceShot()), 'Right drag must not pan horizontally');
  await page.mouse.down({ button: 'right' });
  await page.mouse.move(start[0], start[1] + 50);
  await page.mouse.up({ button: 'right' });
  assert.ok(!before.equals(await faceShot()));
  await page.keyboard.down('Control');
  await page.mouse.down();
  await page.mouse.move(...start);
  await page.mouse.up();
  await page.keyboard.up('Control');
  assert.ok(before.equals(await faceShot()), 'Ctrl left should reverse the vertical pan');
  await page.mouse.wheel(0, -95);
  await page.waitForTimeout(280);
  assert.ok(!before.equals(await faceShot()));
  await page.click('#motionStudio');
  await page.waitForSelector('.motion[data-ready=true]', { timeout: 60000 });
  assert.equal(await page.locator('#moCount').textContent(), '2 / 60');
  assert.deepEqual(errors, []);
  console.log('PASS main camera, reopening, no errors');
} finally {
  await browser.close();
}
