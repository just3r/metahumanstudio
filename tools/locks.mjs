// Sample the eight annotated locks of hair from a local reference strip.
import { portraitFixture } from './portrait_fixture.mjs';
import { chromium } from 'playwright';
import fs from 'node:fs';
const { stripSize, hair } = portraitFixture();
const path =
  process.env.CHROME ||
  process.env.HOME + '/.cache/ms-playwright/chromium-1243/chrome-linux64/chrome';
const browser = await chromium.launch({ executablePath: path });
try {
  const page = await browser.newPage();
  const encoded = await page.evaluate(
    async ({ src, size, strips }) => {
      const ref = new Image();
      ref.src = 'data:image/png;base64,' + src;
      await ref.decode();
      if (ref.width !== size[0] || ref.height !== size[1])
        throw Error('Tämä näyte on vain annetulle viiden kuvan kollaasille.');
      const c = document.createElement('canvas');
      c.width = ref.width;
      c.height = ref.height;
      const ctx = c.getContext('2d');
      ctx.drawImage(ref, 0, 0);
      const pixels = ctx.getImageData(0, 0, c.width, c.height).data;
      if (strips.length !== 8 || strips.some((line) => line.length < 2)) {
        throw Error('Tarkista hiusnäytteiden pisteet.');
      }
      c.width = 512;
      c.height = 512;
      const data = ctx.createImageData(512, 512);
      for (let i = 0; i < 8; i++) {
        const path = strips[i];
        for (let y = 0; y < 512; y++) {
          const s = (y / 512) * (path.length - 1),
            j = Math.floor(s),
            v = s - j;
          const interp = (k) => path[j][k] * (1 - v) + path[j + 1][k] * v;
          for (let x = 0; x < 64; x++) {
            const px = interp(0) + (x - 32) * (i < 4 ? 0.5 : 0.36),
              py = interp(1);
            if (!(px >= 0 && px < ref.width - 1 && py >= 0 && py < ref.height - 1)) {
              throw Error('Hiusnäyte ylittää kuvan rajat.');
            }
            const base = 4 * (Math.floor(py) * ref.width + Math.floor(px)),
              du = px % 1,
              dv = py % 1;
            for (let k = 0; k < 4; k++) {
              const lerp = (idx) => pixels[idx + k] * (1 - du) + pixels[idx + k + 4] * du;
              data.data[4 * (y * 512 + i * 64 + x) + k] =
                lerp(base) * (1 - dv) + lerp(base + 4 * ref.width) * dv;
            }
          }
        }
      }
      ctx.putImageData(data, 0, 0);
      return c.toDataURL('image/png').split(',')[1];
    },
    { src: fs.readFileSync(process.argv[2]).toString('base64'), size: stripSize, strips: hair },
  );
  fs.writeFileSync(process.argv[3], Buffer.from(encoded, 'base64'));
} finally {
  await browser.close();
}
