import { asset } from './phase4-asset.mjs';
import { chromium } from 'playwright';
import fs from 'node:fs';
import { build } from 'esbuild';
const { parts, anchors } = asset();
const { attributes: a, index } = parts[0].geometry;
const {
  OUT = 'reports/phase4/nose',
  LABEL = 'alku',
  TEX,
} = process.env;
if (!TEX) throw new Error('Set TEX for the test fixture.');
fs.mkdirSync(OUT, { recursive: true });
const browser = await chromium.launch({
  executablePath:
    process.env.CHROME ||
    process.env.HOME + '/.cache/ms-playwright/chromium-1243/chrome-linux64/chrome',
  args: ['--enable-unsafe-swiftshader', '--use-angle=swiftshader'],
});
const page = await browser.newPage();
try {
  await page.route('http://view.local/**', async (r) => {
    if (r.request().url().endsWith('face.png')) return r.fulfill({ path: TEX });
    return r.fulfill({ contentType: 'text/html', body: '<!doctype html><body></body>' });
  });
  await page.goto('http://view.local/');
  const bundle = await build({
    stdin: { contents: "import * as T from 'three'; window.three=T;", resolveDir: process.cwd() },
    bundle: true,
    write: false,
  });
  await page.addScriptTag({ content: bundle.outputFiles[0].text });
  const png = await page.evaluate(
    async ([v, uv, normals, idx, p, lids, right]) => {
      const T = window.three;
      const g = new T.BufferGeometry();
      g.setAttribute('position', new T.Float32BufferAttribute(v, 3));
      g.setAttribute('normal', new T.Float32BufferAttribute(normals, 3));
      g.setAttribute('uv', new T.Float32BufferAttribute(uv, 2));
      g.setIndex(idx);
      const texture = await new T.TextureLoader().loadAsync('/face.png');
      texture.flipY = false;
      texture.colorSpace = T.SRGBColorSpace;
      const renderer = new T.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true });
      renderer.setSize(478, 292);
      const target = new T.Vector3(0, (p[30][1] + p[33][1]) * 0.005, p[33][2] * 0.01);
      if (lids) {
        const a = right ? 36 : 42;
        target.set(...p[a].map((x, i) => (x + p[a + 3][i]) * 0.005));
      }
      const scene = new T.Scene(),
        mesh = new T.Mesh(g);
      scene.add(mesh, new T.HemisphereLight(0xfffaf4, 0xffe6dc, 1.52));
      const key = new T.DirectionalLight(0xffffff, 2.1);
      key.position.set(-2, 3, 4);
      scene.add(key);
      const camera = new T.OrthographicCamera(-0.028, 0.028, 0.0171, -0.0171, 0.01, 2);
      const out = document.createElement('canvas');
      out.width = 1434;
      out.height = 876;
      const ctx = out.getContext('2d');
      for (let [row, [yaw, pitch]] of [
        [0, 0],
        [0, -30],
        [35, -24],
      ].entries()) {
        if (lids) {
          yaw = 0;
          pitch = 0;
          g.attributes.position.array.set(lids[row]);
          g.attributes.position.needsUpdate = true;
          g.computeVertexNormals();
        }
        camera.position
          .copy(target)
          .add(
            new T.Vector3(0, 0, 0.4).applyEuler(
              new T.Euler((-pitch * Math.PI) / 180, (yaw * Math.PI) / 180, 0, 'YXZ'),
            ),
          );
        camera.lookAt(target);
        for (const [i, m] of [
          new T.MeshStandardMaterial({ color: 0xc2b7ae }),
          new T.MeshBasicMaterial({ map: texture }),
          new T.MeshStandardMaterial({ map: texture, roughness: 0.72 }),
        ].entries()) {
          mesh.material = m;
          renderer.render(scene, camera);
          ctx.drawImage(renderer.domElement, 478 * i, 292 * row);
        }
      }
      return out.toDataURL();
    },
    [
      ...['position', 'uv', 'normal'].map((k) => Array.from(a[k].array)),
      Array.from(index.array),
      anchors,
      process.env.LIDS
        ? [0, 0.5, 1].map((t) =>
            Array.from(
              new Float32Array(fs.readFileSync('.candidate/p4/eyes/rest-' + t + '-0').buffer),
            ),
          )
        : null,
      process.env.RIGHT,
    ],
  );
  fs.writeFileSync(OUT + '/' + LABEL + '.png', Buffer.from(png.split(',')[1], 'base64'));
} finally {
  await browser.close();
}
