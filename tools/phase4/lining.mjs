// Feed the same neutral geometry to both independent deformation paths.
import { fitLining } from '../../frontend/face/eyelids.js';
import fs from 'node:fs';
const { head, uv, tri, eyes } = JSON.parse(fs.readFileSync(0, 'utf8'));
const cm = (values) => Float32Array.from(values.flat(), (v) => Math.fround(v / 100) * 100);
const mesh = {
  position: cm(head),
  normal: new Float32Array(3 * head.length),
  uv: Float32Array.from(uv.flat()),
  tri: tri.flat(),
};
const joints = [null, null],
  meshes = [];
for (const [k, eye] of eyes.entries()) {
  const pos = cm(eye);
  meshes.push({ name: k ? 'Eye_R' : 'Eye_L', position: pos });
  const pivot = [0, 1, 2].map((j) => {
    const col = pos.filter((_, i) => i % 3 === j);
    return (Math.min(...col) + Math.max(...col)) / 2;
  });
  joints.push({ pivot });
}
const old = mesh.position.slice();
fitLining({ joints, meshes }, mesh);
const changes = [];
for (let i = 0; i < old.length; i += 3) {
  const d = [0, 1, 2].map((k) => mesh.position[i + k] - old[i + k]);
  if (d.some(Boolean)) changes.push([i / 3, d]);
}
process.stdout.write(JSON.stringify(changes));
