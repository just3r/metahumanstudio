import { guides } from '../frontend/guides.js';
// Small interchange format for the local Blender conversion. Root-to-tip order.
for (const { samples, width } of guides())
  console.log(JSON.stringify({ width, points: samples.map((p) => p.toArray()) }));
