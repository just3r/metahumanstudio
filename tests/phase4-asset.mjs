import fs from 'node:fs';
export function asset(path = process.env.GLB || 'reports/local/multifit/v19/live/custom.glb') {
  const bytes = fs.readFileSync(path),
    len = bytes.readUInt32LE(12);
  const doc = JSON.parse(bytes.subarray(20, 20 + len));
  const array = (i) => {
    const a = doc.accessors[i],
      b = doc.bufferViews[a.bufferView],
      type = { 5126: Float32Array, 5123: Uint16Array, 5125: Uint32Array }[a.componentType];
    return {
      array: new type(
        bytes.buffer,
        bytes.byteOffset + 28 + len + (b.byteOffset || 0) + (a.byteOffset || 0),
        a.count * { VEC2: 2, VEC3: 3, SCALAR: 1 }[a.type],
      ),
    };
  };
  const { primitives, extras } = doc.meshes[0];
  return {
    anchors: extras.anchorsCM,
    parts: primitives.map((p) => ({
      material: doc.materials[p.material],
      geometry: {
        attributes: {
          position: array(p.attributes.POSITION),
          normal: array(p.attributes.NORMAL),
          uv: array(p.attributes.TEXCOORD_0),
        },
        index: array(p.indices),
        morphAttributes: { position: p.targets.map((t) => array(t.POSITION)) },
      },
      morphTargetDictionary: Object.fromEntries(extras.targetNames.map((k, i) => [k, i])),
    })),
  };
}
