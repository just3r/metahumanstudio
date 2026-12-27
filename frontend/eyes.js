import rims from '../tools/heads/rims.json' with { type: 'json' };
import * as T from 'three';

// Contact shading follows the actual inner wall, even when the two eye
// apertures differ. Distances are in globe radii and computed once on load.
function socketContact(geometry, eye, center, sign, radius) {
  const pos = geometry.attributes.position;
  const uv = geometry.attributes.uv;
  const tri = geometry.index;
  const surfaces = [];
  const count = eye.geometry.attributes.position.count;
  const inside = (i) => sign * (uv.getX(i) - 0.5) > 0.45 && uv.getY(i) > 0.06 && uv.getY(i) < 0.15;
  const read = (i) => new T.Vector3().fromBufferAttribute(pos, i).sub(center).divideScalar(radius);
  if (tri && pos.count === 24408) {
    for (let i = 0; i < tri.count; i += 3) {
      const a = tri.getX(i),
        b = tri.getX(i + 1),
        c = tri.getX(i + 2);
      if (!inside(a) || !inside(b) || !inside(c)) continue;
      const t = new T.Triangle(read(a), read(b), read(c));
      if (t.a.length() < 2.1 && t.getArea() > 1e-8) surfaces.push(t);
    }
  }
  const attr = new Float32Array(count * 2);
  const local = new T.Vector3(),
    nearest = new T.Vector3();
  for (let i = 0; i < count; i++) {
    local.fromBufferAttribute(eye.geometry.attributes.normal, i).applyQuaternion(eye.quaternion);
    let distance = 1;
    if (local.z > 0.28 && Math.abs(local.y) < 0.69)
      for (const t of surfaces) {
        t.closestPointToPoint(local, nearest);
        distance = Math.min(distance, local.distanceToSquared(nearest));
      }
    attr[2 * i] = Math.sqrt(distance);
    attr[2 * i + 1] = -sign * local.x;
  }
  eye.geometry.setAttribute('socket', new T.BufferAttribute(attr, 2));
}

// A narrow moisture layer on the nasal crescent, defined in each fitted
// aperture's frame. Both UV islands share the same 3D positions here.
export function tearFilm(geometry, colors) {
  const pos = geometry.attributes.position;
  if (pos.count !== 24408) return;
  for (const sign of [-1, 1]) {
    const ring = rims[sign > 0 ? 'Left' : 'Right'][2];
    const start = new T.Vector3().fromBufferAttribute(pos, ring[0]);
    const end = new T.Vector3().fromBufferAttribute(pos, ring[30]);
    const width = start.distanceTo(end);
    if (width < 0.016 || width > 0.048) continue;
    for (let i = 0; i < pos.count; i++) {
      const u = (sign * (pos.getX(i) - start.x)) / width;
      const h = (pos.getY(i) - start.y) / width;
      const z = (pos.getZ(i) - start.z) / width;
      if (u < -0.06 || u > 0.35 || z < -0.35 || z > 0.08 || Math.abs(h) > 0.17) continue;
      const shape = Math.exp(-(((h - 0.029) / 0.077) ** 2 + ((u - 0.125) / 0.145) ** 4));
      colors[3 * i + 2] = shape * T.MathUtils.smoothstep(0.08 - z, 0, 0.085);
    }
  }
}

// Viewer-only inserts. Measured globes share the export's cm frame, with TOPOS sockets as fallback.
// They are neither written into the mesh nor baked into the Base Color.
export function eyes(geometry, keyLight, fitted = false, capture = false, colors = {}) {
  const pair = new T.Group();
  const uv = geometry.attributes.uv,
    points = geometry.attributes.position;
  for (const sign of [-1, 1]) {
    const box = new T.Box3();
    const p = new T.Vector3();
    for (let i = 0; i < uv.count; i++) {
      const u = uv.getX(i),
        v = uv.getY(i);
      if (v < 0.078 || v > 0.13 || (sign < 0 ? u > 0.042 : u < 0.958)) continue;
      box.expandByPoint(p.fromBufferAttribute(points, i));
    }
    const size = box.getSize(new T.Vector3());
    if (size.x < 0.012 || size.x > 0.03 || size.y > 0.024) continue;
    const center = box.getCenter(new T.Vector3());
    const socketX = center.x;
    let radius = size.x * 0.59;
    const calibration = colors?.fit?.[sign < 0 ? 'Eye_R' : 'Eye_L'];
    const axis = new T.Vector3(0, 0, 1);
    let irisScale = 1;
    center.x -= sign * 0.00067;
    center.y += 0.00024;
    center.z = box.max.z - 0.85 * radius;
    if (fitted) {
      center.x = socketX - sign * 0.00104;
      center.y = box.getCenter(new T.Vector3()).y - 0.00034;
      center.z = box.max.z - 0.872 * radius - 0.0049;
      if (capture) {
        center.z += 0.0007 - 0.00335 * T.MathUtils.clamp((size.z - 0.0083) / 0.004, 0, 1);
        center.y += 0.00058;
      }
      // Tapered lash ribbons on the upper and lower rims. Static preview only.
      const verts = [];
      const ring = rims[sign > 0 ? 'Left' : 'Right'][4];
      for (const upper of [true, false]) {
        if (points.count !== 24408) continue;
        const arc = Array.from({ length: 31 }, (_, i) =>
          new T.Vector3().fromBufferAttribute(points, ring[upper ? i : (60 - i) % 60]),
        );
        const edge = new T.CatmullRomCurve3(arc);
        const count = upper ? 112 : 53;
        for (let i = 0; i < count; i++) {
          const phase = (i + 0.23 * Math.sin(16.74 * i)) / count;
          const root = edge.getPointAt(0.14 + 0.835 * phase);
          root.z += 0.00024;
          const len =
            (upper ? 0.0048 : 0.0025) *
            (0.5 + 0.53 * Math.sin(phase * 2.7) + 0.15 * Math.sin(i * 37.27));
          const sweep = sign * (phase * 0.8 - 0.08 + 0.09 * Math.sin(i * 1.72));
          const tilt = upper ? 0.65 : -0.52;
          let last = root;
          const width = upper ? 0.000072 : 0.000056;
          for (let k = 1; k <= 4; k++) {
            const t = k * 0.25;
            const next = root
              .clone()
              .add(
                new T.Vector3(
                  sweep * t * len,
                  tilt * len * t * (0.14 + 0.86 * t),
                  (0.96 * t - 0.34 * t * t) * len,
                ),
              );
            const a = last.clone(),
              b = last.clone(),
              c = next.clone(),
              d = next.clone();
            a.x -= width * (1.25 - t);
            b.x += width * (1.25 - t);
            c.x -= width * (1 - t);
            d.x += width * (1 - t);
            verts.push(...a.toArray(), ...b.toArray(), ...c.toArray());
            if (k < 4) verts.push(...b.toArray(), ...c.toArray(), ...d.toArray());
            last = next;
          }
        }
      }
      const geo = new T.BufferGeometry();
      geo.setAttribute('position', new T.Float32BufferAttribute(verts, 3));
      pair.add(
        new T.Mesh(
          geo,
          new T.MeshBasicMaterial({
            color: 0x493128,
            side: T.DoubleSide,
            transparent: true,
            opacity: 0.69,
          }),
        ),
      );
    }
    if (capture && calibration) {
      center.fromArray(calibration.center).multiplyScalar(0.01);
      radius = calibration.radius * 0.01;
      axis.fromArray(calibration.axis).normalize();
      irisScale = (fitted ? 0.441 : 0.472) / calibration.iris_ratio;
    }
    const rgb = colors[sign < 0 ? 'Eye_R' : 'Eye_L'];
    const sampled = rgb
      ? new T.Color().setRGB(...rgb.map((x) => x / 255), T.SRGBColorSpace)
      : new T.Color(0);
    const mat = new T.ShaderMaterial({
      uniforms: {
        keyLight,
        fitted: { value: fitted },
        sampled: { value: sampled },
        irisScale: { value: irisScale },
      },
      vertexShader: `
      varying vec2 contact;
      varying vec3 local;
      varying vec3 norm;
      attribute vec2 socket;
      void main(){
        contact=socket;
        local=normal;
        norm=normalMatrix*normal;
        gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);
      }`,
      fragmentShader: `
      uniform vec3 keyLight;
      uniform bool fitted;
      uniform float irisScale;
      uniform vec3 sampled;
      varying vec2 contact;
      varying vec3 local;
      varying vec3 norm;
      float hash(float f){return fract(sin(f*2.9)*1531.32);}
      void main(){
        vec3 n=normalize(norm);
        vec2 st=local.xy;
        float r=length(st)*irisScale;
        float a=atan(st.y,st.x);
        float m=hash(floor(a*68.+sin(r*9.)*.8));
        float lines=sin(a*83.+r*7.+sin(a*190.)*.7);
        vec3 iris=mix(vec3(.026,.046,.052),vec3(.18,.245,.25),.22+.14*lines+.32*m);
        if(dot(sampled,sampled) > 0.) iris=sampled*(1.28+.18*lines+.50*(m-.5));
        iris=mix(iris,vec3(.14,.11,.06),.45*(1.-smoothstep(.17,.3,r)));
        iris*=.26+.74*(1.-smoothstep(.36,.49,r));
        vec3 base=mix(iris,vec3(.006,.008,.01),1.-smoothstep(.16,.2,r));
        vec3 white=mix(vec3(.43,.385,.365),vec3(.32,.19,.16),smoothstep(.54,.94,r));
        base=mix(base,white,smoothstep(.443,.501,r));
        float shade=(.3+.53*max(dot(normalize(keyLight),n),0.))*(.83-.57*smoothstep(-.10,.35,st.y))*(1.-.52*smoothstep(.4,.99,r));
        float shine=pow(max(0.,dot(n,normalize(vec3(-.2,.19,1.)))),275.);
        vec3 color=base*shade+vec3(.012,.017,.024)*smoothstep(.03,.25,st.y)+vec3(.53)*shine;
        if(fitted){
          vec3 pigment=mix(iris,vec3(.006,.009,.012),1.-smoothstep(.15,.18,r));
          pigment=mix(pigment,white,smoothstep(.422,.46,r));
          float glint=pow(max(dot(n,normalize(vec3(-.155,.13,1.))),0.),730.);
          color=pigment*(.39+.61*max(0.,dot(n,normalize(keyLight))))*(.83-.47*smoothstep(-.05,.34,st.y))*(1.-.6*smoothstep(.45,.99,r));
          float catchlight=pow(max(0.,dot(local,normalize(vec3(-.14,.088,1.)))),590.);
          // Softbox reflection on the cornea. Retain the sampled eye pigment
          // while breaking up the uniform radial lines toward the limbus.
          vec2 offset = local.xy - vec2(-.07,.086);
          float panel = 1.-smoothstep(.028,.083,length(offset*vec2(.67,1.3)));
          float lamp = 1.-smoothstep(.017,.051,length(offset-vec2(.127,.008)));
          float fibers = sin(73.*a+sin(93.*a+r*24.)+1.85*sin(r*46.+13.*a));
          float fleck = hash(floor(33.*a+sin(r*25.)));
          float ring = smoothstep(.16,.27,r)*(1.-smoothstep(.34,.45,r));
          color *= 1.+ring*(.28+.28*fibers+.56*(fleck-.5));
          color += vec3(.005,.014,.019)*ring;
          color *= .85+.15*smoothstep(-.03,.22,-st.y);
          color+=vec3(.006,.009,.012)+vec3(.12*glint+.02*shine+.15*catchlight+.22*panel+.26*lamp);
          color+=vec3(.02,.024,.027)*smoothstep(.08,.27,st.y);
          // The conjunctiva becomes warmer and more occluded as it meets
          // the inner lid. Keep the iris and pupil independent of this tint.
          float nasal=smoothstep(.33,.69,contact.y);
          float distanceToLid=contact.x;
          float wall=1.-smoothstep(.0,.30,distanceToLid);
          float sclera=smoothstep(.421,.485,r);
          vec3 warm=vec3(.33,.151,.133)*(.81+.19*smoothstep(-.4,.05,st.y));
          color=mix(color,warm,nasal*wall*sclera*.84);
          color*=1.-wall*(.22-.12*nasal)*sclera;
          color+=vec3(.022,.020,.019)*sclera*(1.-wall);
          color*=1.-.15*smoothstep(.04,.32,st.y);
          float wet=exp(-pow(abs(distanceToLid-.042)*45.,2.));
          color+=vec3(.041,.032,.029)*wet*nasal*sclera*smoothstep(.0,.23,-st.y);
        }
        gl_FragColor=vec4(color,1.);
        #include <colorspace_fragment>
      }`,
    });
    const eye = new T.Mesh(new T.SphereGeometry(radius, 120, 80), mat);
    eye.quaternion.setFromUnitVectors(new T.Vector3(0, 0, 1), axis);
    socketContact(geometry, eye, center, sign, radius);
    eye.position.copy(center);
    pair.add(eye);
  }
  return pair;
}
