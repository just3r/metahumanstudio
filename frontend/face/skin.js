import { BufferAttribute, Vector3 } from 'three';

// Analytic height profiles in the neutral head frame stay locked to the
// moving skin. Widths here are in cm, heights are converted to metres.
const parameters = `
varying vec3 vBind;
varying vec2 vTension;
uniform vec3 cornerL,cornerR,lipL,lipR,innerR,innerL;
uniform vec2 closure;
uniform float drive[13];
uniform float applied;
float profile(float d,float width) {
  float z=d/width;
  return exp(-z*z);
}
float crease(float k,float w){
  return profile(k,w)-.3*profile(k,2.4*w);
}
float relief(vec3 pos){
  vec3 p=pos;
  float left=smoothstep(-.55,.55,p.x);
  float smile=mix(drive[6],drive[0],left);
  float cheek=mix(drive[7],drive[1],left);
  float nose=mix(drive[8],drive[2],left);
  float frown=mix(drive[9],drive[3],left);
  float brow=mix(drive[10],drive[4],left);
  float squint=mix(drive[11],drive[5],left);
  vec3 orbit=p-mix(cornerR,cornerL,left);
  vec3 mouth=p-mix(lipR,lipL,left);
  float signX=2.*left-1.;
  float x=orbit.x*signX;
  float y=orbit.y;
  float h=0.;
  float fold=mouth.x*signX-.32+.285*mouth.y+.051*mouth.y*mouth.y;
  float mask=profile(mouth.y-1.11,1.58)*smoothstep(-2.2,-.54,mouth.z);
  h+=mask*(.026*smile+.014*nose+.009*cheek)*crease(fold,.092);
  h+=mask*smile*.008*crease(fold-.23,.06);
  float tail=smoothstep(-.13,.28,x)*profile(x-.45,1.12)*smoothstep(-2.6,-1.3,orbit.z);
  float c=.003*smile+.011*cheek+.015*squint;
  h+=tail*c*(crease(y-.10-.245*x+.05*x*x,.051)+
    .9*crease(y+.05+.085*x+.02*x*x,.043)+.66*crease(y+.23+.38*x,.051));
  float under=profile(x+1.12,1.04)*profile(y+.8,.68);
  h+=under*(cheek+squint)*.009*crease(y+.81-.096*(x+1.12)*(x+1.12),.065);
  float a=abs(p.x);
  float glabella=profile(p.y-9.,.95)*profile(a,.96);
  h+=glabella*.022*frown*crease(a-.34-.085*(p.y-9.),.076);
  float lines=p.y-10.61-.041*a*a+.071*sin(p.x*2.7+.25);
  float forehead=profile(a,3.8)*(.012*brow+.011*drive[12]);
  h+=forehead*(.74*crease(lines+.42,.083)+crease(lines,.075)+.66*crease(lines-.47,.086));
  h+=.012*nose*profile(a-1.03,.65)*crease(p.y-4.57+.45*a,.08);
  return h*smoothstep(3.,6.5,p.z)*applied*clamp(1.+.42*vTension.x,.6,1.42);
}`;
const perturb = `
// Take the broad direction of the orbital skin from the fitted canthi.
// Thin, tightly folded eyelid tissue receives light from both adjoining
// surfaces. Preserve the contact edge and the normals of the socket lining.
vec3 innerCorner = mix(innerR,innerL,step(0.,vBind.x));
vec3 outerCorner = mix(cornerR,cornerL,step(0.,vBind.x));
vec3 eyeCenter = .5*(innerCorner+outerCorner);
vec3 dEye = vBind-eyeCenter;
float width = max(.9,.5*abs(outerCorner.x-innerCorner.x));
float eyePatch = (1.-smoothstep(.85,1.42,abs(dEye.x)/width)) *
                 (1.-smoothstep(.8,1.75,abs(dEye.y))) *
                 smoothstep(-.77,-.08,dEye.z);
vec3 eyeAxis=normalize(vec3(.24*sign(vBind.x)+.24*dEye.x/width,.19*dEye.y,1.));
vec3 surround=mat3(viewMatrix)*eyeAxis;
float facing=dot(normal,surround);
float closeEye=mix(closure.y,closure.x,step(0.,vBind.x));
float softened=mix(.36,.485,closeEye);
normal=normalize(mix(normal,surround,eyePatch*softened*smoothstep(-.76,-.22,facing)));
float h=relief(vBind);
vec3 dX=dFdx(-vViewPosition), dY=dFdy(-vViewPosition);
vec3 sX=cross(dY,normal), sY=cross(normal,dX);
float determinantSkin=dot(dX,sX);
vec3 dh=dFdx(h)*sX+dFdy(h)*sY;
normal=normalize(normal+.01*sign(determinantSkin)*dh/max(1e-12,abs(determinantSkin)));
diffuseColor.rgb*=1.-clamp(h*4.1,-.048,.135);
float pull=vTension.x*applied;
roughnessFactor=clamp(roughnessFactor+.038*pull,.15,1.);
diffuseColor.rgb*=vec3(1.+.013*pull,1.-.023*pull,1.-.014*pull);
// Soften the static shadow of the open eye when the upper lid unfolds.
float lid=smoothstep(.04,.52,vTension.y)*applied;
diffuseColor.rgb*=1.+lid*vec3(.038,.032,.028);
`;
function areas(p, tri, dest) {
  dest.fill(0);
  for (let f = 0; f < tri.length; f += 3) {
    const i = tri[f],
      j = tri[f + 1],
      k = tri[f + 2];
    const x = p[j * 3] - p[i * 3],
      y = p[j * 3 + 1] - p[i * 3 + 1],
      z = p[j * 3 + 2] - p[i * 3 + 2];
    const a = p[k * 3] - p[i * 3],
      b = p[k * 3 + 1] - p[i * 3 + 1],
      c = p[k * 3 + 2] - p[i * 3 + 2];
    const area = Math.sqrt((y * c - z * b) ** 2 + (z * a - x * c) ** 2 + (x * b - y * a) ** 2);
    dest[i] += area;
    dest[j] += area;
    dest[k] += area;
  }
}
export function expressiveSkin(mesh, marks) {
  const g = mesh.geometry,
    rest = g.attributes.position.array.slice(),
    tri = g.index.array;
  const strain = new BufferAttribute(new Float32Array((2 * rest.length) / 3), 2);
  g.setAttribute(
    'bindFace',
    new BufferAttribute(
      rest.map((x) => 100 * x),
      3,
    ),
  );
  g.setAttribute('faceStrain', strain);
  const base = new Float32Array(rest.length / 3),
    actual = base.slice();
  areas(rest, tri, base);
  const origin = (i) => ({ value: new Vector3(...marks[i]) });
  const uniforms = {
    innerL: origin(42),
    innerR: origin(39),
    closure: { value: new Float32Array(2) },
    cornerL: origin(45),
    cornerR: origin(36),
    lipL: origin(54),
    lipR: origin(48),
    drive: { value: new Float32Array(13) },
    applied: { value: 1 },
  };
  mesh.material.onBeforeCompile = (shader) => {
    Object.assign(shader.uniforms, uniforms);
    shader.vertexShader =
      'attribute vec3 bindFace; attribute vec2 faceStrain; varying vec2 vTension; varying vec3 vBind;\n' +
      shader.vertexShader.replace(
        '#include <begin_vertex>',
        '#include <begin_vertex>\n vBind=bindFace;vTension=faceStrain;',
      );
    shader.fragmentShader =
      parameters +
      '\n' +
      shader.fragmentShader.replace(
        '#include <normal_fragment_maps>',
        '#include <normal_fragment_maps>\n' + perturb,
      );
  };
  return (maps, pose) => {
    uniforms.applied.value = maps ? 1 : 0;
    uniforms.closure.value[0] = pose?.eyeBlinkLeft || 0;
    uniforms.closure.value[1] = pose?.eyeBlinkRight || 0;
    if (!maps) return;
    uniforms.drive.value.set(maps);
    const p = g.attributes.position.array;
    areas(p, tri, actual);
    for (let i = 0; i < base.length; i++) {
      const k = i * 3;
      strain.array[2 * i] = Math.max(
        -1,
        Math.min(1, 2.2 * (1 - actual[i] / Math.max(base[i], 1e-13))),
      );
      const eye = rest[k] > 0 ? 'Left' : 'Right';
      strain.array[2 * i + 1] =
        (pose['eyeBlink' + eye] || 0) && rest[k + 1] > 0.053
          ? Math.max(0, 100 * (rest[k + 1] - p[k + 1]))
          : 0;
    }
    strain.needsUpdate = true;
  };
}
