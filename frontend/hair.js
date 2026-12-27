import * as T from 'three';
import { guides } from './guides.js';

// Camera-facing ribbons follow a fixed curve in 3D. Neighbouring filaments
// share the same inertial bend. Only the two spring coordinates need updating.
export async function makeHair(url, keyLight) {
  const fibers = await new T.TextureLoader().loadAsync(url);
  fibers.colorSpace = T.SRGBColorSpace;
  fibers.flipY = false;
  fibers.anisotropy = 4;
  const pos = [],
    flow = [],
    info = [],
    tex = [],
    idx = [];
  for (const { samples, width, tone, strip, phase } of guides()) {
    const n = samples.length - 1,
      line = new T.Vector3();
    for (let i = 0; i <= n; i++) {
      const t = i / n,
        p = samples[i],
        j = pos.length / 3;
      line.subVectors(samples[Math.min(n, i + 1)], samples[Math.max(0, i - 1)]).normalize();
      const taper = Math.min(1, 0.17 + 9 * t, Math.pow(1 - t, 0.75) * 3.1);
      const scale = width * taper * (0.93 + 0.16 * Math.sin(t * 12 + phase * 6.28));
      for (const side of [-1, 1]) {
        pos.push(p.x * 0.01, p.y * 0.01, p.z * 0.01);
        flow.push(...line.toArray());
        info.push(side * scale * 0.005, tone, t, phase);
        tex.push(side, strip);
      }
      if (i < n) idx.push(j, j + 1, j + 2, j + 2, j + 1, j + 3);
    }
  }
  const geo = new T.BufferGeometry();
  for (const [name, data, size] of [
    ['position', pos, 3],
    ['flow', flow, 3],
    ['info', info, 4],
    ['uv', tex, 2],
  ])
    geo.setAttribute(name, new T.Float32BufferAttribute(data, size));
  geo.setIndex(idx);
  const spring = new T.Vector2();
  const mat = new T.ShaderMaterial({
    uniforms: { fibers: { value: fibers }, keyLight, spring: { value: spring } },
    alphaToCoverage: true,
    side: T.DoubleSide,
    vertexShader: `
      attribute vec3 flow;
      attribute vec4 info;
      uniform vec2 spring;
      varying vec3 vT, vN;
      varying vec2 coord;
      varying vec4 optical;
      void main(){
        float t=info.z;
        vec3 p=position;
        float freeLength=(1.-smoothstep(-.20,.04,p.y))*smoothstep(.15,.80,t);
        float bend=(.055*t*t+.945*freeLength)*(.88+.12*sin(40.*p.x));
        p+=bend*vec3(-spring.x*p.z, -spring.y*p.z,spring.x*p.x+spring.y*p.y);
        vec4 mv=modelViewMatrix*vec4(p,1.);
        vT=normalize(normalMatrix*flow);
        vec2 lateral=vec2(-vT.y,vT.x);
        mv.xy+=lateral*info.x/max(.06,length(lateral));
        vec3 axis=vec3(p.x,max(.0,p.y-.102),p.z+.012);
        float envelope=length(axis*vec3(1.09,1.,.945));
        vN=normalMatrix*normalize(axis);
        float exposure=smoothstep(.087,.117,envelope);
        float root=smoothstep(.015,.23,t);
        float lit=.25+.75*exposure;
        float inner=smoothstep(-.07,.05,p.z);
        lit*=mix(1.,.75+.41*inner,1.-smoothstep(.0,.105,p.y));
        coord=uv;
        optical=vec4(info.y*lit,t,info.w,root);
        gl_Position=projectionMatrix*mv;
      }`,
    fragmentShader: `
      uniform sampler2D fibers;
      uniform vec3 keyLight;
      varying vec3 vT, vN;
      varying vec2 coord;
      varying vec4 optical;
      void main(){
        float t=optical.y;
        float u=coord.x*.5+.5;
        float shift=optical.z;
        vec2 st=vec2((coord.y+.10+u*.80)/8.,.025+.81*t+shift*.07);
        vec3 color=texture2D(fibers,st).rgb;
        color=mix(color,vec3(.236,.164,.118),.19);
        vec3 N=normalize(vN), L=normalize(keyLight), T=normalize(vT);
        float spec=dot(T,normalize(L+vec3(0.,0.,1.)));
        float sheen=pow(max(0.,1.-spec*spec),26.);
        float front=max(.0,dot(N,L));
        float scatter=.61+.43*front+.04*N.y;
        float filaments=u*52.+shift*24.+t*6.;
        float fiber=.968+.21*sin(filaments)*exp(-.51*fwidth(filaments));
        fiber*=1.-.25*pow(abs(coord.x),2.);
        float alpha=(1.-smoothstep(.42,.99,abs(coord.x)))*(1.-smoothstep(.945,1.,t));
        if(alpha<.17)discard;
        vec3 c=color*optical.x*scatter*(.41+.64*optical.w)*fiber;
        c+=vec3(1.,.86,.68)*(.082*sheen*(.38+.62*front)+.018*pow(1.-abs(N.z),3.))*optical.x;
        gl_FragColor=vec4(c, .32+.68*alpha);
        #include <colorspace_fragment>
      }`,
  });
  const mesh = new T.Mesh(geo, mat);
  return {
    mesh,
    spring,
    dispose() {
      geo.dispose();
      mat.dispose();
      fibers.dispose();
    },
  };
}
