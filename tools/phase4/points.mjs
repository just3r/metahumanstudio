// Offline measurement sheet. Read the actual skinned vertices from phase4-eyes.mjs.
import fs from 'node:fs';
import { join } from 'node:path';
import assert from 'node:assert/strict';
import { chromium } from 'playwright';
import { pathToFileURL } from 'node:url';

const cases = process.env.EYE_CASES || '.candidate/p4/eyes';
const out = process.env.OUT || 'reports/phase4';
const report = JSON.parse(fs.readFileSync(process.env.EYE_REPORT || join(out, 'eyes.json')));
const rims = JSON.parse(fs.readFileSync('tools/heads/rims.json'));
const data = {};
for (const key of Object.keys(report.Right[0])) {
  const values = fs.readFileSync(join(cases, key + '-0'));
  data[key] = ['Right', 'Left'].map((side) => ({
    rings: rims[side].map((r) =>
      r.map((v) => [0, 1, 2].map((k) => +(values.readFloatLE((v * 3 + k) * 4) * 1000).toFixed(3))),
    ),
    pct: report[side][0][key].percent,
  }));
}
const page = `<!doctype html><html lang="fi"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Silmäluomien reunapisteet · MetaHuman Studio</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#111720;color:#ecf0f7;font:16px/1.5 system-ui,sans-serif}
main{width:min(1060px,94%);margin:3vw auto}b{color:#8edaca;font-size:14px;letter-spacing:.065em}
h1{font-size:clamp(23px,3vw,34px);line-height:1.15;margin:10px 0 8px}p{color:#c4cbd7;margin:8px 0 18px}
select{font:inherit;color:inherit;background:#192331;border:1px solid #536474;border-radius:6px;padding:7px}
nav,.legend{display:flex;align-items:center;gap:12px 24px;flex-wrap:wrap}
.pair{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,360px),1fr));gap:16px;margin:20px auto}
section{background:#1b2431;border:1px solid #374456;border-radius:14px;padding:16px 18px}
label{display:flex;gap:9px;align-items:center}input{accent-color:#7adcca;min-height:20px}
output{font-variant-numeric:tabular-nums;min-width:52px;color:#7adcca}svg{display:block;width:100%}
small{font-size:14px;color:#c4cbd7}h2{font-size:18px;margin:0}footer{margin-top:22px;border-top:1px solid #394658;padding-top:14px}
</style><main><b>METAHUMAN STUDIO</b><h1>Silmäluomien reunapisteet</h1>
<p>Yläluomella ja alaluomella on kummallakin 31 pistettä. Yhteiset silmäkulmat lasketaan kerran.</p>
<nav><label>Ilme <select id="expression"><option value="rest">Lepo</option><option value="up">Katse ylös</option><option value="down">Katse alas</option><option value="side">Sivukatse</option><option value="smile">Hymy</option></select></label>
<label>Sulku <input id="closure" type="range" min="0" max="4" value="0"><output id="pct"></output></label>
<label><input id="all" type="checkbox">Kaikki viisi kehää</label></nav>
<div class="pair" aria-live="polite"></div><div class="legend"><span style="color:#76e3cc">● Yläluomi</span>
<span style="color:#ffc081">● Alaluomi</span><span>● Silmäkulmat</span></div>
<footer><small>Etuprojektio, hahmon puolet. Pisteet on mitattu 3D-verkosta viidessä sulun vaiheessa. Päällekkäiset pisteet voivat sijaita eri syvyyksillä. Näkyvä osuus lasketaan erikseen syvyyskuvasta suhteessa auki olevaan silmään lepoasennossa.</small></footer></main>
<script>
const data=${JSON.stringify(data)};
const id=k=>document.getElementById(k);
function draw(){
 const step=Number(id('closure').value)/4;
 id('pct').value=(step*100)+' %';
 const sets=data[id('expression').value+'-'+step];
 document.querySelector('.pair').innerHTML=sets.map(({rings,pct},i)=>{
 const project=([x,y])=>[(x+(i?-32:32))*15+240,114-(y-68)*15];
 const dots=(ring,aux)=>{
   let pts=ring.map(project);
   let s='<polygon points="'+pts.join(' ')+'" fill="none" stroke="#718195" opacity="'+(aux ? 0.3 : 0.8)+'"/>';
   return s+pts.map(([x,y],j)=>{
     const color=aux?'#6a859e':j%30===0?'#fff':j<30?'#76e3cc':'#ffc081';
     return '<circle cx="'+x+'" cy="'+y+'" r="'+(aux?1.8:3.3)+'" fill="'+color+'"><title>Piste '+(j+1)+' · '+ring[j].join(' / ')+' mm</title></circle>';
   }).join('');
 };
 const more=id('all').checked?rings.map((row,k)=>k===2?'':dots(row,true)).join(''):'';
 return '<section><h2>'+(i?'Vasen':'Oikea')+' silmä</h2><svg role="img" aria-label="Luomien reunat edestä" viewBox="0 0 480 218">'+more+dots(rings[2],false)+'</svg><small>'+ (more?'300 pistettä':'60 reunapistettä')+'　·　Näkyvissä '+pct.toLocaleString('fi-FI',{maximumFractionDigits:1})+' %</small></section>';
 }).join('');
}
document.querySelector('nav').oninput=draw;draw();
</script></html>`;
const dest = join(out, 'pisteet.html');
fs.writeFileSync(dest, page, { mode: 0o600 });
const browser = await chromium.launch({
  executablePath:
    process.env.CHROME ||
    process.env.HOME + '/.cache/ms-playwright/chromium-1243/chrome-linux64/chrome',
});
try {
  const p = await browser.newPage({ viewport: { width: 1160, height: 670 } });
  await p.goto(pathToFileURL(dest).href);
  assert.equal(await p.locator('circle').count(), 120);
  await p.screenshot({ path: join(out, 'pisteet.png'), fullPage: true });
  await p.check('#all');
  assert.equal(await p.locator('circle').count(), 600);
  await p.selectOption('#expression', 'up');
  await p.locator('#closure').press('End');
  for (const s of await p.locator('section small').allInnerTexts())
    assert.match(s, /Näkyvissä 0 %/);
  await p.setViewportSize({ width: 375, height: 720 });
  assert.equal(await p.evaluate(() => document.documentElement.scrollWidth), 375);
  console.log('PASS 120 / 600 projected points, full closure, mobile width');
} finally {
  await browser.close();
}
