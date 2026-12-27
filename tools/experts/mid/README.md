# Paikalliset kasvojen havainnot ja ihon valaistus

## Asennus

Aja projektin juuressa `bash tools/experts/mid/install.sh` kehittäjänä. Komento tarkistaa ADATA-liitoksen ja olemassa olevien tiedostojen SHA256-summat. Puuttuvat painot ja lisenssit tallennetaan hakemistoon `/mnt/data/ai-models/images/metahuman-studio/multifit/mid`. Käytössä ovat projektin nykyiset Python-ympäristöt. Työvaiheet eivät lataa mitään verkosta.

## Ajo

Aseta `d` uuden työn absoluuttiseksi hakemistoksi, johon havainnointivaihe on jo tuottanut neliönmuotoiset `image{i}.png`-kuvat, 512 × 512 pikselin `mask{i}.png`-luokkakartat ja `measured.json`-tiedoston FAN-pisteineen. Taustatyön käynnistin huolehtii normaalisti GPU-lukosta. Käsiajossa käytetään seuraavia komentoja projektin juuressa.

```bash
source env.sh
guard
test -s "$d/measured.json"
.phase3-venv/bin/python -m tools.experts.mid "$d" "$d/experts"
CUDA_CACHE_PATH="$cache/runtime/cuda" flock "$cache/runtime/gpu.lock" \
    .venv/bin/python -m tools.experts.mid.delight "$d" "$d/experts"
```

Ensimmäinen vaihe käyttää ONNX Runtimea CPU:lla. `mid.npz` sisältää seuraavat NumPy-taulukot.

| Avain | Muoto | Sisältö |
|---|---|---|
| `lp` | N × 203 × 2 | LivePortraitin viiden rajauksen mediaani, x ja y 384 × 384 pikselin kamerassa |
| `lp_spread` | N × 203 | Viiden rajauksen pisteiden etäisyyden mediaani yhteisestä mediaanista, pikseleinä |
| `seg` | N × 512 × 512 | SegFormer-B2:n luokka, 0–18 |
| `seg_conf` | N × 512 × 512 | Valitun luokan softmax-arvo |

Pisteet 0–47 kuvaavat luomia, 48–83 huulten ulkoreunaa ja 84–107 sisäreunaa. Pisteet 108–144 seuraavat leukalinjaa, 145–184 kulmakarvoja, 185–196 nenän sivuja, 197–198 silmien keskialueita ja 199–202 nenän keskiviivaa. Indeksit alkavat nollasta. Esimerkiksi suupielet ovat 48 ja 66. Profiilissa peittyvät pisteet on jätettävä pois sovituksesta. Malli ennustaa myös piiloon jäävien pisteiden sijainnin. Pieni hajonta kertoo rajausvakaudesta, eikä se mittaa 3D-virhettä.

Etukuvassa luokat 2, 4 ja 7 ovat kuvan oikealla puolella, 3, 5 ja 8 vasemmalla. Iho on 1, nenä 10, suu 11, huulet 12 ja 13, kaula 14 ja hiukset 17.

Toinen vaihe tuottaa OpenDelightin MAE-mix- ja U-Net-malleilla hajavaloväriarvion yksi kohdistettu kasvokuva kerrallaan. Se käyttää PyTorchin omia operaatioita sekä turvattua painojen latausta (`weights_only=True`). Alkuperäisen testiasetuksen mukainen kohdistus käyttää silmiä ja suupieliä. Kasvomaski muodostetaan ensimmäisen vaiheen tuloksista ja aiemmasta segmentoinnista.

`delight.npz` sisältää kuvan SHA256-summan (`sha256`) ja suhteellisen kirkkauskorjauksen (`gain`, N × 512 × 512). Mukaan otetaan vain molempien segmentointien tunnistama iho, jolla uuden luokituksen arvo ylittää 0,8. Korjauksesta poistetaan valotuseron mediaani, ja tulosta tasoitetaan noin 13 pikselin mittakaavassa. Voimakkuus on 18 % tasoitetusta logaritmisesta erosta ja rajoitus ±2,5 %. Profiilien painotus on pienempi. Rajat häivytetään ja silmät, kulmat, suu, nenä, korvat, kaula ja hiukset jätetään ulkopuolelle.

UV-vaihe lukee korjauksen ainoastaan, jos `cleanup` on käytössä ja tekstuurityyppi on `pbr`. Kuvasummien täytyy vastata työn lähdekuvia. Korjaus saa samat näkyvyyspainot kuin valokuva, ja RGB-kanavien suhteet säilytetään kertomalla niitä samalla kertoimella. Alkuperäinen `raw.png`, täyttövärin määritys, geometria ja UV-koordinaatit säilyvät. Ilman korjaustiedostoa käytetään alkuperäistä menettelyä.

## Alkuperä ja käyttöehdot

- [LivePortrait](https://github.com/KwaiVGI/LivePortrait/blob/9b294b3d0536135442ea73cb01e6cb3ca7029dd3/LICENSE) ja [203 pisteen ONNX-painot](https://huggingface.co/KlingTeam/LivePortrait/blob/82a4fa6735ca58432b6ce39301b4b9ee066dea47/liveportrait/landmark.onnx). Mallikortissa ilmoitetaan MIT. Tässä vaiheessa ei käytetä erillisiä InsightFace-tunnistimia.
- [Yakhyokhuja Valikhujaev, face-parsing](https://github.com/yakhyo/face-parsing/tree/1d65ad3ed5df47e2b5ae1b5cc2ffe9cabe6a4855#license) ja [SegFormer-B2-painot](https://github.com/yakhyo/face-parsing/releases/tag/weights). Koodi on MIT-lisensoitu. Julkaisijan mukaan CelebAMask-HQ ja NVIDIA MiT rajoittavat painojen käytön ei-kaupalliseen tutkimukseen.
- [Han ym., Learning a Delighting Prior for Facial Appearance Capture in the Wild, SIGGRAPH 2026](https://github.com/yxuhan/OpenDelight/tree/431ad736371dcfbf2ce29cfa84b04512df4ea107). Alkuperäinen OpenDelight-koodi on [GPL-3.0-lisensoitu](https://github.com/yxuhan/OpenDelight/blob/431ad736371dcfbf2ce29cfa84b04512df4ea107/LICENSE). Päättelyvaihe on toteutettu paikallisesti julkaistulle verkkorakenteelle. [Valmiiden painojen ohje](https://github.com/yxuhan/OpenDelight/blob/431ad736371dcfbf2ce29cfa84b04512df4ea107/doc/TEST.md) kertoo koulutusaineistot, eikä siinä eritellä painoille omaa lisenssiä.

Kokonaisuus on tarkoitettu paikalliseen ei-kaupalliseen tutkimuskäyttöön. Painoja ei sisällytetä hahmon vientipakettiin. Julkaisijoiden ilmoittamat ONNX-tarkistussummat on tarkistettu Hugging Face LFS- ja GitHub Release -tiedoista. OpenDelightin summat on laskettu tekijöiden linkittämästä latauksesta paikallisesti.
