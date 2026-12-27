# Valokuvien silmämittaukset

## Mallit

- [Periorbital Segmentation](https://github.com/monkeygobah/periorbital_package/tree/8c0ed2758fff19b83846ea879a4df205658f406e), Georgie Nahass ym. [Painot ja mallikortti](https://huggingface.co/grnahass/periorbital_segmentation/tree/e4bc5232e3eebbb2742881a65d788ec28e3ea002) on julkaistu MIT-lisenssillä. Tiedosto `combine.pth` sisältää kuuden luokan 2D-segmentoinnin. SHA-256 on `126a7070cc327e55f6bae5e10448eebdfb0180964babe5897c9566255741b21b`.
- [3DGazeNet](https://github.com/eververas/3DGazeNet/tree/24e606a0a5da9dcdbc99a53d365afbf6e18ca7a7), E. Ververas ym., *3DGazeNet: Generalizing 3D Gaze Estimation with Weak-Supervision from Synthetic Views*. [Tekijöiden NOTICE](https://github.com/eververas/3DGazeNet/blob/24e606a0a5da9dcdbc99a53d365afbf6e18ca7a7/NOTICE) kattaa koodin ja esikoulutetut katsemallit Apache 2.0 -lisenssillä. [Tekijöiden arkistosta](https://drive.google.com/file/d/1mYvKRJGS8LY5IU3I8Qfvm-xINQyby1z5/view) poimitaan vain `data/3dgazenet/models/singleview/vertex/ALL/test_0/checkpoint.pth` nimellä `gaze.pth`. Arkiston SHA-256 on `edb8a2d089f3712792ee11810bf16eedb926a0c38511d9037896beefc06cb1e8` ja painotiedoston `b1252992b15ceacb07218c24f4d1f5cc2b09c4064f77f68ec50e60dfb2c7643f`.

## Asennus ja toistaminen

Aja asennin projektin juuresta kehitystunnuksella. Se tarkistaa ADATA-liitoksen, polun ja tiedostojen SHA-256-tiivisteet sekä tallentaa lisenssit mallien viereen hakemistoon `/mnt/data/ai-models/images/metahuman-studio/multifit/eyes/`. Asennin käyttää olemassa olevia tarkastettuja tiedostoja. Tuotantoon vietäessä palvelutili tarvitsee malleihin lukuoikeuden. Pidä painot palvelutilin kirjoitusoikeuksien ulkopuolella.

```bash
bash tools/experts/eyes/install.sh
```

Sovellus ajaa mittaukset osana työnkulkua. Erillistesti käyttää työn kopiota, johon valmisteluvaihe on jo tuottanut kuvat ja `measured.json`-tiedoston. Aseta `JOB` osoittamaan kopioon. Suorita ilmeiden generointi sen jälkeen, kun samaan hakemistoon on ratkaistu `solution.npz` ja `0/head.obj`. Viimeinen komento vain lukee tuloksia ja edellyttää hyväksyttyä silmäsovitusta.

```bash
source env.sh
guard
flock "$cache/runtime/gpu.lock" .venv/bin/python -m tools.experts.eyes "$JOB" "$JOB/experts"
.venv/bin/python -m tools.heads.expressions "$JOB"
.venv/bin/python -m tools.experts.eyes.validate "$JOB"
```

Mallit rakennetaan paikallisesti torchvisionin kerroksista ilman erillistä mallivarastokoodia. Lataus käyttää tarkistettua tiivistettä, `weights_only=True` ja tiukkaa kerrosnimien ja muotojen tarkistusta. Segmentointi käyttää 256 × 256 kuvapareja ja katsemalli kolmea 128 × 128 rajausta. CUDA-muistin loppuessa mittaus yritetään uudelleen CPU:lla. Mallit eivät tarvitse verkkoyhteyttä asennuksen jälkeen.

## Tulkinta ja rajat

- `experts/eyes.npz` sisältää kaikille näkymille taulukot muodossa (kuva, silmä, …). Kuvan vasemmalla näkyvä silmä on ensimmäinen ja vastaa mallin oikeaa silmää `Eye_R`. Koordinaatit ovat 384 pikselin mittauskehyksessä, jossa x kasvaa oikealle ja y alas. Katsevektorissa y osoittaa ylös ja z kameraan.
- `lid` sisältää 16 ylä- ja 16 alaluomen reunapistettä kuvan vasemmalta oikealle. `corners` sisältää silmäkulmat ja `brow` kulmakarvan keskiviivan. Käytä vastaavaa luottamusarvoa `lid_confidence` tai `brow_confidence`. Nolla tarkoittaa puuttuvaa mittausta.
- `iris`, `radius`, `gaze` ja `confidence` yhdistävät 3DGazeNetin 481 pisteen silmäkohtaisen ennusteen, segmentoinnin ja kelvolliset MediaPipen iirispisteet. `gaze_iris`, `gaze_radius`, `segmentation_iris` ja `segmentation_radius` säilyttävät erilliset arviot. Sivuprofiilin peittyvä silmäpari ja keskenään ristiriitaiset havainnot ohitetaan.
- `experts/eye-fit.json` sisältää hyväksytyn pallosovituksen. `center` ja `radius` annetaan senttimetreinä pään paikallisessa koordinaatistossa. `axis` kuvaa yhteistä neutraalia katsetta ja `iris_ratio` iiriksen ja pallon säteiden suhdetta. `before_px` ja `after_px` ovat iiriksen keskipisteiden keskimääräiset kuvatasovirheet sovitukseen hyväksytyissä näkymissä. `clearance_mm` kertoo silmäpallon pienimmän etäisyyden silmäkuopan UV-saarekkeen ulkopuolisiin ihon kärkipisteisiin. Sarveiskalvon ulkopinta on vielä 0,13 mm ulompana. Mittari ei kata kaikkia kolmioita eikä jokaista ilmettä. Tarkistin mittaa erikseen sarveiskalvon näkyvyyden avonaisessa, puoliksi suljetussa ja suljetussa silmässä levossa, hymyillessä ja leukaa avattaessa.
- Tarvitaan ainakin yksi riittävän luotettava lähes suoraan edestä kuvattu silmäpari. Epävarma tai sovitusvirhettä kasvattava tulos jättää alkuperäisen TOPOS-pohjaisen sovituksen käyttöön. Katsemalli arvioi katseen ja silmän näkyvän muodon kuvasta. Silmämunan takaosa, absoluuttinen koko ja sarveiskalvon muoto jäävät mallin arvioiksi. Kuvatasovirhe ei mittaa 3D-tarkkuutta riippumattomaan skannaukseen nähden.
