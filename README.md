# MetaHuman Studio

MetaHuman Studio tekee kasvokuvista 3D-pään, jonka voi tarkistaa selaimessa ja viedä Blenderiin tai Unreal Engineen. Käyttöliittymä on suomeksi. Kuvien käsittely, työjono ja esikatselu toimivat omalla Linux-koneella.

- **Basic** sovittaa etu- ja sivukuvat yhteen. Voit tarkistaa geometrian ja tekstuurin erikseen ja verrata tulosta lähdekuviin.
- **Advanced** antaa valita muotomallin, rajaukset, laadun ja tekstuurin. Voit sovittaa aiemman työn uudelleen kopiona.
- **Vienti** tukee muun muassa OBJ- ja GLB-tiedostoja. Unreal-pakettiin sisältyy [Editor-ohje](unreal/OHJE.md). Epicin pilveä käyttävät vaiheet suoritetaan erikseen Editorissa.

Tämä on paikalliseen tutkimus- ja kehityskäyttöön tarkoitettu sovellus. Näkymättömien kasvonpiirteiden muoto ja ihon yksityiskohdat ovat arvioita. Käytä kuvia, joihin sinulla on tarvittavat oikeudet.

## Ennen asennusta

Käynnistin on tehty Debian 13 -ympäristöön. Se edellyttää toimivaa systemd-käyttäjäistuntoa, Bubblewrapia käyttäjänimiavaruuksilla sekä NVIDIA-ajuria ja CUDA 12.8 -yhteensopivaa näytönohjainta. Selain tarvitsee WebGL 2:n.

Tarvitset myös Python 3.13:n polussa `/usr/bin/python3`, uv:n, Node.js 22:n, npm:n, Gitin, curlin, g++:n, CMaken, iproute2:n ja util-linuxin. Ensiasennus hakee lukitut lähteet, riippuvuudet, Blenderin, Emscriptenin ja mallit. Varaa levytilaa myös virtuaaliympäristöille ja generoiduille tekstuureille.

**Tarkista mallilevy ennen käynnistystä.** [env.sh](env.sh) edellyttää ADATA-levyä liitospisteessä `/mnt/data`. Jos liitos tai kohdepolku on väärä, lataus keskeytyy. Hakemiston luominen järjestelmälevylle ei riitä. Muussa ympäristössä mallipolut, liitostarkistus ja [eristys](tools/sandbox.sh) täytyy sovittaa käytettävään tallennukseen.

| Sisältö | Polku hakemistossa `/mnt/data/ai-models` |
| --- | --- |
| Geometria, tekstuurit ja kasvomallit | `images/metahuman-studio/` |
| Puhe ja tunnetilat | `audio/metahuman-studio/` |
| Latausvälimuisti ja GPU-lukko | `shared/cache/metahuman-studio/` |

## Käynnistys

Aja komennot tavallisella käyttäjätunnuksella. Ensimmäinen käynnistys asentaa perusympäristön ja TOPOS-geometrian. Saat ensimmäisen mallin valitsemalla **Advanced**, **Geometria**, etukuvan ja **Luo pää**. Basic-tilan edellytykset on lueteltu seuraavassa osiossa.

```bash
git clone https://github.com/just3r/metahumanstudio.git
cd metahumanstudio
cp .env.example .env
findmnt -M /mnt/data
./studio.sh start
./studio.sh status
```

Avaa käynnistimen tulostama osoite, tavallisesti [http://127.0.0.1:7865](http://127.0.0.1:7865). Jos portti on varattu, käynnistin etsii seuraavan vapaan portin. Komento `./local.sh` käynnistää Studion ja avaa selaimen, jos käytössä on työpöytä.

| Komento | Toiminto |
| --- | --- |
| `./studio.sh stop` | Pysäyttää Studion |
| `./studio.sh restart` | Rakentaa selainpaketin ja käynnistää palvelun uudelleen |
| `./studio.sh diagnose` | Tarkistaa laitteiston, eristyksen ja CUDA-yhteyden |
| `./studio.sh install` | Asentaa perusympäristön sekä tekstuurimallit käynnistämättä palvelua |
| `./studio.sh test` | Ajaa Python-testit asennetussa ympäristössä |

## Basic ja tarkka 3D-pää

Perusasennuksen lisäksi tarvitset tekstuurityöntekijän, kasvopisteiden tunnistuksen ja valitun muotomallin. Anna keskeneräisten töiden valmistua ja pysäytä palvelu ennen ympäristöjen muuttamista.

1. Tarkista mallikirjastosta `images/metahuman-studio/phase3/`. Sovitus tarvitsee tähän hakemistoon tiedostot `face_landmarker.task`, `2dfan4.onnx` ja `bisenet_resnet_34.onnx`. Voit käyttää absoluuttisia symbolisia linkkejä mallikirjastossa samalla levyllä oleviin samannimisiin tiedostoihin. 8K-tarkennus käyttää tiedostoa `shared/comfyui/upscale_models/RealESRGAN_x2.pth`. Nämä tiedostot hankitaan erikseen.
2. Asenna tekstuurit komennolla `./studio.sh texture-models` ja sovitus komennolla `./studio.sh phase3-install`. Jälkimmäinen tarkistaa kasvopistemallit ja valmistelee ICT-aineiston.
3. Basic käyttää oletuksena Face Anythingia. Asenna sen lähteet ja lisämoduulit alla olevilla komennoilla. Hanki [mallipainot](https://huggingface.co/UmutKocasari/FaceAnything) niiden käyttöehtojen mukaisesti tarkistetulle mallilevylle polkuun `images/metahuman-studio/faceanything/checkpoint.pt`. [Työntekijä](tools/heads/face_predict.py) tarkistaa painojen SHA-256-tiivisteen. Advancedissa muotomalliksi voi valita myös TOPOSin.

```bash
source env.sh
guard
git clone --no-checkout https://github.com/kocasariumut/FaceAnything.git .fa-eval
git -C .fa-eval checkout --detach 2fb31d11cfa0d750e53c2acaf2c2fda469704ee7
uv pip install --python .venv/bin/python --target .fa-eval/deps --no-deps -r tools/faceanything.lock
```

Valinnaiset lisätoiminnot voi ottaa käyttöön erikseen.

- `bash tools/experts/install.sh` asentaa täydentävät [kasvohavaintojen](tools/experts/mid/README.md), [silmien](tools/experts/eyes/SOURCES.md) ja [pintasovituksen](tools/experts/fusion/README.md) mallit.
- `./studio.sh audio-install` valmistelee puheanimoinnin. Audio2Emotion vaatii malliin oikeutetun Hugging Face -tilin. Käytä asennusvaiheessa Hugging Facen omaa kirjautumista.
- Sivukuvien luonti tarvitsee erikseen validoidun [HQ-Head-ympäristön](https://github.com/Biggaoga/HQ-Head-Generation/tree/240b066d21908dcf31bee4507c14235ec3621984), paikallisen `hqhead/`-lähdepuun, `.hq-venv/`-ympäristön ja painot. [Sovitusmuutokset](tools/hqhead.patch), [riippuvuudet](tools/hqhead.lock) ja [painojen tarkistus](tools/hqweights.sh) ovat mukana. Voit myös lisätä omat sivukuvat.

Käynnistä Studio asennusten jälkeen komennolla `./studio.sh start`. Valitse Basicissa kolme saman henkilön kuvaa, yksi edestä ja yksi kummaltakin sivulta. Käytä tasaista valaistusta ja neutraalia ilmettä. Tarkista tulos kohdassa **Vertaa kuviin** ennen vientiä.

## Asetukset ja yhteydet

[.env.example](.env.example) sisältää kaksi valitsinta. Kopioi se nimellä `.env` ja käytä arvoja `0` tai `1`. Kuoren ympäristömuuttujat ohittavat tiedoston asetukset. Älä tallenna tiedostoon salasanoja tai tunnisteita.

| Asetus | Oletus | Vaikutus |
| --- | --- | --- |
| `STUDIO_LOCAL_ONLY` | `1` | Studio kuuntelee paikallisesti. Arvo `0` sallii myös koneen 192.168.0.0/24-liitännän. Tiedosto `state/local-only` estää lähiverkkokuuntelun aina. |
| `STUDIO_NO_OPEN` | `0` | Arvo `1` estää selaimen automaattisen avaamisen komennolla `./local.sh`. |

Käynnistä palvelu uudelleen verkkoasetuksen vaihdon jälkeen. Suosi [SSH-tunnelia](local/README.md) etäkäytössä. Lähiverkkotila käyttää salaamatonta HTTP:tä ilman kirjautumista. Sallitun verkon käyttäjät näkevät kuvat ja työt, voivat ladata tiedostoja ja käyttää työjonoa. Älä julkaise porttia internetiin.

## Työhistoria ja tiedostot

Työhistoriasta voit avata työn tai aloittaa uuden. **Poista projekti** pyytää vahvistuksen ja poistaa työn versiot, tekstuurit, vientipaketit ja niihin liitetyt raportit. Poisto edellyttää palvelinkoneella tunnistettua paikallista yhteyttä tai SSH-tunnelia. Odota työn ja tekstuurien valmistumista tai peruuta ne ensin. Alkuperäiset kuvat säilyvät, koska usea työ voi käyttää samaa kuvaa.

SQLite-tietokanta on tiedostossa `state/studio.db`. Kuvat, työt ja tekstuurit ovat hakemistoissa `state/images/`, `state/jobs/` ja `state/textures/`. Pidä myös varmuuskopiot ja raportit yksityisinä. Git ei varmuuskopioi näitä tietoja.

```bash
./studio.sh stop
bash tools/backup.sh
./studio.sh start
```

Varmistus tarkistaa palautuksen erillisessä hakemistossa ja tulostaa varmistuspolun. Tarkista varmistus komennolla `sha256sum -c SHA256SUMS` kyseisessä kansiossa. Palauta arkistot ensin tyhjään hakemistoon ja säilytä nykyinen tila, kunnes olet tarkistanut palautetun version. Säilytä konekohtainen `.env` erikseen.

## Kehitys

Palvelin ja työjono ovat hakemistossa [studio](studio/), selainlähteet hakemistossa [frontend](frontend/) ja käyttöliittymän tyylit hakemistossa [static](static/). Rakenna selainmuutokset komennolla `bash tools/build.sh`. Käytä taustapalvelun käynnistämiseen projektin omaa käynnistintä.

Selaintestit käyttävät Playwrightia. Aja kirjoittavat testit vain erillisellä työkopiolla ja sen omalla testiaineistolla. `./studio.sh trial` tarkistaa, että `state/.trial` sisältää työkopion absoluuttisen polun, ja käyttää porttia 7876. `node tests/history.mjs` edellyttää valmista kolmen kuvan Maksimi-työtä ja **poistaa testiprojektin**. Pysäytä koe komennolla `./studio.sh trial stop`. Osa muista testeistä edellyttää erikseen luotuja töitä, mallitiedostoja tai raportteja.

Sovellus ja Python-testit toimivat ilman yksityisiä mittauksia. Erillinen kuuden näkymän vertailu ja siihen liittyvät kuvatyökalut lukevat paikalliset rajaukset ja pisteet tiedostosta `.fixtures/portrait.json`. Python-osan tietomuodon tarkistaa [fixture.py](tools/phase3/fixture.py). Vanhan testimallin tarkistussummat ja silmien mitat luetaan tiedostosta `.fixtures/rig.json`. Pidä hakemisto paikallisena.

Synteettinen puhenäyte on valmiina. Sen uudelleen tuottamiseen tarvitaan `kokoro-onnx` sekä mallikirjaston `audio/metahuman-studio/kokoro/`-hakemistoon tiedostot `kokoro-v1.0.onnx` ja `voices-v1.0.bin`.

## Lähteet ja käyttöehdot

[TOPOS ja DINOv2](sources.lock), [geometriamallit](models.tsv), [tekstuurit](texture.lock.json) sekä muut kolmannen osapuolen komponentit noudattavat omia ehtojaan. Tarkista käyttöehdot ennen mallien, tulosten tai ohjelmiston levitystä. Esimerkiksi Face Anythingin painot on julkaistu [CC BY-NC 4.0 -ehdoin](https://huggingface.co/UmutKocasari/FaceAnything). Tutustu myös [pintasovituksen lähteisiin ja lisensseihin](tools/experts/fusion/README.md).

Repositoriossa on lähdekoodi, asennusohjeet ja synteettinen [puhe-esimerkki](tools/a2f/demo.py). Mallipainot, käyttäjien kuvat, työt ja paikalliset vientipaketit säilytetään erillään.
