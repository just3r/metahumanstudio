# MetaHuman Studion siirtokoe

Pura ZIP omaan kirjoitettavaan kansioon. Säilytä alkuperäinen ZIP. Varmista sen SHA-256 erikseen ja tarkista paikalliset Python-tiedostot ennen suorittamista. Pidä projektista varmuuskopio. Käytä tyhjää, tallennettua testikenttää sekä tallennettua esiasetusta. Jokainen vienti saa oman tunnisteensa ja uuden raportin.

## 1. Kaksi sovitusta samasta esiasetuksesta

1. Käytä ensisijaisesti UE 5.8:aa. Ota Epic Games Launcherin moottoriasetuksista käyttöön MetaHuman Creator Core Data. Ota projektissa käyttöön MetaHuman Creator, Python Editor Script Plugin, Editor Scripting Utilities, Control Rig, Sequencer Scripting ja puhetta varten MetaHuman Animator. Käynnistä Editor uudelleen. Tarkista Output Log. Ota Core Datan asetuksesta kuva nimellä `evidence/core.png`. Luo evidence-kansio tarvittaessa.
2. Luo yksi riggaamaton MetaHuman Character Epicin esiasetuksesta. Valitse vartalo, tallenna, sulje hahmoeditori ja valitse esiasetus Content Browserissa. Aja Tools → Execute Python Script → `01_import.py`. Raportin machine-osaan tulevat moottorin tarkka versio, näkyvät ominaisuudet ja lisäosat. Tarkista puuttuvat tiedot käsin. Muokkauskoe kertoo käytettävyydestä. Paketin asennus jää tuntemattomaksi, kunnes se on tarkistettu erikseen.
3. Tarkista tuloskoodit ja molempien kopioiden avaus. A on MH_Isolated, B on MH_Editable. Kummallekin annetaan sama senttimetreissä tuotu `fit.fbx` SkeletalMesh-assetti, UV0-kohdistus päällä, erilliset silmät ja hampaat pois. Vain `isolate_head_from_body` vaihtuu todeksi A:ssa. FBX:n yksi juuriluu mahdollistaa tuonnin. UE 5.7 voi puuttuvan eristysasetuksen vuoksi pysähtyä tähän. Säilytä puutteellinen raportti. Erilliskokeessa tuo `head.fbx` staattisena mittakaavassa 1 UV0 säilyttäen, tee uusi kopio ja kokeile Import → From Template → Mesh Fit → Match Vertices by UVs. Pidä tämä tulos erillään A/B:stä.
4. Tallenna, sulje projekti ja avaa kopiot uudelleen. Tallenna näyttö nimellä `reopen_ab` alla kuvatulla tavalla. Säilytä B muokattavana. Vertaa edestä ja molemmilta sivuilta silmiä, hampaita, huulia ja kaulaliitosta.

## 2. Pinnan mittaus

Vie kummastakin uudelleen avatusta kopiosta pelkkä neutraali LOD 0 -pään pinta UV0:n kanssa tiedostoihin `evidence/A.obj` ja `evidence/B.obj`. Käytä senttimetrejä, Y ylös ja Z eteen kuten head.obj:ssa. Säilytä UV:t vähintään kuuden desimaalin tarkkuudella. Poista ylimääräiset osat, säilytä kaula. Kirjaa mahdolliset akselimuunnokset. Älä sovita kokoa tai muokkaa UV:itä. Aja puretussa kansiossa NumPyn sisältävällä Pythonilla `python measure_fit.py`. Voit tehdä sen myös toisella koneella.

Tarkista `measurements.json` ennen jatkoa. Mittari vaatii yksikäsitteiset UV-kulmat, eheät saumat ja oikeat nelikulmiot tai niiden triangulaation. Alueet rajataan lähdepään koordinaateilla. Jäykkä kohdistus käyttää kasvoja ja kiinteää skaalaa. Tarkista lähde → A ja A → B erikseen. Kasvojen projektitavoite on mediaani alle 1 mm ja p95 alle 3 mm. Korville ja kaulalle tulostuvat omat poikkeamat. Puuttuva tai epävarma vastaavuus jää arvoon unknown. Älä päättele vastaavuutta pelkästä pistemäärästä.

## 3. Rigi ja koonti

- Kun samasta geometriasta, esiasetuksesta ja Editor-versiosta on jo varmennettu täysrigi, kopioi aiempi v3-raportti nimelle `rig-source.json` ja sen alkuperäinen manifesti nimelle `rig-manifest.json`. Tarkista alkuperäinen näyttö ja assetti. Aja `02_existing.py`. Testaa syntynyt kopio uudelleen ja kokoa se UE Cine -asetuksilla.
- Muussa tapauksessa keskeytä tähän, kunnes käyttäjä on erikseen hyväksynyt tämän lopullisen kopion lähettämisen Epicille. Vain silloin saa ajaa `02_epic_cloud.py` ja hyväksyä sen kyselyn. Se pyytää Full Rigin sekä lähdetekstuurit ja käynnistää UE Cine -koonnin erilliselle kopiolle. Älä toista keskeneräistä pyyntöä. Tarkista kirjautuminen ja Output Log.
- Varmista Full Rig (Joints and Blend Shapes), luut, blendshapet, ladatut tarkat tekstuurit, koonti ja toimiva BP_ erikseen. Kentät `has_face_dna_blendshapes` ja `has_high_resolution_textures` luetaan Characterista. Epäonnistuneen luvun syy kirjataan. Tarkista lisäksi kasvojen liike kuvasta.

## 4. Liike ja ääni

Valitse saman koonnin BP_, Face_ControlBoard_CtrlRig ja MetaHuman_ControlRig. Näytä plugin-sisältö tarvittaessa. Aja `03_sequencer.py` kerran. Tarkista 900 ruutua nopeudella 30 fps ja puuttuvat ohjaimet raportista. Tarkista niska ja hartiat 0–4,5 s, katse ja täysi silmien sulku 4–7 s, kulmat erikseen 7–12 s, hymyt ja epäsymmetria 12–18 s, leuka, hampaat ja huulet 18–28 s sekä paluu neutraaliin 28–30 s. Pakota LODSyncin Forced LOD 0, tarkista lähikuvassa ja käy LOD-tasot molempiin suuntiin. Palauta automaattinen LOD. Kopioi jakso Epicin vakiohahmolle vaihtamalla sidonnat. Pidä kamera ja valaistus samoina. Tallenna kenttä ja sekvenssi, avaa uudelleen ja muokkaa yhtä avainta.

Tee erillinen oikea äänikoe MetaHuman Animatorissa. Tuo sama WAV Sound Waveksi, luo MetaHuman Performance, valitse Audio, kohdista ääni ruutuun 0, prosessoi ja vie animaatio uuteen jaksoon. Tarkista sulut, pyöreät vokaalit ja synkroni. Käsin avainnettu 30 sekunnin jakso ei vahvista puhetta.

Valinnainen paikallisen liikkeen vertailu käyttää samasta Studio-työstä ladattua `motion.json`-tiedostoa ja sille kuulunutta `audio.wav`-tiedostoa ZIPin purkukansiossa. Valitse oma ja Epicin BP_ sekä Face_ControlBoard_CtrlRig. Aja `07_compare.py`. Lisää WAV jaksoon aikamerkkiin 0. Tarkista molemmat liikkeet, puuttuvat ohjaimet ja takaisin luetut arvot. Kopioi kyseisen ajon comparison-*.json nimelle `comparison.json`. Säilytä äänitiedosto ja liikekäyrät samalla nimellä tarkistukseen asti.

## 5. Palautettava materiaalikoe

Jos mukana on skin.png, tarkista sen mitat manifestista. preview.glb käyttää samaa väriä. Pidä muokkaamaton Epicin iho vertailuna. Tallenna kameran ja valojen asetukset. Valitse Outlinerista vain raportin testihahmo. Aja yksi kokeilu kerrallaan.

1. `05_skin.py` vaihtaa Base Colorin. Tarkista listan kaikki Face Skin -materiaalipaikat ja kytkentä kussakin LOD:ssa. Hyväksy vain yksiselitteiset parametrit. Vaihto tehdään lapsi-instansseihin. Säilytä `skin-restore.json`.
2. Tarkista kaula, ilmeet, huokoset, luomet ja huulet. Tallenna kenttä ja avaa uudelleen. Valitse sama actor ja aja `04_verify.py`. Arkistoi raportti ja näyttö kokeen omassa kansiossa.
3. Aja `06_restore.py`, tallenna ja avaa uudelleen. Tarkista alkuperäisten materiaalien ja LOD:ien palautuminen. Jos palautus estyy, säilytä palautustiedosto ja palauta erillinen testikenttä varmuuskopiosta.
4. Jos Detail-kansiossa ovat vastaavat kartat, toista erikseen `05_normal.py` ja `05_srmf.py` aina Epicin ihosta alkaen. Tarkista kanavat ohjeesta Detail/KARTAT.md. Tarkista, että ilmeiden deltakartat pysyvät käytössä. Epäselvä parametri vaatii käsintarkistuksen omassa kopiossa. Raportin skin koskee aktiivista koetta. Palautetut kokeet ovat kohdassa machine.trials.

## 6. Näyttö ja palautus Studioon

Tallenna puretun paketin evidence-kansioon täsmälleen yksi oma kuva tai video per tarkistus. Käytä tiedostonimenä alla olevaa avainta ja päätettä png, jpg, mp4, mov tai webm. Esimerkiksi `evidence/blink.mp4` näyttää silmien sulun ja avautumisen. Korvaa kokeen näyttö aina uutta koetta varten.

- Asennus ja erilliset testit käyttävät nimiä core, reopen_ab, audio.
- Rigi käyttää nimiä bones, blendshapes, textures, cine, blueprint, movement.
- Animaatio käyttää nimiä neck_shoulders, gaze, blink, brows, smile_asymmetry, jaw_teeth_lips, neutral, stock, lod0, lod_up_down, reopen_edit.
- Aktiivinen materiaalikoe käyttää nimiä color, lod, neck, reopen, deltas, same_light.

Aja `04_verify.py` ja vahvista vain näkemäsi. Puuttuva näyttö jää avoimeksi. Raporttiin kirjataan tiedostonimi, koko ja tiiviste. Säilytä aineisto paikallisesti tarkistusta varten. Studio tarkistaa vientisidoksen ja näyttöviitteet. JSON ei todista kuvien sisältöä tai tekijää. Tuo vain `unreal-report.json` kohdasta Unreal-tilanne → Tuo Unreal-raportti. H-vertailuviennillä on oma näkymänsä. Aloita uusi vienti aina puhtaasta kansiosta.

[Mesh Fit](https://dev.epicgames.com/documentation/metahuman/metahuman-creator-from-template-tool-in-unreal-engine) · [Tuontiasetukset 5.8](https://dev.epicgames.com/documentation/en-us/unreal-engine/python-api/class/ImportFromTemplateParams) · [Tuontiasetukset 5.7](https://dev.epicgames.com/documentation/en-us/unreal-engine/python-api/class/ImportFromTemplateParams?application_version=5.7) · [Editorin Python](https://dev.epicgames.com/documentation/en-us/unreal-engine/python-api/class/MetaHumanCharacterEditorSubsystem) · [Character](https://dev.epicgames.com/documentation/en-us/unreal-engine/python-api/class/MetaHumanCharacter) · [Ääniohjaus](https://dev.epicgames.com/documentation/metahuman/audio-driven-animation)
