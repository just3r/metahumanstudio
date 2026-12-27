# Kasvopinnan yhdistäminen

Työvaihe käyttää Pixel3DMM:n normaali- ja UV-ennustimia, VGGT-1B:n yhteistä
kameran ja syvyyden arviota sekä UVFaceFusionin opetettua pintaverkkoa.
Malli lukee kuvat levystä paikallisesti. Varsinainen ajo ei käytä verkkoa,
ulos lähetettäviä kuvia, kirjautumisia eikä FLAME-parametreja. Erillinen
asennusskripti hakee puuttuvat painot ja UVFaceFusionin kaksi julkista
mallipohjatiedostoa.

## Asennus ja ajo

Käytä projektin olemassa olevaa Python-ympäristöä, jossa on PyTorch,
NumPy, SciPy, Pillow ja trimesh, sekä projektin käännettyä
`studio/raster.so`-kirjastoa. Uusia Python-riippuvuuksia ei tarvita.
Aja seuraavat komennot työtilan juuressa. Vaihda esimerkin syöte- ja
tuloshakemistot omiin hakemistoihisi.

```bash
source env.sh
guard
cd "$ROOT/.candidate/multifit"
bash tools/experts/fusion/install.sh "$ROOT/env.sh"
input_dir="$ROOT/state/jobs/$(cat "$ROOT/reports/local/ear-fit/final-id")"
output_dir="$ROOT/reports/local/multifit/fusion/repeat"
flock "$cache/runtime/gpu.lock" .venv/bin/python -m tools.experts.fusion "$input_dir" "$output_dir"
.venv/bin/python -m tools.experts.fusion.check "$output_dir"
```

Asennus tarkistaa ADATA-liitoksen ja todellisen tallennuspolun.
`models.tsv` sisältää kuuden tiedoston nimet, SHA-256-tiivisteet ja alkuperät.
Hakemisto on `/mnt/data/ai-models/images/metahuman-studio/multifit/fusion`.
Jos olemassa oleva tiedosto ei täsmää tiivisteeseen, asennus keskeytyy
korvaamatta tiedostoa. Uudet lataukset vahvistetaan ennen käyttöönottoa.
Hugging Face -tiivisteet tarkistettiin tekijöiden julkaisemista
LFS-tiedoista. UVFaceFusionin Tsinghua-latauksesta tallennettiin ensimmäisen
onnistuneen haun tiiviste. Sille ei ollut erillistä tekijän tarkistussummaa.
Työnkulku käyttää vain paikallisia, tarkastettuja tiedostoja ja
`torch.load(weights_only=True, mmap=True)`-lukua. Lightningin käyttämättömät
OmegaConf-asetustiedot ohjataan tyhjään paikalliseen tietoluokkaan.

Valinnainen `--cpu` pakottaa CPU-ajon. Tavallisessa ajossa CUDA-muistin
loppuminen siirtää kyseisen vaiheen CPU:lle täydellä resoluutiolla ja
kaikilla kuvilla. Jos välituloksetkaan eivät mahdu GPU:lle, koko ajo
uusitaan CPU:lla. Mallit ajetaan peräkkäin. VGGT:ssä vain
automaattisen sekatarkkuuden laskemat lineaariset ja konvoluutiokerrokset
tallennetaan GPU:lle BF16-muodossa. Muut painot säilyvät FP32-muodossa.
DPT-syvyyspään tarvitsemat neljä piirrekarttaa ja viimeisen kerroksen
kamerapiirteet säilytetään. Käyttämättömät mallin osat jäävät levylle.

## Syöte ja tulokset

Syötehakemistoon kuuluvat peräkkäiset saman henkilön kasvokuvat
`image0.png`, `image1.png` jne. sekä vastaavat `mask0.png`, `mask1.png` jne.
Kuvien tulee olla studion valmiiksi rajaamia neliöitä. Käytä samoja
kuvarajauksia ja kuvien järjestystä kuin TOPOS-sovituksessa. Syötteen
parsimaskin luokat 1, 2, 3, 10, 12 ja 13 kuvaavat ihoa, kulmakarvoja,
nenää ja huulia. Sama koko kasvokuva annetaan kummankin Pixel3DMM-verkon
käsittelyyn normaalina ja peilattuna. Yksi kuva toimii myös, mutta silloin
sivun ja syvyyden tulkinta perustuu verkkojen oppimiin muotoihin.
Todellisia eri kulmista otettuja kuvia kannattaa käyttää.

`fusion.npz` on numeerinen NumPy-arkisto. Taulukot ovat float32-muodossa
ellei muuta mainita. N on kuvien lukumäärä ja G on (N, 384, 384).
Pikselin keskipiste on kokonaislukukoordinaatissa. Kuvassa x kasvaa
oikealle ja y alas.

| Kenttä | Muoto | Sisältö |
|---|---|---|
| `xyz` | G × 3 | VGGT:n yhteinen maailma, suhteellinen mittakaava |
| `conf` | G | VGGT:n syvyysluottamus, kalibroimaton arvo |
| `intrins` | N × 3 × 3 | Pikselikoordinaattien kameramatriisit 384 px:n kuvalle |
| `extrins` | N × 3 × 4 | Maailmasta kameraan, OpenCV, z kasvaa poispäin |
| `uv` | G × 2 | Pixel3DMM:n [0,1] UV-arvio UVFaceFusionin kasvokartalle |
| `normals` | G × 3 | Kanoniset yksikkönormaalit, x oikealle, y ylös, z eteen |
| `pvalid` | G | Bool, kasvojen valitut semanttiset alueet |
| `fused_xyz` | G × 3 | Yhdistetyn pinnan 3D-kohta kuvan pikselissä UV:n avulla |
| `fused_valid` | G | Bool, käyttökelpoinen UV-osuma ja kasvomaski |
| `vertices` | 6986 × 3 | Yhdistetyn kasvopinnan kanoniset pisteet |
| `faces` | 13632 × 3 | Kolmiot, int32, nollasta alkavat indeksit |
| `vertex_uv` | 6986 × 2 | Pisteiden UV:t, v kasvaa alaspäin |
| `atlas_xyz` | 512 × 512 × 3 | Yhdistetty kanoninen pintakartta |
| `atlas_valid` | 512 × 512 | Bool, mallipohjan atlasalue |
| `atlas_views` | 512 × 512 | uint8, atlaspistettä suoraan tukevien kuvien määrä |

VGGT:n maailmakoordinaatit eroavat yhdistetyn pinnan kanonisista
koordinaateista. Käytä VGGT:n kameramatriiseja vain `xyz`-kenttään.
Kanonista muotoa verrataan TOPOS-verkkoon kuvapinnan ja kamerasovituksen
kautta. Käytä vain `fused_valid`-maskilla valittuja pisteitä.
UVFaceFusionin UV:t ja pisteindeksit kuuluvat sen omaan mallipohjaan.
`fusion.ply` on erillinen kasvopinta. Se ei sisällä kallon takaosaa,
korvia, kaulaa, hiuksia, silmämunia eikä MetaHumanin kasvorigiä.
Yhdistämisen jälkeinen MetaHuman-vienti perustuu studion TOPOS-verkkoon.

`fusion.json` kirjaa vaihekohtaiset ajat, toteutuneen laskentalaitteen,
PyTorchin varaaman ja käyttämän CUDA-muistin huiput, prosessin RSS-huipun,
pisteiden lukumäärät ja suoran havaintotuen atlasosuutena. Sekunnit
alkavat Python-moduulien latauduttua. GPU-lukon odotus jää ajan ulkopuolelle.
Tarkistuskomento vertaa PLY:tä pisteisiin, projisoi VGGT-pinnan takaisin
kuviin ja mittaa Pixel3DMM-normaalien eron lähimmän UV-vastinpisteen
pintanormaaleihin. Ne mittaavat tulosten keskinäistä johdonmukaisuutta.
Absoluuttinen 3D-tarkkuus vaatisi riippumattoman mitatun vertailupinnan.

## Lähteet ja käyttöehdot

- Xin Ming, Yuxuan Han, Junhai Yong ja Feng Xu,
  [UVFaceFusion](https://github.com/grignarder/UVFaceFusion/tree/f2b55d6f85393fe9a562fba89418c93b4dce9f5b).
  Verkko `fusion_net.py` on alkuperäinen `models.py`. Sovitettu
  ennustepolku `atlas.py` käyttää studion rasterointia, NumPy-pohjaista
  UV-projektiota ja painotettua paikallista interpolointia.
  [GPL v3](LICENSE). Julkaisusta on käytössä perusresoluution malli.
- Simon Giebenhain, Tobias Kirschstein, Martin Rünz, Lourdes Agapito ja
  Matthias Nießner, [Pixel3DMM](https://github.com/SimonGiebenhain/pixel3dmm/tree/fcd1fa973c7715b02a8948dfc679dff53cf85924).
  `pixel.py` toteuttaa julkaistun DINO-B/16-ennusteen paikallisilla
  PyTorch-operaatioilla ja peilauskeskiarvolla.
  [Tekijän painot](https://huggingface.co/SimonGiebenhain/Pixel3dmm/tree/98608f33a2d8af6eed387ac354db6af2030a8f44)
  ja alkuperäinen työ [CC BY-NC 4.0](PIXEL3DMM-LICENSE).
- Meta Platforms, Inc. ja tekijät,
  [VGGT](https://github.com/facebookresearch/vggt/tree/a288dd0f14786c93483e45524328726ab7b1b4ce).
  `vggt/` sisältää UVFaceFusionin mukana toimitetun VGGT:n tarvittavat
  osat. Muutettu 16.12.2026 paikallisia tuonteja, alustusta ja säilytettäviä
  piirteitä varten. [VGGT License](vggt/LICENSE.txt) ja kerroskohtaiset
  [Apache 2.0](vggt/layers/LICENSE) -merkinnät. Käytetyn
  [VGGT-1B-painojulkaisun](https://huggingface.co/facebook/VGGT-1B/tree/860abec7937da0a4c03c41d3c269c366e82abdf9)
  mallikortin lisenssi on CC BY-NC 4.0.

Käyttö tässä projektissa on paikallista ja ei-kaupallista.
Mallipainot säilytetään erillään lähdekoodista.
