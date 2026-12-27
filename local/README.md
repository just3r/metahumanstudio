# MetaHuman Studio SSH-tunnelilla

Käynnistä Studio palvelinkoneella projektikansiosta komennolla `./studio.sh start`.
Jos komento näyttää portin 7865, avaa omalla tietokoneellasi pääte ja aja
seuraava komento. Korvaa käyttäjätunnus ja palvelimen nimi omillasi.

```sh
ssh -N -o ForwardAgent=no -o ExitOnForwardFailure=yes -L 127.0.0.1:7865:127.0.0.1:7865 kayttaja@palvelin
```

Jos Studio valitsi toisen portin, vaihda komentoon viimeinen 7865.
Avaa [Studio selaimessa](http://127.0.0.1:7865/) ja jätä pääte auki.
Ctrl+C sulkee tunnelin. Palvelin jää käyntiin, kunnes pysäytät sen
palvelinkoneella komennolla `./studio.sh stop`.
