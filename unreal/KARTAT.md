# Iho ja materiaalikokeet

Tarkista aina tiedostoluettelo ja koko manifestista. Vaihda vain yksi kartta kerrallaan omaan lapsi-instanssiin. Palauta alkuperäinen materiaali jokaisen kokeen jälkeen.

- skin.png on sRGB Base Color. Raakaprojektio voi sisältää tyhjiä alueita.
- Head_Normal.png on tangenttiavaruuden DirectX-kartta. Valitse Normalmap, sRGB pois ja Flip Green Channel pois. Vihreä kanava on jo käännetty suhteessa normal.png-karttaan.
- Head_SRMF.png on lineaarinen. Valitse Masks ja sRGB pois. R on specular, G roughness, B metallisuus nolla ja A fuzz. Tarkista alfakanavan säilyminen. Käytä tätä vain samalla kanavajärjestyksellä.
- roughness.png ja scatter.png ovat lineaarisia arvioita. Säilytä varsinaisen ihomateriaalin sironta ja ilmekartat.



Jos paketissa on displacement.png tai Head_Displacement.png, kyseessä on valinnainen 16-bittinen lineaarinen korkeuskartta. Neutraali arvo on 32768. Käytä kopiomateriaalissa vain hienovaraiseen yksityiskohtaan, esimerkiksi ±0,1 mm. Poista sRGB. Kartassa yhdistyvät havainnoitu ihon kontrasti ja arvioitu pintakuvio. Vältä saman yksityiskohdan vahvistamista kahdesti normaalikartan kanssa. Tuontiskripti ei siirrä pisteitä tai muuta MetaHumanin alkuperäistä rigiä.
