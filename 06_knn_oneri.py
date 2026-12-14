"""
06_knn_oneri.py
---------------
AMAC: KNN (k-en yakin komsu) ile oneri sistemi.
      Bir sarki verilir -> fuzyon embedding'i en yakin 10 sarki onerilir.

Nasil calisir?
  1. KNN modeli tum sarkilarin fuzyon embedding'lerini hafizasina alir.
  2. Sorgu sarkisinin vektorune COSINE benzerligi en yuksek sarkilari bulur.
  3. Iki kural uygulanir:
       - Ayni sanatcinin sarkilari onerilmez (oneriler cesitli olsun diye).
       - KUME ONCELIGI: once sorguyla AYNI KUMEDEKI sarkilar, sonra digerleri.
         (05_kumeleme.py'nin buldugu kumeler burada kullaniliyor.)

Kullanim:
  python 06_knn_oneri.py                  -> 3 ornek sarki icin oneri gosterir
  python 06_knn_oneri.py "Reverie"        -> adinda "Reverie" gecen sarki icin oneri

Girdi : fuzyon_embedding.npy, fuzyon_ids.txt, kume_etiketleri.npy, sarkilar.pkl
Cikti : oneriler.csv (her sarki icin ilk 10 oneri)
"""
import sys
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
import ayarlar

ONERI_SAYISI = 10
ADAY_HAVUZU = 100     # KNN once en yakin 100 sarkiyi getirir, kurallar bunlardan secer
SANATCI_LIMITI = 1    # cesitlilik: onerilerde her sanatcidan en fazla kac sarki olsun


class OneriSistemi:
    """Fuzyon embedding'leri uzerinde calisan KNN oneri sistemi."""

    def __init__(self, F, d, kumeler):
        self.F = F                    # (sarki sayisi x 1024) fuzyon embedding'leri
        self.d = d                    # sarki bilgileri (ad, sanatci, etiketler)
        self.kumeler = kumeler        # her sarkinin kume numarasi
        # KNN modeli: "brute" = sorguyu her sarkiyla tek tek karsilastir (1.140 sarki icin hizli)
        self.knn = NearestNeighbors(metric="cosine", algorithm="brute").fit(F)

    def oner(self, i, n=ONERI_SAYISI, kume_oncelik=True):
        """i numarali sarki icin n oneri dondurur: [(sarki_no, benzerlik), ...]"""
        # 1) KNN: en yakin ADAY_HAVUZU sarkiyi bul. sklearn "uzaklik" verir: uzaklik = 1 - benzerlik
        uzaklik, komsular = self.knn.kneighbors(self.F[i:i + 1],
                                                n_neighbors=min(ADAY_HAVUZU, len(self.F)))
        adaylar = [(j, 1 - u) for j, u in zip(komsular[0], uzaklik[0])]

        # 2) Kural: sarkinin kendisini ve ayni sanatcinin sarkilarini cikar
        sanatci = self.d.iloc[i]["artist_id"]
        adaylar = [(j, b) for j, b in adaylar
                   if j != i and self.d.iloc[j]["artist_id"] != sanatci]

        # 3) Kural: kume onceligi -> once ayni kumedekiler (kendi icinde benzerlik sirasiyla)
        if kume_oncelik:
            ayni = [(j, b) for j, b in adaylar if self.kumeler[j] == self.kumeler[i]]
            farkli = [(j, b) for j, b in adaylar if self.kumeler[j] != self.kumeler[i]]
            adaylar = ayni + farkli
        # 4) Kural: cesitlilik -> her sanatcidan en fazla SANATCI_LIMITI sarki
        secilen, sayac = [], {}
        for j, b in adaylar:
            sanatci_j = self.d.iloc[j]["artist_id"]
            if sayac.get(sanatci_j, 0) < SANATCI_LIMITI:
                secilen.append((j, b))
                sayac[sanatci_j] = sayac.get(sanatci_j, 0) + 1
            if len(secilen) == n:      # yeterli oneri toplandiysa dur
                break
        return secilen

    def bul(self, metin):
        """Adinda (veya sanatci adinda) metin gecen ilk sarkinin numarasi."""
        eslesme = self.d["sarki_adi"].fillna("").str.contains(metin, case=False, regex=False) | \
                  self.d["sanatci"].fillna("").str.contains(metin, case=False, regex=False)
        return int(np.argmax(eslesme.values)) if eslesme.any() else None

    def goster(self, i):
        """Sorguyu ve onerileri okunakli bicimde yazdirir."""
        s = self.d.iloc[i]
        print(f"\nSORGU: {s['sarki_adi']} - {s['sanatci']}")
        print(f"       kume {self.kumeler[i]} | tur={s['tur']} | enstruman={s['enstruman']}")
        for sira, (j, b) in enumerate(self.oner(i), start=1):
            o = self.d.iloc[j]
            isaret = "*" if self.kumeler[j] == self.kumeler[i] else " "
            print(f"  {sira:2d}. {b:.3f} {isaret} {str(o['sarki_adi'])[:30]:30s} "
                  f"{str(o['sanatci'])[:18]:18s} tur={o['tur']}")
        print("  (* = sorguyla ayni kumede)")


if __name__ == "__main__":
    K = ayarlar.CIKTI_KLASORU
    F = np.load(K / "fuzyon_embedding.npy")
    idler = (K / "fuzyon_ids.txt").read_text(encoding="utf-8").split("\n")
    d = pd.read_pickle(K / "sarkilar.pkl").loc[idler]
    kumeler = np.load(K / "kume_etiketleri.npy")
    sistem = OneriSistemi(F, d, kumeler)
    print(f"Oneri sistemi hazir: {len(F):,} sarki, {kumeler.max() + 1} kume")

    if len(sys.argv) > 1:
        # Komut satirindan sarki adi verildiyse onu ara
        i = sistem.bul(sys.argv[1])
        if i is None:
            print(f"'{sys.argv[1]}' bulunamadi.")
        else:
            sistem.goster(i)
    else:
        # Ornek: farkli turlerden 3 sarki
        for tur in ["classical", "rock", "hiphop"]:
            i = int(np.argmax(d["tur"].apply(lambda t: tur in t).values))
            sistem.goster(i)

        # Tum sarkilar icin onerileri tabloya kaydet (degerlendirme ve arayuz icin)
        satirlar = []
        for i in range(len(F)):
            for sira, (j, b) in enumerate(sistem.oner(i), start=1):
                satirlar.append({"sorgu": idler[i], "sira": sira, "oneri": idler[j],
                                 "benzerlik": round(float(b), 4)})
        pd.DataFrame(satirlar).to_csv(K / "oneriler.csv", index=False)
        print(f"\nTum sarkilarin onerileri kaydedildi: {K / 'oneriler.csv'}")