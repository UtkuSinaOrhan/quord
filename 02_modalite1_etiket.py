"""
02_modalite1_etiket.py
----------------------
AMAC: 1. modalite icin her sarkiya bir EMBEDDING (512 sayilik vektor) cikarmak.

Fikir (CLAP / CLIP mantigi):
  - CLAP modelinin iki parcasi var: ses encoder'i ve METIN encoder'i.
  - Sarkinin etiketlerini (tur, enstruman, ruh hali, sure) Ingilizce bir cumleye ceviriyoruz.
      ornek: "An energetic punk rock song featuring electric guitar. A short track."
  - Bu cumleyi CLAP'in metin encoder'ina veriyoruz -> 512 sayilik embedding.
  - Ses embedding'i de (2. modalite) ayni CLAP modelinden gelecegi icin
    ikisi AYNI UZAYDA olacak ve birlestirilebilecek (fuzyon).

Girdi : v2_cikti/sarkilar.pkl              (01_veri_yukle.py uretti)
Cikti : v2_cikti/modalite1_embedding.npy   (sarki sayisi x 512)
        v2_cikti/modalite1_cumleler.csv    (her sarkinin cumlesi, kontrol icin)
"""
import numpy as np
import pandas as pd
import torch
from transformers import ClapModel, ClapProcessor
import ayarlar

# Jamendo bazi etiketleri bosluksuz yaziyor ("electricguitar"). Metin modeli
# bosluklu halini daha iyi anlar. Bilinen birlesik kelimeleri burada aciyoruz.
DUZELTMELER = {
    "electricguitar": "electric guitar", "acousticguitar": "acoustic guitar",
    "classicalguitar": "classical guitar", "acousticbassguitar": "acoustic bass guitar",
    "electricpiano": "electric piano", "drummachine": "drum machine",
    "doublebass": "double bass", "punkrock": "punk rock", "poprock": "pop rock",
    "hiphop": "hip hop", "triphop": "trip hop", "newage": "new age",
    "easylistening": "easy listening", "drumnbass": "drum and bass",
    "popfolk": "pop folk", "rocknroll": "rock and roll", "classicrock": "classic rock",
    "instrumentalpop": "instrumental pop", "instrumentalrock": "instrumental rock",
    "worldfusion": "world fusion", "darkambient": "dark ambient",
    "deephouse": "deep house", "synthpop": "synth pop", "postrock": "post rock",
    "rnb": "R&B",
}


def duzelt(etiket):
    """Sozlukte varsa bosluklu halini, yoksa etiketin kendisini dondurur."""
    return DUZELTMELER.get(etiket, etiket)

def liste_yaz(kelimeler, baglac="and"):
    """['a','b','c'] -> 'a, b and c'   (Ingilizce liste yazimi)"""
    kelimeler = [duzelt(k) for k in kelimeler]
    if len(kelimeler) <= 1:
        return "".join(kelimeler)
    return ", ".join(kelimeler[:-1]) + f" {baglac} " + kelimeler[-1]


def sure_ifadesi(sure_sn):
    """Sure bir sayi; metin modeli sayilari iyi anlamaz. Uc gruba ayiriyoruz."""
    if sure_sn < 180:
        return "A short track."
    if sure_sn <= 300:
        return "A medium-length track."
    return "A long track."


def etiketten_cumle(sarki):
    """Bir sarkinin etiketlerinden tek bir Ingilizce cumle kurar.

    Sablon:  "A [ruh hali] [tur] song featuring [enstrumanlar]. [sure]."
    Eksik olan kategori cumleden atlanir (sarkilarin cogunda ruh hali/enstruman yok).

    ornek: tur=[punkrock], enstruman=[electricguitar], ruh_hali=[energetic], 150 sn
        -> "An energetic punk rock song featuring electric guitar. A short track."
    """
    ruh = liste_yaz(sarki["ruh_hali"])
    tur = liste_yaz(sarki["tur"]) or "music"     # turu de yoksa sadece "music"
    on_ek = f"{ruh} {tur}" if ruh else tur

    cumle = f"A {on_ek} song"
    if len(sarki["enstruman"]) > 0:
        cumle += " featuring " + liste_yaz(sarki["enstruman"])
    cumle += ". " + sure_ifadesi(sarki["sure_sn"])

    # Ingilizce a/an kurali: sesli harfle basliyorsa "An"
    if on_ek[0].lower() in "aeiou":
        cumle = "An" + cumle[1:]
    return cumle

def metin_embedding(cumleler, model, isleyici, cihaz, parti=256):
    """Cumle listesini 512 boyutlu, uzunlugu 1 olan vektorlere cevirir.

    parti: GPU'ya ayni anda kac cumle verilecegi (bellek yetmezse kucultun).
    """
    sonuclar = []
    for i in range(0, len(cumleler), parti):
        grup = cumleler[i:i + parti]
        # 1) Isleyici (processor): cumleleri modelin anladigi sayilara (token) cevirir
        girdi = isleyici(text=grup, return_tensors="pt", padding=True).to(cihaz)
        # 2) Text encoder'i calistir. no_grad = egitim yok, sadece kullaniyoruz
        with torch.no_grad():
            cikti = model.get_text_features(**girdi)
        # transformers'in yeni surumleri tensor yerine bir nesne dondurebiliyor
        if not torch.is_tensor(cikti):
            cikti = cikti.pooler_output
        # 3) Her vektorun uzunlugunu 1 yap -> carpimlari dogrudan cosine benzerligi olur
        cikti = torch.nn.functional.normalize(cikti.float(), dim=-1)
        sonuclar.append(cikti.cpu().numpy())
        print(f"   {min(i + parti, len(cumleler)):,}/{len(cumleler):,}", end="\r")
    print()
    return np.vstack(sonuclar).astype(np.float32)

if __name__ == "__main__":
    df = pd.read_pickle(ayarlar.CIKTI_KLASORU / "sarkilar.pkl")
    print(f"{len(df):,} sarki yuklendi")

    # 1) Her sarki icin cumle kur
    df["cumle"] = df.apply(etiketten_cumle, axis=1)
    print("\nOrnek cumleler:")
    for _, s in df.sample(5, random_state=1).iterrows():
        print("  -", s["cumle"])

    # 2) Ayni etiketlere sahip sarkilar ayni cumleyi uretir. Her FARKLI cumleyi
    #    sadece bir kere modele verip zaman kazaniyoruz.
    farkli = df["cumle"].unique().tolist()
    print(f"\n{len(df):,} sarkida {len(farkli):,} farkli cumle var -> sadece bunlar islenecek")

    # 3) CLAP modelini yukle (ekran karti varsa onu kullan)
    cihaz = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"CLAP yukleniyor ({ayarlar.CLAP_MODELI}), cihaz: {cihaz}")
    model = ClapModel.from_pretrained(ayarlar.CLAP_MODELI).to(cihaz).eval()
    isleyici = ClapProcessor.from_pretrained(ayarlar.CLAP_MODELI)

    # 4) Farkli cumlelerin embedding'leri
    E_farkli = metin_embedding(farkli, model, isleyici, cihaz)

    # 5) Her sarkiya kendi cumlesinin embedding'ini ata (tablo sirasi korunur)
    cumle_no = {c: i for i, c in enumerate(farkli)}
    E = E_farkli[[cumle_no[c] for c in df["cumle"]]]
    print(f"Embedding boyutu: {E.shape}")   # (sarki sayisi, 512)

    # 6) Kaydet. Satir sirasi sarkilar.pkl'deki sira ile aynidir.
    np.save(ayarlar.CIKTI_KLASORU / "modalite1_embedding.npy", E)
    df[["cumle"]].to_csv(ayarlar.CIKTI_KLASORU / "modalite1_cumleler.csv", encoding="utf-8")

    # 7) Kontrol: bir caz sarkisina en yakin 5 sarki (cosine benzerligi)
    #    Vektorlerin uzunlugu 1 oldugu icin cosine benzerligi = carpim (E @ q)
    sorgu = df.index.get_loc(df[df["tur"].apply(lambda t: "jazz" in t)].index[0])
    benzerlik = E @ E[sorgu]
    en_yakin = np.argsort(-benzerlik)[1:6]
    print(f"\nKONTROL - sorgu: {df.iloc[sorgu]['cumle']}")
    for j in en_yakin:
        print(f"   {benzerlik[j]:.3f}  {df.iloc[j]['cumle']}")
    print("\nTamamlandi: modalite1_embedding.npy kaydedildi")

    