"""
04_fuzyon.py
------------
AMAC: 1. modalite (etiket embedding'i) ile 2. modaliteyi (ses embedding'i)
      tek bir embedding'de birlestirmek (FUZYON).

Iki adim var:
  A) MERKEZLEME: Her modalitenin ortalama vektoru cikarilir.
     Neden? Butun etiket cumleleri "A ... song. A ... track." kalibinda oldugu icin
     metin embedding'leri birbirine cok benziyor (benzerlik hep ~0.95). Ses
     embedding'lerinde ise benzerlik 0.3-0.6 arasinda yayiliyor. Boyle birlestirirsek
     siralamayi neredeyse sadece ses belirler. Ortak kismi (ortalamayi) cikarinca
     geriye sarkilari birbirinden AYIRAN bilgi kalir ve iki modalite ayni olcege gelir.

  B) AGIRLIKLI BIRLESTIRME: iki vektor yan yana konur:
         F = [ sqrt(alpha) * etiket ,  sqrt(1 - alpha) * ses ]      (512 + 512 = 1024 sayi)
     Karekok sayesinde iki birlesik vektorun benzerligi TAM OLARAK su olur:
         benzerlik(F_i, F_j) = alpha * etiket_benzerligi + (1 - alpha) * ses_benzerligi

Fuzyon sadece IKI modalitesi de olan sarkilarda yapilir (sesi olan ~1.140 sarki).

Girdi : sarkilar.pkl, modalite1_embedding.npy, modalite2_embedding.npy, modalite2_ids.txt
Cikti : fuzyon_embedding.npy (1.140 x 1024), fuzyon_ids.txt, merkezler.npz
"""
import numpy as np
import pandas as pd
import ayarlar

ALPHA = 0.75   # 1.0 = sadece etiket, 0.0 = sadece ses, 0.5 = esit agirlik; 0.75 = %75 etiket + %25 ses (en iyi sonuc)

def merkezle(E, ortalama):
    """Ortalama vektoru cikarir ve her vektorun uzunlugunu tekrar 1 yapar."""
    Z = E - ortalama
    return (Z / np.linalg.norm(Z, axis=1, keepdims=True)).astype(np.float32)


def benzerlik_ozeti(E):
    """Tum sarki ciftleri arasindaki benzerliklerin ortalamasi ve yayilimi (std)."""
    S = E @ E.T
    ust = S[np.triu_indices(len(E), k=1)]     # her cifti bir kere say (kosegeni alma)
    return ust.mean(), ust.std()


def fuzyon(etiket, ses, alpha):
    """Iki embedding'i agirlikli olarak yan yana koyar."""
    return np.hstack([np.sqrt(alpha) * etiket, np.sqrt(1 - alpha) * ses]).astype(np.float32)

if __name__ == "__main__":
    K = ayarlar.CIKTI_KLASORU
    df = pd.read_pickle(K / "sarkilar.pkl")
    M1_tum = np.load(K / "modalite1_embedding.npy")                 # 55.609 x 512
    M2 = np.load(K / "modalite2_embedding.npy")                     # 1.140 x 512
    idler = (K / "modalite2_ids.txt").read_text(encoding="utf-8").split("\n")

    # 1) Iki modaliteyi ayni siraya getir: M1'den sadece sesi olan sarkilarin satirlari
    satirlar = df.index.get_indexer(idler)
    M1 = M1_tum[satirlar]
    print(f"Iki modalitesi de olan sarki: {len(idler):,}")

    # 2) Merkezleme. Etiketin ortalamasini 55 bin sarkinin hepsinden hesapliyoruz
    #    (daha guvenilir); sesin ortalamasini elimizdeki 1.140 sarkidan.
    ort1, ort2 = M1_tum.mean(axis=0), M2.mean(axis=0)
    M1c, M2c = merkezle(M1, ort1), merkezle(M2, ort2)

    print("\nBenzerlik dagilimi (tum sarki ciftleri):   ortalama   yayilim(std)")
    for ad, E in [("Etiket - merkezleme ONCESI", M1), ("Etiket - merkezleme SONRASI", M1c),
                  ("Ses    - merkezleme ONCESI", M2), ("Ses    - merkezleme SONRASI", M2c)]:
        ort, std = benzerlik_ozeti(E)
        print(f"   {ad:28s}  {ort:8.3f}   {std:8.3f}")

    # 3) Fuzyon
    F = fuzyon(M1c, M2c, ALPHA)
    print(f"\nFuzyon embedding'i: {F.shape}   (alpha = {ALPHA})")

    # 4) Formul dogru mu? Rastgele bir sarki cifti icin elle kontrol
    i, j = 0, 1
    sol = F[i] @ F[j]
    sag = ALPHA * (M1c[i] @ M1c[j]) + (1 - ALPHA) * (M2c[i] @ M2c[j])
    print(f"Formul kontrolu: benzerlik(F) = {sol:.4f} | alpha*etiket + (1-alpha)*ses = {sag:.4f}")

        # 5) Kaydet. merkezler.npz: katalogda olmayan yeni bir sarki geldiginde
    #    AYNI ortalamalari cikarabilmek icin saklaniyor.
    np.save(K / "fuzyon_embedding.npy", F)
    (K / "fuzyon_ids.txt").write_text("\n".join(idler), encoding="utf-8")
    np.savez(K / "merkezler.npz", etiket=ort1, ses=ort2, alpha=ALPHA)

    # 6) KONTROL: ayni sarkiya uc yontemle en yakin 5 sarki
    d = df.loc[idler]
    sorgu = int(np.argmax(d["tur"].apply(lambda t: "classical" in t).values))
    print(f"\nKONTROL - sorgu: {d.iloc[sorgu]['sarki_adi']}  tur={d.iloc[sorgu]['tur']}")
    for ad, E in [("Sadece ETIKET", M1c), ("Sadece SES", M2c), ("FUZYON", F)]:
        b = E @ E[sorgu]
        print(f"\n   {ad}:")
        for k in np.argsort(-b)[1:6]:
            print(f"      {b[k]:.3f}  {str(d.iloc[k]['sarki_adi'])[:32]:32s}  tur={d.iloc[k]['tur']}")
    print("\nTamamlandi: fuzyon_embedding.npy kaydedildi")

    