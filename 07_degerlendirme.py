"""
07_degerlendirme.py
-------------------
AMAC: Oneri sistemini SAYILARLA olcmek ve farkli yontemleri karsilastirmak.

Karsilastirilan 5 yontem (hepsi ayni kurallarla: ayni sanatci yok, cesitlilik var):
  1. Rastgele oneri          -> alt sinir: "hicbir sey ogrenmeyen sistem"
  2. Sadece ETIKET (mod. 1)
  3. Sadece SES    (mod. 2)
  4. FUZYON
  5. FUZYON + KUME onceligi  -> bizim asil sistemimiz

Olcutler (1.140 sarkinin her biri sorgu yapilir, 10'ar oneri alinir):
  - tur_isabeti      : onerilerin kacinda sorguyla EN AZ BIR ortak tur var
  - tur_ortusmesi    : sorgu ve oneri turlerinin ortalama Jaccard benzerligi
                       (Jaccard = ortak etiket sayisi / toplam farkli etiket sayisi)
  - enstruman_ortusmesi : ayni olcu, enstrumanlar icin
  - sanatci_cesitliligi : 10 oneride kac farkli sanatci var (1.0 = hepsi farkli)
  - katalog_kapsami  : katalogdaki sarkilarin yuzde kaci EN AZ BIR KERE onerildi
                       (dusukse sistem hep ayni populer sarkilari oneriyor demektir)

DIKKAT: Tur/enstruman olcutleri ETIKETLERE dayaniyor. 1. modalite etiketlerden
uretildigi icin bu olcutlerde dogal olarak avantajli. SES modalitesinin rastgeleden
ne kadar iyi oldugu ise tarafsiz bir kanittir (model etiketleri hic gormedi).
"""
import importlib
import numpy as np
import pandas as pd
import ayarlar

# 06'daki oneri sinifini AYNEN kullaniyoruz (ayni kurallar).
# Dosya adi rakamla basladigi icin normal "import" yerine importlib kullaniliyor.
OneriSistemi = importlib.import_module("06_knn_oneri").OneriSistemi
fuzyon_mod = importlib.import_module("04_fuzyon")


def jaccard(a, b):
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if (a or b) else np.nan


def olc(oneriler, d):
    """oneriler: her sorgu icin [onerilen sarki numaralari]. Olcutleri hesaplar."""
    isabet, tur_j, ens_j, cesit, onerilen = [], [], [], [], set()
    for i, liste in enumerate(oneriler):
        q = d.iloc[i]
        o = d.iloc[liste]
        if q["tur"]:
            isabet.append(np.mean([bool(set(q["tur"]) & set(t)) for t in o["tur"]]))
            tur_j.append(np.mean([jaccard(q["tur"], t) for t in o["tur"]]))
        if q["enstruman"]:
            ens_j.append(np.mean([jaccard(q["enstruman"], t) for t in o["enstruman"]]))
        cesit.append(o["artist_id"].nunique() / max(len(liste), 1))
        onerilen.update(liste)
    return {"tur_isabeti": np.mean(isabet), "tur_ortusmesi": np.mean(tur_j),
            "enstruman_ortusmesi": np.mean(ens_j), "sanatci_cesitliligi": np.mean(cesit),
            "katalog_kapsami": len(onerilen) / len(d)}


def rastgele_oneriler(d, n=10, tohum=0):
    """Her sorgu icin farkli sanatcilardan rastgele n sarki (karsilastirma icin alt sinir)."""
    rng = np.random.default_rng(tohum)
    sanatci = d["artist_id"].values
    sonuc = []
    for i in range(len(d)):
        adaylar = np.flatnonzero(sanatci != sanatci[i])
        sonuc.append(list(rng.choice(adaylar, size=n, replace=False)))
    return sonuc


def sistem_oneriler(E, d, kumeler, kume_oncelik):
    sistem = OneriSistemi(E, d, kumeler)
    return [[j for j, _ in sistem.oner(i, kume_oncelik=kume_oncelik)] for i in range(len(E))]


if __name__ == "__main__":
    K = ayarlar.CIKTI_KLASORU
    idler = (K / "fuzyon_ids.txt").read_text(encoding="utf-8").split("\n")
    df = pd.read_pickle(K / "sarkilar.pkl")
    d = df.loc[idler]
    kumeler = np.load(K / "kume_etiketleri.npy")
    F = np.load(K / "fuzyon_embedding.npy")

    # Modaliteleri 04'teki gibi merkezlenmis haliyle hazirla
    mz = np.load(K / "merkezler.npz")
    M1 = fuzyon_mod.merkezle(np.load(K / "modalite1_embedding.npy")[df.index.get_indexer(idler)], mz["etiket"])
    M2 = fuzyon_mod.merkezle(np.load(K / "modalite2_embedding.npy"), mz["ses"])

    # 1) Bes yontemi karsilastir
    yontemler = {
        "1. Rastgele":            lambda: rastgele_oneriler(d),
        "2. Sadece etiket":       lambda: sistem_oneriler(M1, d, kumeler, False),
        "3. Sadece ses":          lambda: sistem_oneriler(M2, d, kumeler, False),
        "4. Fuzyon":              lambda: sistem_oneriler(F, d, kumeler, False),
        "5. Fuzyon + kume":       lambda: sistem_oneriler(F, d, kumeler, True),
    }
    sonuclar = {}
    for ad, uret in yontemler.items():
        print(f"Olculuyor: {ad} ...")
        sonuclar[ad] = olc(uret(), d)
    tablo = pd.DataFrame(sonuclar).T

    pd.set_option("display.width", 200)
    print(f"\nSONUC TABLOSU ({len(d):,} sorgu x 10 oneri; degerler %, yuksek = iyi)")
    print((tablo * 100).round(1).to_string())
    tablo.to_csv(K / "degerlendirme.csv", encoding="utf-8")

    # 2) Alpha taramasi: etiket/ses agirligi degisince ne oluyor?
    print("\nALPHA TARAMASI (fuzyon, kume onceligi olmadan)")
    print("  alpha   tur_isabeti   katalog_kapsami   (1.0 = sadece etiket, 0.0 = sadece ses)")
    for a in [0.0, 0.25, 0.5, 0.75, 1.0]:
        Fa = fuzyon_mod.fuzyon(M1, M2, a)
        s = olc(sistem_oneriler(Fa, d, kumeler, False), d)
        print(f"  {a:4.2f}      %{s['tur_isabeti']*100:5.1f}          %{s['katalog_kapsami']*100:5.1f}")

    print(f"\nKaydedildi: {K / 'degerlendirme.csv'}")