"""
05_kumeleme.py
--------------
AMAC: Fuzyon embedding'lerini kullanarak sarkilari K-Means ile kumelere ayirmak.

K-Means nasil calisir?
  1. Rastgele k tane "kume merkezi" secilir.
  2. Her sarki kendisine EN YAKIN merkeze atanir.
  3. Her merkez, kendisine atanan sarkilarin ortalamasina tasinir.
  4. 2. ve 3. adim, merkezler artik yer degistirmeyene kadar tekrarlanir.

Kac kume (k)? Iki yontemle bakiyoruz:
  - ELBOW (dirsek): k arttikca "inertia" (sarkilarin merkezlerine uzakligi) hep duser.
    Dususun yavasladigi nokta (grafikteki dirsek) iyi bir k'dir.
  - SILHOUETTE: her sarki icin "kendi kumesine ne kadar ait, diger kumelerden ne kadar
    uzak" olcer (-1 ile 1 arasi, yuksek = iyi ayrilmis kumeler).

Girdi : fuzyon_embedding.npy, fuzyon_ids.txt, sarkilar.pkl
Cikti : kume_etiketleri.npy (her sarkinin kume numarasi), kume_merkezleri.npy,
        kumeler.csv (her kumenin ozeti), k_secimi.png (grafik, matplotlib varsa)
"""
import numpy as np
import pandas as pd
from collections import Counter
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import ayarlar

K_ADAYLARI = range(4, 31, 2)   # denenecek kume sayilari: 4, 6, 8, ..., 30
K_SECILEN = None               # None = silhouette'i en yuksek olani otomatik sec
                               # (grafige bakip elle bir sayi da yazabilirsiniz, or. 12)


def k_dene(F, adaylar):
    """Her k icin K-Means calistirir, inertia ve silhouette skorunu dondurur."""
    sonuc = []
    for k in adaylar:
        km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(F)
        sil = silhouette_score(F, km.labels_, metric="cosine")
        sonuc.append({"k": k, "inertia": km.inertia_, "silhouette": sil})
        print(f"   k={k:2d}  inertia={km.inertia_:8.1f}  silhouette={sil:.3f}")
    return pd.DataFrame(sonuc)


def grafik_ciz(tablo, dosya):
    """Elbow ve silhouette grafigini kaydeder (matplotlib yoksa atlar)."""
    try:
        import matplotlib
        matplotlib.use("Agg")              # pencere acmadan dosyaya ciz
        import matplotlib.pyplot as plt
    except ImportError:
        print("   (matplotlib yok, grafik cizilmedi - tablo yeterli)")
        return
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(tablo.k, tablo.inertia, "o-"); ax[0].set(title="Elbow (inertia)", xlabel="k")
    ax[1].plot(tablo.k, tablo.silhouette, "o-"); ax[1].set(title="Silhouette (yuksek = iyi)", xlabel="k")
    fig.tight_layout(); fig.savefig(dosya, dpi=120)
    print(f"   Grafik kaydedildi: {dosya}")


def kume_ozeti(d, etiketler, en_cok=3):
    """Her kumenin buyuklugunu ve en sik tur/enstruman/ruh hali etiketlerini cikarir."""
    satirlar = []
    for c in sorted(set(etiketler)):
        uye = d[etiketler == c]                     # bu kumedeki sarkilar
        satir = {"kume": c, "sarki_sayisi": len(uye)}
        for kat in ["tur", "enstruman", "ruh_hali"]:
            # Kumedeki tum etiketleri say, en sik 3 tanesini yuzdesiyle yaz
            say = Counter(e for liste in uye[kat] for e in liste).most_common(en_cok)
            satir[kat] = ", ".join(f"{e} %{n * 100 // len(uye)}" for e, n in say)
        satirlar.append(satir)
    return pd.DataFrame(satirlar).sort_values("sarki_sayisi", ascending=False)


if __name__ == "__main__":
    K = ayarlar.CIKTI_KLASORU
    F = np.load(K / "fuzyon_embedding.npy")
    idler = (K / "fuzyon_ids.txt").read_text(encoding="utf-8").split("\n")
    d = pd.read_pickle(K / "sarkilar.pkl").loc[idler]
    print(f"{len(F):,} sarki, embedding boyutu {F.shape[1]}")

    # 1) Farkli k degerlerini dene
    print("\n1) Kume sayisi seciliyor...")
    tablo = k_dene(F, K_ADAYLARI)
    grafik_ciz(tablo, K / "k_secimi.png")

    k = K_SECILEN or int(tablo.loc[tablo.silhouette.idxmax(), "k"])
    print(f"\n   Secilen k = {k}")

    # 2) Secilen k ile son kumeleme
    km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(F)
    etiketler = km.labels_

    # 3) Kaydet. Merkezler: yeni bir sarki gelince en yakin merkeze atamak icin lazim
    np.save(K / "kume_etiketleri.npy", etiketler)
    np.save(K / "kume_merkezleri.npy", km.cluster_centers_)
    ozet = kume_ozeti(d, etiketler)
    ozet.to_csv(K / "kumeler.csv", index=False, encoding="utf-8")

    # 4) Kumeleri goster
    print(f"\n2) {k} kumenin ozeti (her kumede en sik etiketler ve yuzdeleri):")
    pd.set_option("display.width", 200, "display.max_colwidth", 60)
    print(ozet[["kume", "sarki_sayisi", "tur", "enstruman"]].to_string(index=False))

    # 5) Kume safligi: her kumede en sik turun payi (ne kadar "tek turlu"?)
    saflik = np.mean([Counter(e for l in d[etiketler == c]["tur"] for e in l).most_common(1)[0][1]
                      / (etiketler == c).sum() for c in range(k)])
    print(f"\nOrtalama kume safligi (en sik turun kumedeki payi): %{saflik * 100:.0f}")
    print("Tamamlandi: kume_etiketleri.npy kaydedildi")