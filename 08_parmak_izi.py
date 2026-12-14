"""
08_parmak_izi.py
----------------
AMAC: Shazam tarzi SARKI TANIMA (parmak izi / audio fingerprinting).
      10 saniyelik bir ses parcasi verilir -> katalogdaki hangi sarki oldugu bulunur.
      Sarki katalogda yoksa "katalogda yok" denir (09'da yedek yol devreye girer).

Bu bir MODALITE DEGILDIR. Benzerlik olcmez, sadece "bu hangi sarki?" sorusunu cevaplar.
Derin ogrenme yok; tamamen sinyal isleme + numpy.

Nasil calisir? (Shazam'in 2003 makalesindeki yontem, Avery Wang)
  1. SPEKTROGRAM : ses -> zaman x frekans tablosu (hangi anda hangi frekans ne kadar guclu)
  2. TEPE NOKTALAR: tablodaki en guclu noktalar secilir ("yildiz haritasi").
                    Gurultu ve ses seviyesi degisse de en guclu noktalar genelde ayni kalir.
  3. HASH        : her tepe noktasi, kendisinden biraz sonraki birkac tepe noktasiyla eslestirilir.
                    (frekans1, frekans2, zaman farki) -> tek bir sayi = hash
  4. INDEKS      : tum sarkilarin hash'leri bir tabloda saklanir: hash -> (hangi sarki, hangi anda)
  5. OYLAMA      : sorgu parcasinin hash'leri tabloda aranir. Dogru sarkida eslesmeler
                    HEP AYNI zaman kaymasini (offset) verir -> o sarki cok oy toplar.
                    Rastgele eslesmeler daginik kalir.

Kullanim:
  python 08_parmak_izi.py           -> veritabanini kurar (ilk sefer ~10-20 dk) ve test eder
  python 08_parmak_izi.py --test    -> veritabani hazirsa sadece testi calistirir

Girdi : sarkilar.pkl, fuzyon_ids.txt, ses dosyalari (mp3)
Cikti : parmak_izi_db.npz (hash veritabani), parmak_izi_test.csv
"""
import sys
import time
import numpy as np
import pandas as pd
import librosa
from scipy.ndimage import maximum_filter
from tqdm import tqdm
import ayarlar

# --- Ayarlar -----------------------------------------------------------------
ORNEKLEME = 11025      # Hz. Tanima icin dusuk ornekleme yeterli (5.5 kHz'e kadar frekans) ve hizli
PENCERE = 2048         # FFT pencere boyu -> 1025 frekans kutusu
ADIM = 512             # pencere kaydirma -> saniyede ~21.5 zaman adimi
KOMSULUK = 15          # tepe noktasi: 15x15'lik komsulugunda en guclu nokta olmali
TEPE_SANIYEDE = 15     # her saniyeden en guclu 15 tepe noktasi tutulur (yogunluk)
ESLESTIRME = 5         # her tepe noktasi sonraki 5 tepe noktasiyla eslestirilir (fan-out)
MAKS_DT = 63           # eslestirilen iki nokta arasi en fazla 63 adim (~2.9 sn)

# Test ayarlari
TEST_SAYISI = 200      # kac rastgele parca denenecek
PARCA_SN = 10          # her test parcasi kac saniye
GURULTU_SNR = 10       # eklenen gurultu (dB). 10 dB = gurultu, sesin ~1/3'u kadar -> zor kosul
DISARIDA = 50          # "katalogda yok" testi icin indekste yokmus gibi davranilan sarki sayisi
ESIK = 15              # en iyi sarkinin oyu bundan azsa -> "katalogda yok" (test sonucuna gore ayarlanir)

DB_DOSYASI = ayarlar.CIKTI_KLASORU / "parmak_izi_db.npz"


# --- 1) Spektrogram + tepe noktalari -----------------------------------------
def tepe_noktalari(y):
    """Ses sinyalinden tepe noktalarini bulur. Donus: (zaman_indeksleri, frekans_indeksleri)"""
    # Spektrogram: |STFT| -> desibel. Satir = frekans, sutun = zaman
    S = np.abs(librosa.stft(y, n_fft=PENCERE, hop_length=ADIM))
    S = librosa.amplitude_to_db(S, ref=np.max)

    # Yerel maksimum: komsulugundaki en buyuk deger kendisi olan noktalar
    yerel_maks = maximum_filter(S, size=KOMSULUK) == S
    # Sessiz yerleri at (en guclu noktadan 60 dB'den daha zayif olanlar)
    yerel_maks &= S > -60
    f, t = np.nonzero(yerel_maks)
    guc = S[f, t]

    # Yogunluk kontrolu: her 1 saniyelik blokta en guclu TEPE_SANIYEDE nokta kalsin
    saniye = ORNEKLEME / ADIM
    blok = (t / saniye).astype(int)
    sira = np.lexsort((-guc, blok))           # once bloga gore, blok icinde guce gore (buyukten kucuge)
    f, t, blok = f[sira], t[sira], blok[sira]
    # her elemanin kendi blogu icindeki sirasi (0, 1, 2, ...)
    blok_basi = np.r_[0, np.flatnonzero(np.diff(blok)) + 1]
    blok_ici_sira = np.arange(len(blok)) - np.repeat(blok_basi, np.diff(np.r_[blok_basi, len(blok)]))
    tut = blok_ici_sira < TEPE_SANIYEDE
    f, t = f[tut], t[tut]

    # zamana gore sirala (eslestirme icin)
    sira = np.lexsort((f, t))
    return t[sira], f[sira]


# --- 2) Hash'ler -------------------------------------------------------------
def hashler(t, f):
    """Tepe noktalarini ciftler halinde hash'e cevirir.
    Donus: (hash dizisi, her hash'in baslangic zamani)"""
    tum_h, tum_t = [], []
    for k in range(1, ESLESTIRME + 1):        # her nokta, k sonraki noktayla eslesiyor
        t1, f1 = t[:-k], f[:-k]
        t2, f2 = t[k:], f[k:]
        dt = t2 - t1
        gecerli = (dt > 0) & (dt <= MAKS_DT)
        # hash = f1 (10 bit) | f2 (10 bit) | dt (6 bit) -> tek bir 32-bit sayi
        h = (f1[gecerli].astype(np.uint32) << 16) | (f2[gecerli].astype(np.uint32) << 6) \
            | dt[gecerli].astype(np.uint32)
        tum_h.append(h)
        tum_t.append(t1[gecerli])
    return np.concatenate(tum_h), np.concatenate(tum_t).astype(np.int32)


def parmak_izi(y):
    """Ses -> (hash'ler, zamanlar). Hem veritabani hem sorgu ayni fonksiyonu kullanir."""
    t, f = tepe_noktalari(y)
    return hashler(t, f)


# --- 3) Veritabani -----------------------------------------------------------
def veritabani_kur(dosyalar):
    """Tum sarkilarin hash'lerini tek bir sirali tabloya koyar."""
    H, S, T = [], [], []
    for no, yol in enumerate(tqdm(dosyalar, desc="Parmak izi")):
        y, _ = librosa.load(yol, sr=ORNEKLEME, mono=True)   # sarkinin TAMAMI
        h, t = parmak_izi(y)
        H.append(h)
        T.append(t)
        S.append(np.full(len(h), no, dtype=np.int16))
    H, S, T = np.concatenate(H), np.concatenate(S), np.concatenate(T)
    # hash'e gore sirala -> arama icin ikili arama (searchsorted) kullanilabilir
    sira = np.argsort(H, kind="stable")
    return H[sira], S[sira], T[sira]


class ParmakIziDB:
    """Kurulu veritabani uzerinde sarki tanima yapar."""

    def __init__(self, H, S, T):
        self.H, self.S, self.T = H, S, T

    def tani(self, y, yok_say=None):
        """Ses parcasini tanir. Donus: (sarki_no veya None, oy, ikinci_en_iyi_oy)
        yok_say: bu sarkilar indekste yokmus gibi davranilir (test icin)."""
        qh, qt = parmak_izi(y)
        # Her sorgu hash'i icin veritabaninda eslesen satirlarin araligini bul
        sol = np.searchsorted(self.H, qh, side="left")
        sag = np.searchsorted(self.H, qh, side="right")
        adet = sag - sol
        if adet.sum() == 0:
            return None, 0, 0
        # Eslesen tum satirlarin indeksleri (araliklari tek diziye acmak)
        satir = np.repeat(sol - np.cumsum(np.r_[0, adet[:-1]]), adet) + np.arange(adet.sum())
        sarki = self.S[satir].astype(np.int64)
        # ZAMAN KAYMASI: sarkidaki zaman - parcadaki zaman. Dogru sarkida hep ayni cikar.
        kayma = self.T[satir].astype(np.int64) - np.repeat(qt, adet)
        if yok_say is not None:
            tut = ~np.isin(sarki, list(yok_say))
            sarki, kayma = sarki[tut], kayma[tut]
            if len(sarki) == 0:
                return None, 0, 0
        # OYLAMA: (sarki, kayma) ciftlerini say
        anahtar = sarki * 1_000_000 + (kayma + 500_000)
        ciftler, oy = np.unique(anahtar, return_counts=True)
        ciftin_sarkisi = ciftler // 1_000_000
        # her sarkinin en iyi kaymadaki oyu
        en_iyi = pd.Series(oy).groupby(ciftin_sarkisi).max().sort_values(ascending=False)
        birinci_oy = int(en_iyi.iloc[0])
        ikinci_oy = int(en_iyi.iloc[1]) if len(en_iyi) > 1 else 0
        if birinci_oy < ESIK:
            return None, birinci_oy, ikinci_oy      # yeterli oy yok -> katalogda yok
        return int(en_iyi.index[0]), birinci_oy, ikinci_oy


def kaydet(H, S, T, idler):
    np.savez(DB_DOSYASI, H=H, S=S, T=T, idler=np.array(idler))


def yukle():
    v = np.load(DB_DOSYASI)
    return ParmakIziDB(v["H"], v["S"], v["T"]), list(v["idler"])


# --- 4) Test -----------------------------------------------------------------
def rastgele_parca(yol, rng):
    """Sarkinin rastgele bir yerinden PARCA_SN saniyelik parca alir, gurultu ekler."""
    sure = librosa.get_duration(path=yol)
    bas = rng.uniform(0, max(0.0, sure - PARCA_SN))
    y, _ = librosa.load(yol, sr=ORNEKLEME, mono=True, offset=bas, duration=PARCA_SN)
    y = y * rng.uniform(0.3, 1.0)                              # ses seviyesi degisimi
    guc = np.mean(y ** 2) + 1e-12
    gurultu = rng.normal(0, np.sqrt(guc / 10 ** (GURULTU_SNR / 10)), len(y))
    return (y + gurultu).astype(np.float32)


def test_et(db, dosyalar, d_alt):
    rng = np.random.default_rng(42)
    n = len(dosyalar)
    disarida = set(rng.choice(n, size=min(DISARIDA, n // 4), replace=False).tolist())
    iceride = [i for i in range(n) if i not in disarida]

    sonuc = []
    # a) Katalogdaki sarkilar: dogru sarkiyi bulmali
    for i in tqdm(rng.choice(iceride, size=min(TEST_SAYISI, len(iceride)), replace=False),
                  desc="Test (katalogda)"):
        bas = time.time()
        tahmin, oy, oy2 = db.tani(rastgele_parca(dosyalar[i], rng), yok_say=disarida)
        sonuc.append(dict(tur="katalogda", gercek=int(i), tahmin=tahmin, oy=oy, ikinci=oy2,
                          dogru=(tahmin == i), sure_ms=1000 * (time.time() - bas)))
    # b) Katalogda olmayan sarkilar: "yok" demeli
    for i in tqdm(sorted(disarida), desc="Test (katalogda yok)"):
        tahmin, oy, oy2 = db.tani(rastgele_parca(dosyalar[i], rng), yok_say=disarida)
        sonuc.append(dict(tur="katalogda_yok", gercek=int(i), tahmin=tahmin, oy=oy, ikinci=oy2,
                          dogru=(tahmin is None), sure_ms=np.nan))
    r = pd.DataFrame(sonuc)

    ic, dis = r[r.tur == "katalogda"], r[r.tur == "katalogda_yok"]
    print(f"\nTEST SONUCU ({PARCA_SN} sn parca, {GURULTU_SNR} dB gurultu, esik = {ESIK} oy)")
    print(f"   Katalogdaki sarkiyi dogru tanima : %{100 * ic.dogru.mean():.1f}  ({ic.dogru.sum()}/{len(ic)})")
    print(f"   Yanlis sarki deme               : %{100 * (ic.tahmin.notna() & ~ic.dogru).mean():.1f}")
    print(f"   Katalogda olmayani 'yok' deme   : %{100 * dis.dogru.mean():.1f}  ({dis.dogru.sum()}/{len(dis)})")
    print(f"   Ortalama tanima suresi          : {ic.sure_ms.mean():.0f} ms")
    print("\nOY DAGILIMI (esigi secmek icin):")
    print(f"   Dogru sarkinin oyu      : en az {ic[ic.dogru].oy.min() if ic.dogru.any() else 0}, "
          f"ortanca {ic.oy.median():.0f}")
    print(f"   Katalogda yokken en iyi : en fazla {dis.oy.max()}, ortanca {dis.oy.median():.0f}")
    print("   -> ESIK bu iki deger arasinda olmali.")

    # ornek: birkac tanima
    print("\nORNEKLER:")
    for _, s in pd.concat([ic.head(3), dis.head(2)]).iterrows():
        gercek = d_alt.iloc[s.gercek]
        bulunan = "KATALOGDA YOK" if pd.isna(s.tahmin) else d_alt.iloc[int(s.tahmin)]["sarki_adi"]
        print(f"   calinan: {str(gercek['sarki_adi'])[:30]:30s} -> bulunan: {str(bulunan)[:30]:30s} "
              f"(oy {s.oy}, ikinci {s.ikinci})")
    r.to_csv(ayarlar.CIKTI_KLASORU / "parmak_izi_test.csv", index=False)


# --- Ana program -------------------------------------------------------------
if __name__ == "__main__":
    K = ayarlar.CIKTI_KLASORU
    d = pd.read_pickle(K / "sarkilar.pkl")
    idler = (K / "fuzyon_ids.txt").read_text(encoding="utf-8").split("\n")
    d_alt = d.loc[idler]                         # 1.140 sarki, fuzyon ile ayni sirada
    dosyalar = d_alt["ses_dosyasi"].tolist()

    if "--test" in sys.argv and DB_DOSYASI.exists():
        db, _ = yukle()
        print("Veritabani yuklendi.")
    else:
        bas = time.time()
        H, S, T = veritabani_kur(dosyalar)
        kaydet(H, S, T, idler)
        db = ParmakIziDB(H, S, T)
        print(f"\nVeritabani kuruldu: {len(H):,} hash, {len(dosyalar):,} sarki, "
              f"{(time.time() - bas) / 60:.1f} dk")
        print(f"   Sarki basina ortalama {len(H) / len(dosyalar):,.0f} hash, "
              f"dosya boyutu ~{H.nbytes * 1.75 / 1e6:.0f} MB")

    test_et(db, dosyalar, d_alt)
    print(f"\nTamamlandi: {DB_DOSYASI.name} kaydedildi")