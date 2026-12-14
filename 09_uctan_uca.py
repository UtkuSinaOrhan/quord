"""
09_uctan_uca.py
---------------
AMAC: Butun sistemi uctan uca calistirmak.
      Bir ses parcasi dinletilir -> taninir (veya tahmin edilir) -> 10 sarki onerilir.

Akis:
  1. PARMAK IZI (08): parca katalogdaki bir sarki mi?
       EVET -> o sarkinin hazir fuzyon embedding'i kullanilir         ("SICAK BASLANGIC")
       HAYIR -> YEDEK YOL                                             ("SOGUK BASLANGIC")
  2. YEDEK YOL (sarki katalogda yok, etiketi de yok):
       a) MODALITE 2: CLAP ses encoder'i -> parcanin ses embedding'i (512)
       b) ETIKET TAHMINI (zero-shot): ses embedding'i, her etiketin metin embedding'iyle
          karsilastirilir ("This is a rock song." ...). En benzer etiketler secilir.
          Hic egitim yapmadan! CLAP sesle metni ayni uzayda ogrendigi icin mumkun.
       c) MODALITE 1: tahmin edilen etiketlerden cumle kurulur (02'deki fonksiyonla)
          -> CLAP metin encoder'i -> etiket embedding'i (512)
       d) FUZYON: 04'teki merkezleme + alpha ile birlestirilir (1024)
  3. KUME: en yakin kume merkezi bulunur (05)
  4. KNN : en yakin sarkilar, ayni kurallarla (kume onceligi + cesitlilik) onerilir (06)

Kullanim:
  python 09_uctan_uca.py                       -> demo: 1 sicak + 1 soguk ornek + olcum
  python 09_uctan_uca.py sarki.mp3             -> kendi ses dosyaniz (ilk 10 sn)
  python 09_uctan_uca.py sarki.mp3 60          -> dosyanin 60. saniyesinden itibaren 10 sn

Girdi : 02-08'in tum ciktilari
Cikti : ekrana sonuc, uctan_uca_olcum.csv
"""
import io
import sys
import time
import importlib
import contextlib
import numpy as np
import pandas as pd
import torch
import librosa
from transformers import ClapModel, ClapProcessor
import ayarlar

# Onceki dosyalardaki fonksiyonlari AYNEN kullaniyoruz (ayni cumle, ayni fuzyon, ayni kurallar)
m1 = importlib.import_module("02_modalite1_etiket")      # etiketten_cumle, metin_embedding
fz = importlib.import_module("04_fuzyon")                # merkezle, fuzyon
knn = importlib.import_module("06_knn_oneri")            # OneriSistemi, kurallar
pi = importlib.import_module("08_parmak_izi")            # parmak izi veritabani

PARCA_SN = 10            # dinletilen parca uzunlugu
CLAP_ORNEKLEME = 48000   # CLAP 48 kHz ses bekler
KAC_ETIKET = {"tur": 2, "enstruman": 2, "ruh_hali": 1}   # tahminde her kategoriden kac etiket
OLCUM_SAYISI = 100       # soguk baslangic olcumunde kac sarki denenecek

# Zero-shot icin etiketleri cumleye ceviren sablonlar
SABLON = {"tur": "This is a {} song.",
          "enstruman": "This is a song with {}.",
          "ruh_hali": "The mood of this song is {}."}


class Quord:
    """Butun parcalari bir arada tutan sistem."""

    def __init__(self):
        K = ayarlar.CIKTI_KLASORU
        print("Sistem yukleniyor...")
        self.idler = (K / "fuzyon_ids.txt").read_text(encoding="utf-8").split("\n")
        tum = pd.read_pickle(K / "sarkilar.pkl")
        self.d = tum.loc[self.idler]
        self.F = np.load(K / "fuzyon_embedding.npy")
        self.kumeler = np.load(K / "kume_etiketleri.npy")
        self.merkezler = np.load(K / "kume_merkezleri.npy")
        v = np.load(K / "merkezler.npz")
        self.ort_etiket, self.ort_ses, self.alpha = v["etiket"], v["ses"], float(v["alpha"])
        self.oneri = knn.OneriSistemi(self.F, self.d, self.kumeler)
        self.pidb, _ = pi.yukle()

        # CLAP modeli
        self.cihaz = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = ClapModel.from_pretrained(ayarlar.CLAP_MODELI).to(self.cihaz).eval()
        self.isleyici = ClapProcessor.from_pretrained(ayarlar.CLAP_MODELI)

        # Zero-shot icin: veri setindeki TUM etiketlerin metin embedding'leri (bir kere)
        self.etiketler, self.etiket_E = {}, {}
        for kat in KAC_ETIKET:
            liste = sorted({e for es in tum[kat] for e in es})
            cumleler = [SABLON[kat].format(m1.duzelt(e)) for e in liste]
            with contextlib.redirect_stdout(io.StringIO()):       # ilerleme yazisini gizle
                E = m1.metin_embedding(cumleler, self.model, self.isleyici, self.cihaz)
            # Kategori icinde merkezle: sablonun ortak etkisini cikarir, farklari one cikarir
            E = E - E.mean(axis=0)
            self.etiketler[kat] = liste
            self.etiket_E[kat] = E / np.linalg.norm(E, axis=1, keepdims=True)
        print(f"Hazir: {len(self.F):,} sarki, {self.merkezler.shape[0]} kume, "
              f"{sum(len(v) for v in self.etiketler.values())} etiket, cihaz: {self.cihaz}")

    # --- Yardimci: CLAP ses embedding'i --------------------------------------
    def ses_embedding(self, y48):
        """48 kHz ses -> 512 boyutlu, uzunlugu 1 olan vektor (03'teki ile ayni yontem)."""
        try:
            girdi = self.isleyici(audio=[y48], sampling_rate=CLAP_ORNEKLEME, return_tensors="pt")
        except (TypeError, ValueError):      # eski transformers surumleri "audios" bekliyor
            girdi = self.isleyici(audios=[y48], sampling_rate=CLAP_ORNEKLEME, return_tensors="pt")
        girdi = {k: v.to(self.cihaz) for k, v in girdi.items()}
        with torch.no_grad():
            cikti = self.model.get_audio_features(**girdi)
        if not torch.is_tensor(cikti):
            cikti = cikti.pooler_output
        cikti = torch.nn.functional.normalize(cikti.float(), dim=-1)
        return cikti.cpu().numpy()[0]

    # --- Yedek yol: etiket tahmini --------------------------------------------
    def etiket_tahmin(self, ses_vektoru):
        """Ses embedding'ine en benzeyen etiketleri secer (zero-shot)."""
        tahmin, puanlar = {}, {}
        for kat, adet in KAC_ETIKET.items():
            benzerlik = self.etiket_E[kat] @ ses_vektoru
            en_iyi = np.argsort(-benzerlik)[:adet]
            tahmin[kat] = [self.etiketler[kat][j] for j in en_iyi]
            puanlar[kat] = [round(float(benzerlik[j]), 3) for j in en_iyi]
        return tahmin, puanlar

    def soguk_vektor(self, y48, sure_sn):
        """Katalogda olmayan sarki icin fuzyon vektoru: ses + tahmin edilen etiketler."""
        a = self.ses_embedding(y48)                                  # Modalite 2
        tahmin, puanlar = self.etiket_tahmin(a)                      # zero-shot etiketler
        cumle = m1.etiketten_cumle({**tahmin, "sure_sn": sure_sn})   # 02'deki cumle kurali
        with contextlib.redirect_stdout(io.StringIO()):           # ilerleme yazisini gizle
            e = m1.metin_embedding([cumle], self.model, self.isleyici, self.cihaz)[0]  # Modalite 1
        # 04'teki gibi: merkezle, sonra alpha ile birlestir
        e_c = fz.merkezle(e[None, :], self.ort_etiket)
        a_c = fz.merkezle(a[None, :], self.ort_ses)
        f = fz.fuzyon(e_c, a_c, self.alpha)[0]
        return f, tahmin, puanlar, cumle

    # --- KNN: bir VEKTOR icin oneri (06'daki kurallarin aynisi) ---------------
    def vektorden_oner(self, f, kume, haric=None, n=knn.ONERI_SAYISI):
        uzaklik, komsu = self.oneri.knn.kneighbors(f[None, :], n_neighbors=knn.ADAY_HAVUZU)
        adaylar = [(j, 1 - u) for j, u in zip(komsu[0], uzaklik[0]) if j != haric]
        ayni = [(j, b) for j, b in adaylar if self.kumeler[j] == kume]
        farkli = [(j, b) for j, b in adaylar if self.kumeler[j] != kume]
        secilen, sayac = [], {}
        for j, b in ayni + farkli:
            s = self.d.iloc[j]["artist_id"]
            if sayac.get(s, 0) < knn.SANATCI_LIMITI:
                secilen.append((j, b))
                sayac[s] = sayac.get(s, 0) + 1
            if len(secilen) == n:
                break
        return secilen

    def kume_bul(self, f):
        """En yakin kume merkezi (K-Means'in kullandigi oklid uzakligi ile)."""
        return int(np.argmin(np.linalg.norm(self.merkezler - f, axis=1)))

    # --- ANA FONKSIYON ---------------------------------------------------------
    def calistir(self, y48, sure_sn, yok_say=None, haric=None, yazdir=True, zorla_soguk=False):
        """Bir ses parcasi icin tum akis. Donus: sonuc sozlugu.
        yok_say     : parmak izi bu sarkilari bilmiyormus gibi davranir (test icin)
        haric       : bu sarki onerilmez (test icin: sarkinin kendisi)
        zorla_soguk : parmak izini atla, dogrudan yedek yolu kullan (olcum icin)"""
        bas = time.time()
        y11 = librosa.resample(y48, orig_sr=CLAP_ORNEKLEME, target_sr=pi.ORNEKLEME)
        sarki, oy, _ = self.pidb.tani(y11, yok_say=yok_say)          # 1) parmak izi
        if zorla_soguk:
            sarki = None

        if sarki is not None:                                          # SICAK BASLANGIC
            yol = "TANINDI (parmak izi)"
            oneriler = self.oneri.oner(sarki)
            kume = int(self.kumeler[sarki])
            bilgi = {"tanindi": self.d.iloc[sarki]["sarki_adi"], "oy": oy}
        else:                                                          # SOGUK BASLANGIC
            yol = "KATALOGDA YOK -> CLAP ile tahmin"
            f, tahmin, puanlar, cumle = self.soguk_vektor(y48, sure_sn)
            kume = self.kume_bul(f)
            oneriler = self.vektorden_oner(f, kume, haric=haric)
            bilgi = {"oy": oy, "tahmin": tahmin, "puanlar": puanlar, "cumle": cumle}

        sonuc = {"yol": yol, "kume": kume, "oneriler": oneriler,
                 "sure_ms": 1000 * (time.time() - bas), **bilgi}
        if yazdir:
            self.goster(sonuc)
        return sonuc

    def goster(self, s):
        print(f"\n   Sonuc: {s['yol']}   (parmak izi oyu {s['oy']}, {s['sure_ms']:.0f} ms)")
        if "tanindi" in s:
            print(f"   Taninan sarki: {s['tanindi']}")
        else:
            for kat in KAC_ETIKET:
                print(f"   Tahmin {kat:10s}: {s['tahmin'][kat]}  puan={s['puanlar'][kat]}")
            print(f"   Kurulan cumle : \"{s['cumle']}\"")
        print(f"   Kume: {s['kume']}")
        print("   Oneriler:")
        for sira, (j, b) in enumerate(s["oneriler"], start=1):
            o = self.d.iloc[j]
            isaret = "*" if self.kumeler[j] == s["kume"] else " "
            print(f"     {sira:2d}. {b:.3f} {isaret} {str(o['sarki_adi'])[:30]:30s} "
                  f"{str(o['sanatci'])[:18]:18s} tur={o['tur']}")


# --- Yardimci: ses dosyasindan parca okuma -----------------------------------
def parca_oku(yol, bas_sn=None):
    """Dosyadan PARCA_SN saniyelik parca (48 kHz). bas_sn verilmezse sarkinin ortasindan."""
    sure = librosa.get_duration(path=yol)
    if bas_sn is None:
        bas_sn = max(0.0, sure / 2 - PARCA_SN / 2)
    y, _ = librosa.load(yol, sr=CLAP_ORNEKLEME, mono=True, offset=bas_sn, duration=PARCA_SN)
    return y.astype(np.float32), sure


def soguk_olcum(q):
    """Katalogdaki sarkilari 'katalogda yokmus gibi' davranarak dener.
    Etiketleri SAKLANIR, sistem sadece sesi duyar. Gercek etiketlerle karsilastirilir."""
    rng = np.random.default_rng(0)
    secilen = rng.choice(len(q.idler), size=min(OLCUM_SAYISI, len(q.idler)), replace=False)
    satirlar = []
    for n, i in enumerate(secilen, start=1):
        i = int(i)
        y48, sure = parca_oku(q.d.iloc[i]["ses_dosyasi"])
        # zorla_soguk: parmak izi kullanilmaz; haric: sarkinin kendisi onerilmez
        s = q.calistir(y48, sure, haric=i, yazdir=False, zorla_soguk=True)
        gercek = q.d.iloc[i]
        sicak = [j for j, _ in q.oneri.oner(i)]                 # karsilastirma: katalogda olsaydi
        soguk = [j for j, _ in s["oneriler"]]

        def isabet(liste):
            return np.mean([bool(set(gercek["tur"]) & set(q.d.iloc[j]["tur"])) for j in liste])

        satirlar.append({
            "sarki": gercek["sarki_adi"], "gercek_tur": gercek["tur"],
            "tahmin_tur": s["tahmin"]["tur"],
            "tur_tahmini_dogru": bool(set(gercek["tur"]) & set(s["tahmin"]["tur"])),
            "enstruman_tahmini_dogru": (bool(set(gercek["enstruman"]) & set(s["tahmin"]["enstruman"]))
                                        if gercek["enstruman"] else np.nan),
            "soguk_tur_isabeti": isabet(soguk), "sicak_tur_isabeti": isabet(sicak),
            "sure_ms": s["sure_ms"]})
        print(f"   {n}/{len(secilen)}", end="\r")
    r = pd.DataFrame(satirlar)
    r.to_csv(ayarlar.CIKTI_KLASORU / "uctan_uca_olcum.csv", index=False)

    print(f"\nSOGUK BASLANGIC OLCUMU ({len(r)} sarki, etiketleri saklandi, sadece {PARCA_SN} sn ses)")
    print(f"   Tur tahmini (ilk {KAC_ETIKET['tur']} tahminden biri dogru)       : "
          f"%{100 * r.tur_tahmini_dogru.mean():.1f}")
    print(f"   Enstruman tahmini (ilk {KAC_ETIKET['enstruman']}'den biri dogru)       : "
          f"%{100 * r.enstruman_tahmini_dogru.mean():.1f}")
    print(f"   Oneri tur isabeti - SOGUK (sadece ses duydu) : %{100 * r.soguk_tur_isabeti.mean():.1f}")
    print(f"   Oneri tur isabeti - SICAK (katalogda olsaydi): %{100 * r.sicak_tur_isabeti.mean():.1f}")
    print(f"   Rastgele oneri (07'den)                      : %19.2")
    print(f"   Ortalama sure                                : {r.sure_ms.mean():.0f} ms")


# --- Ana program -------------------------------------------------------------
if __name__ == "__main__":
    q = Quord()

    if len(sys.argv) > 1:
        # Kendi dosyaniz: python 09_uctan_uca.py sarki.mp3 [baslangic_saniyesi]
        bas_sn = float(sys.argv[2]) if len(sys.argv) > 2 else 0.0
        y48, sure = parca_oku(sys.argv[1], bas_sn)
        print(f"\nDINLETILEN: {sys.argv[1]} ({bas_sn:.0f}. saniyeden {PARCA_SN} sn)")
        q.calistir(y48, sure)
    else:
        # DEMO 1: katalogdaki bir sarki, gurultulu -> parmak iziyle taninmali
        i = int(np.argmax(q.d["tur"].apply(lambda t: "rock" in t).values))
        y48, sure = parca_oku(q.d.iloc[i]["ses_dosyasi"])
        y48 = y48 + np.random.default_rng(1).normal(0, 0.3 * y48.std(), len(y48)).astype(np.float32)
        print(f"\nDEMO 1 - DINLETILEN: {q.d.iloc[i]['sarki_adi']} (katalogda var, gurultu eklendi)")
        q.calistir(y48, sure)

        # DEMO 2: ayni turden baska bir sarki, ama sistem onu HIC TANIMIYORMUS gibi
        j = int(np.argmax(q.d["tur"].apply(lambda t: "classical" in t).values))
        y48, sure = parca_oku(q.d.iloc[j]["ses_dosyasi"])
        g = q.d.iloc[j]
        print(f"\nDEMO 2 - DINLETILEN: {g['sarki_adi']} (katalogda YOKMUS gibi davraniliyor)")
        print(f"   (gercek etiketleri - sistem GORMUYOR: tur={g['tur']}, "
              f"enstruman={g['enstruman']}, ruh_hali={g['ruh_hali']})")
        q.calistir(y48, sure, yok_say={j}, haric=j)

        # OLCUM
        print()
        soguk_olcum(q)