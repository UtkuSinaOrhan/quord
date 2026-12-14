"""
03_modalite2_ses.py
-------------------
AMAC: 2. modalite icin her sarkinin SESINDEN bir embedding (512 sayi) cikarmak.

Adimlar (her sarki icin):
  1. mp3 dosyasini oku -> dalga formu (saniyede 48.000 sayi)
  2. Sarkinin ortasindan 3 tane 10 saniyelik parca kes
  3. Her parcayi CLAP'in AUDIO ENCODER'ina ver (isleyici once mel-spektrograma cevirir)
  4. 3 parcanin vektorlerinin ortalamasini al -> sarkinin ses embedding'i

Girdi : v2_cikti/sarkilar.pkl              (ses_var == True olan ~1.140 sarki)
        v2_cikti/modalite1_embedding.npy   (sadece sondaki capraz kontrol icin)
Cikti : v2_cikti/modalite2_embedding.npy   (sesli sarki sayisi x 512)
        v2_cikti/modalite2_ids.txt         (hangi satir hangi sarki)
"""
import time
import numpy as np
import pandas as pd
import torch
import librosa
from transformers import ClapModel, ClapProcessor
import ayarlar

ORNEKLEME = 48_000    # CLAP sesi saniyede 48.000 ornek olarak bekliyor
PARCA_SN = 10         # CLAP bir seferde 10 saniye dinleyebiliyor
PARCA_SAYISI = 3      # sarkinin ortasindan 3 parca -> toplam 30 saniye

def ses_parcalari(dosya, sure_sn):
    """Sarkinin ORTASINDAN 3 x 10 saniyelik parca dondurur.

    Neden orta? Bas (giris, sessizlik) ve son (fade-out) sarkiyi iyi temsil etmez.
    Ornek: 240 saniyelik sarki -> 105. saniyeden 135. saniyeye kadar okunur.
    """
    toplam = PARCA_SN * PARCA_SAYISI                     # 30 saniye
    baslangic = max(0.0, sure_sn / 2 - toplam / 2)       # ortanin 15 sn oncesi
    # Sadece gereken 30 saniyeyi oku (tum sarkiyi okumaktan cok daha hizli)
    y, _ = librosa.load(dosya, sr=ORNEKLEME, mono=True, offset=baslangic, duration=toplam)

    n = ORNEKLEME * PARCA_SN                             # 10 saniye = 480.000 sayi
    parcalar = [y[i * n:(i + 1) * n] for i in range(PARCA_SAYISI) if len(y) >= (i + 1) * n]
    return parcalar or [y]     # sarki 30 sn'den kisaysa elde ne varsa onu kullan

def ses_embedding(parcalar, model, isleyici, cihaz, tip):
    """Ses parcalarini CLAP audio encoder'indan gecirip TEK bir 512'lik vektor dondurur."""
    # 1) Isleyici: her parcayi mel-spektrograma (sesin zaman-frekans resmi) cevirir
    try:
        girdi = isleyici(audio=parcalar, sampling_rate=ORNEKLEME, return_tensors="pt")
    except TypeError:   # bazi transformers surumlerinde parametrenin adi "audios"
        girdi = isleyici(audios=parcalar, sampling_rate=ORNEKLEME, return_tensors="pt")
    girdi = {k: (v.to(cihaz, tip) if v.is_floating_point() else v.to(cihaz))
             for k, v in girdi.items()}

    # 2) Audio encoder'i calistir -> her parca icin 512 sayi
    with torch.no_grad():
        cikti = model.get_audio_features(**girdi)
    if not torch.is_tensor(cikti):          # yeni transformers surumleri icin
        cikti = cikti.pooler_output

    # 3) Her parcayi normalize et, 3 parcanin ortalamasini al, tekrar normalize et
    v = torch.nn.functional.normalize(cikti.float(), dim=-1).mean(dim=0)
    v = torch.nn.functional.normalize(v, dim=0)
    return v.cpu().numpy()

if __name__ == "__main__":
    df = pd.read_pickle(ayarlar.CIKTI_KLASORU / "sarkilar.pkl")
    sesli = df[df["ses_var"]]
    print(f"Sesi olan sarki: {len(sesli):,}")

    # 1) Modeli yukle. GPU varsa float16 kullan (hizli ve az bellek)
    cihaz = "cuda" if torch.cuda.is_available() else "cpu"
    tip = torch.float16 if cihaz == "cuda" else torch.float32
    print(f"CLAP yukleniyor, cihaz: {cihaz}")
    model = ClapModel.from_pretrained(ayarlar.CLAP_MODELI, torch_dtype=tip).to(cihaz).eval()
    isleyici = ClapProcessor.from_pretrained(ayarlar.CLAP_MODELI)

    # 2) Her sarkinin ses embedding'ini cikar
    E, idler, hatali = [], [], []
    bas = time.time()
    for k, (tid, s) in enumerate(sesli.iterrows(), start=1):
        try:
            parcalar = ses_parcalari(s["ses_dosyasi"], s["sure_sn"])
            E.append(ses_embedding(parcalar, model, isleyici, cihaz, tip))
            idler.append(tid)
        except Exception as hata:          # bozuk/yarim inmis dosya olursa atla
            hatali.append((tid, str(hata)[:80]))
        if k % 50 == 0 or k == len(sesli):
            gecen = time.time() - bas
            kalan = gecen / k * (len(sesli) - k)
            print(f"   {k:,}/{len(sesli):,}  | gecen {gecen:4.0f} sn | kalan ~{kalan:4.0f} sn")

    E = np.stack(E).astype(np.float32)
    print(f"\nEmbedding boyutu: {E.shape} | atlanan bozuk dosya: {len(hatali)}")
    for tid, h in hatali:
        print(f"   atlandi: {tid} -> {h}")

    # 3) Kaydet (ids dosyasi: E'nin hangi satiri hangi sarki)
    np.save(ayarlar.CIKTI_KLASORU / "modalite2_embedding.npy", E)
    (ayarlar.CIKTI_KLASORU / "modalite2_ids.txt").write_text("\n".join(idler), encoding="utf-8")

    # 4) KONTROL 1: Bir sarkiya SESE GORE en yakin 5 sarki ve turleri
    d = df.loc[idler]
    sorgu = int(np.argmax(d["tur"].apply(lambda t: "classical" in t).values))
    benzerlik = E @ E[sorgu]
    print(f"\nKONTROL 1 - sorgu: {d.iloc[sorgu]['sarki_adi']}  tur={d.iloc[sorgu]['tur']}")
    for j in np.argsort(-benzerlik)[1:6]:
        print(f"   {benzerlik[j]:.3f}  {str(d.iloc[j]['sarki_adi'])[:35]:35s}  tur={d.iloc[j]['tur']}")

    # 5) KONTROL 2 (capraz): Ses vektoru, KENDI etiket cumlesine mi daha yakin?
    #    1. ve 2. modalite ayni CLAP uzayindaysa, sesin kendi cumlesine benzerligi
    #    rastgele bir sarkinin cumlesine benzerliginden yuksek cikmali.
    M1 = np.load(ayarlar.CIKTI_KLASORU / "modalite1_embedding.npy")[df.index.get_indexer(idler)]
    kendi = (E * M1).sum(axis=1)                                    # ses_i . metin_i
    karisik = (E * M1[np.random.default_rng(0).permutation(len(E))]).sum(axis=1)
    S = E @ M1.T                                                    # her ses x her metin
    ilk10 = np.mean([(S[i] > S[i, i]).sum() < 10 for i in range(len(E))])
    print("\nKONTROL 2 - ses ile etiket embedding'i ayni uzayda mi?")
    print(f"   ses <-> KENDI etiket cumlesi   : ortalama benzerlik {kendi.mean():.3f}")
    print(f"   ses <-> RASTGELE sarkinin cumlesi: ortalama benzerlik {karisik.mean():.3f}")
    print(f"   Sesten, kendi etiket cumlesini ilk 10'da bulma orani: %{ilk10*100:.1f}"
          f"  (rastgele tahmin: %{10/len(E)*100:.1f})")
    print("\nTamamlandi: modalite2_embedding.npy kaydedildi")

    