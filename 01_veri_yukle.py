"""
01_veri_yukle.py
----------------
AMAC: MTG-Jamendo veri setini okuyup tek bir duzenli tabloya cevirmek.

Bu dosya ne yapar?
  1. autotagging.tsv'den her sarkinin etiketlerini (tur, enstruman, ruh hali) ve suresini okur.
  2. raw.meta.tsv'den sarki adini ve sanatci adini ekler.
  3. Bilgisayardaki ses dosyalarini tarar ve hangi sarkinin sesi oldugunu isaretler.
  4. Sonucu cikti klasorune "sarkilar.pkl" olarak kaydeder.

Sonraki adimlar (modalite 1, modalite 2...) hep bu tabloyu kullanir.
"""
import pandas as pd
import ayarlar      # bir onceki adimda yazdigimiz dosya: yollar orada

# Etiketler dosyada "genre---rock" seklinde yaziyor. Bu uc kategoriyi ayiracagiz.
# Solda Jamendo'daki ingilizce adi, sagda bizim tabloda kullanacagimiz sutun adi.
KATEGORILER = {"genre": "tur", "instrument": "enstruman", "mood/theme": "ruh_hali"}

def etiketleri_oku(dosya):
    """autotagging.tsv dosyasini satir satir okur.

    Dosyanin yapisi: ilk 5 sutun sabit, sonra degisken sayida etiket sutunu var:
        TRACK_ID  ARTIST_ID  ALBUM_ID  PATH  DURATION  etiket1  etiket2 ...
    Sutun sayisi satirdan satira degistigi icin pandas.read_csv yerine elle okuyoruz.
    """
    satirlar = []
    with open(dosya, encoding="utf-8") as f:
        next(f)  # ilk satir baslik, atla
        for satir in f:
            parcalar = satir.rstrip("\n").split("\t")   # tab karakterinden bol
            if len(parcalar) < 5:
                continue  # bozuk satir varsa atla
            etiketler = [e for e in parcalar[5:] if e]   # 6. sutundan sonrasi etiket

            kayit = {
                "track_id": parcalar[0],
                "artist_id": parcalar[1],
                "album_id": parcalar[2],
                "yol": parcalar[3],              # ornek: "14/214.mp3"
                "sure_sn": float(parcalar[4]),   # sarkinin suresi (saniye)
            }
            # Her kategori icin ilgili etiketleri topla: "genre---rock" -> "rock"
            for ing, tr in KATEGORILER.items():
                kayit[tr] = sorted(e.split("---", 1)[1] for e in etiketler
                                   if e.startswith(ing + "---"))
            satirlar.append(kayit)
    return pd.DataFrame(satirlar).set_index("track_id")

def meta_ekle(df, dosya):
    """raw.meta.tsv'den sarki adi ve sanatci adini ekler (sadece gosterim icin)."""
    if not dosya.exists():
        print("  (meta dosyasi yok, sarki adlari eklenmedi)")
        return df
    meta = pd.read_csv(dosya, sep="\t", dtype=str, on_bad_lines="skip").set_index("TRACK_ID")
    meta = meta[["TRACK_NAME", "ARTIST_NAME"]].rename(
        columns={"TRACK_NAME": "sarki_adi", "ARTIST_NAME": "sanatci"})
    return df.join(meta, how="left")   # track_id uzerinden iki tabloyu birlestir


def ses_dosyalarini_bul(df, klasor):
    """Bilgisayardaki ses dosyalarini tarar ve her sarkiya dosya yolunu yazar.

    Dikkat: Jamendo'nun dusuk kaliteli ses dosyalarinin adi "214.low.mp3",
    etiket tablosundaki yol ise "14/214.mp3". Bu yuzden numaradan eslestiriyoruz.
    """
    numaradan_dosyaya = {}
    for mp3 in klasor.rglob("*.mp3"):            # klasor + alt klasorlerdeki tum mp3'ler
        numara = mp3.name.split(".")[0]          # "214.low.mp3" -> "214"
        numaradan_dosyaya[numara] = str(mp3)

    # track_id "track_0000214" -> numara "214"
    numaralar = df.index.str.replace("track_", "").str.lstrip("0")
    df["ses_dosyasi"] = [numaradan_dosyaya.get(n) for n in numaralar]   # yoksa None
    df["ses_var"] = df["ses_dosyasi"].notna()                           # True / False
    return df

if __name__ == "__main__":
    print("1) Etiketler okunuyor...")
    df = etiketleri_oku(ayarlar.ETIKET_DOSYASI)
    print(f"   {len(df):,} sarki okundu")

    print("2) Sarki adlari ekleniyor...")
    df = meta_ekle(df, ayarlar.META_DOSYASI)

    print("3) Ses dosyalari araniyor...")
    df = ses_dosyalarini_bul(df, ayarlar.SES_KLASORU)
    print(f"   Sesi olan sarki: {df['ses_var'].sum():,}")

    # Kisa bir ozet: her kategoride kac farkli etiket var?
    print("\nOZET")
    for tr in KATEGORILER.values():
        farkli = df[tr].explode().dropna().nunique()     # farkli etiket sayisi
        bos = (df[tr].str.len() == 0).sum()              # bu kategoride etiketi olmayan sarki
        print(f"   {tr:10s}: {farkli:3d} farkli etiket | etiketi olmayan sarki: {bos:,}")

    print("\nOrnek bir sarki:")
    print(df.iloc[0])

    cikti = ayarlar.CIKTI_KLASORU / "sarkilar.pkl"
    df.to_pickle(cikti)   # pickle: listeleri (etiketleri) bozmadan saklar
    print(f"\nKaydedildi: {cikti}")