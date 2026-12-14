"""
ayarlar.py
----------
Projedeki tum dosya yollari ve sabit ayarlar burada durur.
Diger dosyalar bu dosyayi "import ayarlar" diyerek kullanir.
Baska bir bilgisayarda calistirirken SADECE bu dosyadaki yollari degistirmek yeterlidir.
"""
from pathlib import Path

# --- Ana klasorler -----------------------------------------------------------
# Path.home() = C:\Users\burak
# Buyuk dosyalar OneDrive disinda duruyor; Masaustu OneDrive'a senkronize oldugu icin
# GB'larca veri buluta yuklenmesin diye.
VERI_KLASORU = Path.home() / "quord_data"

# Jamendo'nun etiket dosyalari (daha once indirdik)
ETIKET_DOSYASI = VERI_KLASORU / "mtg-jamendo-dataset" / "data" / "autotagging.tsv"
META_DOSYASI   = VERI_KLASORU / "mtg-jamendo-dataset" / "data" / "raw.meta.tsv"

# Ses dosyalari (daha once indirdik, ~1.140 sarki)
SES_KLASORU = VERI_KLASORU / "audio-low"

# Bu projenin urettigi her sey (tablolar, embedding'ler) buraya kaydedilir
CIKTI_KLASORU = VERI_KLASORU / "v2_cikti"
CIKTI_KLASORU.mkdir(parents=True, exist_ok=True)   # klasor yoksa olustur

# --- Model ayarlari ----------------------------------------------------------
# Hem ses encoder'i hem metin encoder'i olan CLAP modeli (bilgisayarda zaten indirili)
CLAP_MODELI = "laion/clap-htsat-unfused"


# --- Kontrol: bu dosya tek basina calistirilirsa her sey yerinde mi bakar ------
# "if __name__ == '__main__'" su demek: bu blok SADECE bu dosya dogrudan
# calistirildiginda calisir; baska dosya "import ayarlar" dediginde calismaz.
if __name__ == "__main__":
    kontroller = {
        "Veri klasoru": VERI_KLASORU,
        "Etiket dosyasi": ETIKET_DOSYASI,
        "Meta dosyasi": META_DOSYASI,
        "Ses klasoru": SES_KLASORU,
        "Cikti klasoru": CIKTI_KLASORU,
    }
    for ad, yol in kontroller.items():
        durum = "VAR " if yol.exists() else "YOK!"
        print(f"[{durum}] {ad:15s} -> {yol}")

    ses_sayisi = len(list(SES_KLASORU.rglob("*.mp3"))) if SES_KLASORU.exists() else 0
    print(f"\nBulunan ses dosyasi: {ses_sayisi}")

    # Python ortami dogru mu? (PyTorch ve ekran karti)
    try:
        import torch
        print(f"PyTorch {torch.__version__} | GPU: "
              f"{torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'YOK'}")
    except ImportError:
        print("PyTorch bulunamadi -> yanlis Python secilmis olabilir (Adim 1, madde 2)")