# Quord – Çok Modlu Müzik Öneri Sistemi

Quord, bir şarkıyı **iki farklı açıdan** tanıyan ve benzer şarkılar öneren bir müzik öneri sistemidir:

- **Modalite 1 – Etiketler:** tür, enstrüman, ruh hali ve süre bilgisi bir cümleye çevrilir, CLAP **metin encoder'ı** ile 512 boyutlu bir embedding'e dönüştürülür.
- **Modalite 2 – Ses:** şarkının sesi CLAP **ses encoder'ı** ile 512 boyutlu bir embedding'e dönüştürülür.

İki embedding aynı uzayda olduğu için ağırlıklı olarak birleştirilir (**füzyon**), **K-Means** ile kümelenir ve **KNN** ile en benzer 10 şarkı önerilir. Buna ek olarak Shazam yöntemiyle **şarkı tanıma** (audio fingerprinting) ve katalogda olmayan şarkılar için **soğuk başlangıç** yolu vardır.

> Bitirme projesi. Veri seti: [MTG-Jamendo](https://github.com/MTG/mtg-jamendo-dataset) · Model: [`laion/clap-htsat-unfused`](https://huggingface.co/laion/clap-htsat-unfused)

---

## Sonuçlar

| Ölçüt | Sonuç | Karşılaştırma |
|---|---|---|
| Öneri tür isabeti (füzyon, α = 0,75) | **%70,3** | rastgele %19,2 · sadece etiket %69,1 · sadece ses %46,1 |
| Şarkı tanıma (10 sn parça, 10 dB gürültü) | **%98,5** | yanlış şarkı %0,5 · ortalama 35 ms |
| Katalogda olmayan şarkıya "yok" deme | **%96** | 50 şarkılık test |
| Soğuk başlangıç öneri isabeti (etiket yok, sadece 10 sn ses) | **%44,9** | rastgelenin 2,3 katı |
| Katalog kapsamı | **%97,5** | popülerlik yanlılığı yok |

*Tür isabeti: 10 önerinin kaçında sorgu şarkısıyla en az bir ortak tür var. 1.140 sorgu × 10 öneri.*

### Yöntem karşılaştırması

| Yöntem | Tür isabeti | Tür örtüşmesi | Enstrüman örtüşmesi | Sanatçı çeşitliliği | Katalog kapsamı |
|---|---|---|---|---|---|
| Rastgele | 19,2 | 5,4 | 4,8 | 99,1 | 100 |
| Sadece etiket | 69,1 | 31,5 | 42,9 | 100 | 96,8 |
| Sadece ses | 46,1 | 16,4 | 14,6 | 100 | 99,2 |
| **Füzyon (α = 0,75)** | **70,3** | **31,9** | 39,4 | 100 | 97,5 |
| Füzyon + küme önceliği | 68,5 | 30,9 | 37,3 | 100 | 96,3 |

### Füzyon ağırlığı (α) taraması

| α | 0 (sadece ses) | 0,25 | 0,5 | **0,75** | 1 (sadece etiket) |
|---|---|---|---|---|---|
| Tür isabeti | 46,1 | 58,5 | 66,5 | **70,3** | 69,1 |

---

## Mimari

### Kurulum (bir kere, tüm katalog)

```mermaid
flowchart LR
    E[Etiketler<br/>tür · enstrüman · mood · süre] --> C[Cümle<br/>02]
    C --> M1[Modalite 1<br/>CLAP metin · 512]
    S[Ses mp3] --> M2[Modalite 2<br/>CLAP ses · 512<br/>03]
    M1 --> F[Füzyon · 04<br/>merkezleme + α=0,75<br/>1024]
    M2 --> F
    F --> K[K-Means · 05<br/>k = 8]
    F --> N[KNN · 06<br/>cosine]
    K -. küme önceliği .-> N
    S --> P[Parmak izi DB · 08<br/>16,9 M hash]
```

### Kullanım (bir ses parçası dinletildiğinde)

```mermaid
flowchart LR
    Q[10 sn ses] --> P{Parmak izi<br/>08}
    P -- "oy ≥ 15: tanındı" --> V[Katalogdaki<br/>füzyon vektörü]
    P -- "oy < 15: katalogda yok" --> A[CLAP ses embedding'i]
    A --> Z[Zero-shot etiket tahmini]
    Z --> C[Cümle → Modalite 1]
    A --> F[Füzyon]
    C --> F
    V --> K[En yakın küme]
    F --> K
    K --> N[KNN → 10 öneri]
```

---

## Dosyalar

Her dosya bir adımı yapar, çıktısını `quord_data/v2_cikti/` klasörüne kaydeder; bir sonraki dosya o çıktıyı okur.

| Dosya | Ne yapar | Çıktı |
|---|---|---|
| `ayarlar.py` | Bütün dosya yolları ve model adı | – |
| `01_veri_yukle.py` | Jamendo etiketlerini okur, şarkı adı/sanatçı ekler, ses dosyalarını eşler | `sarkilar.pkl` |
| `02_modalite1_etiket.py` | Etiketler → İngilizce cümle → CLAP metin embedding'i | `modalite1_embedding.npy` (55.609 × 512) |
| `03_modalite2_ses.py` | Şarkının ortasından 3 × 10 sn → CLAP ses embedding'i (ortalama) | `modalite2_embedding.npy` (1.140 × 512) |
| `04_fuzyon.py` | Merkezleme + ağırlıklı füzyon `F = [√α·M1, √(1−α)·M2]` | `fuzyon_embedding.npy` (1.140 × 1024) |
| `05_kumeleme.py` | K-Means, k seçimi (dirsek + silhouette) | `kume_etiketleri.npy`, `kume_merkezleri.npy`, `k_secimi.png` |
| `06_knn_oneri.py` | Cosine KNN + kurallar (aynı sanatçı yok, küme önceliği, çeşitlilik) | `oneriler.csv` |
| `07_degerlendirme.py` | 5 yöntemin karşılaştırılması + α taraması | `degerlendirme.csv` |
| `08_parmak_izi.py` | Shazam tarzı tanıma: spektrogram tepe noktaları → hash → oylama | `parmak_izi_db.npz`, `parmak_izi_test.csv` |
| `09_uctan_uca.py` | Dinlet → tanı (veya tahmin et) → küme → 10 öneri | `uctan_uca_olcum.csv` |

### Önemli yöntemler

- **Etiketten cümle:** `"An energetic punk rock song featuring guitar. A short track."` Dil modeli "rock" ile "punk rock"un yakın olduğunu bilir; elle kurulan 0/1 vektörler bilmez.
- **Merkezleme:** CLAP vektörleri ortak bir yöne yığılır (tüm şarkı çiftleri ~0,6 benzer). Ortalama vektör çıkarılınca benzerlikler ayırt edici hale gelir.
- **Füzyon formülü:** iki şarkının füzyon benzerliği tam olarak `α · etiket_benzerliği + (1−α) · ses_benzerliği` olur.
- **Parmak izi:** Wang (2003) – *An Industrial-Strength Audio Search Algorithm*. Derin öğrenme kullanmaz; bir modalite değil, tanıma katmanıdır.
- **Zero-shot etiket tahmini:** ses vektörü, `"This is a jazz song."` gibi cümlelerin metin vektörleriyle karşılaştırılır. Eğitim gerekmez.

---

## Kurulum

### 1. Python ortamı

```bash
python -m venv venv
venv\Scripts\activate            # Windows
pip install torch --index-url https://download.pytorch.org/whl/cu124   # NVIDIA ekran kartı için
pip install -r requirements.txt
```

Ekran kartı olmadan da çalışır, ancak 02 ve 03 daha yavaş olur.

### 2. Veri

Veri dosyaları GitHub'a konmaz. `ayarlar.py`, verileri kullanıcı klasöründeki `quord_data` altında arar:

```
~/quord_data/
├── mtg-jamendo-dataset/data/autotagging.tsv   # etiketler
├── mtg-jamendo-dataset/data/raw.meta.tsv      # şarkı adı / sanatçı
├── audio-low/00/*.mp3, audio-low/01/*.mp3     # sesler (~1.140 şarkı)
└── v2_cikti/                                  # kodların ürettiği her şey
```

- Etiketler: `git clone https://github.com/MTG/mtg-jamendo-dataset` → `quord_data/mtg-jamendo-dataset`
- Sesler: MTG-Jamendo deposundaki indirme betiğiyle `audio-low` formatında 00 ve 01 numaralı parçalar.

Farklı bir klasör kullanılacaksa sadece `ayarlar.py` değiştirilir. Yolları kontrol etmek için:

```bash
python ayarlar.py
```

### 3. Çalıştırma sırası

```bash
python 01_veri_yukle.py          # ~10 sn
python 02_modalite1_etiket.py    # ~1-2 dk (GPU)
python 03_modalite2_ses.py       # ~5 dk (GPU)
python 04_fuzyon.py
python 05_kumeleme.py
python 06_knn_oneri.py           # veya: python 06_knn_oneri.py "Reverie"
python 07_degerlendirme.py
python 08_parmak_izi.py          # ilk sefer ~10 dk (veritabanı kurulur)
python 09_uctan_uca.py           # demo + soğuk başlangıç ölçümü
```

Kendi ses dosyanızla deneme (katalogda olmayan bir şarkı soğuk başlangıç yolunu çalıştırır):

```bash
python 09_uctan_uca.py "C:\yol\sarki.mp3" 30     # 30. saniyeden itibaren 10 sn
```

---

## Sınırlılıklar

- Değerlendirme ölçütleri etiketlere dayanıyor; Modalite 1 de etiketlerden üretildiği için bu ölçütte doğal bir avantajı var. Ses modelinin rastgeleden 2,4 kat iyi olması bu yüzden daha tarafsız bir kanıt.
- Tür eşleşmesi birebir kelimeyle ölçülüyor ("symphonic" ≠ "classical"). 95 türün çoğu birbirine yakın.
- α aynı veriyle seçildi ve ölçüldü; doğrusu ayarlama/test ayrımı.
- Küme önceliği tür isabetini biraz düşürüyor (%70,3 → %68,5); katkısı açıklanabilirlik ve büyük katalogda hız.
- Katalog 1.140 sesli şarkıyla sınırlı.

## Yol haritası

1. Zero-shot yerine öğrenilmiş etiket tahmini (CLAP ses vektörleri üzerinde linear probe)
2. Ses embedding'ini şarkının tamamından almak
3. Küme önceliğini sert sıralama yerine benzerlik bonusu yapmak
4. Daha fazla ses verisi (audio-low'da 100 parça var, 2'si kullanılıyor)
5. Öğrenilmiş füzyon katmanı (iki embedding'i contrastive kayıpla hizalayan küçük bir ağ)
6. Müziğe özel ses modeli (ör. MERT) ile karşılaştırma

## Kaynaklar

- Bogdanov vd. (2019), *The MTG-Jamendo Dataset for Automatic Music Tagging*, ICML Workshop
- Wu vd. (2023), *Large-scale Contrastive Language-Audio Pretraining (CLAP)*, ICASSP
- Radford vd. (2021), *Learning Transferable Visual Models From Natural Language Supervision (CLIP)*
- Wang (2003), *An Industrial-Strength Audio Search Algorithm*, ISMIR
