*Bu belgenin diğer dil seçenekleri: [English](README.md)*

# Quord 🎵

Quord, müzikologlar, DJ'ler ve müzik tutkunları için geliştirilmiş gelişmiş bir yapay zeka destekli müzik analizi ve keşif platformudur. Standart "şarkı bulma" uygulamalarından farklı olarak Quord, dinlediği sesin derin müzikal yapısını (makam, gam, BPM, enstrüman dağılımı) analiz eder, veritabanındaki diğer şarkılarla matematiksel benzerlik oranlarını hesaplar ve Spotify/Apple Music ile tam entegre çalma listeleri oluşturur.

## İçindekiler

- [Temel Özellikler](#-temel-özellikler)
- [Teknoloji Yığını](#-teknoloji-yığını)
- [Mimari](#-mimari-asenkron-işçi-şablonu)
- [Kurulum ve Çalıştırma](#-kurulum-ve-çalıştırma-geliştirme-ortamı)
- [Yol Haritası](#-yol-haritası-roadmap)
- [Lisans](#-lisans)

---

## 🚀 Temel Özellikler

* **Derin Ses Analizi:** Çalan müziği dinler ve BPM, müzikal makam (key/scale), nota düzeni ve baskın enstrümanları tespit eder.

* **Benzerlik Motoru (Similarity Engine):** Elde edilen müzikal özellikleri vektörlere dönüştürerek, veritabanındaki diğer şarkılarla % üzerinden yapısal benzerlik eşleşmesi yapar.

* **Akıllı Çalma Listeleri:** Özellikle DJ'ler (set hazırlığı için) ve dinleyiciler için harmonik olarak birbirine mükemmel uyan şarkı listeleri oluşturur.

* **Platform Entegrasyonu:** Hazırlanan bu özel listeleri tek tıkla doğrudan Spotify ve Apple Music hesaplarına kaydeder.

## 🛠 Teknoloji Yığını

### Frontend (Mobil Uygulama)

* **Framework:** React Native & Expo

* **Durum Yönetimi (State Management):** Zustand / Redux (Opsiyonel)

* **Kayıt ve İzinler:** `expo-av` (Ses kaydı)

### Backend & AI

* **API:** FastAPI (Python)

* **Ses Analizi:** Librosa / Essentia

* **Makine Öğrenmesi (Benzerlik Hesaplama):** scikit-learn, pgvector

* **Asenkron Görev Yönetimi:** Celery

* **Önbellek & Mesaj Kuyruğu:** Redis

### Veritabanı & Altyapı

* **Veritabanı:** PostgreSQL (Vektör aramaları için `pgvector` eklentisi ile)

* **Konteynerizasyon:** Docker, Docker Compose, Docker Swarm

* **CI/CD:** GitHub Actions

## 📐 Mimari (Asenkron İşçi Şablonu)

Ses analiz süreçleri ağır olduğu için sistem senkron çalışmaz.

1. Mobil uygulama 10-15 saniyelik ses verisini backend'e gönderir.

2. FastAPI, bu görevi alıp **Redis** üzerinden **Celery Worker**'larına iletir.

3. Arka planda çalışan yapay zeka modeli (Librosa/scikit-learn) sesi analiz eder, özelliklerini çıkartır ve PostgreSQL (pgvector) üzerinde en benzer şarkıları sorgular.

4. İşlem bittiğinde, sonuç WebSocket veya Polling üzerinden mobil uygulamaya geri iletilir.

## 🚦 Kurulum ve Çalıştırma (Geliştirme Ortamı)

Projeyi bilgisayarınızda yerel olarak ayağa kaldırmak için aşağıdaki adımları izleyin.

### Gereksinimler

* Node.js & npm / yarn

* Python 3.10+

* Docker & Docker Compose

* Spotify Developer Credentials (API Key & Secret)

### Adımlar

**1. Repoyu Klonlayın:**

```bash
git clone https://github.com/kullaniciadi/quord.git
cd quord
```

**2. Çevresel Değişkenleri Ayarlayın:**
`backend/.env.example` dosyasını `.env` olarak kopyalayın ve içerisindeki Spotify API, veritabanı şifresi gibi bilgileri doldurun.

**3. Konteynerleri Ayağa Kaldırın:**
Backend, PostgreSQL, Redis ve Celery servislerini başlatmak için:

```bash
docker-compose up -d --build
```

**4. Frontend'i Başlatın:**

```bash
cd frontend
npm install
npx expo start
```

## 🗺 Yol Haritası (Roadmap)

* [x] Temel proje mimarisinin ve repoların oluşturulması.

* [ ] Librosa ile lokal ses analizi (BPM ve Key Detection) prototipinin yazılması.

* [ ] FastAPI ve Celery kullanılarak asenkron task kuyruğunun ayağa kaldırılması.

* [ ] React Native üzerinde ses kayıt modülünün ve izin yapısının kurulması.

* [ ] Spotify OAuth2 ve Playlist oluşturma entegrasyonu.

* [ ] Apple Music MusicKit entegrasyonu.

## 📄 Lisans

Bu proje [MIT Lisansı](LICENSE) altında lisanslanmıştır.
