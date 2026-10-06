*Read this in other languages: [Türkçe](README_tr.md)*

# Quord 🎵

Quord is an advanced AI-powered music analysis and discovery platform designed for musicologists, DJs, and music enthusiasts. Unlike standard "song identifier" apps, Quord deeply analyzes the musical structure of the audio (key, scale, BPM, instrument distribution), calculates mathematical similarity percentages with other tracks in the database, and generates fully integrated playlists for Spotify and Apple Music.

## 🚀 Core Features

- **Deep Audio Analysis:** Listens to the playing music and extracts BPM, musical key/scale, note arrangement, and dominant instruments.
- **Similarity Engine:** Converts extracted musical features into vectors to calculate structural similarity percentages with other tracks in the database.
- **Smart Playlists:** Curates harmonically perfectly matched tracklists, especially useful for DJs (set preparation) and listeners.
- **Platform Integration:** Saves these custom playlists directly to your Spotify and Apple Music accounts with a single click.

## 🛠 Tech Stack

### Frontend (Mobile App)
- **Framework:** React Native & Expo
- **State Management:** Zustand / Redux (Optional)
- **Recording & Permissions:** `expo-av` (Audio recording)

### Backend & AI
- **API:** FastAPI (Python)
- **Audio Analysis:** Librosa / Essentia
- **Machine Learning (Similarity):** scikit-learn, pgvector
- **Async Task Management:** Celery
- **Cache & Message Broker:** Redis

### Database & Infrastructure
- **Database:** PostgreSQL (with `pgvector` extension for vector search)
- **Containerization:** Docker, Docker Compose, Docker Swarm
- **CI/CD:** GitHub Actions

## 📐 Architecture (Asynchronous Worker Pattern)

Since audio analysis processes are heavy, the system operates asynchronously:
1. The mobile app sends 10-15 seconds of audio data to the backend.
2. FastAPI receives this task and routes it to **Celery Workers** via **Redis**.
3. The AI model (Librosa/scikit-learn) running in the background analyzes the audio, extracts features, and queries the most similar songs on PostgreSQL (pgvector).
4. Once completed, the result is sent back to the mobile app via WebSocket or Polling.

## 🚦 Getting Started (Development Environment)

Follow these steps to run the project locally.

### Prerequisites
- Node.js & npm / yarn
- Python 3.10+
- Docker & Docker Compose
- Spotify Developer Credentials (API Key & Secret)

### Steps

**1. Clone the repository:**
```bash
git clone https://github.com/yourusername/quord.git
cd quord
```

**2. Set up Environment Variables:**
Copy `backend/.env.example` to `.env` and fill in your Spotify API credentials and database passwords.

**3. Spin up the Containers:**
Start the Backend, PostgreSQL, Redis, and Celery services:
```bash
docker-compose up -d --build
```

**4. Start the Frontend:**
```bash
cd frontend
npm install
npx expo start
```

## 🗺 Roadmap

- [x] Initial project architecture and repository setup.
- [ ] Prototype local audio analysis (BPM and Key Detection) using Librosa.
- [ ] Set up async task queue using FastAPI and Celery.
- [ ] Implement audio recording module and permissions in React Native.
- [ ] Spotify OAuth2 and Playlist creation integration.
- [ ] Apple Music MusicKit integration.
