# NyayaSetu Architecture Specification

**NyayaSetu** is a 100% **Indian-centric** Court Case Finder and Legal Research Platform pairing a hybrid local **Supreme Court + Bare Acts Case Engine** with a **Backend Voice ASR Pipeline** and optional **Gemini** cloud comparison.

## 1. System Topology (Docker Compose Microservices)

Only `api-gateway` binds public host port `80:8000` in [`docker-compose.yml`](../docker-compose.yml); internal services communicate over the isolated `nyaya_private` bridge network.

```mermaid
flowchart LR
    User["User Browser (Landing / Sign Up / Case Finder + Voice Mic)"] -->|HTTP :80| GW["api-gateway (:8000)"]

    subgraph nyaya_private["Private Docker Network (nyaya_private)"]
        GW -->|/| FE["frontend (React + Vite + Nginx :80)"]
        GW -->|/api/auth/*| AUTH["auth-service (:8001)"]
        GW -->|/api/search/*, /api/cases/*, /api/corpus/*| CE["case-engine (:8004)"]

        AUTH -->|Argon2 users| MONGO["mongodb (:27017)"]
        CE -->|Audio /transcribe| VW["voice-worker (:8006)"]
        CE -->|Local Hybrid Search & PDF/TXT| DB["sc_cases.sqlite + sc_embeddings.npy (7,140 cases)"]
    end

    VW -.->|Optional GPU Bridge| SRV["SraVaani-Legal-IN-v3 (host :8010)"]
    CE -.->|Optional Gemini Engine| GEM["Google Gemini Cloud API"]
```

## 2. Core Components

1. **Public Auth Service ([`services/auth_service/main.py`](../services/auth_service/main.py))**
   - Supports open account creation (`POST /auth/signup`), authentication (`POST /auth/login`), token rotation (`POST /auth/refresh`), and identity check (`GET /auth/me`).
   - Uses Argon2id (`pwdlib`) password hashing persisted in MongoDB (`nyayasetu.users`) and HS256 JWT access/refresh tokens validated via [`shared/nyayasetu_shared/auth.py`](../shared/nyayasetu_shared/auth.py).

2. **Hybrid 7,140-Judgment Case Engine ([`services/case_engine/`](../services/case_engine/main.py))**
   - **Offline Index Builder ([`build_case_index.py`](../services/case_engine/build_case_index.py)):** Parses `10` modern landmark Supreme Court cases (`data/corpus/judgments/`), `7,130` real Supreme Court judgments (`ninadn/indian-legal`), and `41` Indian Bare Act provisions (`BNS/BNSS/BSA 2023`, `IPC/CrPC/IEA`, `Constitution of India`) into `sc_cases.sqlite` (with SQLite FTS5) and `sc_embeddings.npy` (`float16` unit-normalized `BAAI/bge-small-en-v1.5` embeddings).
   - **Metadata Parser ([`parser.py`](../services/case_engine/parser.py)):** Extracts File / Case Numbers, Judgment Years & Litigation Spans, Hon'ble Judges, Petitioners & Opponents, Counsel names, Lower-Court Forwardings / Appeal History, Cited Sections, and Holdings directly from primary judgment headers.
   - **Download Generator (`GET /cases/{case_id}/download`):** Streams full court dossiers + judgment bodies as formatted `.pdf` (`PyMuPDF`) or `.txt`.
   - **Dual-Engine Comparison:** Switches cleanly between **`NyayaSetu Local AI`** (`POST /search/nyayasetu`) and **`Gemini`** (`POST /search/gemini`).

3. **Backend Voice-to-Dossier Pipeline (`POST /search/voice` + [`services/audio_viva_worker/main.py`](../services/audio_viva_worker/main.py))**
   - Frontend captures audio via `MediaRecorder` or file upload without browser speech APIs.
   - `voice-worker` decodes audio via `ffmpeg` (`highpass=f=80,loudnorm` to 16 kHz mono float32 PCM), runs **IISc SraVaani-Legal-IN-v3** (when `SRAVANI_SERVICE_URL` is configured) or offline quantized **Faster-Whisper Small (`int8` CTranslate2)**, restores Indian legal terminology via [`legal_asr_norm.py`](../shared/nyayasetu_shared/legal_asr_norm.py), strips spoken filler words in `_clean_spoken_legal_query`, and dispatches directly into the active Case Finder engine.

4. **Frontend ([`frontend/src/`](../frontend/src/App.tsx))**
   - NyaayAI editorial palette (`#16352F` Pine, `#5F1527` Maroon, `#F6F4EC` Warm Stone, `#F6F1E3` Parchment) paired with Adalat AI clean hairline grids, `#FDB72E` accent dots, `Schibsted Grotesk` + `Literata` typography, and responsive mobile breakpoints (`<=600px`, `<=809px`, `<=960px`).
