# NyayaSetu — Indian Court Case Finder & Dual-Engine Legal AI

**NyayaSetu** is a 100% **Indian-centric** legal research & court-dossier platform featuring a clean editorial UI (inspired by **NyaayAI** & **Adalat AI**), public **Sign Up / Log In** JWT authentication, a **backend voice-to-dossier pipeline**, and a **two-engine start page** comparing **NyayaSetu Local AI** against **Gemini**.

> [!NOTE]
> Designed strictly for **Indian Law**: **7,140 Supreme Court of India judgments** (`1948–2020s` archive + modern landmark rulings) paired with **Constitution of India**, **BNS / BNSS / BSA 2023**, and legacy **IPC / CrPC / IEA 1872** provisions.

---

## Quick Start (Docker Compose Microservices)

1. **Build the local 7,140-judgment SQLite FTS5 + vector index (uses cached `ninadn/indian-legal` & `data/corpus/`):**
   ```bash
   .venv/bin/python services/case_engine/build_case_index.py
   ```
2. **Configure optional cloud key in `.env` (needed only if testing `Gemini` engine server-side; users can also paste a key in the Gemini tab):**
   ```bash
   cp .env.example .env
   # GEMINI_API_KEY=your_key_here
   ```
3. **Launch all 6 containers (`mongodb`, `auth-service`, `voice-worker`, `case-engine`, `frontend`, `api-gateway`):**
   ```bash
   docker compose up -d --build
   ```
4. **Open NyayaSetu:**
   - Web App (Landing Page -> Sign Up / Log In -> Dual-Engine Case Finder): **`http://localhost/`**
   - Health Check: **`http://localhost/api/health/all`**
   - Corpus Stats: **`http://localhost/api/corpus/stats`**

---

## Core User Flow

1. **Landing Page:** Presents corpus coverage (`7,140+` Supreme Court judgments, downloadable PDF/TXT case papers, BNS/BNSS/BSA & IPC/CrPC coverage) and a clear side-by-side comparison of **NyayaSetu Local AI** vs. **Gemini**.
2. **Public Sign Up & Log In (`services/auth_service`):**
   - `POST /api/auth/signup`: Registers new users with Argon2 password hashing in MongoDB and issues HS256 JWT access & refresh tokens immediately.
   - `POST /api/auth/login`, `POST /api/auth/refresh`, `GET /api/auth/me`.
3. **Dual-Engine Case Finder (`services/case_engine` + `services/audio_viva_worker`):**
   - **Two switchable engine modes at the top:**
     - **`NyayaSetu Local AI`:** Searches **7,140 indexed Supreme Court judgments** + **41 Bare Act provisions** using hybrid Dense (`BAAI/bge-small-en-v1.5`) + SQLite FTS5 Reciprocal Rank Fusion and extracts structured **Court Case Dossiers**:
       - File / Case Number, Court, Judgment Year & Litigation Span / Timeline
       - Hon'ble Judge(s)
       - Petitioner & Petitioner Counsel, Respondent & Respondent Counsel
       - Lower-Court Forwardings / Appeal Chain
       - Holdings / *Ratio Decidendi* & Applicable Indian Sections
       - **1-Click Download PDF** & **Download TXT** (`GET /api/cases/{case_id}/download?format=pdf|txt`)
     - **`Gemini`:** Queries Google Gemini on the exact same Indian legal problem for comparison (highlights zero attached downloadable court files compared to NyayaSetu's verified archive).
   - **Backend Voice Recorder Pipeline (`POST /api/search/voice`):**
     - Browser records raw audio (`MediaRecorder`) or accepts audio file upload with **zero frontend speech recognition**.
     - Backend `voice-worker` normalizes audio via `ffmpeg` (`highpass=f=80,loudnorm`, 16 kHz mono PCM), transcribes via **IISc SraVaani-Legal-IN-v3** (`SRAVANI_SERVICE_URL` when enabled) or offline **Faster-Whisper Small INT8 CT2**, restores Indian legal citations ([`legal_asr_norm.py`](shared/nyayasetu_shared/legal_asr_norm.py)), removes conversational filler words (`_clean_spoken_legal_query`), and routes the cleaned legal question directly into **NyayaSetu Local AI** or **Gemini**.

---

## Research & Training Assets Included in Repo

- **Phase-2 Trilingual Legal ASR (`services/sravani_asr`):** Fine-tuned **IISc SraVaani-1.0** (`SraVaani-Legal-IN-v3.nemo`) across `14.78h` (`10,137` clips) of Indian Supreme Court hearings, Hindi (`hi_in`), Telugu (`te_in`), and BNS/BNSS/BSA (`SC gold` WER `40.07% -> 30.31%` beam=4). Serve on GPU via:
  ```bash
  SRAVANI_BEAM_SIZE=4 /home/sai-nikhil/Dysthric_1/.venv_nemo/bin/python services/sravani_asr/serve_sravani.py
  ```
- **Custom Indian Legal Transformers (`services/module2_transformers`) & QLoRA Critic (`services/module4_finetuned`):** Trained weights/reports preserved under `models/module2/` and `models/module4/`.
- **Curated RAG Evaluation (`services/module3_rag`, `data/eval/`):** Multi-format Bare Acts, SC landmark judgments, commentary HTML, and BNS/BNSS/BSA Q&A datasets.

---

## Documentation & Testing

- Architecture Specification: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)
- Report & Presentation: [`docs/NyayaSetu_Project_Report.docx`](docs/NyayaSetu_Project_Report.docx), [`docs/NyayaSetu_Presentation.pptx`](docs/NyayaSetu_Presentation.pptx)
- Run automated backend tests:
  ```bash
  .venv/bin/pytest -v
  ```
- Build frontend bundle:
  ```bash
  cd frontend && npm run build
  ```
