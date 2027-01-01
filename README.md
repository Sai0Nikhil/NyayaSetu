# NyayaSetu — Indian Court Case Finder & Multilingual Legal AI

**NyayaSetu** is a 100% **Indian-centric** legal research & court-dossier platform featuring a clean editorial UI (inspired by **NyaayAI** & **Adalat AI**), public **Sign Up / Log In** JWT authentication, a **trilingual voice-to-dossier pipeline (Telugu · Hindi · Indian English)**, an **interactive chronological Supreme Court case tree**, **open-source Telugu/Hindi/English Read Aloud**, and a **dual-engine start page** comparing **NyayaSetu Local AI** against **Gemini**.

> [!NOTE]
> Grounded strictly in **Indian Law**: **17,372 Indian Court Judgments** (`1948–2026`, combining **16,472 Supreme Court of India** rulings — `7,130` historical + `10` curated landmarks + `9,332` 2015–2026 eSCR PDFs from `s3://indian-supreme-court-judgments` — plus **900 State High Court orders** synced from `s3://indian-high-court-judgments` across **Telangana HC**, **Andhra Pradesh HC**, and **Madras HC Madurai Bench**) paired with **1,867 Indian Bare Act provisions** (**Constitution of India**, **BNS / BNSS / BSA 2023**, **IPC / CrPC / IEA 1872**, **Motor Vehicles Act**, **Prevention of Corruption Act**, **NI Act**, **IT Act**, **Transfer of Property Act**, **Indian Contract Act**, **Hindu Marriage Act**, **Consumer Protection Act 2019**, and **Arbitration & Conciliation Act 1996**).

---

## Quick Start (Docker Compose Microservices)

1. **Index & Sync Supreme Court + State High Court Judgments (`1948–2026`):**
   - Base corpus (`data/cases/sc_cases.sqlite` + `sc_embeddings.npy`):
     ```bash
     .venv/bin/python services/case_engine/build_case_index.py
     ```
   - Sync 12 years (`2015–2026`) from public Supreme Court S3 Open Data (`--incremental` tracking via `s3_sync_state`):
     ```bash
     .venv/bin/python services/case_engine/sync_s3_sc.py --start-year 2015 --end-year 2026
     # Sync State High Court orders (Telangana, Andhra Pradesh, Madras-Madurai) & cross-court matter lineage:
     .venv/bin/python services/case_engine/sync_s3_hc.py --year 2026 --per-bench 300
     ```
2. **Configure optional cloud key in `.env` (only needed if using the `Gemini` comparison mode server-side; users can also paste a key in the UI):**
   ```bash
   cp .env.example .env
   # GEMINI_API_KEY=your_key_here
   ```
3. **Launch all 6 containers (`mongodb`, `auth-service`, `voice-worker`, `case-engine`, `frontend`, `api-gateway`):**
   ```bash
   docker compose up -d --build
   ```
4. **Optional — Enable GPU Trilingual SraVaani ASR & Open-Source Telugu MMS-TTS (`localhost:8010`):**
   - When running, `voice-worker` routes voice input to fine-tuned **SraVaani-Legal-IN-v3** (`~90 ms` warm CUDA inference for **Telugu, Hindi, Indian English**) and synthesizes Telugu Read Aloud locally via open-source **`facebook/mms-tts-tel`** (`~94 ms` CUDA):
     ```bash
     ./scripts/start_sravani_host.sh
     ```
   - *(Text search, chronology trees, PDF/TXT downloads, and Gemini do not require the GPU host server; when it is stopped, voice input falls back cleanly to CPU `faster_whisper`.)*
5. **Open NyayaSetu:**
   - Web App: **`http://localhost/`**
   - Service Health Matrix: **`http://localhost/api/health/all`**
   - Live Corpus Stats: **`http://localhost/api/corpus/stats`**

---

## Core Capabilities

1. **Public Auth (`services/auth_service`):** Open Sign Up (`POST /api/auth/signup`), Log In (`POST /api/auth/login`), refresh token rotation, and Argon2id + HS256 JWT protection across search and voice APIs.
2. **Multi-Court Issue-Routed Hybrid Case Engine (`services/case_engine`):**
   - **Legal Issue Classifier & Query Structurer ([`issue_router.py`](services/case_engine/issue_router.py)):** Maps conversational stories across English, Telugu, and Hindi into 12 structured Indian legal issues (including bribery/extortion vs. traffic challan separation and PC Act Section 8 7-day reporting alerts), with optional local `Ollama` (`qwen2.5:7b`) support via `ENABLE_OLLAMA_STRUCTURER=true`.
   - **Jurisdiction Hierarchy + Hybrid Dense/FTS5 RRF ([`main.py`](services/case_engine/main.py)):** Surfaces matching Bare Act provisions first, searches `17,372` SC + HC judgments using multi-query `BAAI/bge-small-en-v1.5` cosine similarity + SQLite FTS5 RRF, prioritizes pan-India Supreme Court (`Article 141`) authority over regional HC orders when unfiltered, and supports `All Courts`, `Supreme Court (Art. 141)`, and `High Courts` + State filtering (`Telangana`, `Andhra Pradesh`, `Tamil Nadu`).
   - **State Govt Stand vs. Court Ratio Separation ([`parser.py`](services/case_engine/parser.py)):** Extracts Government Pleader / Advocate General / State counter-affidavit submissions (`state_submission`) separately from binding `Court Holdings & Ratio` so State arguments are never confused with judicial law.
   - **Branching Cross-Court Chronological Case Tree ([`CaseChronologyTree.tsx`](frontend/src/components/CaseChronologyTree.tsx)):** Draggable pointer/touch DAG flowchart supporting `parent_id` multi-court matter lineage (`matter_proceedings`, e.g. `Patna HC → Supreme Court`) with live SVG cubic Bézier connectors, `Free Move` / `Spring Bounce`, `Reset Tree`, and tap-to-inspect details.
   - **Verified PDF & TXT Downloads:** `GET /api/cases/{case_id}/download?format=pdf|txt`.
3. **Multilingual Voice Search & Telugu/Hindi/English Read Aloud:**
   - **Backend Voice Search (`POST /api/search/voice`):** `Auto (Te/Hi/En)`, `తెలుగు (Telugu)`, `हिन्दी (Hindi)`, or `English (India)` via **SraVaani-Legal-IN-v3** (`iisc_sravani`) or `faster_whisper`, normalized via [`indic_bridge.py`](shared/nyayasetu_shared/indic_bridge.py) and bridged cleanly to English case search.
   - **Read Aloud (`POST /api/voice/tts`):** Switch between `English`, `తెలుగు (Telugu)`, and `हिन्दी (Hindi)` to hear summaries, statutes, or case dossiers read aloud via open-source **`facebook/mms-tts-tel`** (Telugu) or neural `edge-tts` (`te-IN` / `hi-IN` / `en-IN`).

---

## Documentation & Testing

- Architecture Specification: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)
- RAG Pipeline Guide & Word Doc: [`docs/RAG_PIPELINE_GUIDE.md`](docs/RAG_PIPELINE_GUIDE.md), [`docs/NyayaSetu_RAG_Pipeline_Explainer.docx`](docs/NyayaSetu_RAG_Pipeline_Explainer.docx)
- Report & Presentation: [`docs/NyayaSetu_Project_Report.docx`](docs/NyayaSetu_Project_Report.docx), [`docs/NyayaSetu_Presentation.pptx`](docs/NyayaSetu_Presentation.pptx)
- Run automated tests (auth, search, chronology, voice, and 20-case trilingual retrieval benchmark):
  ```bash
  .venv/bin/pytest -v
  ```
- Build frontend bundle:
  ```bash
  cd frontend && npm run build
  ```
