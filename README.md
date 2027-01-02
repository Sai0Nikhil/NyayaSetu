# NyayaSetu — Indian Court Case Finder & Multilingual Legal AI

**NyayaSetu** is a 100% **Indian-centric** legal research & court-dossier platform featuring a clean editorial UI (inspired by **NyaayAI** & **Adalat AI**), public **Sign Up / Log In** JWT authentication, a **trilingual voice-to-dossier pipeline (Telugu · Hindi · Indian English)**, an **interactive chronological Supreme Court case tree**, **open-source Telugu/Hindi/English Read Aloud**, and a **dual-engine start page** comparing **NyayaSetu Local AI** against **Gemini**.

> [!NOTE]
> Grounded strictly in **Indian Law**: **11,604 Supreme Court of India Judgments** spanning the last **15 years (`2012–2026`)** synced directly from **`s3://indian-supreme-court-judgments`** (with **`402` original raw 2026 eSCR PDFs** stored on disk under `data/cases/raw_pdfs/2026/`), paired with **1,867 Indian Bare Act provisions** (**Constitution of India**, **BNS / BNSS / BSA 2023**, **IPC / CrPC / IEA 1872**, **Motor Vehicles Act**, **Prevention of Corruption Act**, **NI Act**, **IT Act**, **Transfer of Property Act**, **Indian Contract Act**, **Hindu Marriage Act**, **Consumer Protection Act 2019**, and **Arbitration & Conciliation Act 1996**).

---

## Quick Start (Docker Compose Microservices)

1. **Rebuild / Sync Clean 15-Year Supreme Court Archive (`2012–2026` + Raw 2026 PDFs):**
   - Clean & sync 15 years (`2012–2026`) from public Supreme Court S3 Open Data and export original `2026` PDFs visibly on disk (`data/cases/raw_pdfs/2026/`):
     ```bash
     .venv/bin/python services/case_engine/rebuild_sc_15y.py
     ```
   - Incremental daily S3 delta sync (`flock`-guarded, updates embeddings + citation graph + reloads workers only after validation):
     ```bash
     ./scripts/run_daily_s3_sync.sh
     # Or manual check:
     .venv/bin/python services/case_engine/sync_s3_sc.py --start-year 2026 --end-year 2027 --incremental
     ```
2. **Optional Cloud Comparison Key (`Gemini` mode):**
   - Paste your Gemini API key directly in the UI (**Zero Key Storage**: stays strictly in browser RAM for the active tab — never saved to disk, `.env`, MongoDB, or Antigravity), or optionally set `GEMINI_API_KEY` in `.env` (`cp .env.example .env`).
   - Built-in **20s per-model timeout + multi-model fallback cascade** (`gemini-3.5-flash-lite` → `gemini-2.5-flash-lite` → `gemini-2.5-flash` → `gemini-2.0-flash` → dynamic `models.list()`).
3. **Launch all 6 containers (`mongodb`, `auth-service`, `voice-worker`, `case-engine`, `frontend`, `api-gateway`):**
   ```bash
   docker compose up -d --build
   ```
4. **Optional — Enable GPU Trilingual SraVaani ASR & Open-Source Telugu MMS-TTS (`localhost:8010`):**
   - When running, `voice-worker` routes voice input to fine-tuned **SraVaani-Legal-IN** (`~90 ms` warm CUDA inference for **Telugu, Hindi, Indian English**) and synthesizes Telugu Read Aloud locally via open-source **`facebook/mms-tts-tel`** (`~94 ms` CUDA):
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
2. **15-Year Supreme Court Issue-Routed Hybrid Case Engine (`services/case_engine`):**
   - **Careful Legal Guide Persona & Zero-Token Clarity Gate ([`guide.py`](services/case_engine/guide.py)):** Blocks vague 1–2 word fragments (e.g. `"artificial intelligence"`) *before* calling Google Gemini or dumping random dossiers, responds with clickable clarification prompts, formats answers in a calm 4-part guide (*What this looks like*, *What you can do now*, *What the law says*, *When to get a lawyer* + **NALSA 15100 / 112 / 1930**), and keeps raw statutes/cases collapsed under **View Legal Details** for clean reading.
   - **Legal Issue Classifier & Query Structurer ([`issue_router.py`](services/case_engine/issue_router.py)):** Maps conversational stories across English, Telugu, and Hindi into 17 structured Indian legal domains (including bribery/extortion vs. traffic challan separation, 498A/85 BNS arrest without notice, Consumer Protection 2019 builder delays, Arbitration, Contract breach, and FIR refusal).
   - **Statutes-First + Dual Vector Hybrid RRF + Legal PageRank ([`main.py`](services/case_engine/main.py), [`build_citation_graph.py`](services/case_engine/build_citation_graph.py)):** Searches `1,867` Bare Act sections (`statutes_fts` + `statute_embeddings.npy`) and `11,604` SC rulings using document `sc_embeddings.npy` + `holding_embeddings.npy` + SQLite FTS5 RRF + damped Legal PageRank across **3,638** directed `Cites` / `Cited By` edges.
   - **LegalStreet-Inspired Verbatim Ratio & Hyperlinked Inspector ([`parser.py`](services/case_engine/parser.py)):** Extracts copyable Neutral Citations (`YYYY INSC NNN`), **What the Court Ordered (Verbatim)** + **Judgment Page pinpoint** badges, interactive **Cites / Cited By** case links (`GET /api/cases/{case_id}`), and clickable Bare Act provision pills (`GET /api/statutes/lookup`).
   - **Interactive Chronological Case Tree ([`CaseChronologyTree.tsx`](frontend/src/components/CaseChronologyTree.tsx)):** Draggable pointer/touch DAG flowchart with live SVG cubic Bézier connectors, `Free Move` / `Spring Bounce`, `Reset Tree`, and tap-to-inspect details.
   - **Enriched Editorial PDF & TXT Downloads:** `GET /api/cases/{case_id}/download?format=pdf|txt` generates publication-grade PyMuPDF `Story` PDFs with a Pine/Marigold masthead, metadata table, verbatim order callout, clickable `Cites` / `Cited By` URI annotations, and prepends the Executive Ratio Cover Sheet directly onto original `2026` eSCR PDFs (`?raw=true` for un-covered scan).
3. **Multilingual Voice Search & Telugu/Hindi/English Read Aloud:**
   - **Backend Voice Search (`POST /api/search/voice`):** `Auto (Te/Hi/En)`, `తెలుగు (Telugu)`, `हिन्दी (Hindi)`, or `English (India)` via fine-tuned **SraVaani-Legal-IN** (`iisc_sravani`) or `faster_whisper`, normalized via [`indic_bridge.py`](shared/nyayasetu_shared/indic_bridge.py) and bridged cleanly to English SC search.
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
