# NyayaSetu Architecture Specification

**NyayaSetu** is a 100% **Indian-centric** Court Case Finder and Multilingual Legal AI platform combining an issue-routed **16,472-Judgment Supreme Court + 53-Provision Bare Acts Case Engine**, an **Interactive Chronological Case Tree**, a **Trilingual Voice ASR + Open-Source Telugu TTS pipeline**, and **Gemini** cloud comparison.

## 1. System Topology (Docker Compose Microservices)

Only `api-gateway` binds public host port `80:8000` in [`docker-compose.yml`](../docker-compose.yml); internal services communicate over the isolated `nyaya_private` bridge network, while `case-engine` bind-mounts `./data/cases:/app/data/cases` for live incremental S3 sync without image rebuilds.

```mermaid
flowchart LR
    User["User Browser (Landing / Auth / Case Finder + Chronology Tree)"] -->|HTTP :80| GW["api-gateway (:8000)"]

    subgraph nyaya_private["Private Docker Network (nyaya_private)"]
        GW -->|/| FE["frontend (React + Vite + Nginx :80)"]
        GW -->|/api/auth/*| AUTH["auth-service (:8001)"]
        GW -->|/api/search/*, /api/cases/*, /api/corpus/*| CE["case-engine (:8004)"]
        GW -->|/api/voice/*| VW["voice-worker (:8006)"]

        AUTH -->|Argon2id users| MONGO["mongodb (:27017)"]
        CE -->|Audio /transcribe| VW
        CE -->|Bind Mount ./data/cases| DB["sc_cases.sqlite + sc_embeddings.npy (16,472 cases · 53 Acts)"]
    end

    VW -.->|GPU Bridge :8010| SRV["SraVaani-Legal-IN-v3 (te/hi/en ASR) + mms-tts-tel / edge-tts"]
    CE -.->|Optional Cloud Comparison| GEM["Google Gemini API"]
    S3["AWS Open Data S3 (indian-supreme-court-judgments)"] -.->|sync_s3_sc.py + sync_sc_daily.sh| DB
```

## 2. Core Components

1. **Public Auth Service ([`services/auth_service/main.py`](../services/auth_service/main.py))**
   - Supports open account registration (`POST /auth/signup`), login (`POST /auth/login`), refresh rotation (`POST /auth/refresh`), and identity checks (`GET /auth/me`) using Argon2id password hashing in MongoDB and HS256 JWT tokens ([`shared/nyayasetu_shared/auth.py`](../shared/nyayasetu_shared/auth.py)).

2. **Issue-Routed 16,472-Judgment Case Engine ([`services/case_engine/`](../services/case_engine/main.py))**
   - **Historical + Modern S3 Corpus ([`build_case_index.py`](../services/case_engine/build_case_index.py) + [`sync_s3_sc.py`](../services/case_engine/sync_s3_sc.py)):** Combines `10` curated landmarks, `7,130` archival SC judgments (`ninadn/indian-legal`), **`9,332` official 2015–2026 eSCR SC PDFs** + Parquet metadata (`s3://indian-supreme-court-judgments`), and **`53` Indian Bare Act provisions** into `sc_cases.sqlite` (SQLite FTS5 + `s3_sync_state`) and `sc_embeddings.npy` (`(16472, 384)` `float16` `BAAI/bge-small-en-v1.5`).
   - **Legal Issue Router ([`issue_router.py`](../services/case_engine/issue_router.py)):** Classifies raw English, Telugu, and Hindi user stories into structured legal issues (`public_servant_bribe_demand`, `driving_licence_traffic_challan`, `arbitrary_arrest_no_notice`, `cheque_dishonour_138`, etc.), triggers statutory safeguards (e.g., PC Act Section 8), injects domain search queries, and filters unrelated exclusions (such as `prostitution`/`brothel` trap cases) before holding reranking.
   - **Dossier & Chronology Extractor ([`parser.py`](../services/case_engine/parser.py)):** Extracts File/Case Numbers, Judgment Years, Judges, Parties, Counsel, Forwardings, Cited Sections, Holdings, and a 4-stage `chronology` (`origin → appeals → supreme_court → judgment`) for [`CaseChronologyTree.tsx`](../frontend/src/components/CaseChronologyTree.tsx).
   - **Hot Reload & Downloads:** `POST /corpus/reload`, `GET /cases/{case_id}/download?format=pdf|txt`.

3. **Trilingual Voice ASR & Multilingual Read-Aloud ([`services/audio_viva_worker/main.py`](../services/audio_viva_worker/main.py) + [`services/sravani_asr/serve_sravani.py`](../services/sravani_asr/serve_sravani.py))**
   - **ASR Cascade (`iisc_sravani → faster_whisper → gemini_audio`):** Routes audio first to host GPU **SraVaani-Legal-IN-v3** (`en`, `te`, `hi`, ~90 ms warm CUDA inference), detects Unicode script via [`indic_bridge.py`](../shared/nyayasetu_shared/indic_bridge.py), restores spoken Indian legal citations, and bridges Telugu/Hindi queries to English case search.
   - **TTS (`POST /tts`):** Translates legal summaries/statutes/holdings to Telugu or Hindi and synthesizes audio via open-source offline **`facebook/mms-tts-tel`** (~94 ms VITS WAV with Telugu number/acronym normalization) or lightweight `edge-tts` (`te-IN`, `hi-IN`, `en-IN`).

4. **Frontend ([`frontend/src/`](../frontend/src/App.tsx))**
   - Editorial Pine (`#16352F`), Maroon (`#5F1527`), Warm Stone (`#F6F4EC`), Parchment (`#F6F1E3`), and Marigold (`#FDB72E`) theme with interactive draggable/touch SVG [`CaseChronologyTree.tsx`](../frontend/src/components/CaseChronologyTree.tsx) (`Free Move` / `Spring Bounce` / `Reset Tree`), voice language selector, and 3-language Read Aloud pill bar.
