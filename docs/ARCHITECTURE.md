# NyayaSetu Architecture Specification

**NyayaSetu** is a 100% **Indian-centric** Court Case Finder and Multilingual Legal AI platform combining an issue-routed **11,604-Judgment Supreme Court Case Engine (`2012–2026`, 15 Years) & 1,867-Provision Bare Acts**, **LegalStreet-inspired Verbatim Order + Pinpoint Page & Neutral Citation cards**, an **Interactive Chronological Case Tree**, **Trilingual Voice ASR + Open-Source Telugu TTS**, and **Gemini (`20s` multi-model fallback)** cloud comparison.

## 1. System Topology (Docker Compose Microservices)

Only `api-gateway` binds public host port `80:8000` in [`docker-compose.yml`](../docker-compose.yml); internal services communicate over the isolated `nyaya_private` bridge network, while `case-engine` bind-mounts `./data/cases:/app/data/cases` for live incremental S3 sync without image rebuilds.

```mermaid
flowchart LR
    User["User Browser (Landing / Auth / Case Finder + DAG Tree)"] -->|HTTP :80| GW["api-gateway (:8000)"]

    subgraph nyaya_private["Private Docker Network (nyaya_private)"]
        GW -->|/| FE["frontend (React + Vite + Nginx :80)"]
        GW -->|/api/auth/*| AUTH["auth-service (:8001)"]
        GW -->|/api/search/*, /api/cases/*, /api/corpus/*| CE["case-engine (:8004)"]
        GW -->|/api/voice/*| VW["voice-worker (:8006)"]

        AUTH -->|Argon2id users| MONGO["mongodb (:27017)"]
        CE -->|Audio /transcribe| VW
        CE -->|Bind Mount ./data/cases| DB["sc_cases.sqlite + sc/holding/statute vectors + raw_pdfs/2026/ (11,604 SC · 1,867 Acts)"]
    end

    VW -.->|GPU Bridge :8010| SRV["SraVaani-Legal-IN (te/hi/en ASR) + mms-tts-tel / edge-tts"]
    CE -.->|20s Timeout + Fallback Cascade| GEM["Google Gemini (3.5-flash-lite -> 2.5 -> 2.0)"]
    S3["AWS Open Data S3 (indian-supreme-court-judgments)"] -.->|rebuild_sc_15y.py + sync_s3_sc.py| DB
```

## 2. Core Components

1. **Public Auth Service ([`services/auth_service/main.py`](../services/auth_service/main.py))**
   - Supports open account registration (`POST /auth/signup`), login (`POST /auth/login`), refresh rotation (`POST /auth/refresh`), and identity checks (`GET /auth/me`) using Argon2id password hashing in MongoDB and HS256 JWT tokens ([`shared/nyayasetu_shared/auth.py`](../shared/nyayasetu_shared/auth.py)).

2. **Issue-Routed 15-Year Supreme Court Case Engine ([`services/case_engine/`](../services/case_engine/main.py))**
   - **Clean 15-Year SC S3 Corpus ([`rebuild_sc_15y.py`](../services/case_engine/rebuild_sc_15y.py), [`sync_s3_sc.py`](../services/case_engine/sync_s3_sc.py), [`upgrade_corpus_intelligence.py`](../services/case_engine/upgrade_corpus_intelligence.py)):** Prunes noisy pre-2012 archival texts and HC orders to keep **`11,604` Supreme Court rulings (`2012–2026`)** synced from `s3://indian-supreme-court-judgments`, stores **`402` original raw 2026 eSCR PDFs** visibly under `data/cases/raw_pdfs/2026/`, and indexes **`1,867` Indian Bare Act provisions** into `sc_cases.sqlite` (FTS5 `cases_fts` + `statutes_fts`), `sc_embeddings.npy`, `holding_embeddings.npy`, and `statute_embeddings.npy`.
   - **Legal Issue Router ([`issue_router.py`](../services/case_engine/issue_router.py)):** Classifies raw English, Telugu, and Hindi user stories across 17 structured legal issues (`public_servant_bribe_demand`, `driving_licence_traffic_challan`, `arbitrary_arrest_no_notice`, `cheque_dishonour_138`, `consumer_deficiency_dispute`, `contract_breach_damages`, `arbitration_dispute`, `matrimonial_divorce_maintenance`, `police_fir_refusal`, etc.) before holding reranking and grounded legal brief synthesis.
   - **LegalStreet-Inspired Dossier & Pinpoint Extractor ([`parser.py`](../services/case_engine/parser.py)):** Extracts Copyable Neutral Citations (`YYYY INSC NNN`), **`verbatim_order`** (`What the Court Ordered`) + **`verbatim_order_page`** (`Judgment, Page N`), **`authorities_cited`**, Judges, Parties, Counsel, Forwardings, separated **`state_submission`**, and `chronology` DAG nodes.
   - **Bidirectional Citation Graph & Legal PageRank ([`build_citation_graph.py`](../services/case_engine/build_citation_graph.py)):** Indexes **3,638** directed `Cites` / `Cited By` edges in `case_citations`, computes 20-iteration damped PageRank (`pagerank_score`) for authority reranking, and serves hyperlinked dossiers (`GET /cases/{case_id}`) and Bare Act lookups (`GET /statutes/lookup?q=...`).
   - **Gemini Cloud Comparison (20s Fallback Cascade + Zero Key Storage):** Browser-RAM-only API key header forwarded per-request across an automatic fallback sequence (`gemini-3.5-flash-lite` → `gemini-2.5-flash-lite` → `gemini-2.5-flash` → `gemini-2.0-flash` → dynamic `models.list()`) with strict 20-second per-model timeout and detailed `fallback_trace`.
   - **Enriched PDF Downloads:** `GET /cases/{case_id}/download?format=pdf|txt` generates styled PyMuPDF `Story` PDFs with a Pine/Marigold masthead, metadata table, verbatim order box, clickable `Cites`/`Cited By` URI annotations, and prepends the Executive Ratio Cover Sheet onto raw `2026` eSCR PDFs (`?raw=true` for bare scan).

3. **Trilingual Voice ASR & Multilingual Read-Aloud ([`services/audio_viva_worker/main.py`](../services/audio_viva_worker/main.py) + [`services/sravani_asr/serve_sravani.py`](../services/sravani_asr/serve_sravani.py))**
   - **ASR Cascade (`iisc_sravani → faster_whisper → gemini_audio`):** Routes audio first to host GPU fine-tuned **SraVaani-Legal-IN** (`en`, `te`, `hi`, ~90 ms warm CUDA inference), detects Unicode script via [`indic_bridge.py`](../shared/nyayasetu_shared/indic_bridge.py), restores spoken Indian legal citations, and bridges Telugu/Hindi queries to English case search.
   - **TTS (`POST /tts`):** Translates legal summaries/statutes/holdings to Telugu or Hindi and synthesizes audio via open-source offline **`facebook/mms-tts-tel`** (~94 ms VITS WAV with Telugu number/acronym normalization) or lightweight `edge-tts` (`te-IN`, `hi-IN`, `en-IN`).

4. **Frontend ([`frontend/src/`](../frontend/src/App.tsx))**
   - Editorial Pine (`#16352F`), Maroon (`#5F1527`), Warm Stone (`#F6F4EC`), Parchment (`#F6F1E3`), and Marigold (`#FDB72E`) theme with copyable Neutral Citation pills, Verbatim Court Order + Pinpoint Page cards, draggable/touch [`CaseChronologyTree.tsx`](../frontend/src/components/CaseChronologyTree.tsx), voice language selector, Zero Key Storage assurance, and 3-language Read Aloud pill bar.
