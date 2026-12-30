# NyayaSetu RAG Pipeline — Easy Guide

> **Downloadable Word Document:** [`docs/NyayaSetu_RAG_Pipeline_Explainer.docx`](NyayaSetu_RAG_Pipeline_Explainer.docx)

## 1. How to Explain Our RAG Pipeline in 30 Seconds (Plain English)

> *"A regular AI chatbot like Gemini answers legal questions only from memory, so it can guess case numbers or miss exact court documents. **NyayaSetu** uses an **Issue-Routed Hybrid RAG** pipeline: whether you type or speak in **Telugu, Hindi, or English**, fine-tuned **SraVaani AI** transcribes it cleanly, our **Legal Issue Classifier** converts your story into exact Indian statutory categories (instead of guessing from raw words like 'police' or 'money'), searches **16,472 Supreme Court judgments (`1948–2026`)** and **53 Indian Bare Act sections** using both vector meaning and SQLite FTS5 keyword rank fusion, reranks & filters mismatches, draws an **interactive 4-node Case Chronology Tree**, reads sections aloud in **Telugu / Hindi / English**, and gives you **1-click downloadable PDF/TXT proof**."*

---

## 2. Visual Pipeline Flow

```mermaid
flowchart LR
    U["1. User Problem<br/>(Typed or Mic Voice: Te / Hi / En)"] --> VW["2. Voice & Indic Bridge<br/>(SraVaani-Legal-IN-v3 GPU / Faster-Whisper<br/>+ indic_bridge Te/Hi -> Legal En)"]
    VW --> IR["3. Legal Issue Router<br/>(Deterministic + Semantic Issue Map<br/>e.g. Bribe vs Traffic vs Arrest -> Exclusions)"]

    IR --> ST["4A. 53 Bare Acts (Statutes First)<br/>(BNS/BNSS/BSA, MV Act, PCA,<br/>NI Act, IT Act, Constitution)"]
    IR --> SC["4B. 16,472 SC Judgments (1948–2026)<br/>(Multi-Query BGE-small + FTS5 RRF<br/>+ Holding Rerank & Exclusion Gate)"]

    SC --> TREE["5. Dossier Parser & Case Tree<br/>(Metadata, Holdings, Chronology DAG,<br/>PDF/TXT + Telugu MMS-TTS Read Aloud)"]
    ST --> TREE
```

---

## 3. Simple Step-by-Step Analogy ("The Digital Law Library")

1. **Step 1 — Building & Daily Syncing the Library (`build_case_index.py` + `sync_s3_sc.py`):**
   - Combines `7,130` historical Supreme Court cases + `10` curated landmark judgments + **`9,332` official 2015–2026 eSCR PDFs** synced from `s3://indian-supreme-court-judgments` (`metadata.parquet` + `english.tar` + incremental `part-*.tar` deltas via `./scripts/sync_sc_daily.sh`), alongside **`53` Indian Bare Act provisions**.
2. **Step 2 — Listening in Your Language (`voice-worker` + `SraVaani-Legal-IN-v3`):**
   - Speak or upload audio in **Telugu (`తెలుగు`)**, **Hindi (`हिन्दी`)**, or **Indian English**. **SraVaani-Legal-IN-v3** transcribes speech in ~90 ms on GPU, [`legal_asr_norm.py`](../shared/nyayasetu_shared/legal_asr_norm.py) restores Indian citations, and [`indic_bridge.py`](../shared/nyayasetu_shared/indic_bridge.py) preserves native script while translating legal intent for English archive search.
3. **Step 3 — Understanding the Legal Issue Before Searching (`issue_router.py`):**
   - Raw stories like *"caught without driving licence, charged ₹2,000 on spot without portal receipt"* are classified cleanly into **`public_servant_bribe_demand`** + **`driving_licence_traffic_challan`** (plus the PC Act Section 8 7-day safeguard alert) instead of letting `"police"` + `"money"` falsely pull unrelated trap cases.
4. **Step 4 — Two Librarians + Strict Reranking (`search_local_nyayasetu`):**
   - **Statutes-First** retrieval surfaces the exact Bare Acts (`Section 7 PCA`, `Section 200 MV Act`, `Section 3/181 MV Act`), while **Multi-Query Dense (`BAAI/bge-small-en-v1.5`) + SQLite FTS5 RRF** pulls candidate judgments, strips topic exclusions, and reranks by title/section/holding alignment.
5. **Step 5 — Honest Proof, Interactive Tree & Telugu Read Aloud:**
   - Every judgment renders a draggable **Supreme Court Chronology Tree**, downloadable `.pdf`/`.txt` proof, and **Read Aloud** in **English, తెలుగు (`facebook/mms-tts-tel` ~94 ms local VITS), or हिन्दी (`edge-tts`)**.
