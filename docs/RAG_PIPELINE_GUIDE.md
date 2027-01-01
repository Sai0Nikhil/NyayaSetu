# NyayaSetu RAG Pipeline — Easy Guide

> **Downloadable Word Document:** [`docs/NyayaSetu_RAG_Pipeline_Explainer.docx`](NyayaSetu_RAG_Pipeline_Explainer.docx)

## 1. How to Explain Our RAG Pipeline in 30 Seconds (Plain English)

> *"A regular AI chatbot like Gemini answers legal questions only from memory, so it can guess case numbers or miss exact court documents. **NyayaSetu** uses an **Issue-Routed Multi-Court Hybrid RAG** pipeline: whether you type or speak in **Telugu, Hindi, or English**, fine-tuned **SraVaani AI** transcribes it cleanly, our **Legal Issue Classifier** converts your story into exact Indian statutory categories (instead of guessing from raw words like 'police' or 'money'), searches **17,372 Supreme Court & State High Court judgments (`1948–2026`: 16,472 SC + 900 HC)** and **1,867 Indian Bare Act sections** with **Article 141 precedent ranking** and **State Govt Stand separation**, draws an **interactive branching Cross-Court Case Chronology DAG**, reads sections aloud in **Telugu / Hindi / English**, and gives you **1-click downloadable PDF/TXT proof**."*

---

## 2. Visual Pipeline Flow

```mermaid
flowchart LR
    U["1. User Problem<br/>(Typed or Mic Voice: Te / Hi / En)"] --> VW["2. Voice & Indic Bridge<br/>(SraVaani-Legal-IN-v3 GPU / Faster-Whisper<br/>+ indic_bridge Te/Hi -> Legal En)"]
    VW --> IR["3. Legal Issue Router<br/>(17 Legal Domains: Bribe vs Traffic,<br/>Arrest, Consumer, Contract, Arbitration)"]

    IR --> ST["4A. 1,867 Bare Acts (Statutes First)<br/>(BNS/BNSS/BSA, MV Act, PCA, NI, IT,<br/>Contract, HMA, CPA 2019, Arbitration)"]
    IR --> SC["4B. 17,372 SC + HC Judgments (1948–2026)<br/>(Doc + Holding BGE Vectors + FTS5 RRF<br/>+ Art. 141 Precedent Weight & Jurisdiction Filter)"]

    SC --> TREE["5. Grounded Brief & Branching DAG<br/>(Court Holding vs State Stand, Matter Lineage,<br/>PDF/TXT + Telugu MMS-TTS Read Aloud)"]
    ST --> TREE
```

---

## 3. Simple Step-by-Step Analogy ("The Digital Law Library")

1. **Step 1 — Building & Syncing Supreme + High Court Libraries (`build_case_index.py` + `sync_s3_sc.py` + `sync_s3_hc.py` + `upgrade_corpus_intelligence.py`):**
   - Combines `7,130` historical Supreme Court cases + `10` curated landmark judgments + `9,332` official 2015–2026 eSCR PDFs (`s3://indian-supreme-court-judgments`) + **`900` 2026 State High Court orders** across Telangana (`taphc`), Andhra Pradesh (`aphc`), and Madras-Madurai (`mdubench`) (`s3://indian-high-court-judgments`), alongside **`1,867` Indian Bare Act provisions** across 12 Central Acts, Constitution Articles, and IPC/CrPC/IEA crosswalks.
2. **Step 2 — Listening in Your Language (`voice-worker` + `SraVaani-Legal-IN-v3`):**
   - Speak or upload audio in **Telugu (`తెలుగు`)**, **Hindi (`हिन्दी`)**, or **Indian English**. **SraVaani-Legal-IN-v3** transcribes speech in ~90 ms on GPU, [`legal_asr_norm.py`](../shared/nyayasetu_shared/legal_asr_norm.py) restores Indian citations, and [`indic_bridge.py`](../shared/nyayasetu_shared/indic_bridge.py) preserves native script while translating legal intent for English archive search.
3. **Step 3 — Understanding the Legal Issue Before Searching (`issue_router.py`):**
   - Raw stories like *"caught without driving licence, charged ₹2,000 on spot without portal receipt"* are classified cleanly into **`public_servant_bribe_demand`** + **`driving_licence_traffic_challan`** (plus the PC Act Section 8 7-day safeguard alert) instead of letting `"police"` + `"money"` falsely pull unrelated trap cases.
4. **Step 4 — Two Librarians, Holding Vectors, Jurisdiction Hierarchy & State Stand Separation (`search_local_nyayasetu` + `parser.py`):**
   - **Statutes-First** retrieval uses semantic vectors + `statutes_fts` across `1,867` Bare Acts, while **Multi-Query Dense (`BAAI/bge-small-en-v1.5` document + judicial `holding_embeddings.npy`) + SQLite FTS5 RRF** pulls candidate SC/HC judgments, prioritizes Supreme Court (`Article 141`) precedent over regional HC orders unless filtered to High Courts/State, separates **`state_submission`** from binding **`Court Holdings & Ratio`**, and synthesizes a fact-grounded legal brief.
5. **Step 5 — Honest Proof, Branching Cross-Court Tree & Telugu Read Aloud:**
   - Linked matters (`matter_proceedings`) render a draggable **Cross-Court Matter Lineage DAG** (`parent_id` branches across High Court and Supreme Court), downloadable `.pdf`/`.txt` proof, and **Read Aloud** in **English, తెలుగు (`facebook/mms-tts-tel` ~94 ms local VITS), or हिन्दी (`edge-tts`)**.
