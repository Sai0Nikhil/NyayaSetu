# NyayaSetu RAG Pipeline — Easy Guide

> **Downloadable Word Document:** [`docs/NyayaSetu_RAG_Pipeline_Explainer.docx`](NyayaSetu_RAG_Pipeline_Explainer.docx)  
> **Review-1 Archive (Frozen Snapshot):** [`docs/review1/`](review1/)

## 1. How to Explain Our RAG Pipeline in 30 Seconds (Plain English)

> *"A regular AI chatbot like Gemini answers legal questions only from memory, so it can guess case numbers or miss exact court documents. **NyayaSetu** uses an **Issue-Routed Supreme Court Hybrid RAG + Citation Graph** pipeline: whether you type or speak in **Telugu, Hindi, or English**, fine-tuned **SraVaani-Legal-IN-v4** transcribes it cleanly, our **Legal Issue Classifier** converts your story into exact Indian statutory categories (instead of guessing from raw words like 'police' or 'money'), searches **11,604 Supreme Court judgments (`2012–2026`, 15 Years)** and **1,867 Indian Bare Act sections** weighted by a **3,638-edge Legal PageRank citation graph**, draws an **interactive draggable Chronology DAG**, reads sections aloud in **Telugu / Hindi / English**, and exports **publication-grade PyMuPDF PDFs** (with Executive Ratio cover sheets prepended onto the **402** authentic `2026` Supreme Court PDFs)."*

---

## 2. Visual Pipeline Flow

```mermaid
flowchart LR
    U["1. User Problem<br/>(Typed or Mic Voice: Te / Hi / En)"] --> VW["2. Voice & Indic Bridge<br/>(SraVaani-Legal-IN-v4 / Faster-Whisper<br/>+ indic_bridge Te/Hi -> Legal En)"]
    VW --> IR["3. Legal Issue Router<br/>(17 Legal Domains: Bribe vs Traffic,<br/>Arrest, Consumer, Contract, Arbitration)"]

    IR --> ST["4A. 1,867 Bare Acts (Statutes First)<br/>(BNS/BNSS/BSA, MV Act, PCA, NI, IT,<br/>Contract, HMA, CPA 2019, Arbitration)"]
    IR --> SC["4B. 11,604 SC Judgments (2012–2026)<br/>(Doc + Holding BGE Vectors + FTS5 RRF<br/>+ 3,638-Edge Legal PageRank Boost)"]

    SC --> TREE["5. Verbatim Dossier, Graph & Enriched PDF<br/>(Pinpoint Order, Cites/Cited-By Inspector,<br/>Chronology DAG, PyMuPDF Story + Raw 2026 PDF)"]
    ST --> TREE
```

---

## 3. Simple Step-by-Step Analogy ("The Digital Law Library")

1. **Step 1 — Clean 15-Year Supreme Court Archive & Citation Graph (`rebuild_sc_15y.py` + `sync_s3_sc.py` + `build_citation_graph.py`):**
   - Synced **11,604 clean Supreme Court judgments (`2012–2026`)** from `s3://indian-supreme-court-judgments` (with **`402` original raw 2026 eSCR PDFs** preserved on disk under `data/cases/raw_pdfs/2026/`) alongside **`1,867` Indian Bare Act provisions**.
   - Extracted **`3,638` directed `Cites` / `Cited By` edges** into `case_citations` and ran 20-iteration damped Legal PageRank (`pagerank_score` up to `4.6151`) so landmark Constitution Benches (e.g., *Lalita Kumari*, *Arnesh Kumar*, *Puttaswamy*, *Shreya Singhal*) rank higher automatically.
2. **Step 2 — Listening in Your Language (`voice-worker` + `SraVaani-Legal-IN-v4`):**
   - Speak or upload audio in **Telugu (`తెలుగు`)**, **Hindi (`हिन्दी`)**, or **Indian English**. **SraVaani-Legal-IN-v4** transcribes speech, [`legal_asr_norm.py`](../shared/nyayasetu_shared/legal_asr_norm.py) restores Indian citations, and [`indic_bridge.py`](../shared/nyayasetu_shared/indic_bridge.py) bridges Telugu/Hindi queries to English archive search.
3. **Step 3 — Understanding the Legal Issue Before Searching (`issue_router.py`):**
   - Raw stories like *"caught without driving licence, charged ₹2,000 on spot without portal receipt"* are classified cleanly into **`public_servant_bribe_demand`** + **`driving_licence_traffic_challan`** (with PC Act Section 8 context) instead of letting `"police"` + `"money"` falsely pull unrelated trap cases.
4. **Step 4 — Two Librarians, Dual Embeddings & Verbatim Ratio Extraction (`search_local_nyayasetu` + `parser.py`):**
   - **Statutes-First** retrieval uses semantic vectors + `statutes_fts` across `1,867` Bare Acts, while **Multi-Query Dense (`BAAI/bge-small-en-v1.5` document + judicial `holding_embeddings.npy`) + SQLite FTS5 RRF + Legal PageRank** pulls the top SC precedents.
   - [`parser.py`](../services/case_engine/parser.py) extracts **Neutral Citations (`YYYY INSC NNN`)**, **What the Court Ordered (Verbatim) + Pinpoint Page**, Counsel submissions vs. Court Ratio, and Chronology DAG nodes.
5. **Step 5 — Instant Dual-Engine Comparison, Hyperlinked Graph & Enriched PDFs:**
   - Switch instantaneously between **NyayaSetu Local AI** and **Gemini** (cached in RAM, `20s` cascade fallback, Zero Key Storage).
   - Click any `Cites` / `Cited By` pill or statutory tag to inspect linked judgments/Bare Acts live, or download enriched **PyMuPDF `Story` PDFs** (with clickable `LINK_URI` citations and a 1-page Executive Ratio Cover Sheet prepended onto original `2026` SC PDFs).
