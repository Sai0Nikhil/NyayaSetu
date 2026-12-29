# NyayaSetu RAG Pipeline — Easy Guide

> **Downloadable Word Document:** [`docs/NyayaSetu_RAG_Pipeline_Explainer.docx`](NyayaSetu_RAG_Pipeline_Explainer.docx)

## 1. How to Explain Our RAG Pipeline in 30 Seconds (Plain English)

> *"A regular AI chatbot like Gemini answers legal questions only from memory, so it can guess case numbers or miss exact court documents. **NyayaSetu** uses **Retrieval-Augmented Generation (RAG)**: before answering, it searches our own indexed legal library of **7,140 Indian Supreme Court judgments** and **53 Indian Bare Act sections** by both **meaning** (vector embeddings) and **exact section numbers** (FTS5 full-text search), pulls out the real file numbers, judges, lawyers, appeal chains, and holdings without inventing details, and gives you **1-click downloadable PDF/TXT proof** for every case."*

---

## 2. Visual Pipeline Flow

```mermaid
flowchart LR
    U["1. User Question<br/>(Typed Text or Mic Voice)"] --> VW["2. Backend Voice & Query Cleaner<br/>(voice-worker: ffmpeg + Faster-Whisper<br/>+ legal_asr_norm citation restorer)"]
    VW --> EMB["3. Query Encoder<br/>(BAAI/bge-small-en-v1.5 384-d Vector<br/>+ Exact Section Code Extractor)"]

    EMB --> SC["4A. 7,140 SC Judgments Index<br/>(0.78 Cosine Sim + 0.22 FTS5<br/>+ 0.09 Section Boost · cutoff >= 0.57)"]
    EMB --> ST["4B. 53 Indian Bare Acts Index<br/>(BNS/BNSS/BSA, MV Act, PCA,<br/>IPC/CrPC, Constitution · Cosine Sim)"]

    SC --> PARSE["5. Deterministic Dossier Parser<br/>(File No, Year, Judge, Parties,<br/>Counsel, Forwardings, Holdings)"]
    ST --> OUT
    PARSE --> OUT["6. Grounded Response UI<br/>(Statutes + Case Cards +<br/>PDF/TXT Download + Read Aloud)"]
```

---

## 3. Simple Step-by-Step Analogy ("The Digital Law Library")

1. **Step 1 — Building the Law Library (Offline Once):**
   - [`build_case_index.py`](../services/case_engine/build_case_index.py) and [`update_statutes_and_clean.py`](../services/case_engine/update_statutes_and_clean.py) organize **`7,140` Supreme Court judgments** (`7,130` archival cases from `ninadn/indian-legal` + `10` curated modern landmark rulings) and **`53` Indian Bare Act provisions** into SQLite FTS5 (`sc_cases.sqlite`) + `float16` `BAAI/bge-small-en-v1.5` embeddings (`sc_embeddings.npy`, `statute_embeddings.npy`).
2. **Step 2 — Listening & Cleaning Your Problem (On the Backend):**
   - If you use **Record Voice** or **Audio File**, the browser sends raw audio to `POST /api/search/voice` -> [`services/audio_viva_worker/main.py`](../services/audio_viva_worker/main.py) (`ffmpeg` noise filtering + offline **Faster-Whisper Small INT8** or **IISc SraVaani-Legal-IN-v3**) -> [`legal_asr_norm.py`](../shared/nyayasetu_shared/legal_asr_norm.py) restores Indian case/section names and trims conversational filler (`"actually"`, `"uh"`, `"spot"`).
3. **Step 3 — Two Librarians Searching Together (Hybrid Retrieval):**
   - **Librarian 1 (Semantic / Meaning Search):** `BAAI/bge-small-en-v1.5` dot product finds cases that match the *situation* even when exact legal words differ (`0.78` weight in [`search_local_nyayasetu`](../services/case_engine/main.py)).
   - **Librarian 2 (Exact Legal Code Search):** SQLite FTS5 + exact section matching catches statutory numbers like `498A`, `35`, `181`, `200`, or `Article 21` (`0.22` weight + `0.09` code boost).
4. **Step 4 — Quality Gate (No Random Junk):**
   - Cases below the semantic threshold (`sim < max(0.57, top_sim - 0.032)`) are filtered out instead of padding unrelated rulings.
5. **Step 5 — Honest Extraction & Downloadable Proof:**
   - [`parser.py`](../services/case_engine/parser.py) extracts real File Numbers, Judges, Counsel, Years, and Lower-Court Forwardings (`null` if missing in text — never guessed) and [`main.py`](../services/case_engine/main.py) generates real `.pdf` (`PyMuPDF`) and `.txt` judgment files on click.

---

## 4. Real Example to Show in Your Demo

- **Voice / Text Problem:** *"Police caught me without a driving license, charged ₹2,000 on spot, and never entered a complaint on the portal."*
- **What NyayaSetu RAG Finds (~122 ms):**
  - **Statutes:** `Section 7 Prevention of Corruption Act 1988` (unrecorded spot cash), `Section 200 Motor Vehicles Act 1988` (official e-challan receipt & portal entry required for spot compounding), `Section 3 & 181 MV Act` (driving without licence), `Section 130 & 177 MV Act`.
  - **Supreme Court Cases:** *Arnesh Kumar v. State of Bihar* (`Criminal Appeal No. 1277 of 2014`), *Civil Appeal No. 2183 of 1988* (driving without licence), *Criminal Appeal No. 211 of 1974* (Prevention of Corruption Act), and *Criminal Appeal No. 208 of 1978* (public servant demanding unauthorized money) — each with **Download PDF** & **Read Aloud**.

---

## 5. Structural RAG Evaluation Benchmark ([`module3_ablation_report.json`](../data/eval/module3_ablation_report.json))

Tested on `60` Indian legal questions (`50` answerable + `10` out-of-corpus unanswerable):

| Ablation Mode | `Hit@5` | `MRR@5` | Counsel Leakage | Answer Faithfulness | Abstention Acc |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `plain_fixed` | `0.96` | `0.7807` | `0.00` | `0.96` | `0.00` |
| `struc_dense` | `1.00` | `0.9800` | `0.40` | `1.00` | `0.00` |
| `hybrid_no_filters` | `1.00` | `0.9900` | `0.36` | `1.00` | `0.00` |
| **`hybrid_full`** | **`1.00`** | **`1.0000`** | **`0.00`** | **`1.00`** | **`1.00`** |
