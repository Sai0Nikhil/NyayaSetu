# NyayaSetu — Voice-Based Indian Moot-Court Mentor & Statute-Grounded Legal AI

**NyayaSetu** is a 100% **Indian-centric** Legal Education AI platform featuring four specialized AI modules, strict Pydantic JSON contracts, JWT RBAC security, and a vibrant *"Color = Legal Voice"* Command Courtroom HUD frontend.

> [!NOTE]
> Designed strictly for **Indian Law** (Constitution of India, **BNS / BNSS / BSA 2023** & legacy **IPC / CrPC / IEA 1872** with `1 July 2024` offence-date routing, plus Indian Supreme Court & High Court precedents). Zero foreign/US law.

---

## Quick Start (Docker Compose Microservices)

1. **Configure API keys (optional for deterministic/offline endpoints, recommended for Module 1/3 Gemini synthesis):**
   ```bash
   cp .env.example .env
   # Add your GEMINI_API_KEY in .env (optional: GROQ_API_KEY, OPENROUTER_API_KEY for fallback)
   ```
2. **Build & launch all 10 containers:**
   ```bash
   docker compose up -d --build
   ```
3. **Open the NyayaSetu Courtroom HUD:**
   - Web UI (via API Gateway, only exposed public port): **`http://localhost/`**
   - Aggregated service health check: **`http://localhost/api/health/all`**

> [!TIP]
> Port `80:8000` is mapped on `api-gateway` in [`docker-compose.yml`](docker-compose.yml) to leave host port `8000` free.

### Demo Login Credentials (Pre-seeded in Auth Service)

| Role | Email | Password | Permissions |
| :--- | :--- | :--- | :--- |
| **Student** | `student@nyayasetu.in` | `Student@2026` | Text/Video/Image mentorship, **Student-Only Audio Viva**, RAG, Custom Transformers, QLoRA Critique |
| **Faculty** | `faculty@nyayasetu.in` | `Faculty@2026` | Read **All Student Viva Scores**, Text/Video/Image, RAG, Transformers, QLoRA Critique (`403` on `/m1/audio`) |
| **Admin** | `admin@nyayasetu.in` | `Admin@2026` | All read/query endpoints + **Manage & Re-ingest RAG Sources** (`/m3/admin/*`) |

---

## Module Architecture & Verified Benchmarks

### Module 1 — Multimodal Indian Legal Mentorship (`services/module1_multimodal`)
Strict Pydantic schemas + structured JSON error handlers ([`errors.py`](shared/nyayasetu_shared/errors.py)), backed by an **N-provider `LLMFallbackRouter`** (`gemini` -> `groq` -> `openrouter` -> `ollama`):
- **Text (`POST /m1/text`):** `{ explanation, applicable_sections[], landmark_case, memory_hook }` with `1 July 2024` IPC/BNS code-era awareness.
- **Audio Viva (`POST /m1/audio` — Student-Only):** Local CPU `faster-whisper` transcription (via `audio-viva-worker`, with Gemini multimodal audio fallback and Phase-2 **IISc SraVaani** hook) + deterministic DB-backed citation verification enriched live via Module 3 (`/m3/verify-citation`) -> `{ transcript, reasoning_score, structure_score, citation_accuracy, feedback[] }`.
- **Video Lecture (`POST /m1/video`):** `ffmpeg` audio extraction + timestamped transcription -> `{ summary, mcqs[{ question, options[], answer, timestamp }] }`.
- **Judgment Page Reader (`POST /m1/image`):** Null-safe OCR/VLM + PyMuPDF text extraction for scanned Indian judgments -> `{ parties[], issue, ratio, final_order }`.

### Module 2 — Custom Indian Legal Transformers (`services/module2_transformers`)
Trained from scratch on **NVIDIA GeForce RTX 3050 6GB Laptop GPU** (`1640.3s` total) using a custom `12,000`-vocab ByteLevel BPE tokenizer built strictly on the MD5 case-ID deduplicated train split (zero judgment leakage across `80/10/10` splits) mined across all `7,030` SC judgments (`ninadn/indian-legal`) and `GSMS-B/Indian-Legal-QA-BNS-BNSS-BSA` (Apache-2.0):

| Model | Architecture & Params | Task | Verified Test Metrics ([`training_report.json`](models/module2/training_report.json)) |
| :--- | :--- | :--- | :--- |
| **Encoder-Only** | BERT-style (`4L, 4H, d=256`, class-weighted, `5,238,304` params) | Classify domain (`constitutional`/`criminal`/`civil`) + tag 29 Indian sections (`303` test cases) | `domain_accuracy = 0.6436`, `domain_macro_f1 = 0.6302`, `provision_accuracy = 0.3102`, `provision_macro_f1 = 0.2706`, `provision_top3_recall = 0.4917` |
| **Decoder-Only** | GPT-style Causal (`6L, 6H, d=384`, `12,991,488` params, weight-tied) | Opposing counsel counter-argument generation (`406` test cases) | `test_loss = 4.8221`, `perplexity = 124.23`, `rougeL`: `0.1856` (`T=0.3`), `distinct_2`: `0.4940 -> 0.8087` |
| **Encoder-Decoder** | Seq2Seq (`4L Enc + 4L Dec, 6H, d=384`, `18,146,816` params) | Summarize judgment into `Issue \| Ratio \| Decision` (`708` test cases) | `test_loss = 3.6535`, `rouge1_f1 = 0.3661`, `rouge2_f1 = 0.0959`, `rougeL_f1 = 0.2542`, `structure_adherence_rate = 0.8333` |

### Module 3 — Statute-Grounded Multi-Format RAG (`services/module3_rag`)
Ingests **all 5 required formats** from `data/corpus/`:
1. **Bare Acts (`JSON`):** Constitution of India, BNS/BNSS/BSA 2023, legacy IPC/CrPC/IEA 1872.
2. **Judgments (`PDF` & `TXT`):** 2-page generated SC judgment PDF (`anuradha_bhasin_2020.pdf`) + 9 SC landmark `.txt` judgments annotated with `[FACTS]`, `[COUNSEL_SUBMISSION_*]`, `[COURT_HOLDING]`, `[FINAL_ORDER]`.
3. **Legal Commentary (`HTML`):** Statutory transition & bail jurisprudence web pages.
4. **Q&A Records (`CSV`):** 180 Apache-2.0 BNS/BNSS/BSA Q&A records (`bns_bnss_bsa_qa.csv`).
5. **Lecture Transcripts (`TXT`):** Timestamped moot procedure lecture transcript.

Evaluated across **60 Indian legal test questions** (50 answerable + 10 out-of-corpus unanswerable; [`module3_ablation_report.json`](data/eval/module3_ablation_report.json)):

| Ablation Mode | Chunks | `Hit@5` | `MRR@5` | Counsel Leakage Rate | Answer Faithfulness | Abstention Accuracy |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `plain_fixed` | 320 | `0.96` | `0.7807` | `0.00` | `0.96` | `0.00` |
| `struc_dense` | 278 | `1.00` | `0.9800` | `0.40` | `1.00` | `0.00` |
| `hybrid_no_filters` | 278 | `1.00` | `0.9900` | `0.36` | `1.00` | `0.00` |
| **`hybrid_full` (Deployed)** | **278** | **`1.00`** | **`1.0000`** | **`0.00`** | **`1.00`** | **`1.00`** |

### Module 4 — Offline `Qwen/Qwen3-1.7B` + 4-bit QLoRA Faculty Critique (`services/module4_finetuned`)
- **Dataset:** [`data/module4/manifest.json`](data/module4/manifest.json) — `258` train / `54` val / `48` held-out test cases across `22` curated Indian legal scenarios (including `4` completely unseen held-out scenarios: Basic Structure, Non-Bijective BNS 152/304/318, Art. 20(3) Selvi, and BSA 26 Khushal Rao).
- **Training:** `4-bit NF4 bfloat16` `Qwen/Qwen3-1.7B` (Apache-2.0) with `QLoRA` (`r=16`, `alpha=32`, 6 epochs cosine LR, all linear projections; `17,432,576` trainable params = `1.0030%`) on RTX 3050 6GB (`1818.7s` total for base benchmark + 6 epochs + fine-tuned benchmark):
  - `train_loss`: `0.9278` -> `0.1209` -> `0.0346` -> `0.0118` -> `0.0023` -> `0.0006`
  - `val_loss`: `0.2170` -> `0.0535` -> `0.0212` -> `0.0056` -> `0.0015` -> `0.0012`
- **Verified Held-Out Benchmark (48 Cases; [`comparison_report.json`](models/module4/comparison_report.json), [`loss_curve.png`](models/module4/loss_curve.png)):**

| Metric | Base `Qwen3-1.7B` (4-bit) | Fine-Tuned `QLoRA` | Delta |
| :--- | :---: | :---: | :---: |
| **JSON Schema Compliance** | `0.2083` (`20.8%`) | **`0.9792` (`97.9%`)** | **`+77.1 pp`** |
| **Faculty Rubric Score MAE** *(lower is better)* | `4.5708` | **`0.9083`** | **`-80.1%`** |
| **Faculty Comment ROUGE-L** | `0.1123` | **`0.4607`** | **`4.10x`** |
| **Missing Precedent Accuracy** | `0.0208` (`2.1%`) | **`0.4792` (`47.9%`)** | **`23.0x`** |

### Phase 2 — Trilingual Indian Legal ASR (`services/sravani_asr`)
Fine-tuned **IISc SraVaani-1.0** (`EncDecHybridRNNTCTCBPEModel`, 448.75M params) on RTX 3050 6GB across **`14.78` hours (`10,137` clips, `98.5%` real human audio)** spanning Indian Supreme Court oral arguments (`kirandevraj/supreme-court-hearings-asr`), Hindi (`google/fleurs` `hi_in`), Telugu (`google/fleurs` `te_in` + speaker-disjoint healthy Control Telugu), and BNS/BNSS/BSA 2023 statutory anchor ([`eval_report.json`](models/sravani_trilingual_v3/eval_report.json)):

| Held-Out Real Benchmark | Base `SraVaani-1.0` WER | **`SraVaani-Legal-IN-v3` Greedy WER** | **`v3` Beam=4 WER** | Exact Match (`Base → v3`) |
| :--- | :---: | :---: | :---: | :---: |
| **SC `gold` (`n=103`, human-verified)** | `40.07%` | **`31.58%`** | **`30.31%`** (`-9.76` pts) | `3.9%` → **`9.7%`** |
| **SC `disjoint` (`n=250`, real court)** | `30.25%` | **`22.96%`** (`-7.29` pts) | — | `6.4% →` **`14.4%`** |
| **Real Hindi `fleurs hi_in` (`n=317`)** | `8.64%` | **`7.80%`** | — | `23.0% →` **`27.1%`** |
| **Real Telugu `fleurs te_in` (`n=350`)** | `19.13%` | **`18.84%`** | — | `15.1% →` **`15.4%`** |
| **Healthy Telugu `spk-disjoint` (`n=300`)** | `26.32%` | **`9.41%`** (`-16.91` pts) | — | `50.0% →` **`76.3%`** |
| **BNS/BNSS/BSA (`n=36`, unseen voices)** | `13.95%` | **`9.71%`** | **`9.71%`** | `5.6% →` **`19.4%`** |

Serve live GPU `SraVaani-Legal-IN-v3` locally and bridge `audio-viva-worker` via `SRAVANI_SERVICE_URL=http://host.docker.internal:8010`:
```bash
SRAVANI_BEAM_SIZE=4 /home/sai-nikhil/Dysthric_1/.venv_nemo/bin/python services/sravani_asr/serve_sravani.py
```

---

## Documentation & Testing

- Architecture & Research Specification: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)
- Project Report & Presentation: [`docs/NyayaSetu_Project_Report.docx`](docs/NyayaSetu_Project_Report.docx), [`docs/NyayaSetu_Presentation.pptx`](docs/NyayaSetu_Presentation.pptx)
- Run automated tests locally (uses in-memory shims cleanly without needing MongoDB/Docker):
  ```bash
  pytest -v
  ```
- Build frontend bundle:
  ```bash
  cd frontend && npm run build
  ```
