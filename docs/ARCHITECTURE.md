# NyayaSetu Architecture & Research Design

**NyayaSetu** (*Voice-Based Moot-Court Mentor for Law Students with Statute-Grounded Answers and Judgment Page Reading*) is a 100% **Indian-centric** Legal Education AI & Research Platform built across four modular NLP/Multimodal pipelines, shared JWT RBAC security, and containerized microservices.

## 1. System Topology (Docker Microservices)

Only `api-gateway` binds a public host port (`80:8000` in [`docker-compose.yml`](../docker-compose.yml)); all other services communicate exclusively over the isolated `nyaya_private` bridge network.

```mermaid
flowchart LR
    User["Law Student / Faculty / Admin (Browser)"] -->|HTTP :80| GW["api-gateway (:8000)"]

    subgraph nyaya_private["Private Docker Network (nyaya_private)"]
        GW -->|/| FE["frontend (React + Vite + Nginx :80)"]
        GW -->|/api/auth/*| AUTH["auth-service (:8001)"]
        GW -->|/api/m1/*| M1["module1-service (:8002)"]
        GW -->|/api/m2/*| M2["module2-service (:8003)"]
        GW -->|/api/m3/*| M3["module3-service (:8004)"]
        GW -->|/api/m4/*| M4["module4-service (:8005)"]

        M1 -->|/transcribe| ASR["audio-viva-worker (:8006)"]
        M1 -->|/m3/verify-citation| M3
        M1 -->|viva_scores| MONGO["mongodb (:27017)"]
        AUTH -->|users & refresh_tokens| MONGO
        M3 -->|vectors| CHROMA["chromadb 1.5.9 (:8000)"]
        M4 -->|HF cache| HFVOL["hf_cache volume"]
    end

    M1 -.->|N-Provider Fallback| EXT["LLMFallbackRouter (Gemini -> Groq -> OpenRouter -> Ollama)"]
    M3 -.->|Grounded Synthesis| EXT
```

## 2. Core Research Pillars & Unifying Contributions

1. **Voice-Pure Structural Chunking (`StrucChunk` + Speaker-Role Filtering)**
   - Legal judgments blend binding court rulings with opposing counsel arguments, lower-court recitals, and statutory extracts.
   - [`services/module3_rag/chunker.py`](../services/module3_rag/chunker.py) parses `[FACTS]`, `[COUNSEL_SUBMISSION_*]`, `[LOWER_COURT]`, `[COURT_HOLDING]`, `[RATIO_DECIDENDI]`, and `[FINAL_ORDER]` along Indian section/proviso boundaries (`Section` / `Article` / `Proviso` / `Explanation`), isolating losing counsel submissions (`counsel_leakage_rate = 0.0` under `hybrid_full`).
2. **Temporal Code-Era Crosswalk (`1 July 2024` Offence-Date Routing)**
   - Pre-`2024-07-01` offences route to **IPC 1860 / CrPC 1973 / Indian Evidence Act 1872**; post-`2024-07-01` offences route to **BNS 2023 / BNSS 2023 / BSA 2023**, including non-bijective transitions (`Section 152 BNS` vs `Section 124A IPC`, `Section 103 BNS` vs `Section 302 IPC`, `Section 63 BSA` vs `Section 65B IEA`).
3. **Deterministic Citation Verification & Two-Signal Abstention**
   - Oral viva (`Module 1`) scores `citation_accuracy` deterministically via [`citations.py`](../services/module1_multimodal/citations.py) enriched live by Module 3's `/m3/verify-citation` endpoint—never LLM-guessed.
   - [`services/module3_rag/verifier.py`](../services/module3_rag/verifier.py) enforces two-signal retrieval abstention (`sim >= 0.675` and `(overlap >= 0.22 or bm25_raw >= 12.4)`) plus post-generation citation checking so out-of-corpus queries deterministically return `"not found in sources"`.
4. **Two-Phase Compute & Extensibility Roadmap**
   - **Phase 1 (Current — 6 GB RTX 3050 + CPU Inference):** Keeps embeddings (`FastEmbed BAAI/bge-small-en-v1.5` CPU) and ASR (`faster-whisper` CPU) off VRAM so custom Transformer training (Module 2) and 4-bit QLoRA (Module 4 `Qwen/Qwen3-1.7B`) fit comfortably in 6 GB VRAM.
   - **Phase 2 (Implemented & Extensible — Trilingual Legal ASR + Institutional GPU Scale):** [`SraVaaniASRProvider`](../services/audio_viva_worker/main.py) supports both HTTP bridging (`SRAVANI_SERVICE_URL` → [`serve_sravani.py`](../services/sravani_asr/serve_sravani.py)) and direct local NeMo inference with **IISc SraVaani-Legal-IN-v3** (`14.78h` real Supreme Court + Hindi + Telugu + BNS adaptation, paired with [`legal_asr_norm.py`](../shared/nyayasetu_shared/legal_asr_norm.py)), while `MODULE4_BASE_MODEL` allows swapping `Qwen/Qwen3-1.7B` for larger Indic/legal base models (`7B–14B`) without changing API contracts.

## 3. Security & RBAC Matrix

Implemented in [`shared/nyayasetu_shared/auth.py`](../shared/nyayasetu_shared/auth.py) and [`services/auth_service/main.py`](../services/auth_service/main.py) using Argon2id password hashing and HS256 JWT (`access` 30m + `refresh` 7d tokens):

| Endpoint Group | `student` | `faculty` | `admin` | Unauthenticated |
| :--- | :---: | :---: | :---: | :---: |
| `/m1/text`, `/m1/video`, `/m1/image` | ✅ | ✅ | ✅ | ❌ `401` |
| `/m1/audio`, `/m1/viva/my-scores` | ✅ | ❌ `403` | ❌ `403` | ❌ `401` |
| `/m1/viva/scores` | ❌ `403` | ✅ | ✅ | ❌ `401` |
| `/m2/*`, `/m3/query`, `/m3/sources`, `/m3/verify-citation`, `/m4/*` | ✅ | ✅ | ✅ | ❌ `401` |
| `/m3/admin/reingest`, `/m3/admin/sources` | ❌ `403` | ❌ `403` | ✅ | ❌ `401` |
