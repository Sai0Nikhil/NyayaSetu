"""NyayaSetu Case Engine: Dual-Engine Indian Legal Case Finder (NyayaSetu Local AI vs. Gemini) & Judgment Downloader."""

from __future__ import annotations

import json
import os
import re
import sqlite3
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Optional

import fitz
import httpx
import numpy as np
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Query, Response, UploadFile, status
from fastembed import TextEmbedding

from nyayasetu_shared.auth import CurrentUser, get_current_user
from nyayasetu_shared.errors import register_json_error_handlers
from nyayasetu_shared.indic_bridge import (
    clean_multilingual_spoken_query,
    detect_script_language,
    translate_legal_text,
)
from nyayasetu_shared.legal_asr_norm import restore_legal_citations
from nyayasetu_shared.schemas import (
    CaseSearchRequest,
    CaseSearchResponse,
    ChronologyStep,
    CorpusStatsResponse,
    CourtCaseDossier,
    StatuteMatch,
)
from services.case_engine.issue_router import ISSUE_CATALOG, LegalIssueSpec, route_legal_issues
from services.case_engine.parser import build_chronology_steps

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.getenv("CASES_DATA_DIR", str(ROOT / "data" / "cases")))
SQLITE_PATH = DATA_DIR / "sc_cases.sqlite"
EMB_PATH = DATA_DIR / "sc_embeddings.npy"
IDS_PATH = DATA_DIR / "sc_case_ids.json"
STAT_EMB_PATH = DATA_DIR / "statute_embeddings.npy"
STAT_IDS_PATH = DATA_DIR / "statute_ids.json"
EMBED_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")

_STOPWORDS = frozenset(
    {
        "the", "and", "for", "with", "that", "this", "from", "have", "having", "what", "which", "who",
        "when", "where", "how", "about", "into", "under", "was", "were", "are", "is", "can",
        "you", "my", "our", "case", "court", "law", "legal", "please", "tell", "find", "give",
        "problem", "issue", "related", "indian", "india", "someone", "person", "actually", "caught",
        "only", "than", "then", "they", "them", "there", "here", "been", "being", "left", "portal",
        "anything", "something", "nothing", "asking", "doing", "things", "like", "spot", "rupees",
        "charged", "registered", "police", "order", "ordered", "mic", "without", "not",
    }
)


class CaseStore:
    def __init__(self) -> None:
        self.conn: sqlite3.Connection | None = None
        self.embeddings: np.ndarray | None = None
        self.case_ids: list[str] = []
        self.statute_embeddings: np.ndarray | None = None
        self.statute_ids: list[str] = []
        self.issue_proto_embeddings: np.ndarray | None = None
        self.embedder: TextEmbedding | None = None
        self.total_judgments: int = 0
        self.total_statutes: int = 0
        self.years_covered: str = "1948–2026"

    def load(self) -> None:
        if not SQLITE_PATH.exists():
            raise RuntimeError(f"Case index not found at {SQLITE_PATH}. Run build_case_index.py first.")
        self.conn = sqlite3.connect(SQLITE_PATH, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row

        cur = self.conn.execute("SELECT COUNT(*), MIN(judgment_year), MAX(judgment_year) FROM cases")
        cnt, y_min, y_max = cur.fetchone()
        self.total_judgments = int(cnt or 0)
        if y_min and y_max:
            self.years_covered = f"{y_min}–{y_max}"

        self.total_statutes = int(self.conn.execute("SELECT COUNT(*) FROM statutes").fetchone()[0] or 0)

        if EMB_PATH.exists() and IDS_PATH.exists():
            self.embeddings = np.load(EMB_PATH).astype(np.float32)
            self.case_ids = json.loads(IDS_PATH.read_text(encoding="utf-8"))
        if STAT_EMB_PATH.exists() and STAT_IDS_PATH.exists():
            self.statute_embeddings = np.load(STAT_EMB_PATH).astype(np.float32)
            self.statute_ids = json.loads(STAT_IDS_PATH.read_text(encoding="utf-8"))
        self.embedder = TextEmbedding(model_name=EMBED_MODEL)
        proto_vecs = np.asarray(
            list(self.embedder.embed([spec.prototype for spec in ISSUE_CATALOG])),
            dtype=np.float32,
        )
        pnorms = np.linalg.norm(proto_vecs, axis=1, keepdims=True)
        pnorms[pnorms == 0] = 1.0
        self.issue_proto_embeddings = proto_vecs / pnorms

    def close(self) -> None:
        if self.conn is not None:
            self.conn.close()
            self.conn = None


store = CaseStore()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    if os.getenv("CASE_ENGINE_SKIP_LOAD", "false").lower() != "true":
        store.load()
    yield
    store.close()


app = FastAPI(title="NyayaSetu Case Engine", version="0.2.0", lifespan=lifespan)
register_json_error_handlers(app)


def _tokenize_query(text: str) -> list[str]:
    raw = re.findall(r"[A-Za-z0-9]{2,}", text.lower())
    out: list[str] = []
    seen: set[str] = set()
    for tok in raw:
        if tok not in _STOPWORDS and tok not in seen and not (tok.isdigit() and int(tok) > 600):
            seen.add(tok)
            out.append(tok)
    return out[:14]


def _embed_texts(texts: list[str]) -> np.ndarray | None:
    if store.embedder is None or not texts:
        return None
    vecs = np.asarray(list(store.embedder.embed(texts)), dtype=np.float32)
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return vecs / norms


def _embed_query(query: str) -> np.ndarray | None:
    mat = _embed_texts([query])
    return mat[0] if mat is not None and len(mat) > 0 else None


def _match_statutes(
    conn: sqlite3.Connection,
    query: str,
    q_vec: np.ndarray | None = None,
    matched_issues: list[LegalIssueSpec] | None = None,
    limit: int = 5,
) -> list[StatuteMatch]:
    tokens = _tokenize_query(query)
    q_nums = set(re.findall(r"\b\d+[a-z]?\b", query.lower()))
    token_res = [(t, re.compile(rf"\b{re.escape(t)}\b")) for t in tokens]
    issue_kws = [kw for iss in (matched_issues or []) for kw in iss.statute_keywords]

    # Prefer semantic similarity when statute_embeddings.npy is loaded
    if q_vec is not None and store.statute_embeddings is not None and len(store.statute_embeddings) > 0:
        ssims = store.statute_embeddings @ q_vec
        rows_by_id = {
            r["statute_id"]: r
            for r in conn.execute("SELECT statute_id, section, act_name, title, summary, era, search_blob FROM statutes").fetchall()
        }
        scored_sem: list[tuple[float, sqlite3.Row]] = []
        for idx, sid in enumerate(store.statute_ids):
            r = rows_by_id.get(sid)
            if r is None:
                continue
            sim = float(ssims[idx])
            sec_low = r["section"].lower()
            blob = r["search_blob"]
            lex_bonus = 0.03 * sum(1 for _, pat in token_res if pat.search(blob))
            sec_bonus = 0.12 * sum(1 for n in q_nums if re.search(rf"\b{re.escape(n)}\b", sec_low))
            issue_bonus = 0.14 * sum(1 for kw in issue_kws if kw in blob or kw in sec_low)
            total = sim + lex_bonus + sec_bonus + issue_bonus
            if sim >= 0.56 or sec_bonus > 0 or lex_bonus >= 0.09 or issue_bonus > 0:
                scored_sem.append((total, r))
        scored_sem.sort(key=lambda x: x[0], reverse=True)
        if scored_sem:
            return [
                StatuteMatch(
                    section=r["section"],
                    act_name=r["act_name"],
                    title=r["title"],
                    summary=r["summary"],
                    era=r["era"],
                )
                for _, r in scored_sem[:limit]
            ]

    if not tokens and not issue_kws:
        return []
    rows = conn.execute("SELECT section, act_name, title, summary, era, search_blob FROM statutes").fetchall()
    scored: list[tuple[float, sqlite3.Row]] = []
    for r in rows:
        blob = r["search_blob"]
        sec_low = r["section"].lower()
        title_low = r["title"].lower()
        hits = sum(1.0 for _, pat in token_res if pat.search(blob))
        title_hits = sum(1.5 for _, pat in token_res if pat.search(title_low))
        iss_hits = sum(2.5 for kw in issue_kws if kw in blob or kw in sec_low)
        score = hits + title_hits + iss_hits
        for n in q_nums:
            if re.search(rf"\b{re.escape(n)}\b", sec_low):
                score += 3.0
        if score >= 2.0 or title_hits >= 1.5:
            scored.append((score, r))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [
        StatuteMatch(
            section=r["section"],
            act_name=r["act_name"],
            title=r["title"],
            summary=r["summary"],
            era=r["era"],
        )
        for _, r in scored[:limit]
    ]


def _row_to_dossier(row: sqlite3.Row, score: float | None = None) -> CourtCaseDossier:
    cid = row["case_id"]
    try:
        secs = json.loads(row["sections_cited"] or "[]")
    except ValueError:
        secs = []
    clean_holdings = re.sub(r"^[%#*_`\s]+", "", str(row["holdings"] or "")).strip()
    raw_chronology = build_chronology_steps(
        case_title=row["case_title"],
        file_number=row["file_number"],
        judgment_year=row["judgment_year"],
        years_elapsed=row["years_elapsed"],
        timeline=row["timeline"],
        judge=row["judge"],
        forwardings=row["forwardings"],
        holdings=clean_holdings,
    )
    return CourtCaseDossier(
        case_id=cid,
        case_title=row["case_title"],
        file_number=row["file_number"],
        court=row["court"],
        judgment_year=row["judgment_year"],
        years_elapsed=row["years_elapsed"],
        timeline=row["timeline"],
        judge=row["judge"],
        petitioner=row["petitioner"],
        respondent=row["respondent"],
        petitioner_counsel=row["petitioner_counsel"],
        respondent_counsel=row["respondent_counsel"],
        forwardings=row["forwardings"],
        sections_cited=secs,
        holdings=clean_holdings,
        chronology=[ChronologyStep(**step) for step in raw_chronology],
        source_label=row["source_label"],
        download_txt_url=f"/api/cases/{cid}/download?format=txt",
        download_pdf_url=f"/api/cases/{cid}/download?format=pdf",
        relevance_score=round(float(score), 4) if score is not None else None,
    )


def search_local_nyayasetu(query: str, top_k: int = 6) -> CaseSearchResponse:
    t0 = time.perf_counter()
    if store.conn is None:
        raise HTTPException(status_code=503, detail="Local legal corpus is not loaded.")

    tokens = _tokenize_query(query)
    q_vec = _embed_query(query)
    matched_issues = route_legal_issues(
        query,
        q_vec=q_vec,
        proto_matrix=store.issue_proto_embeddings,
    )

    # 1. Statutes-first matching with deterministic issue keyword boost
    statutes = _match_statutes(
        store.conn,
        query,
        q_vec=q_vec,
        matched_issues=matched_issues,
        limit=5,
    )

    expanded_texts = [eq for iss in matched_issues for eq in iss.expanded_queries[:2]][:3]
    exp_vecs = _embed_texts(expanded_texts) if expanded_texts else None
    exp_tokens = _tokenize_query(" ".join(expanded_texts)) if expanded_texts else []
    combined_tokens = list(dict.fromkeys(tokens + exp_tokens))[:16]
    exclude_terms = [t for iss in matched_issues for t in iss.exclude_terms if t not in query.lower()]

    scores: dict[int, float] = {}
    sims: np.ndarray | None = None

    # 2. Multi-query dense similarity (raw story + structured issue legal queries)
    if store.embeddings is not None and q_vec is not None and len(store.embeddings) > 0:
        sims = store.embeddings @ q_vec
        if exp_vecs is not None and len(exp_vecs) > 0:
            exp_sims = (store.embeddings @ exp_vecs.T).max(axis=1)
            sims = np.maximum(sims, 0.94 * exp_sims)

        cand_k = min(90, len(sims))
        top_dense = np.argpartition(-sims, cand_k - 1)[:cand_k]
        top_dense = top_dense[np.argsort(-sims[top_dense])]
        top_sim = float(sims[top_dense[0]]) if len(top_dense) > 0 else 0.0
        min_sim = max(0.56, top_sim - 0.045)
        for rank, idx in enumerate(top_dense):
            sim_val = float(sims[idx])
            if sim_val >= min_sim:
                scores[int(idx)] = (0.76 * sim_val) + (0.12 / (25.0 + rank))

    # 3. Hybrid FTS5 lexical RRF across original + structured legal tokens
    fts_hits: set[int] = set()
    if combined_tokens:
        fts_expr = " OR ".join(f'"{t}"' for t in combined_tokens)
        try:
            fts_rows = store.conn.execute(
                "SELECT rowid FROM cases_fts WHERE cases_fts MATCH ? ORDER BY rank LIMIT 75",
                (fts_expr,),
            ).fetchall()
            for rank, fr in enumerate(fts_rows):
                rid = int(fr[0])
                if sims is None or float(sims[rid]) >= 0.56:
                    fts_hits.add(rid)
                    scores[rid] = scores.get(rid, 0.0) + (0.24 / (20.0 + rank))
        except sqlite3.OperationalError:
            pass

    # 4. Direct statutory code / landmark name boost (e.g. 498A, 35(3), 138, 181, 200, Puttaswamy)
    q_codes = set(
        re.findall(
            r"\b(?:498a|41a|65b|66a|66c|66d|124a|304a|35|85|103|106|111|138|152|173|177|181|196|198|200|302|308|438|482|528|19|21|32|368)\b",
            f"{query} {' '.join(expanded_texts)}".lower(),
        )
    )
    if q_codes:
        cur_rows = store.conn.execute(
            "SELECT row_idx, case_title, sections_cited FROM cases WHERE row_idx < 20 OR row_idx IN ({})".format(
                ",".join(str(k) for k in list(scores.keys())[:45]) if scores else "0"
            )
        ).fetchall()
        for r in cur_rows:
            blob_c = f"{r['case_title']} {r['sections_cited']}".lower()
            hits_c = sum(1 for qc in q_codes if re.search(rf"\b{re.escape(qc)}\b", blob_c))
            if hits_c > 0:
                rid = int(r["row_idx"])
                base = float(sims[rid]) * 0.76 if sims is not None else 0.42
                scores[rid] = max(scores.get(rid, base), base) + (0.08 * min(hits_c, 3))

    # Curated landmark tie-breaker only when candidate already passed semantic/lexical screen
    for rid in list(scores.keys()):
        if rid < 10 and (sims is None or float(sims[rid]) >= 0.57):
            scores[rid] *= 1.06

    # 5. Candidate holding rerank + off-topic exclusion filter + strict confidence gate
    shortlist_ids = [rid for rid, _ in sorted(scores.items(), key=lambda x: x[1], reverse=True)[:25]]
    dossiers: list[CourtCaseDossier] = []
    if shortlist_ids:
        placeholders = ",".join("?" for _ in shortlist_ids)
        rows = store.conn.execute(
            f"SELECT * FROM cases WHERE row_idx IN ({placeholders})",
            shortlist_ids,
        ).fetchall()
        row_map = {int(r["row_idx"]): r for r in rows}

        rerank_tokens = [t for t in combined_tokens if len(t) >= 3][:12]
        issue_kws = [kw for iss in matched_issues for kw in iss.statute_keywords]
        reranked: list[tuple[float, sqlite3.Row]] = []
        for rid in shortlist_ids:
            row = row_map.get(rid)
            if row is None:
                continue
            text_low = f"{row['case_title']} {row['sections_cited']} {row['holdings']}".lower()
            if exclude_terms and any(ex in text_low for ex in exclude_terms):
                # Drop obvious topic mismatches (e.g., brothel traps on traffic-bribe stories)
                continue

            sc = scores[rid]
            tok_hits = sum(1 for tok in rerank_tokens if tok in text_low)
            kw_hits = sum(1 for kw in issue_kws if kw in text_low)
            yr = row["judgment_year"] or 0
            recency = 0.025 if yr >= 2015 else 0.0
            final_sc = sc + (0.018 * min(tok_hits, 6)) + (0.05 * min(kw_hits, 3)) + recency
            min_gate = 0.50 if (sims is not None and float(sims[rid]) < 0.55 and rid not in fts_hits) else 0.43
            if final_sc >= min_gate:
                reranked.append((final_sc, row))

        reranked.sort(key=lambda x: x[0], reverse=True)
        for final_sc, row in reranked[:top_k]:
            dossiers.append(_row_to_dossier(row, score=final_sc))

    applicable_sections: list[str] = []
    seen_sec: set[str] = set()
    for st in statutes:
        if st.section not in seen_sec:
            seen_sec.add(st.section)
            applicable_sections.append(st.section)
    for d in dossiers[:3]:
        for s in d.sections_cited:
            if s not in seen_sec and len(applicable_sections) < 10:
                seen_sec.add(s)
                applicable_sections.append(s)

    if statutes or dossiers:
        stat_part = (
            f"Matched {len(statutes)} statutory provisions ({', '.join(s.section for s in statutes[:3])}). "
            if statutes
            else ""
        )
        case_part = (
            f"Retrieved {len(dossiers)} relevant Supreme Court case dossiers from {store.total_judgments:,} indexed Indian judgments "
            f"(spanning {store.years_covered}), led by {dossiers[0].case_title}"
            + (f" [{dossiers[0].file_number}]" if dossiers[0].file_number else "")
            + "."
            if dossiers
            else "No close Supreme Court precedents met the relevance threshold in the local archive; refer to the matched statutory provisions above."
        )
        analysis = f"{stat_part}{case_part}"
    else:
        analysis = "No close statutory or Supreme Court matches were found. Try describing the offence, section number, or dispute type."

    notice_parts: list[str] = []
    if matched_issues:
        notice_parts.append(f"Detected Legal Issue: {matched_issues[0].label}")
        for iss in matched_issues:
            if iss.flag_note:
                notice_parts.append(iss.flag_note)
                break

    latency_ms = int((time.perf_counter() - t0) * 1000)
    return CaseSearchResponse(
        engine="nyayasetu",
        query=query,
        analysis=analysis,
        applicable_sections=applicable_sections,
        statutes=statutes,
        cases=dossiers,
        total_sources_searched=store.total_judgments + store.total_statutes,
        downloadable_papers_count=len(dossiers),
        latency_ms=latency_ms,
        notice=" · ".join(notice_parts) if notice_parts else None,
    )


def _search_gemini_cloud(query: str, top_k: int, api_key: str) -> CaseSearchResponse:
    t0 = time.perf_counter()
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key)
    model_name = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
    prompt = (
        "You are an Indian legal AI assistant. For the user's legal problem below, return STRICT JSON "
        "matching this exact shape:\n"
        "{\n"
        '  "analysis": "concise plain-English explanation of applicable Indian law",\n'
        '  "applicable_sections": ["Section / Article ..."],\n'
        '  "cases": [\n'
        "    {\n"
        '      "case_title": "Party A v. Party B",\n'
        '      "file_number": "case number or null",\n'
        '      "court": "Supreme Court of India / High Court",\n'
        '      "judgment_year": 2020,\n'
        '      "years_elapsed": null,\n'
        '      "timeline": "filing year -> decision year if known",\n'
        '      "judge": "Judge name(s) or null",\n'
        '      "petitioner": "Petitioner or null",\n'
        '      "respondent": "Respondent or null",\n'
        '      "petitioner_counsel": "Counsel if well known or null",\n'
        '      "respondent_counsel": "Counsel if well known or null",\n'
        '      "forwardings": "Lower court appeal chain or null",\n'
        '      "sections_cited": ["Section ..."],\n'
        '      "holdings": "Key holding / ratio"\n'
        "    }\n"
        "  ]\n"
        "}\n"
        "Rules: 100% Indian law only (Constitution, BNS/BNSS/BSA 2023, IPC/CrPC/IEA, Indian courts). "
        "If exact file numbers, judges, or lawyer names are uncertain, set them to null rather than guessing.\n\n"
        f"USER PROBLEM:\n{query}\nReturn up to {min(top_k, 5)} landmark cases."
    )
    resp = client.models.generate_content(
        model=model_name,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            temperature=0.2,
        ),
    )
    raw = (resp.text or "").strip()
    try:
        parsed = json.loads(raw)
    except ValueError as exc:
        raise HTTPException(status_code=502, detail=f"Gemini returned invalid JSON: {exc}") from exc

    cases_out: list[CourtCaseDossier] = []
    for i, item in enumerate(parsed.get("cases") or []):
        cases_out.append(
            CourtCaseDossier(
                case_id=f"gemini_ref_{i}",
                case_title=str(item.get("case_title") or "Indian Precedent"),
                file_number=item.get("file_number"),
                court=str(item.get("court") or "Indian Court"),
                judgment_year=item.get("judgment_year"),
                years_elapsed=item.get("years_elapsed"),
                timeline=item.get("timeline"),
                judge=item.get("judge"),
                petitioner=item.get("petitioner"),
                respondent=item.get("respondent"),
                petitioner_counsel=item.get("petitioner_counsel"),
                respondent_counsel=item.get("respondent_counsel"),
                forwardings=item.get("forwardings"),
                sections_cited=[str(s) for s in (item.get("sections_cited") or [])],
                holdings=str(item.get("holdings") or ""),
                source_label="Gemini Parametric Cloud Knowledge (No local PDF archive)",
                download_txt_url=None,
                download_pdf_url=None,
            )
        )

    return CaseSearchResponse(
        engine="gemini",
        query=query,
        analysis=str(parsed.get("analysis") or ""),
        applicable_sections=[str(s) for s in (parsed.get("applicable_sections") or [])],
        statutes=[],
        cases=cases_out,
        total_sources_searched=0,
        downloadable_papers_count=0,
        latency_ms=int((time.perf_counter() - t0) * 1000),
        notice=f"Generated by Google {model_name}. Cloud answers do not attach verifiable downloadable court judgment files — switch to NyayaSetu Local AI to download verified Supreme Court PDFs.",
    )


@app.get("/health")
async def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "service": "case-engine",
        "indexed_judgments": store.total_judgments,
        "indexed_statutes": store.total_statutes,
    }


@app.get("/corpus/stats", response_model=CorpusStatsResponse)
async def corpus_stats() -> CorpusStatsResponse:
    return CorpusStatsResponse(
        total_judgments=store.total_judgments,
        total_statute_sections=store.total_statutes,
        total_downloadable_files=store.total_judgments,
        years_covered=store.years_covered,
        gemini_configured=bool(os.getenv("GEMINI_API_KEY", "").strip()),
    )


@app.post("/corpus/reload", response_model=CorpusStatsResponse)
async def corpus_reload(_user: CurrentUser = Depends(get_current_user)) -> CorpusStatsResponse:
    store.close()
    store.load()
    return await corpus_stats()


def _prepare_multilingual_search(raw_query: str, language_hint: str = "auto") -> tuple[str, str, str | None]:
    """Detect Telugu/Hindi text and bridge it to English for 7,140 SC cases & Bare Acts search."""
    cleaned = clean_multilingual_spoken_query(raw_query)
    detected = detect_script_language(cleaned)
    if detected == "en" and language_hint in ("te", "hi") and not cleaned.isascii():
        detected = language_hint
    if detected in ("te", "hi"):
        translated = translate_legal_text(cleaned, target_lang="en", source_lang=detected)
        return translated or cleaned, detected, translated
    return cleaned, "en", None


@app.post("/search/nyayasetu", response_model=CaseSearchResponse)
async def search_nyayasetu_endpoint(
    body: CaseSearchRequest,
    _user: CurrentUser = Depends(get_current_user),
) -> CaseSearchResponse:
    search_q, detected_lang, translated_q = _prepare_multilingual_search(body.query, body.language)
    res = search_local_nyayasetu(search_q, body.top_k)
    res.query = body.query
    res.detected_language = detected_lang
    res.translated_query = translated_q
    if translated_q and detected_lang in ("te", "hi"):
        lang_name = "Telugu" if detected_lang == "te" else "Hindi"
        bridge_note = f'Multilingual {lang_name} query -> Search focus: "{translated_q}"'
        res.notice = f"{bridge_note} · {res.notice}" if res.notice else bridge_note
    return res


@app.post("/search/gemini", response_model=CaseSearchResponse)
async def search_gemini_endpoint(
    body: CaseSearchRequest,
    _user: CurrentUser = Depends(get_current_user),
    x_gemini_api_key: Optional[str] = Header(default=None),
) -> CaseSearchResponse:
    key = (x_gemini_api_key or os.getenv("GEMINI_API_KEY", "")).strip()
    if not key:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="GEMINI_API_KEY is not configured on the server. Paste a Gemini API key in Gemini mode or set GEMINI_API_KEY in .env.",
        )
    try:
        res = _search_gemini_cloud(body.query, body.top_k, key)
        res.detected_language = detect_script_language(body.query)
        return res
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Gemini API error: {exc}") from exc


def _clean_spoken_legal_query(raw_text: str) -> str:
    """Normalize ASR output on the backend while preserving Telugu/Hindi Unicode scripts."""
    return clean_multilingual_spoken_query(raw_text)


async def _transcribe_via_voice_worker(
    audio_bytes: bytes,
    filename: str,
    content_type: str,
    language: str = "auto",
) -> tuple[str, str, str]:
    voice_url = os.getenv("VOICE_WORKER_URL", "http://voice-worker:8006").rstrip("/")
    async with httpx.AsyncClient(timeout=90.0) as client:
        resp = await client.post(
            f"{voice_url}/transcribe",
            files={"file": (filename or "voice.webm", audio_bytes, content_type or "audio/webm")},
            data={"language": language or "auto", "preferred_provider": "auto"},
        )
    if resp.status_code != 200:
        detail = resp.text
        try:
            detail = resp.json().get("detail") or resp.json().get("message") or detail
        except ValueError:
            pass
        raise HTTPException(status_code=502, detail=f"Backend voice transcription failed: {detail}")
    payload = resp.json()
    transcript = str(payload.get("transcript") or "")
    provider = str(payload.get("provider") or "iisc_sravani")
    detected_lang = str(payload.get("language") or detect_script_language(transcript) or "en")
    return transcript, provider, detected_lang


@app.post("/search/voice", response_model=CaseSearchResponse)
async def search_by_voice(
    audio: UploadFile = File(...),
    engine: str = Form(default="nyayasetu"),
    top_k: int = Form(default=6),
    language: str = Form(default="auto"),
    _user: CurrentUser = Depends(get_current_user),
    x_gemini_api_key: Optional[str] = Header(default=None),
) -> CaseSearchResponse:
    """Backend voice-to-dossier pipeline: Audio -> SraVaani Multilingual ASR (te/hi/en) -> Legal Bridge -> Case Search."""
    audio_bytes = await audio.read()
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="Recorded audio is empty.")

    asr_res = await _transcribe_via_voice_worker(
        audio_bytes,
        audio.filename or "voice_query.webm",
        audio.content_type or "audio/webm",
        language=language,
    )
    if len(asr_res) == 3:
        raw_transcript, provider, worker_lang = asr_res
    else:
        raw_transcript, provider = asr_res  # type: ignore[misc]
        worker_lang = detect_script_language(raw_transcript)

    clean_query = _clean_spoken_legal_query(raw_transcript)
    if len(clean_query) < 2:
        raise HTTPException(
            status_code=422,
            detail="No clear spoken legal question was detected in the recording. Please speak clearly and try again.",
        )

    search_query, detected_lang, translated_q = _prepare_multilingual_search(clean_query, worker_lang)

    k = max(1, min(int(top_k), 15))
    if engine == "gemini":
        key = (x_gemini_api_key or os.getenv("GEMINI_API_KEY", "")).strip()
        if not key:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f'Transcribed voice as "{clean_query}", but GEMINI_API_KEY is not configured. Paste a Gemini key or switch to NyayaSetu Local AI.',
            )
        result = _search_gemini_cloud(clean_query, k, key)
    else:
        result = search_local_nyayasetu(search_query, k)

    result.query = clean_query
    result.transcript = clean_query
    result.asr_provider = provider
    result.detected_language = detected_lang
    result.translated_query = translated_q
    lang_tag = f" · {detected_lang.upper()}" if detected_lang else ""
    bridge_bit = f' · English match: "{translated_q}"' if translated_q else ""
    voice_note = f'Backend voice pipeline ({provider}{lang_tag}) -> "{clean_query}"{bridge_bit}'
    result.notice = f"{voice_note} · {result.notice}" if result.notice else voice_note
    return result


def _build_pdf_bytes(row: sqlite3.Row) -> bytes:
    doc = fitz.open()
    meta_lines = [
        f"NYAYASETU VERIFIED COURT CASE PAPER — {row['case_id']}",
        "=" * 72,
        f"Case Title:        {row['case_title']}",
        f"File / Case No.:   {row['file_number'] or 'See judgment text'}",
        f"Court:             {row['court']}",
        f"Judgment Year:     {row['judgment_year'] or 'See text'}"
        + (f" ({row['years_elapsed']} yrs span)" if row["years_elapsed"] else ""),
        f"Timeline:          {row['timeline'] or 'N/A'}",
        f"Hon'ble Judge(s):  {row['judge'] or 'See judgment text'}",
        f"Petitioner:        {row['petitioner'] or 'See judgment text'}",
        f"Petitioner Counsel:{row['petitioner_counsel'] or 'See judgment text'}",
        f"Respondent:        {row['respondent'] or 'See judgment text'}",
        f"Respondent Counsel:{row['respondent_counsel'] or 'See judgment text'}",
        f"Forwardings:       {row['forwardings'] or 'N/A'}",
        "=" * 72,
        "",
        "HOLDINGS / SUMMARY:",
        row["holdings"],
        "",
        "=" * 72,
        "FULL JUDGMENT TEXT:",
        "",
        row["full_text"],
    ]
    full_str = "\n".join(meta_lines)
    # Word-wrap cleanly into paginated A4 PDF pages
    import textwrap

    wrapped: list[str] = []
    for para in full_str.splitlines():
        if not para.strip():
            wrapped.append("")
        else:
            wrapped.extend(textwrap.wrap(para, width=92))

    lines_per_page = 56
    for i in range(0, len(wrapped), lines_per_page):
        page = doc.new_page(width=595, height=842)
        chunk_txt = "\n".join(wrapped[i : i + lines_per_page])
        page.insert_text((44, 48), chunk_txt, fontsize=9.2, fontname="helv")

    return doc.tobytes()


@app.get("/cases/{case_id}/download")
async def download_case(
    case_id: str,
    format: str = Query(default="pdf", pattern="^(pdf|txt)$"),
) -> Response:
    if store.conn is None:
        raise HTTPException(status_code=503, detail="Case store unavailable.")
    row = store.conn.execute("SELECT * FROM cases WHERE case_id = ?", (case_id,)).fetchone()
    if row is None:
        raise HTTPException(status_code=404, detail=f"Case '{case_id}' not found.")

    safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", case_id)
    if format == "txt":
        body = (
            f"NYAYASETU VERIFIED COURT CASE PAPER ({row['case_id']})\n"
            f"Case Title: {row['case_title']}\n"
            f"File Number: {row['file_number'] or 'N/A'}\n"
            f"Court: {row['court']}\n"
            f"Year / Timeline: {row['timeline'] or row['judgment_year'] or 'N/A'}\n"
            f"Judge(s): {row['judge'] or 'See text'}\n"
            f"Petitioner: {row['petitioner'] or 'See text'} | Counsel: {row['petitioner_counsel'] or 'See text'}\n"
            f"Respondent: {row['respondent'] or 'See text'} | Counsel: {row['respondent_counsel'] or 'See text'}\n"
            f"Forwardings / Lower Courts: {row['forwardings'] or 'N/A'}\n"
            f"Holdings: {row['holdings']}\n"
            + ("=" * 80)
            + "\n\n"
            + row["full_text"]
        )
        return Response(
            content=body.encode("utf-8"),
            media_type="text/plain; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{safe_name}.txt"'},
        )

    pdf_bytes = _build_pdf_bytes(row)
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{safe_name}.pdf"'},
    )
