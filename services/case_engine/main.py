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
from services.case_engine.parser import (
    build_chronology_steps,
    extract_legalstreet_ratio_fields,
    extract_state_submission,
)

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.getenv("CASES_DATA_DIR", str(ROOT / "data" / "cases")))
SQLITE_PATH = DATA_DIR / "sc_cases.sqlite"
EMB_PATH = DATA_DIR / "sc_embeddings.npy"
HOLD_EMB_PATH = DATA_DIR / "holding_embeddings.npy"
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
        self.holding_embeddings: np.ndarray | None = None
        self.case_ids: list[str] = []
        self.row_court_levels: list[str] = []
        self.row_states: list[str] = []
        self.statute_embeddings: np.ndarray | None = None
        self.statute_ids: list[str] = []
        self.issue_proto_embeddings: np.ndarray | None = None
        self.embedder: TextEmbedding | None = None
        self.total_judgments: int = 0
        self.supreme_court_count: int = 0
        self.high_court_count: int = 0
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

        cols = {r[1] for r in self.conn.execute("PRAGMA table_info(cases)").fetchall()}
        if "court_level" in cols and "state" in cols:
            meta_rows = self.conn.execute("SELECT court_level, state FROM cases ORDER BY row_idx ASC").fetchall()
            self.row_court_levels = [str(r[0] or "supreme_court") for r in meta_rows]
            self.row_states = [str(r[1] or "All India") for r in meta_rows]
            self.supreme_court_count = sum(1 for lv in self.row_court_levels if lv == "supreme_court")
            self.high_court_count = sum(1 for lv in self.row_court_levels if lv == "high_court")
        else:
            self.row_court_levels = ["supreme_court"] * self.total_judgments
            self.row_states = ["All India"] * self.total_judgments
            self.supreme_court_count = self.total_judgments
            self.high_court_count = 0

        self.total_statutes = int(self.conn.execute("SELECT COUNT(*) FROM statutes").fetchone()[0] or 0)

        if EMB_PATH.exists() and IDS_PATH.exists():
            self.embeddings = np.load(EMB_PATH).astype(np.float32)
            self.case_ids = json.loads(IDS_PATH.read_text(encoding="utf-8"))
        if HOLD_EMB_PATH.exists():
            self.holding_embeddings = np.load(HOLD_EMB_PATH).astype(np.float32)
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


_CURATED_STATUTE_PREFIXES = (
    "bns_bnss_bsa_2023_",
    "constitution_key_articles_",
    "ipc_crpc_iea_legacy_",
    "motor_vehicles_corruption_civic_",
)


def _match_statutes(
    conn: sqlite3.Connection,
    query: str,
    q_vec: np.ndarray | None = None,
    matched_issues: list[LegalIssueSpec] | None = None,
    limit: int = 5,
) -> list[StatuteMatch]:
    tokens = _tokenize_query(query)
    q_low = query.lower()
    explicit_def = any(k in q_low for k in ("definition", "define ", "short title", "commencement"))
    # Capture statutory numbers explicitly tied to legal terms or 2+ digit codes (skip "2000" rupees noise unless IT Act 2000)
    q_nums = {
        n
        for n in re.findall(r"\b(\d+[a-z]?)\b", q_low)
        if not (n.isdigit() and int(n) >= 600 and int(n) not in (1860, 1872, 1881, 1882, 1955, 1988, 1996, 2000, 2019, 2023))
    }
    token_res = [(t, re.compile(rf"\b{re.escape(t)}\b")) for t in tokens]
    issue_kws = [kw for iss in (matched_issues or []) for kw in iss.statute_keywords]

    if q_vec is not None and store.statute_embeddings is not None and len(store.statute_embeddings) > 0:
        ssims = store.statute_embeddings @ q_vec
        cand_n = min(65, len(ssims))
        top_idx = np.argpartition(-ssims, cand_n - 1)[:cand_n]
        cand_sids: set[str] = {store.statute_ids[int(i)] for i in top_idx if int(i) < len(store.statute_ids)}
        sim_by_sid = {store.statute_ids[int(i)]: float(ssims[int(i)]) for i in range(len(store.statute_ids))}

        # Supplement with statutes_fts hits when available
        fts_terms = list(dict.fromkeys(tokens + [kw.split()[0] for kw in issue_kws if kw]))[:12]
        if fts_terms:
            try:
                fts_expr = " OR ".join(f'"{t}"' for t in fts_terms if t.isalnum())
                if fts_expr:
                    for fr in conn.execute(
                        "SELECT statute_id FROM statutes WHERE rowid IN (SELECT rowid FROM statutes_fts WHERE statutes_fts MATCH ? LIMIT 35)",
                        (fts_expr,),
                    ).fetchall():
                        cand_sids.add(fr["statute_id"])
            except sqlite3.OperationalError:
                pass

        # Always keep curated landmark Bare Acts in the candidate pool (~53 rows)
        for cr in conn.execute("SELECT statute_id FROM statutes WHERE rowid <= 60").fetchall():
            cand_sids.add(cr["statute_id"])

        placeholders = ",".join("?" for _ in cand_sids)
        rows = conn.execute(
            f"SELECT statute_id, section, act_name, title, summary, era, search_blob FROM statutes WHERE statute_id IN ({placeholders})",
            list(cand_sids),
        ).fetchall()

        scored_sem: list[tuple[float, sqlite3.Row]] = []
        for r in rows:
            sid = r["statute_id"]
            sim = sim_by_sid.get(sid, 0.45)
            sec_low = r["section"].lower()
            title_low = r["title"].lower()
            blob = r["search_blob"]
            if not explicit_def and (
                title_low.startswith("short title") or title_low == "definitions" or title_low.startswith("definitions.")
            ):
                continue
            lex_bonus = 0.03 * sum(1 for _, pat in token_res if pat.search(blob))
            title_bonus = 0.05 * sum(1 for _, pat in token_res if pat.search(title_low))
            sec_bonus = 0.14 * sum(1 for n in q_nums if re.search(rf"\b{re.escape(n)}\b", sec_low))
            issue_bonus = 0.13 * sum(1 for kw in issue_kws if kw in blob or kw in sec_low)
            curated_bonus = 0.045 if sid.startswith(_CURATED_STATUTE_PREFIXES) else 0.0
            total = sim + lex_bonus + title_bonus + sec_bonus + issue_bonus + curated_bonus
            if sim >= 0.56 or sec_bonus > 0 or (lex_bonus >= 0.09 and sim >= 0.48) or issue_bonus > 0:
                scored_sem.append((total, r))

        scored_sem.sort(key=lambda x: x[0], reverse=True)
        out: list[StatuteMatch] = []
        seen_keys: set[str] = set()
        for _, r in scored_sem:
            k = r["section"].lower()
            if k in seen_keys:
                continue
            seen_keys.add(k)
            out.append(
                StatuteMatch(
                    section=r["section"],
                    act_name=r["act_name"],
                    title=r["title"],
                    summary=r["summary"],
                    era=r["era"],
                )
            )
            if len(out) >= limit:
                break
        if out:
            return out

    if not tokens and not issue_kws:
        return []
    rows = conn.execute("SELECT section, act_name, title, summary, era, search_blob FROM statutes LIMIT 300").fetchall()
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


def _row_get(row: sqlite3.Row, key: str, default: Any = None) -> Any:
    return row[key] if key in row.keys() else default


def _row_to_dossier(row: sqlite3.Row, score: float | None = None) -> CourtCaseDossier:
    cid = row["case_id"]
    try:
        secs = json.loads(row["sections_cited"] or "[]")
    except ValueError:
        secs = []
    clean_holdings = re.sub(r"^[%#*_`\s]+", "", str(row["holdings"] or "")).strip()
    court_level = str(_row_get(row, "court_level") or "supreme_court")
    state = str(_row_get(row, "state") or "All India")
    binding_scope = str(
        _row_get(row, "binding_scope")
        or ("Binding Pan-India (Article 141)" if court_level == "supreme_court" else f"Binding in {state} · Persuasive across India")
    )
    matter_id = _row_get(row, "matter_id")
    state_sub = _row_get(row, "state_submission")
    if not state_sub and _row_get(row, "full_text"):
        state_sub = extract_state_submission(str(row["full_text"]))

    linked_procs: list[dict[str, Any]] = []
    if matter_id and store.conn is not None:
        try:
            proc_rows = store.conn.execute(
                "SELECT * FROM matter_proceedings WHERE matter_id = ?",
                (matter_id,),
            ).fetchall()
            linked_procs = [dict(pr) for pr in proc_rows]
        except sqlite3.OperationalError:
            linked_procs = []

    raw_chronology = build_chronology_steps(
        case_title=row["case_title"],
        file_number=row["file_number"],
        judgment_year=row["judgment_year"],
        years_elapsed=row["years_elapsed"],
        timeline=row["timeline"],
        judge=row["judge"],
        forwardings=row["forwardings"],
        holdings=clean_holdings,
        court_level=court_level,
        court=row["court"],
        state=state,
        linked_proceedings=linked_procs,
    )
    ratio_fields = extract_legalstreet_ratio_fields(
        raw_text=str(_row_get(row, "full_text") or ""),
        holdings=clean_holdings,
        file_number=row["file_number"],
        judgment_year=row["judgment_year"],
        case_title=row["case_title"],
    )
    return CourtCaseDossier(
        case_id=cid,
        case_title=row["case_title"],
        file_number=row["file_number"],
        court=row["court"],
        court_level=court_level,
        state=state,
        binding_scope=binding_scope,
        judgment_year=row["judgment_year"],
        years_elapsed=row["years_elapsed"],
        timeline=row["timeline"],
        judge=row["judge"],
        petitioner=row["petitioner"],
        respondent=row["respondent"],
        petitioner_counsel=row["petitioner_counsel"],
        respondent_counsel=row["respondent_counsel"],
        forwardings=row["forwardings"],
        state_submission=state_sub,
        matter_id=matter_id,
        neutral_citation=ratio_fields["neutral_citation"],
        verbatim_order=ratio_fields["verbatim_order"],
        verbatim_order_page=ratio_fields["verbatim_order_page"],
        authorities_cited=ratio_fields["authorities_cited"],
        sections_cited=secs,
        holdings=clean_holdings,
        chronology=[ChronologyStep(**step) for step in raw_chronology],
        source_label=row["source_label"],
        download_txt_url=f"/api/cases/{cid}/download?format=txt",
        download_pdf_url=f"/api/cases/{cid}/download?format=pdf",
        relevance_score=round(float(score), 4) if score is not None else None,
    )


def _passes_court_filter(rid: int, court_filter: str, state_filter: str) -> bool:
    if court_filter != "all" and rid < len(store.row_court_levels):
        if store.row_court_levels[rid] != court_filter:
            return False
    if state_filter and state_filter.lower() != "all" and rid < len(store.row_states):
        if store.row_states[rid].lower() != state_filter.lower():
            return False
    return True


def _first_sentences(text: str, max_chars: int = 260) -> str:
    cleaned = re.sub(r"\s+", " ", (text or "")).strip()
    if len(cleaned) <= max_chars:
        return cleaned
    cut = cleaned[:max_chars]
    for sep in (". ", "; ", ", "):
        idx = cut.rfind(sep)
        if idx >= 110:
            return cut[: idx + 1].strip()
    return cut.rsplit(" ", 1)[0].strip() + "..."


def _try_local_llm_synthesis(
    query: str,
    statutes: list[StatuteMatch],
    dossiers: list[CourtCaseDossier],
) -> str | None:
    if os.getenv("ENABLE_LOCAL_LLM_SYNTHESIS", "false").lower() != "true":
        return None
    ollama_url = os.getenv("OLLAMA_URL", "http://host.docker.internal:11434").rstrip("/")
    model = os.getenv("OLLAMA_MODEL", "qwen2.5:7b")
    stat_ctx = "\n".join(f"- {s.section} ({s.act_name}): {s.summary[:260]}" for s in statutes[:4]) or "None"
    case_ctx = "\n".join(
        f"- {d.case_title} [{d.file_number or d.court}, {d.judgment_year or 'n.d.'} | {d.binding_scope}]: "
        f"{_first_sentences(d.holdings, 260)}"
        for d in dossiers[:3]
    ) or "None"
    prompt = (
        "You are NyayaSetu Indian Legal AI. Answer the user's legal situation concisely in 3-4 sentences "
        "grounded STRICTLY in the retrieved Indian Bare Acts and Court Holdings below. "
        "Cite exact section numbers and case titles. Never fabricate sections or holdings.\n\n"
        f"User Query: {query[:600]}\n\nRetrieved Bare Acts:\n{stat_ctx}\n\nRetrieved Precedents:\n{case_ctx}"
    )
    try:
        with httpx.Client(timeout=12.0) as client:
            resp = client.post(
                f"{ollama_url}/api/chat",
                json={
                    "model": model,
                    "stream": False,
                    "options": {"temperature": 0.1, "num_predict": 220},
                    "messages": [{"role": "user", "content": prompt}],
                },
            )
        if resp.status_code == 200:
            content = str(resp.json().get("message", {}).get("content") or "").strip()
            if len(content) >= 40:
                return content
    except Exception:
        return None
    return None


def _synthesize_grounded_analysis(
    query: str,
    matched_issues: list[LegalIssueSpec],
    statutes: list[StatuteMatch],
    dossiers: list[CourtCaseDossier],
    total_judgments: int,
    years_covered: str,
) -> str:
    if not statutes and not dossiers:
        return "No close statutory or Indian court matches were found. Try describing the offence, section number, or dispute type."

    llm_ans = _try_local_llm_synthesis(query, statutes, dossiers)
    if llm_ans:
        return llm_ans

    parts: list[str] = []
    if matched_issues:
        parts.append(f"Legal Focus — {matched_issues[0].label}.")
    if statutes:
        top_st = statutes[0]
        st_brief = f"{top_st.section} ({top_st.title}): {_first_sentences(top_st.summary, 220)}"
        if len(statutes) > 1:
            sec2 = statutes[1]
            st_brief += f" Paired with {sec2.section} ({_first_sentences(sec2.summary, 150)})."
        parts.append(st_brief)

    if dossiers:
        top_c = dossiers[0]
        scope_tag = top_c.binding_scope or ("Binding Pan-India (Article 141)" if top_c.court_level == "supreme_court" else "High Court Precedent")
        ref_tag = f" [{top_c.file_number}]" if top_c.file_number else ""
        ratio = _first_sentences(top_c.holdings, 250)
        corpus_lbl = "Supreme Court judgments" if store.high_court_count == 0 else "SC+HC judgments"
        parts.append(
            f"Lead Precedent ({len(dossiers)} dossiers from {total_judgments:,} {corpus_lbl}, {years_covered}): "
            f"{top_c.case_title}{ref_tag} ({scope_tag}) — {ratio}"
        )
        if top_c.state_submission:
            parts.append("Note: State Government / Respondent counter-submissions are separated from binding Court Ratio inside the dossier.")
    else:
        parts.append("No close court precedents met the relevance threshold in the local archive; rely on the matched Bare Act provisions above.")
    return " ".join(parts)


def search_local_nyayasetu(
    query: str,
    top_k: int = 6,
    court_filter: str = "all",
    state_filter: str = "all",
) -> CaseSearchResponse:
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

    # 1. Statutes-first matching across ~2,200+ Bare Act sections + crosswalks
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

    # 2. Multi-query dense similarity (document vector + focused Court Holding vector)
    if store.embeddings is not None and q_vec is not None and len(store.embeddings) > 0:
        sims = store.embeddings @ q_vec
        if exp_vecs is not None and len(exp_vecs) > 0:
            exp_sims = (store.embeddings @ exp_vecs.T).max(axis=1)
            sims = np.maximum(sims, 0.94 * exp_sims)

        if store.holding_embeddings is not None and len(store.holding_embeddings) == len(sims):
            hold_sims = store.holding_embeddings @ q_vec
            if exp_vecs is not None and len(exp_vecs) > 0:
                hold_exp = (store.holding_embeddings @ exp_vecs.T).max(axis=1)
                hold_sims = np.maximum(hold_sims, 0.96 * hold_exp)
            sims = np.clip(np.maximum(sims, 1.04 * hold_sims), -1.0, 1.0)

        # Apply optional court/state mask cleanly before top-k selection
        if (court_filter != "all" or (state_filter and state_filter.lower() != "all")) and len(store.row_court_levels) == len(sims):
            mask = np.ones(len(sims), dtype=bool)
            if court_filter != "all":
                mask &= np.array([lv == court_filter for lv in store.row_court_levels], dtype=bool)
            if state_filter and state_filter.lower() != "all":
                sf_low = state_filter.lower()
                mask &= np.array([st.lower() == sf_low for st in store.row_states], dtype=bool)
            sims = np.where(mask, sims, -1.0)

        cand_k = min(100, len(sims))
        top_dense = np.argpartition(-sims, cand_k - 1)[:cand_k]
        top_dense = top_dense[np.argsort(-sims[top_dense])]
        top_sim = float(sims[top_dense[0]]) if len(top_dense) > 0 else 0.0
        min_sim = max(0.55, top_sim - 0.048)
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
                "SELECT rowid FROM cases_fts WHERE cases_fts MATCH ? ORDER BY rank LIMIT 90",
                (fts_expr,),
            ).fetchall()
            for rank, fr in enumerate(fts_rows):
                rid = int(fr[0])
                if not _passes_court_filter(rid, court_filter, state_filter):
                    continue
                if sims is None or float(sims[rid]) >= 0.54:
                    fts_hits.add(rid)
                    scores[rid] = scores.get(rid, 0.0) + (0.24 / (20.0 + rank))
        except sqlite3.OperationalError:
            pass

    # 4. Direct statutory code / landmark name boost
    q_codes = set(
        re.findall(
            r"\b(?:498a|41a|65b|66a|66c|66d|124a|304a|10|11|13|19|21|24|32|34|35|73|74|85|103|106|111|125|138|144|152|154|163|173|175|177|181|196|198|200|302|308|318|368|420|438|482|528)\b",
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
            rid = int(r["row_idx"])
            if not _passes_court_filter(rid, court_filter, state_filter):
                continue
            blob_c = f"{r['case_title']} {r['sections_cited']}".lower()
            hits_c = sum(1 for qc in q_codes if re.search(rf"\b{re.escape(qc)}\b", blob_c))
            if hits_c > 0:
                base = float(sims[rid]) * 0.76 if sims is not None else 0.42
                scores[rid] = max(scores.get(rid, base), base) + (0.08 * min(hits_c, 3))

    # Precedent Hierarchy: Supreme Court (Art. 141) priority over regional HC + curated landmark nudge
    for rid in list(scores.keys()):
        if rid < 10 and (sims is None or float(sims[rid]) >= 0.56):
            scores[rid] *= 1.06
        elif court_filter == "all" and rid < len(store.row_court_levels) and store.row_court_levels[rid] == "supreme_court":
            scores[rid] *= 1.035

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
            if row is None or not _passes_court_filter(rid, court_filter, state_filter):
                continue
            text_low = f"{row['case_title']} {row['sections_cited']} {row['holdings']}".lower()
            if exclude_terms and any(ex in text_low for ex in exclude_terms):
                continue

            sc = scores[rid]
            tok_hits = sum(1 for tok in rerank_tokens if tok in text_low)
            kw_hits = sum(1 for kw in issue_kws if kw in text_low)
            yr = row["judgment_year"] or 0
            recency = 0.025 if yr >= 2015 else 0.0
            final_sc = sc + (0.018 * min(tok_hits, 6)) + (0.05 * min(kw_hits, 3)) + recency
            min_gate = 0.50 if (sims is not None and float(sims[rid]) < 0.54 and rid not in fts_hits) else 0.42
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

    analysis = _synthesize_grounded_analysis(
        query=query,
        matched_issues=matched_issues,
        statutes=statutes,
        dossiers=dossiers,
        total_judgments=store.total_judgments,
        years_covered=store.years_covered,
    )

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
    from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeout
    from google import genai
    from google.genai import types

    t0 = time.perf_counter()
    per_model_timeout_sec = float(os.getenv("GEMINI_TIMEOUT_SECONDS", "20"))
    client = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(timeout=int(per_model_timeout_sec * 1000)),
    )

    env_model = os.getenv("GEMINI_MODEL", "").strip()
    candidates: list[str] = []
    for m in (env_model, "gemini-3.5-flash-lite", "gemini-2.5-flash-lite", "gemini-2.5-flash", "gemini-2.0-flash"):
        if m and m not in candidates:
            candidates.append(m)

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

    def _call_one(model_id: str) -> str:
        resp = client.models.generate_content(
            model=model_id,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                temperature=0.2,
            ),
        )
        return (resp.text or "").strip()

    def _run_with_timeout(model_id: str) -> tuple[str | None, str | None, int]:
        m_t0 = time.perf_counter()
        ex = ThreadPoolExecutor(max_workers=1)
        fut = ex.submit(_call_one, model_id)
        try:
            txt = fut.result(timeout=per_model_timeout_sec)
            return txt, None, int((time.perf_counter() - m_t0) * 1000)
        except FuturesTimeout:
            return None, f"Timed out after {int(per_model_timeout_sec)}s", int((time.perf_counter() - m_t0) * 1000)
        except Exception as exc:
            err_msg = re.sub(r"AIza[0-9A-Za-z\-_]+", "[REDACTED_KEY]", str(exc)).strip()
            return None, err_msg[:220], int((time.perf_counter() - m_t0) * 1000)
        finally:
            ex.shutdown(wait=False, cancel_futures=True)

    fallback_trace: list[str] = []
    chosen_model: str | None = None
    parsed: dict[str, Any] | None = None
    tried: set[str] = set()

    def _try_candidate(model_id: str) -> bool:
        nonlocal chosen_model, parsed
        if model_id in tried:
            return False
        tried.add(model_id)
        raw, err, ms = _run_with_timeout(model_id)
        if err:
            fallback_trace.append(f"{model_id}: FAILED ({ms}ms) -> {err}")
            return False
        try:
            data = json.loads(raw or "")
            if not isinstance(data, dict):
                raise ValueError("JSON root must be an object")
            parsed = data
            chosen_model = model_id
            fallback_trace.append(f"{model_id}: OK ({ms}ms)")
            return True
        except ValueError as exc:
            fallback_trace.append(f"{model_id}: INVALID JSON ({ms}ms) -> {exc}")
            return False

    succeeded = False
    for cand in candidates:
        if _try_candidate(cand):
            succeeded = True
            break

    # Dynamic discovery if all preferred aliases returned 404/timeout
    if not succeeded:
        try:
            for mod in client.models.list():
                name = str(getattr(mod, "name", "") or "").replace("models/", "")
                actions = getattr(mod, "supported_actions", None) or []
                if name and ("flash" in name or "pro" in name) and (not actions or "generateContent" in actions):
                    if _try_candidate(name):
                        succeeded = True
                        break
                    if len(tried) >= 7:
                        break
        except Exception as exc:
            fallback_trace.append(f"models.list(): {str(exc)[:140]}")

    if not succeeded or parsed is None or chosen_model is None:
        raise HTTPException(
            status_code=502,
            detail="All Gemini cloud models timed out (20s) or failed. Traceback: " + " | ".join(fallback_trace),
        )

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

    failover_note = (
        f" · Fallback trace ({len(fallback_trace)} step(s)): {' -> '.join(fallback_trace)}"
        if len(fallback_trace) > 1
        else ""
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
        notice=(
            f"Generated by Google {chosen_model} (parametric JSON, key never stored). "
            "Switch to NyayaSetu Local AI for verified Supreme Court PDFs." + failover_note
        ),
        fallback_trace=fallback_trace,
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
        supreme_court_count=store.supreme_court_count,
        high_court_count=store.high_court_count,
    )


@app.post("/corpus/reload", response_model=CorpusStatsResponse)
async def corpus_reload(_user: CurrentUser = Depends(get_current_user)) -> CorpusStatsResponse:
    store.close()
    store.load()
    return await corpus_stats()


def _prepare_multilingual_search(raw_query: str, language_hint: str = "auto") -> tuple[str, str, str | None]:
    """Detect Telugu/Hindi text and bridge it to English for Indian Supreme Court & High Court search."""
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
    res = search_local_nyayasetu(
        search_q,
        body.top_k,
        court_filter=body.court_filter,
        state_filter=body.state_filter,
    )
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
    court_filter: str = Form(default="all"),
    state_filter: str = Form(default="all"),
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
        result = search_local_nyayasetu(
            search_query,
            k,
            court_filter=court_filter,
            state_filter=state_filter,
        )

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

    raw_rel = _row_get(row, "raw_pdf_path")
    if raw_rel:
        raw_path = (DATA_DIR / str(raw_rel)).resolve()
        if str(raw_path).startswith(str(DATA_DIR.resolve())) and raw_path.is_file():
            return Response(
                content=raw_path.read_bytes(),
                media_type="application/pdf",
                headers={"Content-Disposition": f'attachment; filename="{safe_name}.pdf"'},
            )

    pdf_bytes = _build_pdf_bytes(row)
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{safe_name}.pdf"'},
    )
