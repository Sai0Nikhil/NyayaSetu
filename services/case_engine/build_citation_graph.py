"""Build bidirectional Supreme Court Citation Graph (`case_citations`) + Legal PageRank across sc_cases.sqlite.

Scans all indexed judgments deterministically for:
  1. Neutral Citations (`YYYY INSC NNN`)
  2. Supreme Court Case / Appeal Numbers (`Criminal Appeal No. 1277 of 2014`, `W.P.(C) No. 494 of 2012`, etc.)
  3. Normalized Party-vs-Party precedent names (`Arnesh Kumar v. State of Bihar`, `Puttaswamy v. Union of India`, etc.)

Populates:
  - `case_citations(src_case_id, dst_case_id, match_type, context_cite)`
  - `cases.cites_count`, `cases.cited_by_count`, `cases.pagerank_score`
"""

from __future__ import annotations

import math
import os
import re
import sqlite3
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.getenv("CASES_DATA_DIR", str(ROOT / "data" / "cases")))
SQLITE_PATH = DATA_DIR / "sc_cases.sqlite"

_INSC_RE = re.compile(r"\b(201[2-9]|202[0-6])\s*[\]\)]?\s*INSC\s*[\[\(]?\s*(\d{1,5})\b", re.I)
_CASE_NO_RE = re.compile(
    r"((?:Special Leave Petition|Criminal Appeal|Civil Appeal|Writ Petition|Transfer Petition|Review Petition)\s*(?:\([^)]{1,18}\))?\s*No\.?\s*\d{1,6}\s+of\s+(?:19|20)\d{2})",
    re.I,
)
_VS_CASE_RE = re.compile(
    r"\b([A-Z][A-Za-z.&'\- ]{2,42}\s+(?:v\.|vs\.?|versus)\s+[A-Z][A-Za-z.&'\- ]{2,42})(?=\s*(?:\(|\[|,|\d{4}|;|$))",
)


def _norm_title_key(raw: str) -> str:
    t = re.sub(r"\bv(?:s\.?|ersus)?\.?\b", " v ", (raw or "").lower())
    t = re.sub(r"\b(?:ors|anr|etc|pvt|ltd|retd)\b\.?", " ", t)
    t = re.sub(r"[^a-z0-9]+", " ", t).strip()
    return re.sub(r"\s+", " ", t)


def _norm_caseno_key(raw: str) -> str:
    s = re.sub(r"\s+", " ", (raw or "").lower())
    s = re.sub(r"[^a-z0-9]+", "", s)
    return s


def main() -> None:
    t0 = time.perf_counter()
    if not SQLITE_PATH.exists():
        raise RuntimeError(f"Missing {SQLITE_PATH}")

    conn = sqlite3.connect(SQLITE_PATH, timeout=60.0)
    conn.row_factory = sqlite3.Row

    cols = {r[1] for r in conn.execute("PRAGMA table_info(cases)").fetchall()}
    for col_name, col_def in (
        ("cites_count", "INTEGER DEFAULT 0"),
        ("cited_by_count", "INTEGER DEFAULT 0"),
        ("pagerank_score", "REAL DEFAULT 0.0"),
    ):
        if col_name not in cols:
            conn.execute(f"ALTER TABLE cases ADD COLUMN {col_name} {col_def}")

    conn.execute("DROP TABLE IF EXISTS case_citations")
    conn.execute(
        """
        CREATE TABLE case_citations (
            src_case_id TEXT NOT NULL,
            dst_case_id TEXT NOT NULL,
            match_type TEXT NOT NULL,
            context_cite TEXT,
            PRIMARY KEY (src_case_id, dst_case_id)
        )
        """
    )
    conn.execute("CREATE INDEX idx_citations_src ON case_citations(src_case_id)")
    conn.execute("CREATE INDEX idx_citations_dst ON case_citations(dst_case_id)")
    conn.commit()

    rows = conn.execute(
        "SELECT case_id, case_title, file_number, judgment_year, full_text FROM cases ORDER BY row_idx ASC"
    ).fetchall()

    # Build lookup dictionaries across all indexed SC judgments
    insc_map: dict[str, str] = {}
    caseno_map: dict[str, str] = {}
    title_map: dict[str, str] = {}
    shorthand_map: dict[str, str] = {}
    year_by_id: dict[str, int] = {}

    for r in rows:
        cid = r["case_id"]
        yr = int(r["judgment_year"] or 2020)
        year_by_id[cid] = yr
        head = f"{r['file_number'] or ''} {(r['full_text'] or '')[:2200]}"
        for m in _INSC_RE.finditer(head):
            key = f"{m.group(1)} INSC {int(m.group(2))}"
            insc_map.setdefault(key, cid)

        if r["file_number"]:
            for cm in _CASE_NO_RE.finditer(r["file_number"]):
                ck = _norm_caseno_key(cm.group(1))
                if len(ck) >= 12:
                    caseno_map.setdefault(ck, cid)

        title = str(r["case_title"] or "").strip()
        if title and not title.startswith("Supreme Court Ruling"):
            tk = _norm_title_key(title)
            if len(tk) >= 14 and " v " in tk:
                title_map.setdefault(tk, cid)
                # Unique first-party surname key for landmark cases
                if cid.startswith("landmark_"):
                    pet_side = tk.split(" v ", 1)[0].strip()
                    if len(pet_side) >= 8 and "union of india" not in pet_side and "state of" not in pet_side:
                        shorthand_map.setdefault(pet_side, cid)

    # Extra high-signal landmark shorthands for 2012-2026 SC cases
    landmark_aliases = {
        "arnesh kumar": "landmark_arnesh_kumar_2014",
        "lalita kumari": "landmark_lalita_kumari_2014",
        "shreya singhal": "landmark_shreya_singhal_2015",
        "k s puttaswamy": "landmark_puttaswamy_2017",
        "justice k s puttaswamy": "landmark_puttaswamy_2017",
        "anuradha bhasin": "landmark_anuradha_bhasin_2020",
        "arjun panditrao": "landmark_arjun_panditrao_2020",
        "sushila aggarwal": "landmark_sushila_aggarwal_2020",
    }
    valid_ids = set(year_by_id.keys())
    for k, v in landmark_aliases.items():
        if v in valid_ids:
            shorthand_map[k] = v

    edges: dict[tuple[str, str], tuple[str, str]] = {}
    out_adj: dict[str, set[str]] = defaultdict(set)
    in_adj: dict[str, set[str]] = defaultdict(set)

    for r in rows:
        src_id = r["case_id"]
        src_yr = year_by_id[src_id]
        txt = str(r["full_text"] or "")
        body = txt[:28000]

        # 1. Neutral Citation matches
        for m in _INSC_RE.finditer(body):
            key = f"{m.group(1)} INSC {int(m.group(2))}"
            dst_id = insc_map.get(key)
            if dst_id and dst_id != src_id and src_yr >= year_by_id.get(dst_id, 2012):
                edges.setdefault((src_id, dst_id), ("neutral_citation", key))
                out_adj[src_id].add(dst_id)
                in_adj[dst_id].add(src_id)

        # 2. Appeal / Petition number matches
        for m in _CASE_NO_RE.finditer(body):
            ck = _norm_caseno_key(m.group(1))
            dst_id = caseno_map.get(ck)
            if dst_id and dst_id != src_id and src_yr >= year_by_id.get(dst_id, 2012):
                edges.setdefault((src_id, dst_id), ("case_number", m.group(1)[:64]))
                out_adj[src_id].add(dst_id)
                in_adj[dst_id].add(src_id)

        # 3. Party-vs-Party precedent matches
        for m in _VS_CASE_RE.finditer(body):
            tk = _norm_title_key(m.group(1))
            dst_id = title_map.get(tk)
            if not dst_id and " v " in tk:
                pet = tk.split(" v ", 1)[0].strip()
                dst_id = shorthand_map.get(pet)
            if dst_id and dst_id != src_id and src_yr >= year_by_id.get(dst_id, 2012):
                edges.setdefault((src_id, dst_id), ("case_name", m.group(1)[:72]))
                out_adj[src_id].add(dst_id)
                in_adj[dst_id].add(src_id)

        # 4. Famous landmark shorthand mentions
        body_low = body.lower()
        for alias, dst_id in shorthand_map.items():
            if dst_id != src_id and src_yr >= year_by_id.get(dst_id, 2012) and alias in body_low:
                edges.setdefault((src_id, dst_id), ("landmark_ref", alias.title()))
                out_adj[src_id].add(dst_id)
                in_adj[dst_id].add(src_id)

    edge_rows = [(s, d, mt, ctx) for (s, d), (mt, ctx) in edges.items()]
    conn.executemany(
        "INSERT OR IGNORE INTO case_citations (src_case_id, dst_case_id, match_type, context_cite) VALUES (?,?,?,?)",
        edge_rows,
    )

    # Power-iteration Legal PageRank across all 11,604 nodes (d = 0.85, 20 iterations)
    n = len(valid_ids)
    pr = {cid: 1.0 / n for cid in valid_ids}
    damping = 0.85
    for _ in range(20):
        new_pr = {cid: (1.0 - damping) / n for cid in valid_ids}
        sink_mass = sum(pr[cid] for cid in valid_ids if not out_adj.get(cid))
        sink_share = damping * sink_mass / n
        for cid in valid_ids:
            new_pr[cid] += sink_share
        for src_id, dsts in list(out_adj.items()):
            if not dsts:
                continue
            share = damping * pr[src_id] / len(dsts)
            for dst_id in dsts:
                new_pr[dst_id] += share
        pr = new_pr

    max_pr = max(pr.values()) or 1.0
    updates = [
        (len(out_adj[cid]), len(in_adj[cid]), round(math.log1p(pr[cid] / max_pr * 100.0), 6), cid)
        for cid in valid_ids
    ]
    conn.executemany(
        "UPDATE cases SET cites_count = ?, cited_by_count = ?, pagerank_score = ? WHERE case_id = ?",
        updates,
    )
    conn.commit()

    top_cited = conn.execute(
        "SELECT case_id, case_title, judgment_year, cited_by_count, cites_count FROM cases ORDER BY cited_by_count DESC LIMIT 10"
    ).fetchall()
    conn.close()
    print(f"Built citation graph in {time.perf_counter()-t0:.2f}s: {len(edge_rows)} directed edges across {n} SC cases.")
    print("Top cited cases:")
    for tc in top_cited:
        print(f"  [{tc['cited_by_count']} cited_by | {tc['cites_count']} cites] {tc['case_title']} ({tc['judgment_year']}) [{tc['case_id']}]")


if __name__ == "__main__":
    main()
