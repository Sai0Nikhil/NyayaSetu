"""Upgrade sc_cases.sqlite & vector indices for sharper Indian legal retrieval:

1. Expands `statutes` from 53 handpicked provisions to ~2,000+ real official Indian Bare Act
   sections parsed from cached `geekyrakshit/indian-legal-acts` (BNS 2023, BNSS 2023, BSA 2023,
   Motor Vehicles Act 1988, Prevention of Corruption Act 1988, NI Act 1881, IT Act 2000,
   Transfer of Property Act 1882, Indian Contract Act 1872, Hindu Marriage Act 1955,
   Consumer Protection Act 2019, Arbitration & Conciliation Act 1996) merged with the curated
   Constitution/IPC/CrPC/crosswalk JSONs in `data/corpus/bare_acts/`.
2. Builds SQLite FTS5 (`statutes_fts`) + `statute_embeddings.npy` (`BAAI/bge-small-en-v1.5`)
   across all expanded Bare Act provisions for sub-5ms hybrid statute search.
3. Builds `holding_embeddings.npy` (`(N, 384)` float16) strictly over `case_title +
   sections_cited + holdings` across all indexed SC + HC judgments so semantic ranking targets
   judicial ratio rather than noisy counsel headers.
"""

from __future__ import annotations

import json
import re
import sqlite3
import time
from pathlib import Path

import numpy as np
from datasets import load_dataset
from fastembed import TextEmbedding

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "data" / "cases"
SQLITE_PATH = OUT_DIR / "sc_cases.sqlite"
STAT_EMB_PATH = OUT_DIR / "statute_embeddings.npy"
STAT_IDS_PATH = OUT_DIR / "statute_ids.json"
HOLD_EMB_PATH = OUT_DIR / "holding_embeddings.npy"

TARGET_ACTS: dict[str, tuple[str, str]] = {
    "The Bharatiya Nyaya Sanhita, 2023": ("BNS 2023", "bns_2023"),
    "The Bharatiya Nagarik Suraksha Sanhita, 2023": ("BNSS 2023", "bnss_2023"),
    "The Bharatiya Sakshya Adhiniyam, 2023": ("BSA 2023", "bsa_2023"),
    "The Motor Vehicles Act, 1988": ("Motor Vehicles Act, 1988", "motor_vehicles_1988"),
    "The Prevention of Corruption Act, 1988": ("Prevention of Corruption Act, 1988", "pca_1988"),
    "The Negotiable Instruments Act, 1881": ("Negotiable Instruments Act, 1881", "ni_act_1881"),
    "The Information Technology Act, 2000": ("Information Technology Act, 2000", "it_act_2000"),
    "The Transfer of Property Act, 1882": ("Transfer of Property Act, 1882", "tpa_1882"),
    "The Indian Contract Act, 1872": ("Indian Contract Act, 1872", "contract_1872"),
    "The Hindu Marriage Act, 1955": ("Hindu Marriage Act, 1955", "hma_1955"),
    "The Consumer Protection Act, 2019": ("Consumer Protection Act, 2019", "cpa_2019"),
    "The Arbitration and Conciliation Act, 1996": ("Arbitration & Conciliation Act, 1996", "arbitration_1996"),
}

_ENACT_RE = re.compile(r"(?:BE it enacted by Parliament|PRELIMINARY\s*\n+\s*(?:\*\*)?1\.)")
_SEC_START_RE = re.compile(
    r"(?m)^(?:\*{1,2})?(?:\[)?(\d+[A-Z]{0,2})\.\s+([^\n—–\-]{3,140}?)\s*[—–\-]{1,3}\s*(?:\*{0,2})"
)


def _clean_md_text(raw: str) -> str:
    txt = re.sub(r"\*{1,2}", "", raw)
    txt = re.sub(r"\n-{3,}\n", "\n", txt)
    txt = re.sub(r"\s+", " ", txt).strip()
    return txt


def _norm_sec_key(act_short: str, sec_num: str) -> tuple[str, str]:
    act_k = re.sub(r"[^a-z0-9]+", "", act_short.lower())
    sec_k = re.sub(r"[^a-z0-9]+", "", sec_num.lower())
    return act_k, sec_k


def _extract_sections_from_act_md(md: str, act_short: str, code_era: str) -> list[dict]:
    """Parse individual statutory sections from a Central Act Markdown document."""
    enact_matches = list(_ENACT_RE.finditer(md))
    body = md[enact_matches[-1].start() :] if enact_matches else md
    matches = list(_SEC_START_RE.finditer(body))
    if not matches:
        return []

    seen_num: dict[str, dict] = {}
    for i, m in enumerate(matches):
        sec_num = m.group(1).strip()
        raw_title = _clean_md_text(m.group(2)).rstrip(".")
        # Skip noise matches like stray footnote numbers or empty titles
        if not raw_title or len(raw_title) < 4 or raw_title[0].islower():
            continue
        end = matches[i + 1].start() if i + 1 < len(matches) else len(body)
        chunk = _clean_md_text(body[m.end() : min(end, m.end() + 1800)])
        if len(chunk) < 25:
            continue
        # Keep the longest body text if amendment notes trigger a duplicate number
        prev = seen_num.get(sec_num)
        if prev and len(prev["summary"]) >= len(chunk):
            continue
        seen_num[sec_num] = {
            "sec_num": sec_num,
            "section": f"Section {sec_num} {act_short}",
            "act_name": act_short,
            "title": raw_title[:160],
            "summary": chunk[:950],
            "era": code_era,
        }
    return list(seen_num.values())


def main() -> None:
    t0 = time.perf_counter()
    if not SQLITE_PATH.exists():
        raise RuntimeError(f"Missing {SQLITE_PATH}. Run build_case_index.py first.")

    conn = sqlite3.connect(SQLITE_PATH)
    conn.row_factory = sqlite3.Row

    # 1. Load curated Bare Acts first (preserves Constitution + IPC/CrPC/IEA crosswalks)
    rows_to_insert: list[tuple[str, str, str, str, str, str, str]] = []
    curated_keys: set[tuple[str, str]] = set()
    bare_dir = ROOT / "data" / "corpus" / "bare_acts"
    stat_count = 0

    for jf in sorted(bare_dir.glob("*.json")):
        data = json.loads(jf.read_text(encoding="utf-8"))
        top_act = str(data.get("act_name") or jf.stem.replace("_", " ").upper()).strip() if isinstance(data, dict) else jf.stem.upper()
        top_era = str(data.get("code_era") or "indian_law").strip() if isinstance(data, dict) else "indian_law"
        entries = data if isinstance(data, list) else data.get("sections") or data.get("provisions") or []
        for entry in entries:
            sec = str(entry.get("citation_ref") or entry.get("section") or entry.get("number") or "").strip()
            act = str(entry.get("act") or entry.get("act_name") or top_act).strip()
            title = str(entry.get("heading") or entry.get("title") or sec).strip()
            text = str(entry.get("text") or entry.get("summary") or "").strip()
            era = str(entry.get("code_era") or entry.get("era") or top_era).strip()
            if not sec or not text:
                continue
            sid = f"{jf.stem}_{stat_count:04d}"
            equiv = f"{entry.get('legacy_equivalent', '')} {entry.get('bns_equivalent', '')}".strip()
            full_summary = f"{text} ({equiv})" if equiv else text
            blob = f"{sec} {act} {title} {text} {equiv}"
            rows_to_insert.append((sid, sec, act, title, full_summary[:1000], era, blob.lower()))
            num_m = re.search(r"\b(\d+[A-Z]?)\b", sec)
            if num_m:
                curated_keys.add(_norm_sec_key(act.split("/")[0], num_m.group(1)))
                for short_lbl, _ in TARGET_ACTS.values():
                    if short_lbl.lower().split()[0] in sec.lower() or short_lbl.lower().split()[0] in act.lower():
                        curated_keys.add(_norm_sec_key(short_lbl, num_m.group(1)))
            stat_count += 1

    # 2. Expand with full Central Bare Acts from cached geekyrakshit/indian-legal-acts
    ds = load_dataset("geekyrakshit/indian-legal-acts", split="central")
    hf_added = 0
    for row in ds:
        st = (row.get("Short Title") or "").strip()
        if st not in TARGET_ACTS:
            continue
        act_short, era = TARGET_ACTS[st]
        parsed = _extract_sections_from_act_md(row.get("Markdown") or "", act_short, era)
        for item in parsed:
            if _norm_sec_key(act_short, item["sec_num"]) in curated_keys:
                continue
            sid = f"{era}_{item['sec_num']}_{stat_count:05d}"
            blob = f"{item['section']} {item['act_name']} {item['title']} {item['summary']}"
            rows_to_insert.append(
                (sid, item["section"], item["act_name"], item["title"], item["summary"], item["era"], blob.lower())
            )
            stat_count += 1
            hf_added += 1

    conn.execute("DELETE FROM statutes")
    conn.executemany("INSERT OR REPLACE INTO statutes VALUES (?,?,?,?,?,?,?)", rows_to_insert)

    # Create / rebuild FTS5 index over statutes for fast lexical search across 2,000+ provisions
    conn.execute("DROP TABLE IF EXISTS statutes_fts")
    conn.execute(
        """
        CREATE VIRTUAL TABLE statutes_fts USING fts5(
            section, act_name, title, summary, search_blob,
            content='statutes', content_rowid='rowid'
        )
        """
    )
    conn.execute("INSERT INTO statutes_fts(statutes_fts) VALUES('rebuild')")
    conn.commit()

    print(f"Indexed {len(rows_to_insert)} Bare Act statutes (+{hf_added} from geekyrakshit/indian-legal-acts).")

    # 3. Embed all statutes with BAAI/bge-small-en-v1.5
    embedder = TextEmbedding(model_name="BAAI/bge-small-en-v1.5")
    stat_rows = conn.execute("SELECT statute_id, section, title, summary FROM statutes ORDER BY rowid").fetchall()
    stat_ids = [r["statute_id"] for r in stat_rows]
    stat_texts = [f"{r['section']}. {r['title']}. {r['summary'][:600]}" for r in stat_rows]
    stat_vecs = np.asarray(list(embedder.embed(stat_texts, batch_size=64)), dtype=np.float32)
    stat_norms = np.linalg.norm(stat_vecs, axis=1, keepdims=True) + 1e-12
    stat_vecs = (stat_vecs / stat_norms).astype(np.float16)
    np.save(STAT_EMB_PATH, stat_vecs)
    STAT_IDS_PATH.write_text(json.dumps(stat_ids), encoding="utf-8")
    print(f"Saved {STAT_EMB_PATH.name} shape={stat_vecs.shape}")

    # 4. Build dedicated judicial holding embeddings across all SC + HC cases
    case_rows = conn.execute(
        "SELECT row_idx, case_title, sections_cited, holdings, court, state FROM cases ORDER BY row_idx"
    ).fetchall()
    hold_texts: list[str] = []
    for r in case_rows:
        try:
            secs = ", ".join(json.loads(r["sections_cited"] or "[]")[:8])
        except ValueError:
            secs = ""
        title = str(r["case_title"] or "")
        hold = str(r["holdings"] or "")[:700]
        court_meta = f"{r['court'] or ''} {r['state'] or ''}".strip()
        hold_texts.append(f"{title} ({court_meta}). Provisions: {secs}. Holding: {hold}".strip())

    t_emb = time.perf_counter()
    hold_vecs = np.asarray(list(embedder.embed(hold_texts, batch_size=64)), dtype=np.float32)
    hold_norms = np.linalg.norm(hold_vecs, axis=1, keepdims=True) + 1e-12
    hold_vecs = (hold_vecs / hold_norms).astype(np.float16)
    np.save(HOLD_EMB_PATH, hold_vecs)
    conn.close()
    print(
        f"Saved {HOLD_EMB_PATH.name} shape={hold_vecs.shape} "
        f"in {time.perf_counter() - t_emb:.1f}s (total {time.perf_counter() - t0:.1f}s)."
    )


if __name__ == "__main__":
    main()
