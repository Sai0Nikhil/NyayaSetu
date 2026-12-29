"""Fast updater (<2s) to refresh Bare Acts statutes, compute statute_embeddings.npy, and scrub noisy petitioner/section artifacts in sc_cases.sqlite without re-embedding all 7,140 cases."""

from __future__ import annotations

import json
import os
import re
import sqlite3
from pathlib import Path

import numpy as np
from fastembed import TextEmbedding

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "data" / "cases"
SQLITE_PATH = OUT_DIR / "sc_cases.sqlite"
STAT_EMB_PATH = OUT_DIR / "statute_embeddings.npy"
STAT_IDS_PATH = OUT_DIR / "statute_ids.json"


def main() -> None:
    if not SQLITE_PATH.exists():
        raise RuntimeError(f"Missing {SQLITE_PATH}. Run build_case_index.py first.")

    conn = sqlite3.connect(SQLITE_PATH)
    conn.row_factory = sqlite3.Row

    # 1. Reload all Bare Acts JSONs into statutes table
    conn.execute("DELETE FROM statutes")
    bare_dir = ROOT / "data" / "corpus" / "bare_acts"
    stat_count = 0
    stat_ids: list[str] = []
    stat_texts: list[str] = []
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
            conn.execute(
                "INSERT OR REPLACE INTO statutes VALUES (?,?,?,?,?,?,?)",
                (sid, sec, act, title, full_summary[:1000], era, blob.lower()),
            )
            stat_ids.append(sid)
            stat_texts.append(f"{sec}. {title}. {full_summary[:700]}")
            stat_count += 1

    # 2. Scrub 'No. 1' / numeric petitioner junk & context-free section fragments across cases table
    rows = conn.execute("SELECT row_idx, case_title, file_number, judgment_year, petitioner, sections_cited, holdings FROM cases").fetchall()
    updated = 0
    for r in rows:
        pet = r["petitioner"]
        title = r["case_title"]
        dirty = False
        if pet and re.match(r"^(?:no\.?\s*\d+|\d+|one|two|nos\.?)$", pet.strip(), re.I):
            pet = None
            fn = r["file_number"]
            yr = r["judgment_year"]
            title = f"Supreme Court Ruling — {fn} ({yr})" if (fn and yr) else (f"Supreme Court Ruling — {fn}" if fn else "Supreme Court of India Judgment")
            dirty = True

        secs = json.loads(r["sections_cited"] or "[]")
        clean_secs = [
            s for s in secs
            if re.search(
                r"(?:article|constitution|ipc|i\.p\.c|crpc|cr\.p\.c|bns|bnss|bsa|iea|evidence|income|contract|arbitration|companies|motor|corruption|property|act|code)",
                s.lower(),
            )
        ]
        if clean_secs != secs:
            dirty = True

        holdings = re.sub(r"^[%#*_`\s]+", "", str(r["holdings"] or "")).strip()
        if holdings != r["holdings"]:
            dirty = True

        if dirty:
            conn.execute(
                "UPDATE cases SET case_title = ?, petitioner = ?, sections_cited = ?, holdings = ? WHERE row_idx = ?",
                (title, pet, json.dumps(clean_secs), holdings, r["row_idx"]),
            )
            updated += 1

    conn.execute("INSERT INTO cases_fts(cases_fts) VALUES('rebuild')")
    conn.commit()
    conn.close()

    # 3. Precompute unit-normalized float16 statute embeddings
    embedder = TextEmbedding(model_name="BAAI/bge-small-en-v1.5")
    vecs = list(embedder.embed(stat_texts, batch_size=64))
    mat = np.asarray(vecs, dtype=np.float32)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    mat = (mat / norms).astype(np.float16)
    np.save(STAT_EMB_PATH, mat)
    STAT_IDS_PATH.write_text(json.dumps(stat_ids), encoding="utf-8")
    print(f"Refreshed {stat_count} statutes (emb shape={mat.shape}), scrubbed {updated} case rows.")


if __name__ == "__main__":
    main()
