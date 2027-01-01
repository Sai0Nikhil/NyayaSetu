"""Cross-Court Matter Migration & Targeted High Court S3 Ingestion (`s3://indian-high-court-judgments`).

1. Non-destructively migrates `data/cases/sc_cases.sqlite` to support multi-court precedent hierarchy:
   - `cases` columns: `court_level`, `state`, `bench`, `binding_scope`, `state_submission`, `matter_id`
   - Relational matter lineage tables: `matters`, `matter_proceedings`
2. Backfills `state_submission` (State Govt / Pleader / Counter-Affidavit stand separated from Court Holding).
3. Streams a balanced starter pack of 2026 High Court rulings (Telangana `taphc`, Andhra Pradesh `aphc`,
   and Madras Madurai Bench `mdubench`) from public AWS Open Data (`s3://indian-high-court-judgments`),
   appends incremental FastEmbed float16 vectors, and links cross-court `matter_proceedings`.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import re
import sqlite3
import sys
import tarfile
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import fitz
import httpx
import numpy as np
import pyarrow.parquet as pq
from fastembed import TextEmbedding

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from services.case_engine.parser import extract_sc_dossier_fields, extract_state_submission  # noqa: E402

DATA_DIR = Path(os.getenv("CASES_DATA_DIR", str(ROOT / "data" / "cases")))
SQLITE_PATH = DATA_DIR / "sc_cases.sqlite"
EMB_PATH = DATA_DIR / "sc_embeddings.npy"
IDS_PATH = DATA_DIR / "sc_case_ids.json"

HC_S3_BASE = "https://indian-high-court-judgments.s3.amazonaws.com"
EMBED_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")

DEFAULT_BENCHES: tuple[dict[str, str], ...] = (
    {
        "court_code": "36_29",
        "bench": "taphc",
        "state": "Telangana",
        "court_name": "High Court for the State of Telangana",
    },
    {
        "court_code": "28_2",
        "bench": "aphc",
        "state": "Andhra Pradesh",
        "court_name": "High Court of Andhra Pradesh",
    },
    {
        "court_code": "33_10",
        "bench": "mdubench",
        "state": "Tamil Nadu",
        "court_name": "Madras High Court (Madurai Bench)",
    },
)


def migrate_schema(conn: sqlite3.Connection) -> None:
    cols = {r[1] for r in conn.execute("PRAGMA table_info(cases)").fetchall()}
    additions = [
        ("court_level", "TEXT NOT NULL DEFAULT 'supreme_court'"),
        ("state", "TEXT NOT NULL DEFAULT 'All India'"),
        ("bench", "TEXT"),
        ("binding_scope", "TEXT NOT NULL DEFAULT 'Binding Pan-India (Article 141)'"),
        ("state_submission", "TEXT"),
        ("matter_id", "TEXT"),
    ]
    for col_name, col_def in additions:
        if col_name not in cols:
            conn.execute(f"ALTER TABLE cases ADD COLUMN {col_name} {col_def}")

    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS matters (
            matter_id TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            state TEXT NOT NULL,
            dispute_summary TEXT,
            created_at TEXT NOT NULL
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS matter_proceedings (
            proc_id TEXT PRIMARY KEY,
            matter_id TEXT NOT NULL,
            case_id TEXT,
            court_level TEXT NOT NULL,
            court_name TEXT NOT NULL,
            case_no TEXT,
            filing_year INTEGER,
            decision_year INTEGER,
            relation_type TEXT NOT NULL,
            parent_proc_id TEXT,
            summary_label TEXT NOT NULL,
            detail TEXT
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS hc_sync_state (
            s3_key TEXT PRIMARY KEY,
            year INTEGER NOT NULL,
            court_code TEXT NOT NULL,
            bench TEXT NOT NULL,
            ingested_count INTEGER NOT NULL,
            synced_at TEXT NOT NULL
        )
        """
    )
    conn.commit()


def _parse_hc_title(raw_title: str) -> tuple[str | None, str, str | None, str | None]:
    """Parse 'CRLA/129/2026 of Sujit Goldar Vs State of Telangana' cleanly."""
    clean = re.sub(r"\s+", " ", (raw_title or "").strip())
    file_no: str | None = None
    body = clean
    m = re.match(r"^([A-Z./()-]+\s*\d+/\d{4})\s+of\s+(.+)$", clean, re.I)
    if m:
        file_no = m.group(1).strip()
        body = m.group(2).strip()
    parts = re.split(r"\s+Vs\.?\s+|\s+versus\s+|\s+v\.\s+", body, maxsplit=1, flags=re.I)
    if len(parts) == 2:
        pet = parts[0].strip(" ,.")
        resp = parts[1].strip(" ,.")
        title = f"{pet} v. {resp}"
        return file_no, title, pet, resp
    return file_no, body, None, None


def _extract_hc_pdf_text(pdf_bytes: bytes) -> str:
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    if len(doc) == 0:
        return ""
    pages = list(range(min(len(doc), 30)))
    if len(doc) > 35:
        pages.extend(range(len(doc) - 5, len(doc)))
    text = "\n".join(doc[i].get_text("text") for i in pages)
    doc.close()
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def _build_hc_holding_summary(raw_text: str, disposal: str | None, court_name: str) -> str:
    body = re.sub(r"\s+", " ", raw_text).strip()
    # Skip formal High Court date/coram header where possible
    m = re.search(r"\b(?:ORDER|JUDGMENT|ORAL ORDER)\s*[:.-]?\s*", body[:3500], re.I)
    start = m.end() if m else min(380, len(body))
    snippet = body[start : start + 760].strip()
    if len(snippet) < 80:
        snippet = body[:760].strip()
    if disposal and disposal.strip() and disposal.lower() not in snippet.lower():
        snippet = f"{snippet} Final Order: {disposal.strip()} ({court_name})."
    return snippet[:950]


def backfill_state_submissions_and_matters(conn: sqlite3.Connection) -> None:
    """Populate state_submission & cross-court matter_proceedings cleanly on key SC/HC disputes."""
    rows = conn.execute(
        "SELECT row_idx, case_id, case_title, forwardings, judgment_year, full_text FROM cases WHERE state_submission IS NULL AND row_idx < 400"
    ).fetchall()
    updated = 0
    for r in rows:
        sub = extract_state_submission(r["full_text"] or "")
        if sub:
            conn.execute("UPDATE cases SET state_submission = ? WHERE row_idx = ?", (sub, r["row_idx"]))
            updated += 1

    # Seed cross-court lineage for curated multi-court landmarks so DAG branching renders cleanly
    landmarks = [
        {
            "case_id": "landmark_arnesh_kumar_2014",
            "matter_id": "matter_arnesh_kumar_498a",
            "title": "Arnesh Kumar Arrest Notice Guidelines (Patna HC -> Supreme Court)",
            "state": "Bihar",
            "proc_id": "proc_arnesh_patna_hc_2013",
            "court_name": "Patna High Court",
            "case_no": "Cr. Misc. Anticipatory Bail (2013)",
            "filing_year": 2013,
            "decision_year": 2013,
            "relation_type": "impugned_hc_order",
            "parent_proc_id": "origin",
            "summary_label": "Patna HC Denied Anticipatory Bail",
            "detail": "Patna High Court rejected anticipatory bail in Section 498A IPC dispute, triggering Special Leave Petition before Supreme Court.",
        },
        {
            "case_id": "landmark_sushila_aggarwal_2020",
            "matter_id": "matter_sushila_aggarwal_438",
            "title": "Sushila Aggarwal Anticipatory Bail Reference (Delhi HC -> SC 5-Judge Bench)",
            "state": "Delhi",
            "proc_id": "proc_sushila_delhi_hc_2017",
            "court_name": "Delhi High Court",
            "case_no": "Bail Application (2017)",
            "filing_year": 2017,
            "decision_year": 2017,
            "relation_type": "hc_to_sc_reference",
            "parent_proc_id": "appeals",
            "summary_label": "Delhi HC Order Appealed to SC",
            "detail": "Order of Delhi High Court led to 5-Judge Constitution Bench reference settling duration of anticipatory bail across India.",
        },
        {
            "case_id": "landmark_arjun_panditrao_2020",
            "matter_id": "matter_arjun_panditrao_65b",
            "title": "Arjun Panditrao 65B Certificate Dispute (Bombay HC -> Supreme Court)",
            "state": "Maharashtra",
            "proc_id": "proc_arjun_bombay_hc_2017",
            "court_name": "Bombay High Court (Aurangabad Bench)",
            "case_no": "Election Petition (2017)",
            "filing_year": 2014,
            "decision_year": 2017,
            "relation_type": "parallel_hc_compliance",
            "parent_proc_id": "appeals",
            "summary_label": "Bombay HC Election Petition Verdict",
            "detail": "Bombay High Court (Aurangabad Bench) allowed election petition relying on electronic video records, appealed to SC 3-Judge Bench.",
        },
    ]
    now = datetime.now(timezone.utc).isoformat()
    for lm in landmarks:
        conn.execute(
            "INSERT OR IGNORE INTO matters VALUES (?,?,?,?,?)",
            (lm["matter_id"], lm["title"], lm["state"], lm["detail"], now),
        )
        conn.execute(
            "UPDATE cases SET matter_id = ? WHERE case_id = ?",
            (lm["matter_id"], lm["case_id"]),
        )
        conn.execute(
            "INSERT OR IGNORE INTO matter_proceedings VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                lm["proc_id"],
                lm["matter_id"],
                lm["case_id"],
                "high_court",
                lm["court_name"],
                lm["case_no"],
                lm["filing_year"],
                lm["decision_year"],
                lm["relation_type"],
                lm["parent_proc_id"],
                lm["summary_label"],
                lm["detail"],
            ),
        )
    conn.commit()
    print(f"Schema migrated: +{updated} SC state_submission extracts & {len(landmarks)} cross-court matter links seeded.", flush=True)


def sync_high_courts(year: int = 2026, max_per_bench: int = 350, max_part_mb: float = 240.0) -> dict[str, int]:
    if not SQLITE_PATH.exists():
        raise RuntimeError(f"{SQLITE_PATH} not found.")

    t0 = time.time()
    conn = sqlite3.connect(SQLITE_PATH, timeout=60.0)
    conn.row_factory = sqlite3.Row
    migrate_schema(conn)
    backfill_state_submissions_and_matters(conn)

    existing_case_ids = {r[0] for r in conn.execute("SELECT case_id FROM cases").fetchall()}
    synced_keys = {r[0] for r in conn.execute("SELECT s3_key FROM hc_sync_state").fetchall()}
    max_row = conn.execute("SELECT COALESCE(MAX(row_idx), -1) FROM cases").fetchone()[0]
    next_row_idx = int(max_row) + 1

    tmp_dir = Path(tempfile.gettempdir()) / "nyayasetu_hc_sync"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    total_added = 0

    with httpx.Client(follow_redirects=True, timeout=180.0) as client:
        for spec in DEFAULT_BENCHES:
            cc = spec["court_code"]
            bench = spec["bench"]
            state = spec["state"]
            court_name = spec["court_name"]

            # List available tar parts under this year/court/bench and pick compact parts first
            list_url = f"{HC_S3_BASE}/?list-type=2&prefix=data/tar/year={year}/court={cc}/bench={bench}/"
            lr = client.get(list_url, timeout=30.0)
            if lr.status_code != 200:
                print(f"[{state} HC] Failed listing ({lr.status_code}), skipping.")
                continue

            keys_sizes = re.findall(r"<Key>([^<]+)</Key>.*?<Size>(\d+)</Size>", lr.text, re.S)
            tar_candidates = [
                (k, int(sz))
                for k, sz in keys_sizes
                if k.endswith(".tar") and int(sz) <= max_part_mb * 1_000_000 and k not in synced_keys
            ]
            tar_candidates.sort(key=lambda x: x[1])
            if not tar_candidates:
                # Fallback to smallest tar part if all parts exceed cap and none synced yet
                all_tars = [(k, int(sz)) for k, sz in keys_sizes if k.endswith(".tar") and k not in synced_keys]
                all_tars.sort(key=lambda x: x[1])
                tar_candidates = all_tars[:1]

            if not tar_candidates:
                print(f"[{state} HC] Already up-to-date.")
                continue

            # Fetch High Court Parquet metadata
            pq_url = f"{HC_S3_BASE}/metadata/parquet/year={year}/court={cc}/bench={bench}/metadata.parquet"
            pq_resp = client.get(pq_url, timeout=60.0)
            meta_by_pdf: dict[str, dict[str, Any]] = {}
            if pq_resp.status_code == 200:
                tbl = pq.read_table(io.BytesIO(pq_resp.content))
                cols = [c for c in tbl.column_names if c != "raw_html"]
                col_lists = {c: tbl[c].to_pylist() for c in cols}
                for i in range(tbl.num_rows):
                    plink = str(col_lists.get("pdf_link", [""])[i] or "")
                    if plink:
                        meta_by_pdf[Path(plink).name] = {c: col_lists[c][i] for c in cols}
                print(f"[{state} HC] Loaded {len(meta_by_pdf)} parquet records.", flush=True)

            bench_added = 0
            for s3_key, sz in tar_candidates:
                if bench_added >= max_per_bench:
                    break
                tar_path = tmp_dir / f"{bench}_{Path(s3_key).name}"
                print(f"[{state} HC] Downloading {Path(s3_key).name} ({sz/1e6:.1f} MB)...", flush=True)
                with client.stream("GET", f"{HC_S3_BASE}/{s3_key}", timeout=300.0) as r:
                    r.raise_for_status()
                    with open(tar_path, "wb") as f:
                        for chunk in r.iter_bytes(chunk_size=1024 * 256):
                            f.write(chunk)

                part_added = 0
                try:
                    with tarfile.open(tar_path, "r:*") as tf:
                        for member in tf:
                            if bench_added >= max_per_bench:
                                break
                            if not member.isfile() or not member.name.lower().endswith(".pdf"):
                                continue
                            fname = Path(member.name).name
                            cid = f"hc_{bench}_{Path(fname).stem}"
                            if cid in existing_case_ids:
                                continue

                            meta = meta_by_pdf.get(fname, {})
                            if str(meta.get("withheld") or "").lower() == "true":
                                continue

                            fobj = tf.extractfile(member)
                            if fobj is None:
                                continue
                            pdf_bytes = fobj.read()
                            if not pdf_bytes:
                                continue
                            try:
                                raw_text = _extract_hc_pdf_text(pdf_bytes)
                            except Exception:
                                continue
                            if len(raw_text) < 120:
                                continue

                            file_no, parsed_title, pet, resp = _parse_hc_title(str(meta.get("title") or ""))
                            disposal = str(meta.get("disposal_nature") or "").strip() or None
                            holdings = _build_hc_holding_summary(raw_text, disposal, court_name)
                            parsed = extract_sc_dossier_fields(
                                raw_text,
                                summary_text=holdings,
                                default_title=parsed_title or None,
                            )
                            state_sub = extract_state_submission(raw_text)
                            judge = str(meta.get("judge") or "").strip().title() or parsed["judge"]
                            reg_date = str(meta.get("date_of_registration") or "").strip()
                            dec_date = str(meta.get("decision_date") or "").split(" ")[0].strip()

                            years_span = parsed["years_elapsed"]
                            if reg_date and dec_date:
                                try:
                                    y1 = int(reg_date[-4:])
                                    y2 = int(dec_date[:4]) if dec_date[:4].isdigit() else int(dec_date[-4:])
                                    years_span = max(0, y2 - y1)
                                except ValueError:
                                    pass
                            timeline_txt = f"Filed {reg_date or year} → Decided {dec_date or year}" if (reg_date or dec_date) else f"Decided {year}"
                            binding_scope = f"Binding in {state} · Persuasive across India"
                            source_label = f"{court_name} ({year} · {meta.get('cnr') or Path(fname).stem})"

                            record = (
                                next_row_idx,
                                cid,
                                parsed_title or parsed["case_title"],
                                file_no or parsed["file_number"],
                                court_name,
                                year,
                                years_span,
                                timeline_txt,
                                judge,
                                pet or parsed["petitioner"],
                                resp or parsed["respondent"],
                                parsed["petitioner_counsel"],
                                parsed["respondent_counsel"],
                                parsed["forwardings"],
                                json.dumps(parsed["sections_cited"]),
                                holdings,
                                source_label,
                                raw_text[:45_000],
                                "high_court",
                                state,
                                bench,
                                binding_scope,
                                state_sub,
                                None,
                            )
                            conn.execute(
                                "INSERT INTO cases VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                                record,
                            )
                            existing_case_ids.add(cid)
                            next_row_idx += 1
                            part_added += 1
                            bench_added += 1
                            total_added += 1
                finally:
                    tar_path.unlink(missing_ok=True)

                conn.execute(
                    "INSERT OR REPLACE INTO hc_sync_state VALUES (?,?,?,?,?,?)",
                    (s3_key, year, cc, bench, part_added, datetime.now(timezone.utc).isoformat()),
                )
                conn.commit()
                print(f"  -> {bench}: +{part_added} HC orders committed (running +{total_added}).", flush=True)

    if total_added > 0:
        print("Rebuilding SQLite FTS5 index...", flush=True)
        conn.execute("INSERT INTO cases_fts(cases_fts) VALUES('rebuild')")
        conn.commit()

    existing_ids: list[str] = json.loads(IDS_PATH.read_text(encoding="utf-8")) if IDS_PATH.exists() else []
    existing_emb = np.load(EMB_PATH).astype(np.float16) if EMB_PATH.exists() else None
    missing_rows = conn.execute(
        "SELECT row_idx, case_id, case_title, file_number, state, court, sections_cited, holdings FROM cases WHERE row_idx >= ? ORDER BY row_idx ASC",
        (len(existing_ids),),
    ).fetchall()

    if missing_rows:
        print(f"Embedding {len(missing_rows)} High Court orders on CPU...", flush=True)
        texts = []
        new_ids = []
        for r in missing_rows:
            try:
                secs = " ".join(json.loads(r["sections_cited"] or "[]"))
            except ValueError:
                secs = ""
            texts.append(f"{r['court']} {r['state']} {r['case_title']} {r['file_number'] or ''} {secs} {str(r['holdings'] or '')[:850]}")
            new_ids.append(r["case_id"])
        embedder = TextEmbedding(model_name=EMBED_MODEL)
        vecs = np.asarray(list(embedder.embed(texts, batch_size=64)), dtype=np.float32)
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        new_mat = (vecs / norms).astype(np.float16)
        merged = np.vstack([existing_emb, new_mat]) if existing_emb is not None and len(existing_emb) > 0 else new_mat
        tmp_emb = DATA_DIR / "sc_embeddings.tmp.npy"
        np.save(tmp_emb, merged)
        tmp_emb.replace(EMB_PATH)
        IDS_PATH.write_text(json.dumps(existing_ids + new_ids), encoding="utf-8")
        print(f"Updated embeddings: {merged.shape} ({EMB_PATH.stat().st_size / 1e6:.2f} MB)", flush=True)

    conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    conn.execute("PRAGMA journal_mode=DELETE")
    total_all = conn.execute("SELECT COUNT(*) FROM cases").fetchone()[0]
    conn.close()
    print(f"HC Sync DONE in {time.time() - t0:.1f}s: +{total_added} HC orders, total corpus = {total_all}.", flush=True)
    return {"added": total_added, "total": int(total_all)}


def main() -> None:
    p = argparse.ArgumentParser(description="Migrate schema & ingest targeted High Court S3 orders.")
    p.add_argument("--year", type=int, default=2026)
    p.add_argument("--max-per-bench", type=int, default=350)
    p.add_argument("--max-part-mb", type=float, default=240.0)
    args = p.parse_args()
    sync_high_courts(year=args.year, max_per_bench=args.max_per_bench, max_part_mb=args.max_part_mb)


if __name__ == "__main__":
    main()
