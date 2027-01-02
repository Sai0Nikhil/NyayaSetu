"""Rebuild NyayaSetu corpus cleanly to Supreme Court ONLY — Last 15 Years (2012–2026):

1. Removes all High Court orders (`court_level = 'high_court'`) and all pre-2012 cases (`judgment_year < 2012`).
2. Streams & ingests official 2012, 2013, 2014 Supreme Court eSCR PDFs from `s3://indian-supreme-court-judgments`
   (extending the 2015–2026 S3 archive to a full clean 15-year window: 2012–2026).
3. Saves actual original Supreme Court PDFs for 2026 visibly on disk at `data/cases/raw_pdfs/2026/*.pdf`
   and populates `raw_pdf_path` on 2026 SC cases so users can inspect & download raw original PDFs.
4. Repacks `row_idx` contiguously, rebuilds `cases_fts`, and recomputes aligned `sc_embeddings.npy`
   + `holding_embeddings.npy` (`BAAI/bge-small-en-v1.5`, GPU FP16 when CUDA is available).
"""

from __future__ import annotations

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

import fitz
import httpx
import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from services.case_engine.parser import extract_sc_dossier_fields  # noqa: E402
from services.case_engine.sync_s3_sc import (  # noqa: E402
    S3_BASE,
    _download_tar_to_tmp,
    _ensure_sync_table,
    _fetch_index_json,
    _fetch_year_metadata,
    _smart_case_title,
    _smart_name,
)

DATA_DIR = Path(os.getenv("CASES_DATA_DIR", str(ROOT / "data" / "cases")))
SQLITE_PATH = DATA_DIR / "sc_cases.sqlite"
EMB_PATH = DATA_DIR / "sc_embeddings.npy"
HOLD_EMB_PATH = DATA_DIR / "holding_embeddings.npy"
IDS_PATH = DATA_DIR / "sc_case_ids.json"
RAW_2026_DIR = DATA_DIR / "raw_pdfs" / "2026"


def _extract_pdf_with_pages(pdf_bytes: bytes) -> str:
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    pages: list[str] = []
    for idx, page in enumerate(doc, start=1):
        txt = page.get_text("text").strip()
        if txt:
            pages.append(f"[Page {idx}]\n{txt}")
        if idx >= 40:
            break
    doc.close()
    return "\n\n".join(pages).strip()


def _prune_to_sc_15_years(conn: sqlite3.Connection) -> None:
    cols = {r[1] for r in conn.execute("PRAGMA table_info(cases)").fetchall()}
    if "raw_pdf_path" not in cols:
        conn.execute("ALTER TABLE cases ADD COLUMN raw_pdf_path TEXT")
        conn.commit()

    before = conn.execute("SELECT COUNT(*) FROM cases").fetchone()[0]
    hc_del = conn.execute("DELETE FROM cases WHERE court_level = 'high_court'").rowcount
    old_del = conn.execute(
        "DELETE FROM cases WHERE judgment_year IS NULL OR judgment_year < 2012"
    ).rowcount
    # Clear HC sync state
    try:
        conn.execute("DELETE FROM hc_sync_state")
    except sqlite3.OperationalError:
        pass
    conn.commit()
    after = conn.execute("SELECT COUNT(*) FROM cases").fetchone()[0]
    print(f"Pruned corpus: {before} -> {after} SC 2012–2026 rows (removed {hc_del} HC + {old_del} pre-2012 rows).", flush=True)


def _sync_missing_years_and_2026_pdfs(conn: sqlite3.Connection) -> None:
    _ensure_sync_table(conn)
    existing_case_ids: set[str] = {r[0] for r in conn.execute("SELECT case_id FROM cases").fetchall()}
    synced_parts: set[str] = {r[0] for r in conn.execute("SELECT s3_key FROM s3_sync_state").fetchall()}
    max_row = conn.execute("SELECT COALESCE(MAX(row_idx), -1) FROM cases").fetchone()[0]
    next_row_idx = int(max_row) + 1

    RAW_2026_DIR.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(tempfile.gettempdir()) / "nyayasetu_s3_sync_15y"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    with httpx.Client(follow_redirects=True, timeout=180.0) as client:
        # 1. Ingest 2012, 2013, 2014 (plus any unsynced 2015–2026 deltas)
        for year in range(2012, 2027):
            idx_data = _fetch_index_json(client, year)
            if not idx_data:
                continue
            parts = idx_data.get("parts") or []
            pending_parts = []
            for part in parts:
                part_name = str(part.get("name") or "")
                if not part_name.endswith(".tar"):
                    continue
                s3_key = f"data/tar/year={year}/english/{part_name}"
                # Always process 2026 tars if raw_pdfs/2026 doesn't have PDFs yet
                need_raw_2026 = year == 2026 and len(list(RAW_2026_DIR.glob("*.pdf"))) < 250
                if s3_key in synced_parts and not need_raw_2026:
                    continue
                pending_parts.append((part_name, s3_key))

            if not pending_parts:
                print(f"[{year}] Already synced.", flush=True)
                continue

            print(f"[{year}] Fetching metadata.parquet & {len(pending_parts)} tar part(s)...", flush=True)
            meta_map = _fetch_year_metadata(client, year)
            year_added = 0
            year_raw_pdfs = 0

            for part_name, s3_key in pending_parts:
                tar_url = f"{S3_BASE}/{s3_key}"
                tar_path = tmp_dir / f"{year}_{part_name}"
                t_dl = time.time()
                print(f"  Downloading {s3_key}...", flush=True)
                _download_tar_to_tmp(client, tar_url, tar_path)
                print(f"  Downloaded {tar_path.stat().st_size / 1e6:.1f} MB in {time.time() - t_dl:.1f}s", flush=True)

                part_added = 0
                try:
                    with tarfile.open(tar_path, "r:*") as tf:
                        for member in tf:
                            if not member.isfile() or not member.name.lower().endswith(".pdf"):
                                continue
                            stem = Path(member.name).stem
                            clean_stem = re.sub(r"_EN$", "", stem, flags=re.I)
                            cid = f"escr_{clean_stem}"

                            fobj = tf.extractfile(member)
                            if fobj is None:
                                continue
                            pdf_bytes = fobj.read()

                            rel_pdf_path: str | None = None
                            if year == 2026:
                                pdf_out = RAW_2026_DIR / f"{clean_stem}.pdf"
                                if not pdf_out.exists():
                                    pdf_out.write_bytes(pdf_bytes)
                                    year_raw_pdfs += 1
                                rel_pdf_path = f"raw_pdfs/2026/{clean_stem}.pdf"
                                if cid in existing_case_ids:
                                    conn.execute(
                                        "UPDATE cases SET raw_pdf_path = ? WHERE case_id = ?",
                                        (rel_pdf_path, cid),
                                    )
                                    continue

                            if cid in existing_case_ids:
                                continue

                            try:
                                raw_text = _extract_pdf_with_pages(pdf_bytes)
                            except Exception:
                                continue
                            if len(raw_text) < 250:
                                continue

                            m = meta_map.get(clean_stem, {})
                            title_raw = str(m.get("title") or "").strip()
                            pet = _smart_name(m.get("pet"))
                            resp = _smart_name(m.get("res"))
                            if not title_raw and pet and resp:
                                title_raw = f"{pet} v. {resp}"
                            title = _smart_case_title(title_raw) if title_raw else ""

                            parsed = extract_sc_dossier_fields(raw_text=raw_text, default_title=title or None)
                            if not title:
                                title = parsed["case_title"]

                            nc_disp = str(m.get("nc_display") or "").strip()
                            case_id_meta = str(m.get("case_id") or "").strip()
                            file_no = parsed["file_number"] or (case_id_meta or None)
                            if nc_disp and file_no and nc_disp not in file_no:
                                file_no = f"{file_no} ({nc_disp})"
                            elif nc_disp and not file_no:
                                file_no = nc_disp

                            judge = _smart_name(m.get("judge")) or parsed["judge"]
                            dec_date = str(m.get("decision_date") or "").strip()
                            j_year = parsed["judgment_year"] or year
                            if dec_date and re.match(r"^\d{4}", dec_date):
                                j_year = int(dec_date[:4])
                            timeline = parsed["timeline"] or (f"Decided on {dec_date}" if dec_date else f"Decided in {j_year}")
                            stored_text = raw_text[:28000]
                            source_label = f"Supreme Court of India (eSCR S3 · {j_year})"

                            conn.execute(
                                """INSERT INTO cases (
                                    row_idx, case_id, case_title, file_number, court, judgment_year,
                                    years_elapsed, timeline, judge, petitioner, respondent,
                                    petitioner_counsel, respondent_counsel, forwardings,
                                    sections_cited, holdings, source_label, full_text,
                                    court_level, state, binding_scope, raw_pdf_path
                                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                                (
                                    next_row_idx,
                                    cid,
                                    title,
                                    file_no,
                                    "Supreme Court of India",
                                    j_year,
                                    parsed["years_elapsed"],
                                    timeline,
                                    judge,
                                    pet,
                                    resp,
                                    parsed["petitioner_counsel"],
                                    parsed["respondent_counsel"],
                                    parsed["forwardings"],
                                    json.dumps(parsed["sections_cited"]),
                                    parsed["holdings"],
                                    source_label,
                                    stored_text,
                                    "supreme_court",
                                    "All India",
                                    "Binding Pan-India (Article 141)",
                                    rel_pdf_path,
                                ),
                            )
                            existing_case_ids.add(cid)
                            next_row_idx += 1
                            part_added += 1
                            year_added += 1
                finally:
                    if tar_path.exists():
                        tar_path.unlink(missing_ok=True)

                conn.execute(
                    "INSERT OR REPLACE INTO s3_sync_state VALUES (?,?,?,?,?)",
                    (s3_key, year, part_name, part_added, datetime.now(timezone.utc).isoformat()),
                )
                conn.commit()
                print(f"  -> {part_name}: +{part_added} new SC cases (raw 2026 PDFs saved: {year_raw_pdfs})", flush=True)

            print(f"[{year}] Done (+{year_added} cases).", flush=True)


def _repack_and_embed(conn: sqlite3.Connection) -> None:
    print("Repacking row_idx contiguously (landmarks first, then chronological SC 2012–2026)...", flush=True)
    rows = conn.execute(
        """
        SELECT case_id FROM cases
        ORDER BY CASE WHEN case_id LIKE 'landmark_%' THEN 0 ELSE 1 END, judgment_year DESC, case_id ASC
        """
    ).fetchall()

    # Assign temporary negative indices first to avoid UNIQUE(row_idx) collisions
    for idx, r in enumerate(rows):
        conn.execute("UPDATE cases SET row_idx = ? WHERE case_id = ?", (-(idx + 1), r["case_id"]))
    conn.execute("UPDATE cases SET row_idx = -row_idx - 1")
    conn.commit()

    print("Rebuilding cases_fts...", flush=True)
    conn.execute("INSERT INTO cases_fts(cases_fts) VALUES('rebuild')")
    conn.commit()

    all_rows = conn.execute(
        "SELECT row_idx, case_id, case_title, file_number, sections_cited, holdings, court, state FROM cases ORDER BY row_idx ASC"
    ).fetchall()
    doc_texts: list[str] = []
    hold_texts: list[str] = []
    case_ids: list[str] = []
    for r in all_rows:
        case_ids.append(r["case_id"])
        try:
            secs = ", ".join(json.loads(r["sections_cited"] or "[]")[:8])
        except ValueError:
            secs = ""
        title = str(r["case_title"] or "")
        fn = str(r["file_number"] or "")
        hold = str(r["holdings"] or "")
        doc_texts.append(f"{title} {fn} {secs} {hold[:850]}".strip())
        hold_texts.append(f"{title} ({r['court']}). Provisions: {secs}. Holding: {hold[:700]}".strip())

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Computing sc_embeddings & holding_embeddings for {len(case_ids)} SC cases on {device}...", flush=True)
    t_emb = time.perf_counter()
    tok = AutoTokenizer.from_pretrained("BAAI/bge-small-en-v1.5")
    model = AutoModel.from_pretrained("BAAI/bge-small-en-v1.5").to(device)
    if device == "cuda":
        model = model.half()
    model.eval()

    def encode_all(texts: list[str]) -> np.ndarray:
        out = np.empty((len(texts), 384), dtype=np.float16)
        bs = 128
        with torch.no_grad():
            for i in range(0, len(texts), bs):
                enc = tok(texts[i : i + bs], padding=True, truncation=True, max_length=256, return_tensors="pt").to(device)
                vec = model(**enc).last_hidden_state[:, 0, :].float()
                vec = torch.nn.functional.normalize(vec, p=2, dim=1)
                out[i : i + bs] = vec.cpu().numpy().astype(np.float16)
        return out

    sc_vecs = encode_all(doc_texts)
    hold_vecs = encode_all(hold_texts)
    np.save(EMB_PATH, sc_vecs)
    np.save(HOLD_EMB_PATH, hold_vecs)
    IDS_PATH.write_text(json.dumps(case_ids), encoding="utf-8")

    conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    conn.execute("PRAGMA journal_mode=DELETE")
    conn.execute("VACUUM")
    print(
        f"Rebuild complete: {len(case_ids)} Supreme Court judgments (2012–2026), "
        f"vectors shape={sc_vecs.shape} computed in {time.perf_counter() - t_emb:.1f}s.",
        flush=True,
    )


def main() -> None:
    if not SQLITE_PATH.exists():
        raise RuntimeError(f"Missing {SQLITE_PATH}")
    conn = sqlite3.connect(SQLITE_PATH, timeout=60.0)
    conn.row_factory = sqlite3.Row
    try:
        _prune_to_sc_15_years(conn)
        _sync_missing_years_and_2026_pdfs(conn)
        _repack_and_embed(conn)
    finally:
        conn.close()


if __name__ == "__main__":
    main()
