"""Incremental S3 Sync & Backfill for Indian Supreme Court Judgments (2015–2026+).

Streams official eSCR English judgment tarballs and Parquet metadata directly over HTTPS
from `s3://indian-supreme-court-judgments` (`--no-sign-request` not required; uses HTTPS),
appends new records cleanly into `data/cases/sc_cases.sqlite` (preserving existing landmarks
and legacy judgments), computes FastEmbed float16 embeddings only for newly added rows, and
tracks `s3_sync_state` so subsequent daily runs download ONLY newly added `part-*.tar` deltas.

Usage:
  .venv/bin/python services/case_engine/sync_s3_sc.py --start-year 2015 --end-year 2026
  .venv/bin/python services/case_engine/sync_s3_sc.py --start-year 2026 --end-year 2026 --incremental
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

from services.case_engine.parser import extract_sc_dossier_fields  # noqa: E402

DATA_DIR = Path(os.getenv("CASES_DATA_DIR", str(ROOT / "data" / "cases")))
SQLITE_PATH = DATA_DIR / "sc_cases.sqlite"
EMB_PATH = DATA_DIR / "sc_embeddings.npy"
IDS_PATH = DATA_DIR / "sc_case_ids.json"

S3_BASE = "https://indian-supreme-court-judgments.s3.amazonaws.com"
EMBED_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")

_ACRONYMS = {"M/S", "UOI", "SC", "HC", "BNS", "BNSS", "BSA", "IPC", "CRPC", "IT", "NDPS", "PMLA", "GST", "RBI", "SEBI", "CBI", "ED", "NCT", "OR", "ORS.", "ORS", "ANR.", "ANR", "PVT.", "LTD.", "CO."}


def _smart_case_title(raw_title: str) -> str:
    txt = re.sub(r"\s+versus\s+", " v. ", (raw_title or "").strip(), flags=re.I)
    txt = re.sub(r"\s+", " ", txt)
    words = []
    for w in txt.split(" "):
        up = w.upper()
        if w.lower() == "v.":
            words.append("v.")
        elif up in _ACRONYMS or (len(w) <= 4 and "." in w):
            words.append(up)
        elif w.isupper() and len(w) > 1:
            words.append(w.capitalize())
        else:
            words.append(w)
    return " ".join(words).strip()


def _smart_name(raw_name: str | None) -> str | None:
    if not raw_name:
        return None
    s = re.sub(r"\s+", " ", str(raw_name).strip())
    if not s:
        return None
    return _smart_case_title(s)


def _extract_pdf_text(pdf_bytes: bytes) -> str:
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    n_pages = len(doc)
    if n_pages == 0:
        return ""
    if n_pages <= 45:
        pages = list(range(n_pages))
    else:
        # Preserve judgment head/reasoning + closing paragraphs/operative order
        pages = list(range(35)) + list(range(n_pages - 10, n_pages))
    chunks = [doc[i].get_text("text") for i in pages]
    doc.close()
    text = "\n".join(chunks)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    return text


def _build_modern_summary(raw_text: str, description: str | None, disposal: str | None) -> str:
    parts: list[str] = []
    if description and len(description.strip()) > 20:
        parts.append(re.sub(r"\s+", " ", description.strip()))

    # Extract actual judgment reasoning body (skipping top eSCR caption & advocate appearance header)
    if not parts:
        m = re.search(r"\bJUDGMENT\b|\bO\s*R\s*D\s*E\s*R\b", raw_text[:6000])
        start = m.end() if m else min(900, len(raw_text))
        snippet = re.sub(r"\s+", " ", raw_text[start : start + 1400]).strip()
        # Drop leading judge signature line if short
        snippet = re.sub(r"^[A-Z.\s,'-]{3,80}\b(?:C\.?J\.?I?\.?|J\.?)\s*[:.-]?\s*", "", snippet).strip()
        if snippet:
            parts.append(snippet[:750])

    # Extract tail operative line if informative
    tail = re.sub(r"\s+", " ", raw_text[-1400:]).strip()
    tail_m = re.search(r"((?:Accordingly|In the result|For the reasons|We therefore|Appeal(?:s)? (?:is|are) (?:allowed|dismissed)|The writ petition)[^.]{15,240}\.)", tail, re.I)
    if tail_m:
        parts.append(tail_m.group(1).strip())

    if disposal and disposal.strip():
        disp = disposal.strip()
        if disp.lower() not in " ".join(parts).lower():
            parts.append(f"Final Order: {disp}.")

    out = " ".join(parts).strip()
    if len(out) > 950:
        out = out[:947].rsplit(" ", 1)[0] + "..."
    return out


def _ensure_sync_table(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS s3_sync_state (
            s3_key TEXT PRIMARY KEY,
            year INTEGER NOT NULL,
            part_name TEXT NOT NULL,
            file_count INTEGER NOT NULL,
            synced_at TEXT NOT NULL
        )
        """
    )


def _fetch_year_metadata(client: httpx.Client, year: int) -> dict[str, dict[str, Any]]:
    url = f"{S3_BASE}/metadata/parquet/year={year}/metadata.parquet"
    resp = client.get(url, timeout=60.0)
    if resp.status_code != 200:
        print(f"  [WARN] Metadata parquet missing for {year} (HTTP {resp.status_code}); continuing with PDF text extraction.")
        return {}
    table = pq.read_table(io.BytesIO(resp.content))
    cols = table.column_names
    meta_map: dict[str, dict[str, Any]] = {}
    n = table.num_rows
    col_data = {c: table[c].to_pylist() for c in cols if c != "raw_html"}
    for i in range(n):
        p = str(col_data.get("path", [""])[i] or "").strip()
        if not p:
            continue
        meta_map[p] = {c: col_data[c][i] for c in col_data}
    return meta_map


def _fetch_index_json(client: httpx.Client, year: int) -> dict[str, Any] | None:
    url = f"{S3_BASE}/data/tar/year={year}/english/english.index.json"
    resp = client.get(url, timeout=30.0)
    if resp.status_code != 200:
        print(f"  [WARN] No english.index.json for {year} (HTTP {resp.status_code})")
        return None
    return resp.json()


def _download_tar_to_tmp(client: httpx.Client, url: str, dest: Path) -> None:
    with client.stream("GET", url, timeout=300.0) as resp:
        resp.raise_for_status()
        with open(dest, "wb") as f:
            for chunk in resp.iter_bytes(chunk_size=1024 * 256):
                f.write(chunk)


def sync_years(
    start_year: int,
    end_year: int,
    incremental: bool = False,
    keep_tar: bool = False,
    reload_url: str | None = None,
) -> dict[str, int]:
    if not SQLITE_PATH.exists():
        raise RuntimeError(f"{SQLITE_PATH} does not exist. Run build_case_index.py first.")

    t_start = time.time()
    conn = sqlite3.connect(SQLITE_PATH, timeout=60.0)
    conn.row_factory = sqlite3.Row
    _ensure_sync_table(conn)

    existing_case_ids: set[str] = {
        r[0] for r in conn.execute("SELECT case_id FROM cases").fetchall()
    }
    existing_title_years: set[tuple[str, int | None]] = {
        (re.sub(r"[^a-z0-9]+", "", (r[0] or "").lower())[:48], r[1])
        for r in conn.execute("SELECT case_title, judgment_year FROM cases WHERE case_id LIKE 'landmark_%'").fetchall()
    }
    synced_parts: set[str] = {
        r[0] for r in conn.execute("SELECT s3_key FROM s3_sync_state").fetchall()
    }
    max_row = conn.execute("SELECT COALESCE(MAX(row_idx), -1) FROM cases").fetchone()[0]
    next_row_idx = int(max_row) + 1

    total_added = 0
    total_skipped = 0

    tmp_dir = Path(tempfile.gettempdir()) / "nyayasetu_s3_sync"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    with httpx.Client(follow_redirects=True, timeout=120.0) as client:
        for year in range(start_year, end_year + 1):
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
                if incremental and s3_key in synced_parts:
                    continue
                if s3_key in synced_parts:
                    continue
                pending_parts.append((part_name, s3_key, part.get("files") or []))

            if not pending_parts:
                print(f"[{year}] Already up-to-date ({len(parts)} part(s)).", flush=True)
                continue

            print(f"[{year}] Fetching metadata.parquet & {len(pending_parts)} tar part(s)...", flush=True)
            meta_map = _fetch_year_metadata(client, year)

            year_added = 0
            for part_name, s3_key, _listed_files in pending_parts:
                tar_url = f"{S3_BASE}/{s3_key}"
                tar_path = tmp_dir / f"{year}_{part_name}"
                t_dl = time.time()
                print(f"  Downloading {s3_key}...", flush=True)
                _download_tar_to_tmp(client, tar_url, tar_path)
                sz_mb = tar_path.stat().st_size / 1e6
                print(f"  Downloaded {sz_mb:.1f} MB in {time.time() - t_dl:.1f}s -> extracting...", flush=True)

                part_added = 0
                try:
                    with tarfile.open(tar_path, "r:*") as tf:
                        for member in tf:
                            if not member.isfile() or not member.name.lower().endswith(".pdf"):
                                continue
                            stem = Path(member.name).stem
                            clean_stem = re.sub(r"_EN$", "", stem, flags=re.I)
                            cid = f"escr_{clean_stem}"
                            if cid in existing_case_ids:
                                total_skipped += 1
                                continue

                            fobj = tf.extractfile(member)
                            if fobj is None:
                                continue
                            pdf_bytes = fobj.read()
                            if not pdf_bytes:
                                continue

                            try:
                                raw_text = _extract_pdf_text(pdf_bytes)
                            except Exception:
                                continue
                            if len(raw_text) < 80:
                                continue

                            meta = meta_map.get(clean_stem) or meta_map.get(stem) or {}
                            raw_title = str(meta.get("title") or "").strip()
                            nice_title = _smart_case_title(raw_title) if raw_title else None

                            # Deduplicate against curated landmark rulings
                            if nice_title:
                                tkey = (re.sub(r"[^a-z0-9]+", "", nice_title.lower())[:48], year)
                                if tkey in existing_title_years:
                                    total_skipped += 1
                                    continue

                            summary_hint = _build_modern_summary(
                                raw_text,
                                str(meta.get("description") or ""),
                                str(meta.get("disposal_nature") or ""),
                            )
                            parsed = extract_sc_dossier_fields(
                                raw_text,
                                summary_text=summary_hint,
                                default_title=nice_title,
                            )

                            sc_case_id = str(meta.get("case_id") or "").strip()
                            parsed_file_no = parsed["file_number"]
                            if sc_case_id and parsed_file_no and sc_case_id not in parsed_file_no:
                                file_number = f"{parsed_file_no} ({sc_case_id})"
                            else:
                                file_number = parsed_file_no or sc_case_id or None

                            judge = _smart_name(meta.get("judge")) or parsed["judge"]
                            petitioner = _smart_name(meta.get("petitioner")) or parsed["petitioner"]
                            respondent = _smart_name(meta.get("respondent")) or parsed["respondent"]
                            citation = str(meta.get("citation") or "").strip()
                            dec_date = str(meta.get("decision_date") or "").strip()

                            timeline = parsed["timeline"]
                            if dec_date and timeline and dec_date not in timeline:
                                timeline = f"{timeline} · Decided {dec_date}"
                            elif dec_date and not timeline:
                                timeline = f"Decided on {dec_date}"

                            source_tag = citation or sc_case_id or clean_stem
                            source_label = f"Supreme Court of India eSCR ({year} · {source_tag})"
                            stored_text = raw_text[:55_000]

                            record = (
                                next_row_idx,
                                cid,
                                nice_title or parsed["case_title"],
                                file_number,
                                "Supreme Court of India",
                                year,
                                parsed["years_elapsed"],
                                timeline,
                                judge,
                                petitioner,
                                respondent,
                                parsed["petitioner_counsel"],
                                parsed["respondent_counsel"],
                                parsed["forwardings"],
                                json.dumps(parsed["sections_cited"]),
                                parsed["holdings"],
                                source_label,
                                stored_text,
                            )
                            conn.execute(
                                """INSERT INTO cases (
                                    row_idx, case_id, case_title, file_number, court, judgment_year,
                                    years_elapsed, timeline, judge, petitioner, respondent,
                                    petitioner_counsel, respondent_counsel, forwardings,
                                    sections_cited, holdings, source_label, full_text
                                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                                record,
                            )
                            existing_case_ids.add(cid)
                            next_row_idx += 1
                            part_added += 1
                            year_added += 1
                            total_added += 1
                finally:
                    if not keep_tar and tar_path.exists():
                        tar_path.unlink(missing_ok=True)

                conn.execute(
                    "INSERT OR REPLACE INTO s3_sync_state VALUES (?,?,?,?,?)",
                    (
                        s3_key,
                        year,
                        part_name,
                        part_added,
                        datetime.now(timezone.utc).isoformat(),
                    ),
                )
                conn.commit()
                print(f"  -> {part_name}: +{part_added} new judgments committed (running total +{total_added}).", flush=True)

            print(f"[{year}] Completed (+{year_added} judgments).", flush=True)

    # Rebuild FTS5 index across all rows if new rows were added
    if total_added > 0:
        print("Rebuilding SQLite FTS5 index...", flush=True)
        conn.execute("INSERT INTO cases_fts(cases_fts) VALUES('rebuild')")
        conn.commit()

    # Synchronize vector embeddings incrementally so we never re-embed already-embedded rows
    existing_ids: list[str] = json.loads(IDS_PATH.read_text(encoding="utf-8")) if IDS_PATH.exists() else []
    existing_emb = np.load(EMB_PATH).astype(np.float16) if EMB_PATH.exists() else None
    num_emb = len(existing_ids)

    missing_rows = conn.execute(
        "SELECT row_idx, case_id, case_title, file_number, sections_cited, holdings FROM cases WHERE row_idx >= ? ORDER BY row_idx ASC",
        (num_emb,),
    ).fetchall()

    if missing_rows:
        print(f"Computing FastEmbed vectors for {len(missing_rows)} newly added SC judgments...", flush=True)
        t_emb = time.time()
        texts_to_embed: list[str] = []
        new_ids: list[str] = []
        for r in missing_rows:
            try:
                secs = " ".join(json.loads(r["sections_cited"] or "[]"))
            except ValueError:
                secs = ""
            texts_to_embed.append(f"{r['case_title']} {r['file_number'] or ''} {secs} {str(r['holdings'] or '')[:850]}")
            new_ids.append(r["case_id"])

        embedder = TextEmbedding(model_name=EMBED_MODEL)
        vecs = list(embedder.embed(texts_to_embed, batch_size=64))
        new_mat = np.asarray(vecs, dtype=np.float32)
        norms = np.linalg.norm(new_mat, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        new_mat = (new_mat / norms).astype(np.float16)

        if existing_emb is not None and len(existing_emb) > 0:
            merged_mat = np.vstack([existing_emb, new_mat])
        else:
            merged_mat = new_mat

        tmp_emb = DATA_DIR / "sc_embeddings.tmp.npy"
        np.save(tmp_emb, merged_mat)
        tmp_emb.replace(EMB_PATH)
        IDS_PATH.write_text(json.dumps(existing_ids + new_ids), encoding="utf-8")
        print(f"Embeddings updated: shape={merged_mat.shape} ({EMB_PATH.stat().st_size / 1e6:.2f} MB) in {time.time() - t_emb:.1f}s", flush=True)

    # Flush WAL cleanly into main sqlite file so Docker bind-mounted containers read clean state
    conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    conn.execute("PRAGMA journal_mode=DELETE")
    total_cases = conn.execute("SELECT COUNT(*) FROM cases").fetchone()[0]
    conn.close()

    if reload_url and total_added > 0:
        try:
            r = httpx.post(reload_url, timeout=15.0)
            print(f"Triggered live case-engine reload ({reload_url}) -> HTTP {r.status_code}", flush=True)
        except Exception as exc:
            print(f"[WARN] Could not trigger live reload at {reload_url}: {exc}", flush=True)

    print(
        f"DONE in {time.time() - t_start:.1f}s: +{total_added} new SC cases ingested, "
        f"{total_skipped} skipped/deduped, total indexed cases = {total_cases}.",
        flush=True,
    )
    return {"added": total_added, "skipped": total_skipped, "total": int(total_cases)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Backfill & incrementally sync Indian Supreme Court S3 judgments.")
    parser.add_argument("--start-year", type=int, default=2015)
    parser.add_argument("--end-year", type=int, default=2026)
    parser.add_argument("--incremental", action="store_true", help="Skip already-synced S3 tar parts.")
    parser.add_argument("--keep-tar", action="store_true", help="Keep downloaded tar files in /tmp.")
    parser.add_argument("--reload-url", type=str, default=None, help="Optional case-engine /corpus/reload URL.")
    args = parser.parse_args()
    sync_years(
        start_year=args.start_year,
        end_year=args.end_year,
        incremental=args.incremental,
        keep_tar=args.keep_tar,
        reload_url=args.reload_url,
    )


if __name__ == "__main__":
    main()
