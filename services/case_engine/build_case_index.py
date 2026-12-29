"""Build the offline Indian Supreme Court & Bare-Acts Hybrid Index (SQLite FTS5 + FastEmbed float16 vectors).

Ingests:
  1. 10 curated landmark SC judgments in data/corpus/judgments/
  2. All 7,130 real Supreme Court judgments from cached ninadn/indian-legal (train + test)
  3. All Bare Acts & IPC<->BNS crosswalks in data/corpus/bare_acts/

Outputs (written to data/cases/, ignored by git):
  - sc_cases.sqlite   (cases table + FTS5 index + statutes table)
  - sc_embeddings.npy (N x 384 float16 unit-normalized embeddings for instant cosine search)
  - sc_case_ids.json  (aligned row_idx -> case_id mapping)
"""

from __future__ import annotations

import csv
import glob
import json
import os
import re
import sqlite3
import sys
import time
from pathlib import Path

import fitz
import numpy as np
from fastembed import TextEmbedding

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from services.case_engine.parser import extract_sc_dossier_fields  # noqa: E402

csv.field_size_limit(10_000_000)

OUT_DIR = ROOT / "data" / "cases"
SQLITE_PATH = OUT_DIR / "sc_cases.sqlite"
EMB_PATH = OUT_DIR / "sc_embeddings.npy"
IDS_PATH = OUT_DIR / "sc_case_ids.json"

LANDMARK_METADATA: dict[str, dict] = {
    "arnesh_kumar_2014": {
        "case_title": "Arnesh Kumar v. State of Bihar",
        "file_number": "Criminal Appeal No. 1277 of 2014",
        "judgment_year": 2014,
        "timeline": "2014 (Supreme Court Special Leave Petition (Crl.) No. 9127 of 2013 → 2014)",
        "years_elapsed": 1,
        "judge": "Chandramauli Kr. Prasad, J. & Pinaki Chandra Ghose, J.",
        "petitioner": "Arnesh Kumar",
        "respondent": "State of Bihar & Anr.",
        "petitioner_counsel": "Counsel for Petitioner (Arnesh Kumar)",
        "respondent_counsel": "Counsel for State of Bihar",
        "forwardings": "Appeal by special leave against order of the Patna High Court denying anticipatory bail under Section 498A IPC.",
        "sections_cited": ["Section 498A IPC", "Section 85 BNS", "Section 41 CrPC", "Section 41A CrPC", "Section 35(3) BNSS", "Article 21 Constitution of India"],
    },
    "puttaswamy_2017": {
        "case_title": "Justice K.S. Puttaswamy (Retd.) v. Union of India",
        "file_number": "Writ Petition (Civil) No. 494 of 2012",
        "judgment_year": 2017,
        "timeline": "2012 → 2015 Reference → 2017 9-Judge Constitution Bench (5 yrs)",
        "years_elapsed": 5,
        "judge": "J.S. Khehar C.J., D.Y. Chandrachud J., S.K. Kaul J., J. Chelameswar J., S.A. Bobde J., et al.",
        "petitioner": "Justice K.S. Puttaswamy (Retd.) & Ors.",
        "respondent": "Union of India & Ors.",
        "petitioner_counsel": "Gopal Subramanium, Shyam Divan, Arvind Datar, Anand Grover, et al.",
        "respondent_counsel": "K.K. Venugopal (Attorney General for India), Tushar Mehta (ASG), et al.",
        "forwardings": "Referred by 3-Judge Bench (2015) to 9-Judge Constitution Bench to reconsider M.P. Sharma (1954) & Kharak Singh (1962).",
        "sections_cited": ["Article 21 Constitution of India", "Article 14 Constitution of India", "Article 19 Constitution of India"],
    },
    "anuradha_bhasin_2020": {
        "case_title": "Anuradha Bhasin v. Union of India",
        "file_number": "Writ Petition (Civil) No. 1031 of 2019",
        "judgment_year": 2020,
        "timeline": "Aug 2019 → Jan 2020 (1 yr)",
        "years_elapsed": 1,
        "judge": "N.V. Ramana, J., R. Subhash Reddy, J. & B.R. Gavai, J.",
        "petitioner": "Anuradha Bhasin (Executive Editor, Kashmir Times)",
        "respondent": "Union of India & Ors.",
        "petitioner_counsel": "Vrinda Grover, Kapil Sibal, Huzefa Ahmadi, et al.",
        "respondent_counsel": "K.K. Venugopal (AG), Tushar Mehta (SG)",
        "forwardings": "Original Writ Petition under Article 32 of the Constitution challenging J&K telecom/internet suspension.",
        "sections_cited": ["Article 19(1)(a) Constitution of India", "Article 19(1)(g) Constitution of India", "Article 19(2) Constitution of India", "Section 144 CrPC", "Section 163 BNSS"],
    },
    "shreya_singhal_2015": {
        "case_title": "Shreya Singhal v. Union of India",
        "file_number": "Writ Petition (Criminal) No. 167 of 2012",
        "judgment_year": 2015,
        "timeline": "2012 → 2015 (3 yrs)",
        "years_elapsed": 3,
        "judge": "J. Chelameswar, J. & Rohinton Fali Nariman, J.",
        "petitioner": "Shreya Singhal & Ors.",
        "respondent": "Union of India",
        "petitioner_counsel": "Soli J. Sorabjee, Arvind Datar, Gopal Sankaranarayanan, et al.",
        "respondent_counsel": "Tushar Mehta (ASG)",
        "forwardings": "Original Article 32 Writ Petitions challenging Section 66A Information Technology Act, 2000.",
        "sections_cited": ["Article 19(1)(a) Constitution of India", "Article 19(2) Constitution of India", "Section 66A IT Act 2000", "Section 79 IT Act 2000"],
    },
    "lalita_kumari_2014": {
        "case_title": "Lalita Kumari v. Govt. of Uttar Pradesh",
        "file_number": "Writ Petition (Criminal) No. 68 of 2008",
        "judgment_year": 2014,
        "timeline": "2008 → 2012 Reference → Nov 2013/2014 (6 yrs)",
        "years_elapsed": 6,
        "judge": "P. Sathasivam C.J., B.S. Chauhan J., Ranjana Prakash Desai J., Ranjan Gogoi J., S.A. Bobde J.",
        "petitioner": "Lalita Kumari (Minor through Bhola Kamat)",
        "respondent": "Government of Uttar Pradesh & Ors.",
        "petitioner_counsel": "S.B. Upadhyay, et al.",
        "respondent_counsel": "Siddharth Luthra (ASG), Ratnakar Dash, et al.",
        "forwardings": "Constitution Bench reference on mandatory registration of FIR upon cognizable offence disclosure.",
        "sections_cited": ["Section 154 CrPC", "Section 173 BNSS", "Article 21 Constitution of India"],
    },
    "sushila_aggarwal_2020": {
        "case_title": "Sushila Aggarwal v. State (NCT of Delhi)",
        "file_number": "Special Leave Petition (Criminal) No. 7281-7282 of 2017",
        "judgment_year": 2020,
        "timeline": "2017 → 2018 Reference → Jan 2020 5-Judge Bench (3 yrs)",
        "years_elapsed": 3,
        "judge": "Arun Mishra J., Indira Banerjee J., Vineet Saran J., M.R. Shah J., S. Ravindra Bhat J.",
        "petitioner": "Sushila Aggarwal & Ors.",
        "respondent": "State (NCT of Delhi) & Anr.",
        "petitioner_counsel": "Harin P. Raval (Amicus Curiae), et al.",
        "respondent_counsel": "Tushar Mehta (SG), Vikramjit Banerjee (ASG)",
        "forwardings": "Reference to 5-Judge Constitution Bench resolving conflict between Gurbaksh Singh Sibbia (1980) and Salauddin Abdulsamad Shaikh (1996).",
        "sections_cited": ["Section 438 CrPC", "Section 482 BNSS", "Article 21 Constitution of India"],
    },
    "arjun_panditrao_2020": {
        "case_title": "Arjun Panditrao Khotkar v. Kailash Kushanrao Gorantyal",
        "file_number": "Civil Appeal No. 20825-20826 of 2017",
        "judgment_year": 2020,
        "timeline": "2014 Election → 2017 Bombay HC → Jul 2020 SC 3-Judge Bench (6 yrs)",
        "years_elapsed": 6,
        "judge": "Rohinton Fali Nariman J., S. Ravindra Bhat J., V. Ramasubramanian J.",
        "petitioner": "Arjun Panditrao Khotkar",
        "respondent": "Kailash Kushanrao Gorantyal & Ors.",
        "petitioner_counsel": "Meenakshi Arora, et al.",
        "respondent_counsel": "Devadatt Kamat, et al.",
        "forwardings": "Appeal from Bombay High Court (Aurangabad Bench) election petition decision; clarifying Anvar P.V. v. P.K. Basheer (2014).",
        "sections_cited": ["Section 65B Indian Evidence Act", "Section 63 BSA 2023", "Section 65A Indian Evidence Act"],
    },
    "kesavananda_bharati_1973": {
        "case_title": "Kesavananda Bharati v. State of Kerala",
        "file_number": "Writ Petition (Civil) No. 135 of 1970",
        "judgment_year": 1973,
        "timeline": "1970 → Apr 1973 13-Judge Constitution Bench (3 yrs)",
        "years_elapsed": 3,
        "judge": "S.M. Sikri C.J., H.R. Khanna J., K.S. Hegde J., A.N. Ray J., et al. (13-Judge Bench)",
        "petitioner": "His Holiness Kesavananda Bharati Sripadagalvaru",
        "respondent": "State of Kerala & Anr.",
        "petitioner_counsel": "N.A. Palkhivala, F.S. Nariman, Soli Sorabjee, et al.",
        "respondent_counsel": "Niren De (AG), H.M. Seervai, Lal Narayan Sinha",
        "forwardings": "13-Judge Bench reconsidering Golak Nath v. State of Punjab (1967) and the 24th, 25th, and 29th Constitutional Amendments.",
        "sections_cited": ["Article 368 Constitution of India", "Article 13 Constitution of India", "Article 32 Constitution of India"],
    },
    "maneka_gandhi_1978": {
        "case_title": "Maneka Gandhi v. Union of India",
        "file_number": "Writ Petition (Civil) No. 231 of 1977",
        "judgment_year": 1978,
        "timeline": "Jul 1977 Impounding → Jan 1978 7-Judge Bench (1 yr)",
        "years_elapsed": 1,
        "judge": "M.H. Beg C.J., P.N. Bhagwati J., Y.V. Chandrachud J., V.R. Krishna Iyer J., et al.",
        "petitioner": "Maneka Gandhi",
        "respondent": "Union of India",
        "petitioner_counsel": "Soli J. Sorabjee, et al.",
        "respondent_counsel": "S.V. Gupte (Attorney General for India)",
        "forwardings": "Original Article 32 Writ Petition expanding Article 21 personal liberty beyond A.K. Gopalan (1950).",
        "sections_cited": ["Article 21 Constitution of India", "Article 14 Constitution of India", "Article 19 Constitution of India", "Section 10(3)(c) Passports Act 1967"],
    },
    "bachan_singh_1980": {
        "case_title": "Bachan Singh v. State of Punjab",
        "file_number": "Criminal Appeal No. 273 of 1979",
        "judgment_year": 1980,
        "timeline": "Sessions Trial → Punjab & Haryana HC → May 1980 5-Judge Bench",
        "years_elapsed": 2,
        "judge": "Y.V. Chandrachud C.J., P.N. Bhagwati J., R.S. Sarkaria J., A.C. Gupta J., N.L. Untwalia J.",
        "petitioner": "Bachan Singh",
        "respondent": "State of Punjab",
        "petitioner_counsel": "R.K. Garg, H.K. Puri, et al.",
        "respondent_counsel": "Soli J. Sorabjee (SG), R.S. Sodhi, et al.",
        "forwardings": "Appeal from Punjab & Haryana High Court affirming death sentence; constitutional challenge to Section 302 IPC.",
        "sections_cited": ["Section 302 IPC", "Section 103 BNS", "Section 354(3) CrPC", "Section 393(3) BNSS", "Article 21 Constitution of India"],
    },
}


def _find_cached_csvs() -> list[tuple[str, Path]]:
    snaps = sorted(
        glob.glob(os.path.expanduser("~/.cache/huggingface/hub/datasets--ninadn--indian-legal/snapshots/*"))
    )
    out: list[tuple[str, Path]] = []
    if not snaps:
        return out
    snap = Path(snaps[-1])
    for split in ("train", "test"):
        p = snap / f"{split}.csv"
        if p.exists():
            out.append((split, p))
    return out


def _read_judgment_file(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        doc = fitz.open(path)
        return "\n".join(page.get_text("text") for page in doc)
    return path.read_text(encoding="utf-8", errors="replace")


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if SQLITE_PATH.exists():
        SQLITE_PATH.unlink()

    conn = sqlite3.connect(SQLITE_PATH)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute(
        """
        CREATE TABLE cases (
            row_idx INTEGER PRIMARY KEY,
            case_id TEXT UNIQUE NOT NULL,
            case_title TEXT NOT NULL,
            file_number TEXT,
            court TEXT NOT NULL,
            judgment_year INTEGER,
            years_elapsed INTEGER,
            timeline TEXT,
            judge TEXT,
            petitioner TEXT,
            respondent TEXT,
            petitioner_counsel TEXT,
            respondent_counsel TEXT,
            forwardings TEXT,
            sections_cited TEXT,
            holdings TEXT NOT NULL,
            source_label TEXT NOT NULL,
            full_text TEXT NOT NULL
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE statutes (
            statute_id TEXT PRIMARY KEY,
            section TEXT NOT NULL,
            act_name TEXT NOT NULL,
            title TEXT NOT NULL,
            summary TEXT NOT NULL,
            era TEXT NOT NULL,
            search_blob TEXT NOT NULL
        )
        """
    )
    conn.execute(
        """
        CREATE VIRTUAL TABLE cases_fts USING fts5(
            case_id UNINDEXED,
            case_title,
            file_number,
            judge,
            petitioner,
            respondent,
            sections_cited,
            holdings,
            content='cases',
            content_rowid='row_idx'
        )
        """
    )

    embed_texts: list[str] = []
    case_ids: list[str] = []
    row_idx = 0

    # 1. Load 10 curated landmark Supreme Court judgments first
    judgments_dir = ROOT / "data" / "corpus" / "judgments"
    for p in sorted(judgments_dir.iterdir()):
        if p.suffix.lower() not in (".txt", ".pdf"):
            continue
        stem = p.stem
        raw = _read_judgment_file(p)
        meta = LANDMARK_METADATA.get(stem, {})
        parsed = extract_sc_dossier_fields(raw, default_title=meta.get("case_title"))
        holding_match = re.search(r"\[COURT_HOLDING\]\s*(.+?)(?=\[FINAL_ORDER\]|$)", raw, re.S)
        order_match = re.search(r"\[FINAL_ORDER\]\s*(.+)$", raw, re.S)
        holdings = parsed["holdings"]
        if holding_match:
            holdings = holding_match.group(1).strip()
            if order_match:
                holdings = f"{holdings} Final Order: {order_match.group(1).strip()}"

        record = (
            row_idx,
            f"landmark_{stem}",
            meta.get("case_title") or parsed["case_title"],
            meta.get("file_number") or parsed["file_number"],
            "Supreme Court of India",
            meta.get("judgment_year") or parsed["judgment_year"],
            meta.get("years_elapsed") if "years_elapsed" in meta else parsed["years_elapsed"],
            meta.get("timeline") or parsed["timeline"],
            meta.get("judge") or parsed["judge"],
            meta.get("petitioner") or parsed["petitioner"],
            meta.get("respondent") or parsed["respondent"],
            meta.get("petitioner_counsel") or parsed["petitioner_counsel"],
            meta.get("respondent_counsel") or parsed["respondent_counsel"],
            meta.get("forwardings") or parsed["forwardings"],
            json.dumps(meta.get("sections_cited") or parsed["sections_cited"]),
            holdings,
            "Curated Landmark SC Judgment",
            raw,
        )
        conn.execute("INSERT INTO cases VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", record)
        sec_str = " ".join(meta.get("sections_cited") or parsed["sections_cited"])
        embed_texts.append(f"{record[2]} {record[3] or ''} {sec_str} {holdings[:900]}")
        case_ids.append(record[1])
        row_idx += 1

    # 2. Load 7,130 real Supreme Court judgments from ninadn/indian-legal
    csvs = _find_cached_csvs()
    if not csvs:
        print("WARNING: ninadn/indian-legal cache not found; index contains curated cases only.")
    for split, csv_path in csvs:
        with open(csv_path, encoding="utf-8", errors="replace") as f:
            reader = csv.DictReader(f)
            for idx, row in enumerate(reader):
                raw = (row.get("Text") or "").strip()
                summary = (row.get("Summary") or "").strip()
                if not raw:
                    continue
                parsed = extract_sc_dossier_fields(raw, summary_text=summary)
                cid = f"sc_{split}_{idx:04d}"
                sec_json = json.dumps(parsed["sections_cited"])
                record = (
                    row_idx,
                    cid,
                    parsed["case_title"],
                    parsed["file_number"],
                    parsed["court"],
                    parsed["judgment_year"],
                    parsed["years_elapsed"],
                    parsed["timeline"],
                    parsed["judge"],
                    parsed["petitioner"],
                    parsed["respondent"],
                    parsed["petitioner_counsel"],
                    parsed["respondent_counsel"],
                    parsed["forwardings"],
                    sec_json,
                    parsed["holdings"],
                    f"Supreme Court Archive ({split})",
                    raw,
                )
                conn.execute("INSERT INTO cases VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", record)
                sec_str = " ".join(parsed["sections_cited"])
                embed_texts.append(f"{parsed['case_title']} {parsed['file_number'] or ''} {sec_str} {parsed['holdings'][:800]}")
                case_ids.append(cid)
                row_idx += 1

    conn.execute("INSERT INTO cases_fts(cases_fts) VALUES('rebuild')")

    # 3. Load Bare Acts JSON files into statutes table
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
            conn.execute(
                "INSERT OR REPLACE INTO statutes VALUES (?,?,?,?,?,?,?)",
                (sid, sec, act, title, full_summary[:1000], era, blob.lower()),
            )
            stat_count += 1

    conn.commit()
    conn.close()

    print(f"SQLite built: {row_idx} cases, {stat_count} bare-act provisions in {time.time() - t0:.1f}s")

    # 4. Precompute FastEmbed BGE-small embeddings (unit-normalized float16)
    t_emb = time.time()
    embedder = TextEmbedding(model_name="BAAI/bge-small-en-v1.5")
    vecs = list(embedder.embed(embed_texts, batch_size=128))
    mat = np.asarray(vecs, dtype=np.float32)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    mat = (mat / norms).astype(np.float16)
    np.save(EMB_PATH, mat)
    IDS_PATH.write_text(json.dumps(case_ids), encoding="utf-8")
    print(f"Embeddings saved: shape={mat.shape} ({EMB_PATH.stat().st_size / 1e6:.2f} MB) in {time.time() - t_emb:.1f}s")


if __name__ == "__main__":
    main()
