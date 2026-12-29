"""End-to-end verification tests for Public Sign Up / Log In and Dual-Engine Case Finder."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "services" / "auth_service"))
sys.path.insert(0, str(ROOT))


def _auth_client() -> TestClient:
    os.environ["AUTH_USE_INMEMORY"] = "true"
    os.environ["JWT_SECRET_KEY"] = "test-secret-nyayasetu"
    import services.auth_service.main as auth_main

    return TestClient(auth_main.app)


def test_public_signup_login_duplicate_conflict_and_refresh():
    with _auth_client() as client:
        # Public Sign Up creates user and returns JWT pair
        r = client.post(
            "/auth/signup",
            json={
                "full_name": "Ananya Iyer",
                "email": "ananya@example.com",
                "password": "StrongPassword123",
            },
        )
        assert r.status_code == 201, r.text
        data = r.json()
        assert data["user"]["email"] == "ananya@example.com"
        assert data["user"]["role"] == "user"
        assert "access_token" in data and "refresh_token" in data

        # Duplicate signup returns 409 Conflict
        dup = client.post(
            "/auth/signup",
            json={
                "full_name": "Ananya Iyer",
                "email": "ananya@example.com",
                "password": "StrongPassword123",
            },
        )
        assert dup.status_code == 409

        # Login succeeds
        login_res = client.post(
            "/auth/login",
            json={"email": "ananya@example.com", "password": "StrongPassword123"},
        )
        assert login_res.status_code == 200
        tok = login_res.json()["access_token"]

        # Protected /auth/me works
        me_res = client.get("/auth/me", headers={"Authorization": f"Bearer {tok}"})
        assert me_res.status_code == 200
        assert me_res.json()["full_name"] == "Ananya Iyer"

        # Refresh token rotates cleanly
        ref_res = client.post("/auth/refresh", json={"refresh_token": data["refresh_token"]})
        assert ref_res.status_code == 200
        assert "access_token" in ref_res.json()


def test_nyayasetu_local_search_gemini_guard_and_pdf_txt_download(tmp_path):
    """Build a focused SQLite store and verify NyayaSetu search, PDF/TXT downloads, and Gemini guard."""
    import json
    import sqlite3
    from nyayasetu_shared.schemas import CaseSearchResponse, CourtCaseDossier
    from services.case_engine import main as ce_main

    # Build lightweight isolated DB for fast unit test
    db_path = tmp_path / "sc_cases.sqlite"
    conn = sqlite3.connect(db_path)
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
    conn.execute(
        "INSERT INTO cases VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (
            0,
            "landmark_arnesh_kumar_2014",
            "Arnesh Kumar v. State of Bihar",
            "Criminal Appeal No. 1277 of 2014",
            "Supreme Court of India",
            2014,
            1,
            "2013 -> 2014 (1 yrs span)",
            "Chandramauli Kr. Prasad, J.",
            "Arnesh Kumar",
            "State of Bihar",
            "Counsel for Petitioner",
            "Counsel for State of Bihar",
            "Appeal against Patna High Court denying anticipatory bail under Section 498A IPC.",
            json.dumps(["Section 498A IPC", "Section 41A CrPC", "Section 35(3) BNSS"]),
            "No automatic arrest without Section 41A CrPC / Section 35(3) BNSS notice.",
            "Curated Landmark SC Judgment",
            "Full Supreme Court Judgment text of Arnesh Kumar v. State of Bihar (2014).",
        ),
    )
    conn.execute("INSERT INTO cases_fts(cases_fts) VALUES('rebuild')")
    conn.execute(
        "INSERT INTO statutes VALUES (?,?,?,?,?,?,?)",
        (
            "bnss_35",
            "Section 35(3) BNSS 2023",
            "Bharatiya Nagarik Suraksha Sanhita, 2023",
            "Notice of appearance before police",
            "Mandatory written notice for offences up to 7 years (replaces Section 41A CrPC).",
            "bns_2023",
            "section 35(3) bnss 2023 41a crpc arrest notice 498a 85 bns",
        ),
    )
    conn.commit()
    conn.close()

    os.environ["CASE_ENGINE_SKIP_LOAD"] = "true"
    ce_main.store.conn = sqlite3.connect(db_path, check_same_thread=False)
    ce_main.store.conn.row_factory = sqlite3.Row
    ce_main.store.total_judgments = 1
    ce_main.store.total_statutes = 1
    ce_main.store.years_covered = "2014–2014"
    ce_main.store.embeddings = None
    ce_main.store.embedder = None

    with _auth_client() as auth_c:
        tok = auth_c.post(
            "/auth/signup",
            json={"full_name": "Tester", "email": "t@example.com", "password": "Password1"},
        ).json()["access_token"]

    os.environ["JWT_SECRET_KEY"] = "test-secret-nyayasetu"
    with TestClient(ce_main.app) as client:
        # Unauthenticated search rejected with 401
        unauth = client.post("/search/nyayasetu", json={"query": "arrest without 41A notice"})
        assert unauth.status_code == 401

        # Authenticated NyayaSetu search returns structured dossier & download links
        res = client.post(
            "/search/nyayasetu",
            headers={"Authorization": f"Bearer {tok}"},
            json={"query": "police arrest without 41A notice under 498A IPC"},
        )
        assert res.status_code == 200, res.text
        body = res.json()
        assert body["engine"] == "nyayasetu"
        assert len(body["cases"]) == 1
        dossier = body["cases"][0]
        assert dossier["file_number"] == "Criminal Appeal No. 1277 of 2014"
        assert dossier["judge"] == "Chandramauli Kr. Prasad, J."
        assert dossier["download_pdf_url"].endswith("format=pdf")
        assert dossier["download_txt_url"].endswith("format=txt")
        assert len(dossier["chronology"]) == 4
        assert [step["step_id"] for step in dossier["chronology"]] == [
            "origin",
            "appeals",
            "supreme_court",
            "judgment",
        ]
        for step in dossier["chronology"]:
            assert 1 <= len(step["short_label"].split()) <= 6
            assert step["detail"]

        # Download TXT
        txt_dl = client.get("/cases/landmark_arnesh_kumar_2014/download?format=txt")
        assert txt_dl.status_code == 200
        assert "Criminal Appeal No. 1277 of 2014" in txt_dl.text

        # Download PDF
        pdf_dl = client.get("/cases/landmark_arnesh_kumar_2014/download?format=pdf")
        assert pdf_dl.status_code == 200
        assert pdf_dl.content.startswith(b"%PDF")

        # Gemini without API key returns 400 guidance
        os.environ.pop("GEMINI_API_KEY", None)
        gem_missing = client.post(
            "/search/gemini",
            headers={"Authorization": f"Bearer {tok}"},
            json={"query": "arrest without notice"},
        )
        assert gem_missing.status_code == 400

        # Gemini with mocked cloud call works cleanly
        mock_resp = CaseSearchResponse(
            engine="gemini",
            query="arrest without notice",
            analysis="Gemini analysis",
            applicable_sections=["Section 35(3) BNSS"],
            cases=[
                CourtCaseDossier(
                    case_id="gemini_ref_0",
                    case_title="Arnesh Kumar v. State of Bihar",
                    holdings="Check notice requirement.",
                )
            ],
        )
        with patch("services.case_engine.main._search_gemini_cloud", return_value=mock_resp):
            gem_ok = client.post(
                "/search/gemini",
                headers={"Authorization": f"Bearer {tok}", "X-Gemini-Api-Key": "dummy-key"},
                json={"query": "arrest without notice"},
            )
            assert gem_ok.status_code == 200
            assert gem_ok.json()["engine"] == "gemini"

        # Backend voice search cleans filler speech, restores citations, and retrieves dossier
        async def _fake_asr(*_args, **_kwargs):
            return ("uh hello nyayasetu please find cases for arnes kumar arrest without section forty one a notice", "faster_whisper")

        with patch("services.case_engine.main._transcribe_via_voice_worker", side_effect=_fake_asr):
            voice_res = client.post(
                "/search/voice",
                headers={"Authorization": f"Bearer {tok}"},
                files={"audio": ("voice.webm", b"dummy-audio-bytes", "audio/webm")},
                data={"engine": "nyayasetu", "top_k": "3"},
            )
            assert voice_res.status_code == 200, voice_res.text
            vjson = voice_res.json()
            assert vjson["asr_provider"] == "faster_whisper"
            assert "Arnesh Kumar" in vjson["transcript"]
            assert len(vjson["cases"]) >= 1
            assert vjson["cases"][0]["file_number"] == "Criminal Appeal No. 1277 of 2014"

        # Multilingual Telugu voice search preserves Telugu transcript & bridges query via offline/indic bridge
        async def _fake_te_asr(*_args, **_kwargs):
            return ("పోలీసులు నోటీసు లేకుండా అరెస్టు చేశారు", "iisc_sravani", "te")

        with patch("services.case_engine.main._transcribe_via_voice_worker", side_effect=_fake_te_asr):
            with patch("nyayasetu_shared.indic_bridge.translate_legal_text", return_value="police arrest without notice"):
                with patch("services.case_engine.main.translate_legal_text", return_value="police arrest without notice"):
                    te_res = client.post(
                        "/search/voice",
                        headers={"Authorization": f"Bearer {tok}"},
                        files={"audio": ("te.wav", b"dummy-audio-bytes", "audio/wav")},
                        data={"engine": "nyayasetu", "top_k": "3", "language": "te"},
                    )
                    assert te_res.status_code == 200, te_res.text
                    te_json = te_res.json()
                    assert te_json["asr_provider"] == "iisc_sravani"
                    assert te_json["detected_language"] == "te"
                    assert "పోలీసులు" in te_json["transcript"]
                    assert te_json["translated_query"] == "police arrest without notice"
                    assert len(te_json["cases"]) >= 1

    ce_main.store.close()
