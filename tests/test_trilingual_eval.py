"""Trilingual (English, Telugu, Hindi) retrieval quality benchmark against live NyayaSetu index."""

from __future__ import annotations

import json
import os
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
SQLITE_PATH = ROOT / "data" / "cases" / "sc_cases.sqlite"
EVAL_PATH = ROOT / "tests" / "eval_trilingual_queries.json"


@pytest.mark.skipif(not SQLITE_PATH.exists(), reason="Full SC SQLite corpus not present")
def test_trilingual_conversational_retrieval_accuracy():
    os.environ["CASE_ENGINE_SKIP_LOAD"] = "false"
    os.environ["AUTH_USE_INMEMORY"] = "true"
    os.environ["JWT_SECRET_KEY"] = "test-secret-nyayasetu-eval-key-32bytes"

    from services.auth_service import main as auth_main
    from services.case_engine import main as ce_main

    cases = json.loads(EVAL_PATH.read_text(encoding="utf-8"))

    with TestClient(auth_main.app) as auth_c:
        tok = auth_c.post(
            "/auth/signup",
            json={"full_name": "EvalRunner", "email": "eval@example.com", "password": "StrongPassword123"},
        ).json()["access_token"]

    # Force offline indic_bridge glossary so evaluation does not rely on external network
    with patch.dict(os.environ, {"STRICT_LOCAL_PRIVACY": "true"}):
        with TestClient(ce_main.app) as client:
            statute_hits = 0
            forbidden_violations = 0
            case_hits = 0
            case_checks = 0

            for item in cases:
                res = client.post(
                    "/search/nyayasetu",
                    headers={"Authorization": f"Bearer {tok}"},
                    json={"query": item["query"], "top_k": 5, "language": item["lang"]},
                )
                assert res.status_code == 200, f"{item['id']}: {res.text}"
                body = res.json()

                stat_blob = " ".join(
                    f"{s['section']} {s['act_name']} {s['title']}" for s in body.get("statutes", [])
                ).lower()
                if any(exp.lower() in stat_blob for exp in item.get("expected_statute_any", [])):
                    statute_hits += 1

                case_blob = " ".join(
                    f"{c['case_title']} {c['holdings']}" for c in body.get("cases", [])
                ).lower()
                for bad in item.get("forbidden_case_terms", []):
                    if bad.lower() in case_blob:
                        forbidden_violations += 1

                exp_cases = item.get("expected_case_any") or []
                if exp_cases:
                    case_checks += 1
                    if any(ec.lower() in case_blob for ec in exp_cases):
                        case_hits += 1

            statute_rate = statute_hits / len(cases)
            assert statute_rate >= 0.90, f"Statute Hit@5 too low: {statute_hits}/{len(cases)}"
            assert forbidden_violations == 0, f"Off-topic false positives detected: {forbidden_violations}"
            if case_checks:
                assert (case_hits / case_checks) >= 0.85, f"Landmark case Hit@5 too low: {case_hits}/{case_checks}"

            # 15-Year Supreme Court (2012–2026) stats, zero HC rows, LegalStreet ratio extraction, and raw 2026 PDF check
            stats_res = client.get("/corpus/stats")
            assert stats_res.status_code == 200
            st = stats_res.json()
            assert st["high_court_count"] == 0
            assert st["supreme_court_count"] >= 11000
            assert st["years_covered"] == "2012–2026"
            assert st["total_statute_sections"] >= 1800
            assert st["newest_judgment_date"] == "04 Dec 2026"
            assert st["last_synced_at"]

            cpa_res = client.post(
                "/search/nyayasetu",
                headers={"Authorization": f"Bearer {tok}"},
                json={"query": "Builder delayed flat handover deficiency in service consumer complaint refund", "top_k": 4},
            )
            assert cpa_res.status_code == 200, cpa_res.text
            cpa_body = cpa_res.json()
            assert any("Consumer" in s["act_name"] for s in cpa_body.get("statutes", []))
            assert "Legal Focus" in cpa_body["analysis"] or "Consumer" in cpa_body["analysis"]
            assert cpa_body["cases"][0].get("verbatim_order")
            assert cpa_body["cases"][0].get("verbatim_order_page")

            arnesh_res = client.post(
                "/search/nyayasetu",
                headers={"Authorization": f"Bearer {tok}"},
                json={"query": "Arnesh Kumar arrest without notice 498A", "top_k": 3},
            )
            assert arnesh_res.status_code == 200
            arnesh_cases = [c for c in arnesh_res.json()["cases"] if "Arnesh Kumar" in c["case_title"]]
            assert arnesh_cases and len(arnesh_cases[0]["chronology"]) >= 4

            recency_res = client.post(
                "/search/nyayasetu",
                headers={"Authorization": f"Bearer {tok}"},
                json={"query": "latest 2026 Supreme Court ruling on arrest and bail", "top_k": 3},
            )
            assert recency_res.status_code == 200
            assert "Archive Coverage Notice" in (recency_res.json().get("notice") or "")
            assert "04 Dec 2026" in (recency_res.json().get("notice") or "")


def test_gemini_20s_timeout_and_multimodel_fallback():
    """Verify _search_gemini_cloud fails over cleanly on 404/timeout to the next available Gemini model."""
    import types as pytypes
    from google import genai
    from services.case_engine.main import _search_gemini_cloud

    calls: list[str] = []

    class FakeModels:
        def generate_content(self, *, model, contents, config):
            calls.append(model)
            if model == "gemini-3.5-flash-lite":
                raise RuntimeError("404 NOT_FOUND: model retired")
            return pytypes.SimpleNamespace(
                text=json.dumps(
                    {
                        "analysis": "Motor Vehicles Act Section 181 & Section 200 govern challan compounding.",
                        "applicable_sections": ["Section 181 MV Act", "Section 200 MV Act"],
                        "cases": [
                            {
                                "case_title": "Arnesh Kumar v. State of Bihar",
                                "court": "Supreme Court of India",
                                "judgment_year": 2014,
                                "sections_cited": ["Section 41A CrPC"],
                                "holdings": "No automatic arrest without written necessity reasons.",
                            }
                        ],
                    }
                )
            )

        def list(self):
            return []

    class FakeClient:
        def __init__(self, **_kwargs):
            self.models = FakeModels()

    with patch.object(genai, "Client", FakeClient):
        res = _search_gemini_cloud("Police demanded money without challan", 3, "AIzaFakeTestKeyForUnitTest")
    assert calls == ["gemini-3.5-flash-lite", "gemini-2.5-flash-lite"]
    assert res.engine == "gemini"
    assert len(res.fallback_trace) == 2
    assert "gemini-2.5-flash-lite" in (res.notice or "")


@pytest.mark.skipif(not SQLITE_PATH.exists(), reason="Full SC SQLite corpus not present")
def test_citation_graph_and_enriched_pdf_downloads():
    """Verify citation graph links, statute lookup, styled PDF generation, and 2026 raw+cover PDF merge."""
    import sqlite3
    try:
        import pymupdf as fitz
    except ImportError:
        import fitz

    os.environ["CASE_ENGINE_SKIP_LOAD"] = "false"
    from services.case_engine import main as ce_main

    with TestClient(ce_main.app) as client:
        case_res = client.get("/cases/landmark_arnesh_kumar_2014")
        assert case_res.status_code == 200, case_res.text
        arnesh = case_res.json()
        assert arnesh["cited_by_count"] > 0
        assert arnesh["pagerank_score"] > 0
        assert len(arnesh["cited_by_cases"]) > 0

        stat_res = client.get("/statutes/lookup", params={"q": "Section 41A CrPC", "limit": 4})
        assert stat_res.status_code == 200, stat_res.text
        assert len(stat_res.json()) >= 1

        pdf_res = client.get("/cases/landmark_arnesh_kumar_2014/download", params={"format": "pdf"})
        assert pdf_res.status_code == 200
        assert pdf_res.headers["content-type"] == "application/pdf"
        doc = fitz.open("pdf", pdf_res.content)
        assert len(doc) >= 2
        combined_text = "\n".join(p.get_text() for p in doc)
        assert "NYAYASETU" in combined_text
        assert "COURT HOLDINGS & RATIO DECIDENDI" in combined_text
        assert "CITATION GRAPH" in combined_text
        total_links = sum(len(p.get_links()) for p in doc[:2])
        assert total_links >= 1

        conn = sqlite3.connect(SQLITE_PATH)
        row_2026 = conn.execute(
            "SELECT case_id FROM cases WHERE raw_pdf_path IS NOT NULL AND raw_pdf_path != '' LIMIT 1"
        ).fetchone()
        conn.close()
        if row_2026:
            cid_2026 = row_2026[0]
            enriched_2026 = client.get(f"/cases/{cid_2026}/download", params={"format": "pdf"})
            raw_2026 = client.get(f"/cases/{cid_2026}/download", params={"format": "pdf", "raw": "true"})
            assert enriched_2026.status_code == 200 and raw_2026.status_code == 200
            d_enriched = fitz.open("pdf", enriched_2026.content)
            d_raw = fitz.open("pdf", raw_2026.content)
            assert len(d_enriched) >= len(d_raw) + 1
            assert "Supreme Court Pages Attached Below" in d_enriched[0].get_text()


@pytest.mark.skipif(not SQLITE_PATH.exists(), reason="Full SC SQLite corpus not present")
def test_short_query_zero_token_gate_and_legal_guide():
    """Verify 2-word vague prompts like 'artificial intelligence' spend 0 Gemini tokens and return clarification prompts."""
    from services.auth_service import main as auth_main
    from services.case_engine import main as ce_main

    os.environ["CASE_ENGINE_SKIP_LOAD"] = "false"
    os.environ["AUTH_USE_INMEMORY"] = "true"
    os.environ["JWT_SECRET_KEY"] = "test-secret-nyayasetu-eval-key-32bytes"

    with TestClient(auth_main.app) as auth_c:
        tok = auth_c.post(
            "/auth/signup",
            json={"full_name": "GuideTester", "email": "guide_eval@example.com", "password": "StrongPassword123"},
        ).json()["access_token"]

    with TestClient(ce_main.app) as client:
        # 1. Local AI blocks 'artificial intelligence' without pulling random dossiers
        r_local = client.post(
            "/search/nyayasetu",
            headers={"Authorization": f"Bearer {tok}"},
            json={"query": "artificial intelligence", "top_k": 5},
        )
        assert r_local.status_code == 200, r_local.text
        body_local = r_local.json()
        assert body_local["needs_clarification"] is True
        assert body_local["cases"] == []
        assert body_local["statutes"] == []
        assert len(body_local["clarification_prompts"]) >= 2

        # 2. Gemini blocks 'artificial intelligence' BEFORE API key / cloud call (0 tokens wasted!)
        with patch("services.case_engine.main._search_gemini_cloud") as mock_gem:
            r_gem = client.post(
                "/search/gemini",
                headers={"Authorization": f"Bearer {tok}"},
                json={"query": "artificial intelligence", "top_k": 5},
            )
            assert r_gem.status_code == 200, r_gem.text
            assert r_gem.json()["needs_clarification"] is True
            mock_gem.assert_not_called()

        # 3. Full citizen query returns 4-part Careful Legal Guide + NALSA 15100 + plain Read Aloud text
        r_full = client.post(
            "/search/nyayasetu",
            headers={"Authorization": f"Bearer {tok}"},
            json={"query": "Police arrested my brother without notice in a 498A dispute yesterday", "top_k": 4},
        )
        assert r_full.status_code == 200, r_full.text
        g = r_full.json()
        assert g["needs_clarification"] is False
        assert g["guide_what_it_looks_like"]
        assert len(g["guide_what_to_do_now"]) >= 2
        assert g["guide_what_law_says"]
        assert "15100" in (g["guide_when_to_get_lawyer"] or "")
        assert "112" in (g["urgent_helpline"] or "")
        assert g["read_aloud_plain_text"] and "Criminal Appeal" not in g["read_aloud_plain_text"]


