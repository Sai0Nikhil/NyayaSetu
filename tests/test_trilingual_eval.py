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

            # Multi-court corpus stats, expanded Bare Acts (1,867+), Telangana HC filter, and cross-court branching
            stats_res = client.get("/corpus/stats")
            assert stats_res.status_code == 200
            st = stats_res.json()
            assert st["supreme_court_count"] >= 16472
            assert st["high_court_count"] >= 900
            assert st["total_statute_sections"] >= 1800

            cpa_res = client.post(
                "/search/nyayasetu",
                headers={"Authorization": f"Bearer {tok}"},
                json={"query": "Builder delayed flat handover deficiency in service consumer complaint refund", "top_k": 4},
            )
            assert cpa_res.status_code == 200, cpa_res.text
            cpa_body = cpa_res.json()
            assert any("Consumer" in s["act_name"] for s in cpa_body.get("statutes", []))
            assert "Legal Focus" in cpa_body["analysis"] or "Consumer" in cpa_body["analysis"]

            hc_res = client.post(
                "/search/nyayasetu",
                headers={"Authorization": f"Bearer {tok}"},
                json={
                    "query": "writ petition state government quashing bail appeal",
                    "top_k": 5,
                    "court_filter": "high_court",
                    "state_filter": "Telangana",
                },
            )
            assert hc_res.status_code == 200, hc_res.text
            hc_cases = hc_res.json()["cases"]
            assert len(hc_cases) >= 1
            for hc in hc_cases:
                assert hc["court_level"] == "high_court"
                assert hc["state"] == "Telangana"
                assert "Telangana" in hc["binding_scope"]

            arnesh_res = client.post(
                "/search/nyayasetu",
                headers={"Authorization": f"Bearer {tok}"},
                json={"query": "Arnesh Kumar arrest without notice 498A", "top_k": 3},
            )
            assert arnesh_res.status_code == 200
            arnesh_cases = [c for c in arnesh_res.json()["cases"] if "Arnesh Kumar" in c["case_title"]]
            assert arnesh_cases and len(arnesh_cases[0]["chronology"]) >= 5
