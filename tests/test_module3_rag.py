"""Unit and integration tests for Module 3 Statute-Grounded Indian Legal RAG."""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient

os.environ["JWT_SECRET_KEY"] = "test-secret-key-for-nyayasetu-pytest-2026"
os.environ["AUTH_USE_INMEMORY"] = "true"
os.environ["MODULE3_USE_EPHEMERAL"] = "true"

ROOT = Path(__file__).resolve().parent.parent
M3_DIR = ROOT / "services" / "module3_rag"
sys.path.insert(0, str(M3_DIR))


def _load_module(name: str, file_path: Path):
    spec = importlib.util.spec_from_file_location(name, str(file_path))
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


auth_mod = _load_module("auth_for_m3", ROOT / "services" / "auth_service" / "main.py")
m3_mod = _load_module("module3_main", M3_DIR / "main.py")

from nyayasetu_shared.llm_router import ProviderResult  # noqa: E402


@pytest.fixture(scope="module")
def tokens():
    with TestClient(auth_mod.app) as auth_client:
        stu = auth_client.post(
            "/auth/login",
            json={"email": "student@nyayasetu.in", "password": "Student@2026"},
        ).json()["access_token"]
        adm = auth_client.post(
            "/auth/login",
            json={"email": "admin@nyayasetu.in", "password": "Admin@2026"},
        ).json()["access_token"]
        return {"student": stu, "admin": adm}


@pytest.fixture(scope="module")
def m3_client():
    with TestClient(m3_mod.app) as client:
        yield client


def test_multi_format_corpus_ingested(m3_client: TestClient, tokens: dict[str, str]):
    resp = m3_client.get("/m3/sources", headers={"Authorization": f"Bearer {tokens['student']}"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["total_chunks"] > 200
    formats = {s["file_format"] for s in body["sources"]}
    types = {s["source_type"] for s in body["sources"]}
    assert {"json", "txt", "pdf", "html", "csv"}.issubset(formats)
    assert {"bare_act", "judgment", "commentary", "qa_record", "lecture_transcript"}.issubset(types)


def test_speaker_purity_and_offence_date_routing(m3_client: TestClient, tokens: dict[str, str]):
    headers = {"Authorization": f"Bearer {tokens['student']}"}

    # Pre-1 July 2024 offence date should prioritize IPC Section 302
    mock_pre = ProviderResult(
        data=m3_mod._RAGAnswerDraft(
            answer="For an offence committed in March 2023, Section 302 IPC 1860 governs punishment for murder."
        ),
        provider="gemini",
        model="gemini-3.5-flash-lite",
        latency_ms=20,
    )
    with patch.object(m3_mod._router, "generate_structured", new=AsyncMock(return_value=mock_pre)):
        r_pre = m3_client.post(
            "/m3/query",
            headers=headers,
            json={
                "question": "Which section punishes murder committed on 10 March 2023?",
                "offence_date": "2023-03-10",
                "top_k": 5,
            },
        )
        assert r_pre.status_code == 200
        j_pre = r_pre.json()
        assert j_pre["offence_era_applied"] == "ipc_1860"
        assert j_pre["grounded"] is True
        assert any("302" in c["citation_ref"] for c in j_pre["retrieved_chunks"])
        assert all(c["speaker_role"] != "counsel_submission" for c in j_pre["retrieved_chunks"])

    # Post-1 July 2024 offence date should prioritize BNS Section 103
    mock_post = ProviderResult(
        data=m3_mod._RAGAnswerDraft(
            answer="For an offence committed in August 2024, Section 103 BNS 2023 governs punishment for murder."
        ),
        provider="gemini",
        model="gemini-3.5-flash-lite",
        latency_ms=20,
    )
    with patch.object(m3_mod._router, "generate_structured", new=AsyncMock(return_value=mock_post)):
        r_post = m3_client.post(
            "/m3/query",
            headers=headers,
            json={
                "question": "Which section punishes murder committed on 15 August 2024?",
                "offence_date": "2024-08-15",
                "top_k": 5,
            },
        )
        assert r_post.status_code == 200
        j_post = r_post.json()
        assert j_post["offence_era_applied"] == "bns_2023"
        assert j_post["grounded"] is True
        assert any("103" in c["citation_ref"] for c in j_post["retrieved_chunks"])


def test_unanswerable_query_abstains_strictly(m3_client: TestClient, tokens: dict[str, str]):
    headers = {"Authorization": f"Bearer {tokens['student']}"}
    r = m3_client.post(
        "/m3/query",
        headers=headers,
        json={"question": "Explain the Delaware corporate business judgment rule in US mergers."},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["answer"] == "not found in sources"
    assert body["abstained"] is True
    assert body["grounded"] is False


def test_hallucinated_citation_blocked_by_verifier(m3_client: TestClient, tokens: dict[str, str]):
    headers = {"Authorization": f"Bearer {tokens['student']}"}
    # Force LLM to invent a non-existent Section 9999 BNS
    hallucinated = ProviderResult(
        data=m3_mod._RAGAnswerDraft(answer="Under Section 9999 BNS, privacy is defined."),
        provider="gemini",
        model="gemini-3.5-flash-lite",
        latency_ms=10,
    )
    with patch.object(m3_mod._router, "generate_structured", new=AsyncMock(return_value=hallucinated)):
        r = m3_client.post(
            "/m3/query",
            headers=headers,
            json={"question": "What did Puttaswamy (2017) hold on right to privacy?"},
        )
        assert r.status_code == 200
        body = r.json()
        assert body["answer"] == "not found in sources"
        assert body["abstained"] is True


def test_admin_only_source_upload(m3_client: TestClient, tokens: dict[str, str]):
    r_stu = m3_client.post(
        "/m3/admin/sources",
        headers={"Authorization": f"Bearer {tokens['student']}"},
        files={"file": ("note.txt", b"[COURT_HOLDING]\nSection 124 BNS note.", "text/plain")},
    )
    assert r_stu.status_code == 403

    r_adm = m3_client.post(
        "/m3/admin/sources",
        headers={"Authorization": f"Bearer {tokens['admin']}"},
        files={"file": ("note.txt", b"[COURT_HOLDING]\nThe Supreme Court holds that bail is the rule.", "text/plain")},
        data={"source_type": "judgment", "title": "Admin Test Note", "citation_ref": "Admin Note (2025)"},
    )
    assert r_adm.status_code == 200
    assert r_adm.json()["chunks_added"] >= 1
