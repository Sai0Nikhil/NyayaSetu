"""Unit and integration tests for Auth Service, shared JWT RBAC, JSON errors, and Module 1."""

from __future__ import annotations

import importlib.util
import io
import os
import sys
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pymupdf
import pytest
from fastapi.testclient import TestClient

os.environ["JWT_SECRET_KEY"] = "test-secret-key-for-nyayasetu-pytest-2026"
os.environ["AUTH_USE_INMEMORY"] = "true"
os.environ["MODULE1_USE_INMEMORY"] = "true"
os.environ["MODULE3_USE_EPHEMERAL"] = "true"

ROOT = Path(__file__).resolve().parent.parent


def _load_module(name: str, file_path: Path):
    spec = importlib.util.spec_from_file_location(name, str(file_path))
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


sys.path.insert(0, str(ROOT / "services" / "module1_multimodal"))
sys.path.insert(0, str(ROOT / "services" / "module3_rag"))

auth_mod = _load_module("auth_service_main", ROOT / "services" / "auth_service" / "main.py")
m1_mod = _load_module("module1_service_main", ROOT / "services" / "module1_multimodal" / "main.py")
m3_mod = _load_module("module3_service_main", ROOT / "services" / "module3_rag" / "main.py")

from citations import evaluate_citations_against_db, resolve_code_era  # noqa: E402
from nyayasetu_shared.llm_router import ProviderResult  # noqa: E402
from nyayasetu_shared.schemas import (  # noqa: E402
    JudgmentPageResponse,
    MCQItem,
    TextQueryResponse,
    VideoLectureResponse,
)


@pytest.fixture()
def auth_client():
    with TestClient(auth_mod.app) as client:
        yield client


@pytest.fixture()
def m1_client():
    with TestClient(m1_mod.app) as client:
        yield client


@pytest.fixture()
def m3_client():
    with TestClient(m3_mod.app) as client:
        yield client


def _login(auth_client: TestClient, email: str, password: str) -> dict[str, str]:
    resp = auth_client.post("/auth/login", json={"email": email, "password": password})
    assert resp.status_code == 200, resp.text
    return resp.json()


def test_auth_login_refresh_and_me(auth_client: TestClient):
    tokens = _login(auth_client, "student@nyayasetu.in", "Student@2026")
    assert tokens["user"]["role"] == "student"
    assert tokens["access_token"]
    assert tokens["refresh_token"]

    me_resp = auth_client.get(
        "/auth/me",
        headers={"Authorization": f"Bearer {tokens['access_token']}"},
    )
    assert me_resp.status_code == 200
    assert me_resp.json()["email"] == "student@nyayasetu.in"

    ref_resp = auth_client.post("/auth/refresh", json={"refresh_token": tokens["refresh_token"]})
    assert ref_resp.status_code == 200
    assert ref_resp.json()["access_token"]

    bad_resp = auth_client.post("/auth/login", json={"email": "student@nyayasetu.in", "password": "wrong"})
    assert bad_resp.status_code == 401
    assert bad_resp.json()["error"] == "http_error"


def test_rbac_enforcement_across_services(
    auth_client: TestClient, m1_client: TestClient, m3_client: TestClient
):
    student_tok = _login(auth_client, "student@nyayasetu.in", "Student@2026")["access_token"]
    faculty_tok = _login(auth_client, "faculty@nyayasetu.in", "Faculty@2026")["access_token"]
    admin_tok = _login(auth_client, "admin@nyayasetu.in", "Admin@2026")["access_token"]

    # Unauthenticated returns 401 JSON
    unauth = m1_client.post("/m1/text", json={"question": "What is Article 21?"})
    assert unauth.status_code == 401
    assert unauth.json()["status_code"] == 401

    # Faculty cannot access student-only audio viva endpoint (403)
    fac_viva = m1_client.post(
        "/m1/audio",
        headers={"Authorization": f"Bearer {faculty_tok}"},
        files={"file": ("viva.wav", b"RIFF0000", "audio/wav")},
    )
    assert fac_viva.status_code == 403

    # Student cannot read all faculty scores (403), faculty can (200)
    stu_scores = m1_client.get("/m1/viva/scores", headers={"Authorization": f"Bearer {student_tok}"})
    assert stu_scores.status_code == 403
    fac_scores = m1_client.get("/m1/viva/scores", headers={"Authorization": f"Bearer {faculty_tok}"})
    assert fac_scores.status_code == 200

    # Admin manages sources, student blocked (403)
    stu_admin = m3_client.post(
        "/m3/admin/sources",
        headers={"Authorization": f"Bearer {student_tok}"},
        files={"file": ("rbac.txt", b"[COURT_HOLDING]\nTest", "text/plain")},
    )
    assert stu_admin.status_code == 403
    adm_ok = m3_client.post(
        "/m3/admin/sources",
        headers={"Authorization": f"Bearer {admin_tok}"},
        files={"file": ("rbac.txt", b"[COURT_HOLDING]\nTest", "text/plain")},
    )
    assert adm_ok.status_code == 200


def test_offence_date_routing_and_deterministic_citations():
    pre_bns = resolve_code_era("2024-06-30")
    post_bns = resolve_code_era("2024-07-01")
    assert "IPC 1860" in pre_bns
    assert "BNS 2023" in post_bns

    cit = evaluate_citations_against_db(
        "My Lords, under Article 21 and Section 103 BNS, as held in Maneka Gandhi, "
        "and compare with Section 999 BNS."
    )
    assert len(cit["verified"]) == 3
    assert len(cit["unverified"]) == 1
    assert 0.0 <= float(cit["citation_accuracy"]) <= 10.0


def test_module1_text_audio_video_image_strict_schemas(auth_client: TestClient, m1_client: TestClient):
    student_tok = _login(auth_client, "student@nyayasetu.in", "Student@2026")["access_token"]
    headers = {"Authorization": f"Bearer {student_tok}"}

    # 1. Text endpoint
    mock_text = ProviderResult(
        data=TextQueryResponse(
            explanation="Article 21 guarantees life and personal liberty per fair procedure.",
            applicable_sections=["Article 21, Constitution of India"],
            landmark_case="Maneka Gandhi v. Union of India (1978)",
            memory_hook="21 = Fair, Just & Reasonable Procedure",
        ),
        provider="gemini",
        model="gemini-3.5-flash-lite",
        latency_ms=42,
    )
    with patch.object(m1_mod._router, "generate_structured", new=AsyncMock(return_value=mock_text)):
        resp = m1_client.post("/m1/text", headers=headers, json={"question": "Explain Article 21"})
        assert resp.status_code == 200
        assert set(resp.json().keys()) == {"explanation", "applicable_sections", "landmark_case", "memory_hook"}

    # 2. Audio viva endpoint (mock worker + rubric LLM)
    mock_tx = {
        "transcript": "My Lords, I rely on Article 21 and Section 103 BNS as affirmed in Bachan Singh.",
        "provider": "faster_whisper",
        "model": "faster-whisper-base-cpu",
    }
    mock_rubric = ProviderResult(
        data=m1_mod._AudioRubricSchema(
            reasoning_score=8.2,
            structure_score=7.5,
            feedback=["Good reliance on Bachan Singh; address mitigating factors."],
        ),
        provider="gemini",
        model="gemini-3.5-flash-lite",
        latency_ms=55,
    )
    with (
        patch.object(m1_mod, "_transcribe_via_worker", new=AsyncMock(return_value=mock_tx)),
        patch.object(m1_mod._router, "generate_structured", new=AsyncMock(return_value=mock_rubric)),
    ):
        resp = m1_client.post(
            "/m1/audio",
            headers=headers,
            files={"file": ("arg.wav", b"RIFF0000", "audio/wav")},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert set(body.keys()) == {
            "transcript",
            "reasoning_score",
            "structure_score",
            "citation_accuracy",
            "feedback",
        }
        assert body["citation_accuracy"] > 8.0

    # 3. Video endpoint (transcript-timestamped MCQs)
    mock_video_tx = {
        "transcript": "Under Section 173 BNSS, Zero FIR can be lodged anywhere.",
        "segments": [{"start_sec": 12.0, "end_sec": 18.0, "start_ts": "00:12", "end_ts": "00:18", "text": "Zero FIR under Section 173 BNSS"}],
    }
    mock_video_res = ProviderResult(
        data=VideoLectureResponse(
            summary="Explains Zero FIR registration under Section 173 BNSS.",
            mcqs=[
                MCQItem(
                    question="Which BNSS provision covers Zero FIR?",
                    options=["Section 35 BNSS", "Section 173 BNSS", "Section 480 BNSS", "Section 528 BNSS"],
                    answer="Section 173 BNSS",
                    timestamp="00:12",
                )
            ],
        ),
        provider="gemini",
        model="gemini-3.5-flash-lite",
        latency_ms=61,
    )
    with (
        patch.object(m1_mod, "_extract_audio_wav", new=AsyncMock(return_value=b"RIFFWAV")),
        patch.object(m1_mod, "_transcribe_via_worker", new=AsyncMock(return_value=mock_video_tx)),
        patch.object(m1_mod._router, "generate_structured", new=AsyncMock(return_value=mock_video_res)),
    ):
        resp = m1_client.post(
            "/m1/video",
            headers=headers,
            files={"file": ("lecture.mp4", b"FAKEVIDEO", "video/mp4")},
        )
        assert resp.status_code == 200
        assert resp.json()["mcqs"][0]["timestamp"] == "00:12"

    # 4. Image / PDF judgment page endpoint (null-safe when ratio/final_order absent on page 1)
    pdf_doc = pymupdf.open()
    page = pdf_doc.new_page()
    page.insert_text((72, 72), "IN THE SUPREME COURT OF INDIA\nManeka Gandhi v. Union of India")
    pdf_bytes = pdf_doc.tobytes()

    mock_img_res = ProviderResult(
        data=JudgmentPageResponse(
            parties=["Maneka Gandhi", "Union of India"],
            issue=None,
            ratio=None,
            final_order=None,
        ),
        provider="gemini",
        model="gemini-3.5-flash-lite",
        latency_ms=50,
    )
    with patch.object(m1_mod._router, "generate_structured", new=AsyncMock(return_value=mock_img_res)):
        resp = m1_client.post(
            "/m1/image",
            headers=headers,
            files={"file": ("page1.pdf", pdf_bytes, "application/pdf")},
        )
        assert resp.status_code == 200
        j = resp.json()
        assert set(j.keys()) == {"parties", "issue", "ratio", "final_order"}
        assert j["issue"] is None
        assert j["final_order"] is None


def test_audio_viva_module3_citation_enrichment_and_fallback(auth_client: TestClient, m1_client: TestClient):
    student_tok = _login(auth_client, "student@nyayasetu.in", "Student@2026")["access_token"]
    headers = {"Authorization": f"Bearer {student_tok}"}

    # Section 74 BNS is absent from the curated local registry, so local accuracy starts at 0.0
    mock_tx = {
        "transcript": "My Lords, Section 74 BNS criminalises assault or use of criminal force to woman with intent to outrage her modesty.",
        "provider": "faster_whisper",
        "model": "faster-whisper-base-cpu",
    }
    mock_rubric = ProviderResult(
        data=m1_mod._AudioRubricSchema(
            reasoning_score=7.5,
            structure_score=7.0,
            feedback=["Explain mens rea clearly."],
        ),
        provider="gemini",
        model="gemini-3.5-flash-lite",
        latency_ms=40,
    )

    # Case A: Module 3 verifies Section 74 BNS -> citation_accuracy increases from 0.0 to 8.5
    with (
        patch.object(m1_mod, "_transcribe_via_worker", new=AsyncMock(return_value=mock_tx)),
        patch.object(m1_mod._router, "generate_structured", new=AsyncMock(return_value=mock_rubric)),
        patch.object(
            m1_mod,
            "_verify_unconfirmed_via_module3",
            new=AsyncMock(return_value=(["BNS Section 74 [Module 3 RAG-Verified]"], [])),
        ),
    ):
        resp_enriched = m1_client.post(
            "/m1/audio",
            headers=headers,
            files={"file": ("arg.wav", b"RIFF0000", "audio/wav")},
        )
        assert resp_enriched.status_code == 200
        assert resp_enriched.json()["citation_accuracy"] == 8.5

    # Case B: Module 3 unreachable -> falls back gracefully to local deterministic score (0.0)
    with (
        patch.object(m1_mod, "_transcribe_via_worker", new=AsyncMock(return_value=mock_tx)),
        patch.object(m1_mod._router, "generate_structured", new=AsyncMock(return_value=mock_rubric)),
        patch.dict(os.environ, {"MODULE3_SERVICE_URL": "http://127.0.0.1:59999"}),
    ):
        resp_fallback = m1_client.post(
            "/m1/audio",
            headers=headers,
            files={"file": ("arg.wav", b"RIFF0000", "audio/wav")},
        )
        assert resp_fallback.status_code == 200
        assert resp_fallback.json()["citation_accuracy"] == 0.0

