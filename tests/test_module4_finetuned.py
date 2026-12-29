"""Unit & integration tests for Module 4 offline Qwen3-1.7B QLoRA critique service."""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

os.environ["JWT_SECRET_KEY"] = "test-secret-key-for-nyayasetu-pytest-2026"
os.environ["AUTH_USE_INMEMORY"] = "true"
os.environ["MODULE4_DISABLE_HF_LOAD"] = "true"

ROOT = Path(__file__).resolve().parent.parent
M4_DIR = ROOT / "services" / "module4_finetuned"


def _load_module(name: str, file_path: Path):
    spec = importlib.util.spec_from_file_location(name, str(file_path))
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


auth_mod = _load_module("auth_for_m4", ROOT / "services" / "auth_service" / "main.py")
m4_mod = _load_module("module4_main", M4_DIR / "main.py")


@pytest.fixture(scope="module")
def student_headers():
    with TestClient(auth_mod.app) as auth_client:
        tok = auth_client.post(
            "/auth/login",
            json={"email": "student@nyayasetu.in", "password": "Student@2026"},
        ).json()["access_token"]
        return {"Authorization": f"Bearer {tok}"}


def test_module4_status_and_critique_mocked(student_headers: dict[str, str]):
    with TestClient(m4_mod.app) as client:
        h = client.get("/health")
        assert h.status_code == 200
        assert h.json()["license"] == "Apache-2.0"

        st = client.get("/m4/status", headers=student_headers)
        assert st.status_code == 200
        assert st.json()["base_model"] == "Qwen/Qwen3-1.7B"

        mock_ft = m4_mod.CritiqueResponse(
            strengths=["Correctly cites Article 21."],
            gaps=["Omits Maneka Gandhi golden triangle."],
            missing_precedent="Maneka Gandhi v. Union of India (1978)",
            faculty_rubric_score=5.5,
            model_mode="finetuned_qlora",
        )
        mock_base = m4_mod.CritiqueResponse(
            strengths=["Good start."],
            gaps=["Needs more detail."],
            missing_precedent="None",
            faculty_rubric_score=7.0,
            model_mode="base",
        )
        with patch.object(
            m4_mod._engine,
            "_run_generation",
            side_effect=[mock_ft, mock_base, mock_ft],
        ):
            c_resp = client.post(
                "/m4/critique",
                headers=student_headers,
                json={"student_argument": "My Lords, Article 21 protects liberty."},
            )
            assert c_resp.status_code == 200
            assert c_resp.json()["model_mode"] == "finetuned_qlora"

            cmp_resp = client.post(
                "/m4/compare",
                headers=student_headers,
                json={"student_argument": "My Lords, Article 21 protects liberty."},
            )
            assert cmp_resp.status_code == 200
            assert cmp_resp.json()["base_critique"]["model_mode"] == "base"
            assert cmp_resp.json()["finetuned_critique"]["model_mode"] == "finetuned_qlora"
