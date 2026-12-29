"""Unit & integration tests for Module 2 custom Indian Legal Transformers."""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

os.environ["JWT_SECRET_KEY"] = "test-secret-key-for-nyayasetu-pytest-2026"
os.environ["AUTH_USE_INMEMORY"] = "true"

ROOT = Path(__file__).resolve().parent.parent
M2_DIR = ROOT / "services" / "module2_transformers"
sys.path.insert(0, str(M2_DIR))


def _load_module(name: str, file_path: Path):
    spec = importlib.util.spec_from_file_location(name, str(file_path))
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


auth_mod = _load_module("auth_for_m2", ROOT / "services" / "auth_service" / "main.py")
m2_mod = _load_module("module2_main", M2_DIR / "main.py")


@pytest.fixture(scope="module")
def student_headers():
    with TestClient(auth_mod.app) as auth_client:
        tok = auth_client.post(
            "/auth/login",
            json={"email": "student@nyayasetu.in", "password": "Student@2026"},
        ).json()["access_token"]
        return {"Authorization": f"Bearer {tok}"}


def test_module2_endpoints_with_trained_models(student_headers: dict[str, str]):
    model_dir = ROOT / "models" / "module2"
    if not (model_dir / "encoder_classifier.pt").exists():
        pytest.skip("Module 2 weights not trained yet.")

    with TestClient(m2_mod.app) as client:
        h = client.get("/health").json()
        assert h["loaded"]["encoder"] is True
        assert h["loaded"]["decoder"] is True
        assert h["loaded"]["seq2seq"] is True

        # 1. Encoder classify + provision tag
        r1 = client.post(
            "/m2/classify",
            headers=student_headers,
            json={"query": "Writ petition under Article 21 and Article 14 challenging arbitrary detention."},
        )
        assert r1.status_code == 200
        j1 = r1.json()
        assert j1["domain"] in ("constitutional", "criminal", "civil")
        assert len(j1["top_provisions"]) >= 1

        # 2. Decoder counter-argument with sampling parameters
        r2 = client.post(
            "/m2/counter-argument",
            headers=student_headers,
            json={
                "petitioner_submission": "Counsel for the appellant submitted that the arrest violated Section 41 CrPC.",
                "temperature": 0.7,
                "top_k": 40,
                "top_p": 0.9,
            },
        )
        assert r2.status_code == 200
        assert isinstance(r2.json()["counter_argument"], str)

        # 3. Seq2Seq judgment summary into Issue / Ratio / Decision
        r3 = client.post(
            "/m2/summarize",
            headers=student_headers,
            json={
                "judgment_excerpt": (
                    "The appellant challenged the High Court order dismissing his writ petition under Article 226. "
                    "After hearing both counsel, this Court finds no violation of Article 14. Appeal is dismissed."
                )
            },
        )
        assert r3.status_code == 200
        j3 = r3.json()
        assert set(j3.keys()) == {"issue", "ratio", "decision", "raw_structured_text"}
