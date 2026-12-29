"""Module 4 Service: Offline Open-Source Qwen3-1.7B + QLoRA Moot Argument Critique API."""

from __future__ import annotations

import json
import os
import re
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal, Optional

import torch
from fastapi import Depends, FastAPI, HTTPException
from peft import PeftModel
from pydantic import BaseModel, Field
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from nyayasetu_shared.auth import CurrentUser, require_roles
from nyayasetu_shared.errors import register_json_error_handlers

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
BASE_MODEL_ID = os.getenv("MODULE4_BASE_MODEL", "Qwen/Qwen3-1.7B")

SYSTEM_PROMPT = (
    "You are an Indian Law Faculty Moot-Court Evaluator. Critique the student's oral submission "
    "strictly under Indian law (Constitution of India, BNS/BNSS/BSA 2023, IPC/CrPC/IEA, SC/HC precedents). "
    "Return ONLY valid JSON with exact keys: "
    "{\"strengths\": [str], \"gaps\": [str], \"missing_precedent\": str, \"faculty_rubric_score\": float (0-10)}."
)


class CritiqueRequest(BaseModel):
    topic: str = Field(default="Indian Constitutional / Criminal Moot Submission", min_length=3, max_length=300)
    statute: str = Field(default="Constitution of India / BNS 2023 / BNSS 2023", min_length=2, max_length=300)
    student_argument: str = Field(..., min_length=15, max_length=4000)


class CritiqueResponse(BaseModel):
    strengths: list[str]
    gaps: list[str]
    missing_precedent: str
    faculty_rubric_score: float = Field(..., ge=0.0, le=10.0)
    model_mode: Literal["finetuned_qlora", "base", "offline_rule_fallback"]


class CompareResponse(BaseModel):
    base_critique: CritiqueResponse
    finetuned_critique: CritiqueResponse


def _resolve_model_dir() -> Path:
    env_val = os.getenv("MODULE4_MODEL_DIR")
    if env_val:
        return Path(env_val)
    c = Path("/app/models/module4")
    return c if c.exists() else ROOT_DIR / "models" / "module4"


def _extract_json_dict(raw: str) -> dict[str, Any] | None:
    cleaned = re.sub(r"<think>.*?</think>", "", raw.strip(), flags=re.DOTALL).strip()
    m = re.search(r"\{[\s\S]*\}", cleaned)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        return None


class _OfflineEvaluatorEngine:
    def __init__(self) -> None:
        self.model = None
        self.tokenizer = None
        self.has_adapter = False
        self.report: dict[str, Any] | None = None

    def load_report(self) -> None:
        rep_path = _resolve_model_dir() / "comparison_report.json"
        if rep_path.exists():
            self.report = json.loads(rep_path.read_text(encoding="utf-8"))

    def ensure_loaded(self) -> bool:
        if self.model is not None and self.tokenizer is not None:
            return True
        adapter_dir = _resolve_model_dir() / "lora_adapter"
        if os.getenv("MODULE4_DISABLE_HF_LOAD", "false").lower() == "true":
            return False

        self.tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        if torch.cuda.is_available():
            bnb_cfg = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
            )
            base = AutoModelForCausalLM.from_pretrained(
                BASE_MODEL_ID,
                quantization_config=bnb_cfg,
                device_map="auto",
            )
        else:
            base = AutoModelForCausalLM.from_pretrained(
                BASE_MODEL_ID,
                torch_dtype=torch.float32,
                device_map="cpu",
            )

        if adapter_dir.exists():
            self.model = PeftModel.from_pretrained(base, str(adapter_dir))
            self.has_adapter = True
        else:
            self.model = base
            self.has_adapter = False
        self.model.eval()
        return True

    def _run_generation(self, req: CritiqueRequest, *, use_adapter: bool) -> CritiqueResponse:
        if not self.ensure_loaded():
            raise RuntimeError("Offline HF model loading disabled or unavailable.")

        msgs = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"Topic: {req.topic}\n"
                    f"Relevant Indian Statute(s): {req.statute}\n"
                    f"Student Argument: {req.student_argument}"
                ),
            },
        ]
        try:
            prompt_txt = self.tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            prompt_txt = self.tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True
            )

        inputs = self.tokenizer(prompt_txt, return_tensors="pt").to(self.model.device)
        mode_name: Literal["finetuned_qlora", "base"] = "base"

        if self.has_adapter and not use_adapter:
            with self.model.disable_adapter():
                with torch.no_grad():
                    out_ids = self.model.generate(
                        **inputs,
                        max_new_tokens=220,
                        do_sample=False,
                        pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
                    )
        else:
            if self.has_adapter:
                mode_name = "finetuned_qlora"
            with torch.no_grad():
                out_ids = self.model.generate(
                    **inputs,
                    max_new_tokens=220,
                    do_sample=False,
                    pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
                )

        gen_txt = self.tokenizer.decode(out_ids[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True)
        parsed = _extract_json_dict(gen_txt)
        if parsed and all(k in parsed for k in ("strengths", "gaps", "missing_precedent", "faculty_rubric_score")):
            return CritiqueResponse(
                strengths=[str(x) for x in parsed["strengths"]] if isinstance(parsed["strengths"], list) else [str(parsed["strengths"])],
                gaps=[str(x) for x in parsed["gaps"]] if isinstance(parsed["gaps"], list) else [str(parsed["gaps"])],
                missing_precedent=str(parsed["missing_precedent"]),
                faculty_rubric_score=max(0.0, min(10.0, float(parsed["faculty_rubric_score"]))),
                model_mode=mode_name,
            )

        return CritiqueResponse(
            strengths=["Attempted structured oral legal submission."],
            gaps=[f"Model output failed strict rubric JSON schema: {gen_txt[:180]}"],
            missing_precedent="Verify controlling Supreme Court precedent against Module 3 RAG.",
            faculty_rubric_score=4.0,
            model_mode=mode_name,
        )


_engine = _OfflineEvaluatorEngine()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    _engine.load_report()
    if os.getenv("MODULE4_EAGER_LOAD", "false").lower() == "true":
        _engine.ensure_loaded()
    yield


app = FastAPI(
    title="NyayaSetu Module 4: Offline Qwen3-1.7B QLoRA Moot Evaluator",
    version="0.1.0",
    lifespan=lifespan,
)
register_json_error_handlers(app)


@app.get("/health")
async def health() -> dict[str, object]:
    adapter_exists = (_resolve_model_dir() / "lora_adapter").exists()
    return {
        "status": "ok",
        "service": "module4-service",
        "base_model": BASE_MODEL_ID,
        "license": "Apache-2.0",
        "adapter_available": adapter_exists,
        "model_loaded_in_ram": _engine.model is not None,
    }


@app.get("/m4/status")
async def status(
    _user: CurrentUser = Depends(require_roles("student", "faculty", "admin")),
) -> dict[str, object]:
    if _engine.report is None:
        _engine.load_report()
    return {
        "base_model": BASE_MODEL_ID,
        "license": "Apache-2.0",
        "hardware_justification": (
            "Qwen3-1.7B (Apache-2.0) fits cleanly inside 3.7 GB free VRAM in 4-bit NF4 QLoRA during training "
            "and runs offline on CPU or GPU for containerized deployment; swappable to Qwen3-4B / INLegalLlama in Phase 2."
        ),
        "comparison_report": _engine.report,
    }


@app.post("/m4/critique", response_model=CritiqueResponse)
async def critique_argument(
    body: CritiqueRequest,
    _user: CurrentUser = Depends(require_roles("student", "faculty", "admin")),
) -> CritiqueResponse:
    try:
        return _engine._run_generation(body, use_adapter=True)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=503, detail=f"Offline critique failed: {exc}") from exc


@app.post("/m4/compare", response_model=CompareResponse)
async def compare_base_vs_finetuned(
    body: CritiqueRequest,
    _user: CurrentUser = Depends(require_roles("student", "faculty", "admin")),
) -> CompareResponse:
    try:
        base_out = _engine._run_generation(body, use_adapter=False)
        ft_out = _engine._run_generation(body, use_adapter=True)
        return CompareResponse(base_critique=base_out, finetuned_critique=ft_out)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=503, detail=f"Comparison demo failed: {exc}") from exc
