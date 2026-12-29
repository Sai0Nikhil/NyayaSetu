"""Module 1 Service: Existing AI + Multimodal Indian Legal Endpoints with Strict Pydantic JSON."""

from __future__ import annotations

import asyncio
import logging
import os
import tempfile
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import pymupdf
import httpx
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Response, UploadFile
from motor.motor_asyncio import AsyncIOMotorClient, AsyncIOMotorDatabase
from pydantic import BaseModel, Field

from nyayasetu_shared.auth import CurrentUser, require_roles
from nyayasetu_shared.errors import register_json_error_handlers
from nyayasetu_shared.llm_router import LLMFallbackRouter, MediaBlob
from nyayasetu_shared.schemas import (
    AudioEvaluationResponse,
    JudgmentPageResponse,
    MCQItem,
    TextQueryRequest,
    TextQueryResponse,
    VideoLectureResponse,
)

from citations import compute_citation_score, evaluate_citations_against_db, resolve_code_era

logger = logging.getLogger("nyayasetu.module1")


class _InMemoryScores:
    def __init__(self) -> None:
        self.items: list[dict[str, Any]] = []

    async def insert_one(self, doc: dict[str, Any]) -> None:
        self.items.append(dict(doc))

    async def find_all(self, filt: Optional[dict[str, Any]] = None) -> list[dict[str, Any]]:
        if not filt:
            return [dict(d) for d in self.items]
        return [dict(d) for d in self.items if all(d.get(k) == v for k, v in filt.items())]


class _AudioRubricSchema(BaseModel):
    reasoning_score: float = Field(..., ge=0.0, le=10.0)
    structure_score: float = Field(..., ge=0.0, le=10.0)
    feedback: list[str] = Field(..., min_length=1)


_mongo_client: AsyncIOMotorClient | None = None
_db: AsyncIOMotorDatabase | None = None
_inmem_scores = _InMemoryScores()
_router = LLMFallbackRouter()


def _use_inmemory() -> bool:
    return os.getenv("MODULE1_USE_INMEMORY", "false").lower() == "true"


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global _mongo_client, _db
    if not _use_inmemory():
        mongo_uri = os.getenv("MONGO_URI", "mongodb://mongodb:27017")
        mongo_db = os.getenv("MONGO_DB_NAME", "nyayasetu")
        _mongo_client = AsyncIOMotorClient(mongo_uri, serverSelectionTimeoutMS=4000)
        _db = _mongo_client[mongo_db]
    yield
    if _mongo_client is not None:
        _mongo_client.close()


app = FastAPI(
    title="NyayaSetu Module 1: Multimodal Indian Legal AI",
    version="0.1.0",
    lifespan=lifespan,
)
register_json_error_handlers(app)


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok", "service": "module1-service"}


# ---------------------------------------------------------------------------
# 1. TEXT: Indian Statute / Article Question -> Strict JSON
# ---------------------------------------------------------------------------


@app.post("/m1/text", response_model=TextQueryResponse)
async def ask_legal_text(
    body: TextQueryRequest,
    response: Response,
    _user: CurrentUser = Depends(require_roles("student", "faculty", "admin")),
) -> TextQueryResponse:
    era_guidance = resolve_code_era(body.offence_date)
    system_instruction = (
        "You are NyayaSetu, an authoritative Indian Moot-Court Legal Mentor. "
        "ONLY cite Indian law (Constitution of India, BNS/BNSS/BSA 2023, IPC/CrPC/IEA 1872, "
        "and Supreme Court or High Courts of India). Never cite US or foreign law. "
        f"{era_guidance} "
        f"Respond in language '{body.language}' (keeping exact statutory names/section numbers clear)."
    )
    prompt = (
        f"Student Legal Question: {body.question}\n\n"
        "Return JSON with:\n"
        "- explanation: clear doctrinal explanation grounded in Indian statutes\n"
        "- applicable_sections: list of exact Indian Articles/Sections (e.g. 'Article 21, Constitution of India', 'Section 103 BNS (formerly Section 302 IPC)')\n"
        "- landmark_case: one key Indian Supreme Court or High Court precedent with year & principle\n"
        "- memory_hook: concise mnemonic/memory hook for moot-court oral recall"
    )
    try:
        res = await _router.generate_structured(
            prompt=prompt,
            system_instruction=system_instruction,
            schema_cls=TextQueryResponse,
            modality="text",
            allow_external=True,
        )
        response.headers["X-Provider-Used"] = f"{res.provider}/{res.model}"
        return res.data
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=503, detail=f"Text AI pipeline failed: {exc}") from exc


# ---------------------------------------------------------------------------
# 2. AUDIO: Spoken Moot Argument -> Student-Only Viva Scoring + Faculty Read
# ---------------------------------------------------------------------------


async def _transcribe_via_worker(
    *, audio_bytes: bytes, filename: str, content_type: str, language: str
) -> dict[str, Any]:
    worker_url = os.getenv("AUDIO_WORKER_URL", "http://audio-viva-worker:8006")
    async with httpx.AsyncClient(timeout=120.0) as client:
        files = {"file": (filename, audio_bytes, content_type or "audio/wav")}
        data = {"language": language, "preferred_provider": "auto"}
        resp = await client.post(f"{worker_url}/transcribe", files=files, data=data)
        resp.raise_for_status()
        return resp.json()


async def _save_viva_score(record: dict[str, Any]) -> None:
    if _db is not None:
        try:
            await _db["viva_scores"].insert_one(dict(record))
            return
        except Exception as exc:  # noqa: BLE001
            logger.warning("MongoDB write failed, buffering in-memory: %s", exc)
    await _inmem_scores.insert_one(record)


async def _verify_unconfirmed_via_module3(
    unverified: list[str], auth_header: str | None
) -> tuple[list[str], list[str]]:
    """Enrich unconfirmed local citations via Module 3 /m3/verify-citation when reachable."""
    module3_url = os.getenv("MODULE3_SERVICE_URL", "http://module3-service:8004").strip().rstrip("/")
    if not module3_url or not unverified or not auth_header:
        return [], list(unverified)

    newly_verified: list[str] = []
    still_unverified: list[str] = []
    try:
        async with httpx.AsyncClient(timeout=3.0) as client:
            for item in unverified[:6]:
                clean_cit = item.split(" (not in verified local registry)", 1)[0].strip()
                try:
                    resp = await client.get(
                        f"{module3_url}/m3/verify-citation",
                        params={"citation": clean_cit},
                        headers={"Authorization": auth_header},
                    )
                    if resp.status_code == 200 and resp.json().get("verified"):
                        matched = resp.json().get("matched_citations") or [clean_cit]
                        newly_verified.append(f"{matched[0]} [Module 3 RAG-Verified]")
                        continue
                except Exception as exc:  # noqa: BLE001
                    logger.debug("Module 3 citation probe failed for %s: %s", clean_cit, exc)
                still_unverified.append(item)
    except Exception as exc:  # noqa: BLE001
        logger.debug("Module 3 RAG citation enrichment unavailable, using local registry: %s", exc)
        return [], list(unverified)

    still_unverified.extend(unverified[6:])
    return newly_verified, still_unverified


@app.post("/m1/audio", response_model=AudioEvaluationResponse)
async def evaluate_spoken_moot(
    response: Response,
    file: UploadFile = File(...),
    language: str = Form(default="en"),
    moot_prompt: str = Form(default="General Indian Constitutional/Criminal Moot Submission"),
    authorization: str | None = Header(default=None),
    user: CurrentUser = Depends(require_roles("student")),
) -> AudioEvaluationResponse:
    audio_bytes = await file.read()
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="Uploaded audio file is empty.")

    try:
        tx_data = await _transcribe_via_worker(
            audio_bytes=audio_bytes,
            filename=file.filename or "viva.wav",
            content_type=file.content_type or "audio/wav",
            language=language,
        )
        transcript = str(tx_data.get("transcript", "")).strip()
        asr_meta = f"{tx_data.get('provider')}/{tx_data.get('model')}"
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=503, detail=f"Audio transcription worker unavailable: {exc}") from exc

    if not transcript:
        raise HTTPException(status_code=422, detail="No audible speech could be transcribed from audio.")

    # Deterministic DB-backed citation accuracy (never LLM-guessed!)
    cit = evaluate_citations_against_db(transcript)
    verified_list = list(cit["verified"])
    unverified_list = list(cit["unverified"])
    if unverified_list:
        m3_verified, unverified_list = await _verify_unconfirmed_via_module3(unverified_list, authorization)
        if m3_verified:
            verified_list.extend(m3_verified)
    citation_accuracy = compute_citation_score(verified_list, unverified_list)

    # Score reasoning & structure via LLM router (strictly privacy-aware)
    rubric_prompt = (
        f"Moot Court Topic: {moot_prompt}\n"
        f"Student Oral Transcript: {transcript}\n"
        f"Deterministic Verified Indian Citations Found: {verified_list}\n"
        f"Unverified Citations Found: {unverified_list}\n\n"
        "Evaluate the student's oral advocacy strictly on Indian moot-court standards (IRAC flow, "
        "statutory/precedent application, counter-argument anticipation, clarity). "
        "Return JSON with reasoning_score (0-10), structure_score (0-10), and actionable feedback[]."
    )
    provider_meta = asr_meta
    try:
        res = await _router.generate_structured(
            prompt=rubric_prompt,
            system_instruction=(
                "You are an Indian Supreme Court Moot Bench Judge evaluating a student's oral submission. "
                "Be constructive, adversarial against weak logic, and strictly Indian-law focused."
            ),
            schema_cls=_AudioRubricSchema,
            modality="text",
            allow_external=True,
            temperature=0.2,
        )
        reasoning_score = round(res.data.reasoning_score, 1)
        structure_score = round(res.data.structure_score, 1)
        feedback = list(res.data.feedback)
        provider_meta = f"{asr_meta} + {res.provider}/{res.model}"
    except Exception as exc:  # noqa: BLE001
        logger.warning("LLM rubric scoring unavailable, using deterministic fallback: %s", exc)
        words = len(transcript.split())
        reasoning_score = min(8.0, round(4.0 + (words / 40.0), 1))
        structure_score = 6.5 if any(k in transcript.lower() for k in ("issue", "submit", "held", "therefore")) else 4.5
        feedback = [
            "Cite exact Indian statutory provisions (e.g. Article 21, Section 103 BNS / 302 IPC) to anchor submissions.",
            "Structure your submission explicitly into Issue, Rule, Application, and Prayer.",
        ]
        provider_meta = f"{asr_meta} + deterministic-fallback"

    if unverified_list:
        feedback.append(f"Verify unconfirmed citations against Bare Acts: {', '.join(unverified_list)}")

    result = AudioEvaluationResponse(
        transcript=transcript,
        reasoning_score=reasoning_score,
        structure_score=structure_score,
        citation_accuracy=citation_accuracy,
        feedback=feedback,
    )

    await _save_viva_score(
        {
            "viva_id": str(uuid.uuid4()),
            "student_id": user.user_id,
            "student_email": user.email,
            "moot_prompt": moot_prompt,
            "language": language,
            "transcript": transcript,
            "reasoning_score": reasoning_score,
            "structure_score": structure_score,
            "citation_accuracy": citation_accuracy,
            "verified_citations": verified_list,
            "unverified_citations": unverified_list,
            "feedback": feedback,
            "provider": provider_meta,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
    )

    response.headers["X-Provider-Used"] = provider_meta
    return result


@app.get("/m1/viva/scores")
async def list_all_viva_scores(
    _user: CurrentUser = Depends(require_roles("faculty", "admin")),
) -> dict[str, Any]:
    if _db is not None:
        try:
            docs = await _db["viva_scores"].find({}, {"_id": 0}).sort("created_at", -1).to_list(length=200)
            return {"count": len(docs), "scores": docs}
        except Exception:  # noqa: BLE001
            pass
    docs = await _inmem_scores.find_all()
    return {"count": len(docs), "scores": docs}


@app.get("/m1/viva/my-scores")
async def list_my_viva_scores(
    user: CurrentUser = Depends(require_roles("student")),
) -> dict[str, Any]:
    if _db is not None:
        try:
            docs = (
                await _db["viva_scores"]
                .find({"student_id": user.user_id}, {"_id": 0})
                .sort("created_at", -1)
                .to_list(length=100)
            )
            return {"count": len(docs), "scores": docs}
        except Exception:  # noqa: BLE001
            pass
    docs = await _inmem_scores.find_all({"student_id": user.user_id})
    return {"count": len(docs), "scores": docs}


# ---------------------------------------------------------------------------
# 3. VIDEO: Court-Procedure Lecture Clip -> Transcript-Timestamped MCQs
# ---------------------------------------------------------------------------


async def _extract_audio_wav(video_bytes: bytes, suffix: str) -> bytes:
    with tempfile.TemporaryDirectory() as tmpdir:
        in_path = Path(tmpdir) / f"lecture{suffix}"
        out_path = Path(tmpdir) / "audio.wav"
        in_path.write_bytes(video_bytes)
        proc = await asyncio.create_subprocess_exec(
            "ffmpeg",
            "-y",
            "-i",
            str(in_path),
            "-vn",
            "-acodec",
            "pcm_s16le",
            "-ar",
            "16000",
            "-ac",
            "1",
            str(out_path),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        _, stderr = await proc.communicate()
        if proc.returncode != 0 or not out_path.exists():
            raise RuntimeError(f"ffmpeg audio extraction failed: {stderr.decode(errors='ignore')[:300]}")
        return out_path.read_bytes()


@app.post("/m1/video", response_model=VideoLectureResponse)
async def analyze_procedure_video(
    response: Response,
    file: UploadFile = File(...),
    num_mcqs: int = Form(default=4, ge=1, le=10),
    language: str = Form(default="en"),
    _user: CurrentUser = Depends(require_roles("student", "faculty", "admin")),
) -> VideoLectureResponse:
    video_bytes = await file.read()
    if not video_bytes:
        raise HTTPException(status_code=400, detail="Uploaded video file is empty.")

    suffix = Path(file.filename or "clip.mp4").suffix or ".mp4"
    segments: list[dict[str, Any]] = []
    transcript_text = ""

    # Step A: Extract audio & obtain real timestamps from audio-viva-worker
    try:
        wav_bytes = await _extract_audio_wav(video_bytes, suffix)
        tx = await _transcribe_via_worker(
            audio_bytes=wav_bytes,
            filename="lecture.wav",
            content_type="audio/wav",
            language=language,
        )
        segments = tx.get("segments", [])
        transcript_text = str(tx.get("transcript", "")).strip()
    except Exception as exc:  # noqa: BLE001
        logger.warning("Audio track transcription fallback to direct video multimodal: %s", exc)

    if segments:
        formatted_segments = "\n".join(
            f"[{s['start_ts']} - {s['end_ts']}] {s['text']}" for s in segments[:80]
        )
        prompt = (
            f"Below is a timestamped transcript of an Indian court-procedure / moot-court lecture:\n"
            f"{formatted_segments}\n\n"
            f"Summarize the procedural takeaways and create {num_mcqs} MCQs. "
            "CRITICAL: Every MCQ's 'timestamp' field MUST use the exact [MM:SS] start timestamp "
            "from the segment above where that concept is explained."
        )
        res = await _router.generate_structured(
            prompt=prompt,
            system_instruction=(
                "You are an Indian Legal Education tutor creating accurate procedural summaries and MCQs "
                "from lecture transcripts. Never invent timestamps."
            ),
            schema_cls=VideoLectureResponse,
            modality="text",
            allow_external=True,
        )
        response.headers["X-Provider-Used"] = f"{res.provider}/{res.model}"
        return res.data

    # Direct multimodal video fallback (when no audio track / worker offline)
    prompt = (
        f"Analyze this Indian court-procedure lecture clip (language hint: {language}). "
        f"Provide a concise procedural summary and {num_mcqs} MCQs with approximate MM:SS timestamps."
    )
    try:
        res = await _router.generate_structured(
            prompt=prompt,
            system_instruction="You are an Indian Legal Education assistant.",
            schema_cls=VideoLectureResponse,
            modality="video",
            media=[MediaBlob(data=video_bytes, mime_type=file.content_type or "video/mp4")],
            allow_external=True,
        )
        response.headers["X-Provider-Used"] = f"{res.provider}/{res.model}"
        return res.data
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=503, detail=f"Video analysis failed: {exc}") from exc


# ---------------------------------------------------------------------------
# 4. IMAGE: Scanned Judgment Page -> Null-Safe Structured JSON
# ---------------------------------------------------------------------------


def _prepare_page_image_and_text(raw_bytes: bytes, filename: str, content_type: str) -> tuple[bytes, str, str]:
    """Convert single-page PDF to PNG + extract any native text layer; pass images through cleanly."""
    is_pdf = content_type == "application/pdf" or filename.lower().endswith(".pdf")
    if not is_pdf:
        return raw_bytes, content_type or "image/png", ""

    doc = pymupdf.open(stream=raw_bytes, filetype="pdf")
    if len(doc) == 0:
        raise HTTPException(status_code=400, detail="Uploaded PDF has zero pages.")
    page = doc[0]
    native_text = page.get_text("text").strip()
    pix = page.get_pixmap(dpi=180)
    png_bytes = pix.tobytes("png")
    return png_bytes, "image/png", native_text


@app.post("/m1/image", response_model=JudgmentPageResponse)
async def read_judgment_page(
    response: Response,
    file: UploadFile = File(...),
    _user: CurrentUser = Depends(require_roles("student", "faculty", "admin")),
) -> JudgmentPageResponse:
    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded judgment page is empty.")

    img_bytes, img_mime, native_text = _prepare_page_image_and_text(
        raw_bytes,
        file.filename or "page.png",
        file.content_type or "image/png",
    )

    text_hint = f"\nExtracted embedded PDF text:\n{native_text[:3500]}\n" if native_text else ""
    prompt = (
        "Read this single page from an Indian court judgment (Supreme Court / High Court / Tribunal)."
        f"{text_hint}\n"
        "Extract ONLY what is explicitly visible on this page:\n"
        "- parties: list of appellant/petitioner and respondent names if visible on this page (else [])\n"
        "- issue: legal issue framed on this page, or null if NOT present on this page\n"
        "- ratio: court's ratio decidendi / binding reasoning on this page, or null if NOT present on this page\n"
        "- final_order: dispositive order/verdict (e.g. 'Appeal dismissed') on this page, or null if NOT present on this page.\n"
        "CRITICAL: Distinguish counsel submissions ('learned counsel submitted...') from the Court's own ratio. "
        "NEVER fabricate or guess fields that do not appear on this specific page; return null instead."
    )
    try:
        res = await _router.generate_structured(
            prompt=prompt,
            system_instruction=(
                "You are a precision Indian Court Judgment Page Reader. Strictly separate counsel submissions "
                "from judicial holdings, and return null for any field not explicitly visible on the page."
            ),
            schema_cls=JudgmentPageResponse,
            modality="image",
            media=[MediaBlob(data=img_bytes, mime_type=img_mime)],
            allow_external=True,
            temperature=0.0,
        )
        response.headers["X-Provider-Used"] = f"{res.provider}/{res.model}"
        return res.data
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=503, detail=f"Judgment page reading failed: {exc}") from exc
