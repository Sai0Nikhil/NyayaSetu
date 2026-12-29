"""Audio-Viva Worker: Modular ASR service (FasterWhisper CPU / Gemini Audio / Phase-2 IISc SraVaani hook)."""

from __future__ import annotations

import asyncio
import logging
import os
import subprocess
import tempfile
import wave
from pathlib import Path
from typing import Literal, Optional, Protocol

import httpx
from fastapi import FastAPI, File, Form, HTTPException, Response, UploadFile
from pydantic import BaseModel, Field

from nyayasetu_shared.errors import register_json_error_handlers
from nyayasetu_shared.indic_bridge import clean_multilingual_spoken_query, detect_script_language
from nyayasetu_shared.llm_router import LLMFallbackRouter, MediaBlob

logger = logging.getLogger("nyayasetu.audio_worker")


class TranscriptSegment(BaseModel):
    start_sec: float
    end_sec: float
    start_ts: str
    end_ts: str
    text: str


class TranscriptionResult(BaseModel):
    transcript: str
    language: str
    duration_sec: float
    words_per_minute: float
    segments: list[TranscriptSegment] = Field(default_factory=list)
    provider: str
    model: str


class _GeminiTranscriptSchema(BaseModel):
    transcript: str
    detected_language: str = "en"
    segments: list[TranscriptSegment] = Field(default_factory=list)


def _fmt_ts(seconds: float) -> str:
    sec = max(0, int(round(seconds)))
    m, s = divmod(sec, 60)
    h, m = divmod(m, 60)
    return f"{h:02d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


class ASRProvider(Protocol):
    name: str

    async def transcribe(
        self, *, audio_bytes: bytes, filename: str, mime_type: str, language: str
    ) -> TranscriptionResult: ...


class FasterWhisperASRProvider:
    """Local CPU Faster-Whisper provider using ffmpeg PCM decoding + offline CT2 weights."""

    name = "faster_whisper"

    def __init__(self) -> None:
        self.local_model_dir = os.getenv("FASTER_WHISPER_MODEL_PATH", "/app/whisper_small_ct2")
        self.model_size = os.getenv("FASTER_WHISPER_MODEL", "small")
        self.device = os.getenv("FASTER_WHISPER_DEVICE", "cpu")
        self.compute_type = os.getenv("FASTER_WHISPER_COMPUTE_TYPE", "int8")
        self._model = None

    def _get_model(self):
        if self._model is None:
            from faster_whisper import WhisperModel  # type: ignore[import-not-found]

            if Path(self.local_model_dir).exists():
                self._model = WhisperModel(
                    self.local_model_dir,
                    device=self.device,
                    compute_type=self.compute_type,
                    local_files_only=True,
                )
            else:
                self._model = WhisperModel(
                    self.model_size,
                    device=self.device,
                    compute_type=self.compute_type,
                )
        return self._model

    def _transcribe_sync(self, audio_bytes: bytes, filename: str, language: str) -> TranscriptionResult:
        import numpy as np

        suffix = Path(filename).suffix or ".webm"
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=True) as tmp:
            tmp.write(audio_bytes)
            tmp.flush()
            pcm = subprocess.check_output(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-y",
                    "-i",
                    tmp.name,
                    "-af",
                    "highpass=f=80,loudnorm",
                    "-ac",
                    "1",
                    "-ar",
                    "16000",
                    "-f",
                    "s16le",
                    "-",
                ],
                stderr=subprocess.PIPE,
            )
            audio = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
            duration = float(len(audio)) / 16000.0
            model = self._get_model()
            lang_arg = None if language in ("auto", "") else language
            segs_iter, info = model.transcribe(audio, language=lang_arg, vad_filter=True)
            segments: list[TranscriptSegment] = []
            texts: list[str] = []
            for seg in segs_iter:
                txt = seg.text.strip()
                if txt:
                    texts.append(txt)
                    segments.append(
                        TranscriptSegment(
                            start_sec=round(seg.start, 2),
                            end_sec=round(seg.end, 2),
                            start_ts=_fmt_ts(seg.start),
                            end_ts=_fmt_ts(seg.end),
                            text=txt,
                        )
                    )
            full_text = clean_multilingual_spoken_query(" ".join(texts).strip())
            duration = float(getattr(info, "duration", 0.0) or duration)
            word_count = len(full_text.split())
            wpm = round((word_count / duration) * 60.0, 1) if duration > 0 else 0.0
            return TranscriptionResult(
                transcript=full_text,
                language=str(getattr(info, "language", language) or detect_script_language(full_text)),
                duration_sec=round(duration, 2),
                words_per_minute=wpm,
                segments=segments,
                provider=self.name,
                model=f"faster-whisper-{self.model_size}-{self.device}",
            )

    async def transcribe(
        self, *, audio_bytes: bytes, filename: str, mime_type: str, language: str
    ) -> TranscriptionResult:
        return await asyncio.to_thread(self._transcribe_sync, audio_bytes, filename, language)


class GeminiAudioASRProvider:
    """Multimodal Gemini fallback supporting Indic code-mixed courtroom speech."""

    name = "gemini_audio"

    def __init__(self, router: LLMFallbackRouter) -> None:
        self.router = router

    async def transcribe(
        self, *, audio_bytes: bytes, filename: str, mime_type: str, language: str
    ) -> TranscriptionResult:
        prompt = (
            f"Transcribe this Indian moot-court audio verbatim. Preferred language hint: '{language}'. "
            "Preserve Indian legal terms, Article numbers, BNS/BNSS/BSA/IPC/CrPC sections, and case names accurately. "
            "Also return approximate timestamped segments."
        )
        res = await self.router.generate_structured(
            prompt=prompt,
            system_instruction="You are an accurate Indian legal speech transcription engine.",
            schema_cls=_GeminiTranscriptSchema,
            modality="audio",
            media=[MediaBlob(data=audio_bytes, mime_type=mime_type or "audio/wav")],
            allow_external=True,
            temperature=0.0,
        )
        full_text = res.data.transcript.strip()
        duration = res.data.segments[-1].end_sec if res.data.segments else 0.0
        wpm = round((len(full_text.split()) / duration) * 60.0, 1) if duration > 0 else 0.0
        return TranscriptionResult(
            transcript=full_text,
            language=res.data.detected_language,
            duration_sec=duration,
            words_per_minute=wpm,
            segments=res.data.segments,
            provider=res.provider,
            model=res.model,
        )


class SraVaaniASRProvider:
    """Phase 2 IISc SPIRE Lab SraVaani-Legal-IN provider (HTTP bridge or local NeMo runtime)."""

    name = "iisc_sravani"

    def __init__(self) -> None:
        self.checkpoint_path = os.getenv("SRAVANI_MODEL_PATH", "/models/sravani_trilingual_v3/SraVaani-Legal-IN-v3.nemo")
        self._nemo_model = None

    def _load_local_nemo(self, ckpt_path: str):
        if self._nemo_model is None:
            from nemo.collections.asr.models import EncDecHybridRNNTCTCBPEModel  # type: ignore[import-not-found]
            from omegaconf import OmegaConf  # type: ignore[import-not-found]

            device = os.getenv("SRAVANI_DEVICE", "cpu")
            model = EncDecHybridRNNTCTCBPEModel.restore_from(ckpt_path, map_location=device)
            model.eval()
            model.change_decoding_strategy(
                OmegaConf.create({"strategy": "greedy_batch", "greedy": {}}),
                decoder_type=os.getenv("SRAVANI_DECODER", "rnnt"),
            )
            self._nemo_model = model
        return self._nemo_model

    def _transcribe_local_sync(self, audio_bytes: bytes, filename: str, language: str, ckpt_path: str) -> TranscriptionResult:
        suffix = Path(filename).suffix or ".wav"
        with tempfile.TemporaryDirectory() as td:
            src_path = Path(td) / f"in{suffix}"
            wav_path = Path(td) / "norm_16k.wav"
            src_path.write_bytes(audio_bytes)
            subprocess.run(
                ["ffmpeg", "-y", "-i", str(src_path), "-ar", "16000", "-ac", "1", str(wav_path)],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            with wave.open(str(wav_path), "rb") as wf:
                duration = float(wf.getnframes()) / float(wf.getframerate() or 16000)

            model = self._load_local_nemo(ckpt_path)
            out = model.transcribe([str(wav_path)], batch_size=1, verbose=False)
            raw_txt = (getattr(out[0], "text", str(out[0])) if out else "").strip()
            final_txt = clean_multilingual_spoken_query(raw_txt)
            detected_lang = detect_script_language(final_txt)
            wpm = round((len(final_txt.split()) / duration) * 60.0, 1) if duration > 0 else 0.0
            segments = (
                [
                    TranscriptSegment(
                        start_sec=0.0,
                        end_sec=round(duration, 2),
                        start_ts="00:00",
                        end_ts=_fmt_ts(duration),
                        text=final_txt,
                    )
                ]
                if final_txt
                else []
            )
            return TranscriptionResult(
                transcript=final_txt,
                language=detected_lang if language in ("auto", "") else language,
                duration_sec=round(duration, 2),
                words_per_minute=wpm,
                segments=segments,
                provider=self.name,
                model=Path(ckpt_path).stem,
            )

    async def transcribe(
        self, *, audio_bytes: bytes, filename: str, mime_type: str, language: str
    ) -> TranscriptionResult:
        service_url = os.getenv("SRAVANI_SERVICE_URL", "").strip()
        if service_url:
            async with httpx.AsyncClient(timeout=30.0) as client:
                resp = await client.post(
                    f"{service_url.rstrip('/')}/transcribe",
                    files={"file": (filename or "audio.wav", audio_bytes, mime_type or "audio/wav")},
                    data={"language": language or "auto", "restore_citations": "true"},
                )
                resp.raise_for_status()
                payload = resp.json()
                payload["transcript"] = clean_multilingual_spoken_query(payload.get("transcript", ""))
                return TranscriptionResult(**payload)

        ckpt_path = os.getenv("SRAVANI_MODEL_PATH", self.checkpoint_path)
        if not Path(ckpt_path).exists():
            raise RuntimeError(
                f"IISc SraVaani not available: set SRAVANI_SERVICE_URL or mount .nemo weights at '{ckpt_path}'."
            )
        try:
            return await asyncio.to_thread(
                self._transcribe_local_sync, audio_bytes, filename, language, ckpt_path
            )
        except ImportError as exc:
            raise RuntimeError(
                "NeMo toolkit not installed in worker container; set SRAVANI_SERVICE_URL to host/GPU SraVaani service."
            ) from exc


class TTSRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=2500)
    language: Literal["te", "hi", "en"] = "te"
    tts_engine: Literal["auto", "mms", "neural"] = "auto"


app = FastAPI(title="NyayaSetu Audio-Viva Worker", version="0.2.0")
register_json_error_handlers(app)

_router = LLMFallbackRouter()
_providers: dict[str, ASRProvider] = {
    "iisc_sravani": SraVaaniASRProvider(),
    "faster_whisper": FasterWhisperASRProvider(),
    "gemini_audio": GeminiAudioASRProvider(_router),
}


@app.get("/health")
async def health() -> dict[str, str | bool]:
    ckpt_path = os.getenv("SRAVANI_MODEL_PATH", "/models/sravani_trilingual_v3/SraVaani-Legal-IN-v3.nemo")
    service_url = os.getenv("SRAVANI_SERVICE_URL", "").strip()
    sravani_ready = Path(ckpt_path).exists()
    if service_url:
        try:
            async with httpx.AsyncClient(timeout=2.0) as client:
                r = await client.get(f"{service_url.rstrip('/')}/health")
                sravani_ready = r.status_code == 200 and r.json().get("status") == "ok"
        except Exception:
            sravani_ready = False
    return {
        "status": "ok",
        "service": "audio-viva-worker",
        "default_asr": os.getenv("ASR_PROVIDER", "iisc_sravani"),
        "sravani_configured": sravani_ready,
    }


@app.post("/transcribe", response_model=TranscriptionResult)
async def transcribe_audio(
    file: UploadFile = File(...),
    language: str = Form(default="auto"),
    preferred_provider: Optional[Literal["auto", "faster_whisper", "gemini_audio", "iisc_sravani"]] = Form(
        default="auto"
    ),
) -> TranscriptionResult:
    audio_bytes = await file.read()
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="Uploaded audio file is empty.")

    strict_privacy = os.getenv("STRICT_LOCAL_PRIVACY", "false").lower() == "true"
    default_primary = os.getenv("ASR_PROVIDER", "iisc_sravani")

    if preferred_provider and preferred_provider != "auto":
        order = [preferred_provider]
    else:
        order = [default_primary, "iisc_sravani", "faster_whisper"]
        if not strict_privacy:
            order.append("gemini_audio")

    # Deduplicate while preserving order
    seen: set[str] = set()
    cascade = [p for p in order if not (p in seen or seen.add(p))]

    errors: list[str] = []
    for name in cascade:
        provider = _providers.get(name)
        if provider is None:
            continue
        try:
            return await provider.transcribe(
                audio_bytes=audio_bytes,
                filename=file.filename or "audio.wav",
                mime_type=file.content_type or "audio/wav",
                language=language,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("ASR provider '%s' failed: %s", name, exc)
            errors.append(f"{name}: {exc}")

    raise HTTPException(
        status_code=503,
        detail="All ASR providers failed: " + " | ".join(errors),
    )


@app.post("/tts")
async def synthesize_speech(body: TTSRequest) -> Response:
    """Synthesize Telugu, Hindi, or Indian English Read-Aloud speech via Indic TTS bridge."""
    service_url = os.getenv("SRAVANI_SERVICE_URL", "http://host.docker.internal:8010").strip()
    if not service_url:
        raise HTTPException(status_code=503, detail="SRAVANI_SERVICE_URL not configured for backend TTS.")
    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.post(
                f"{service_url.rstrip('/')}/tts",
                json=body.model_dump(),
            )
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Indic TTS bridge unreachable: {exc}") from exc

    if resp.status_code != 200:
        raise HTTPException(status_code=resp.status_code, detail=resp.text)

    headers = {
        k: v
        for k, v in resp.headers.items()
        if k.lower() in ("x-tts-provider", "x-tts-language", "x-translated-text-b64")
    }
    return Response(
        content=resp.content,
        media_type=resp.headers.get("content-type", "audio/wav"),
        headers=headers,
    )
