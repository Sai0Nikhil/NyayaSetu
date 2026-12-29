"""Zero-dependency HTTP ASR server for fine-tuned IISc SraVaani-Legal-IN (.venv_nemo compatible).

Uses Python stdlib ThreadingHTTPServer + email multipart parser so it runs directly inside
`/home/sai-nikhil/Dysthric_1/.venv_nemo` without installing FastAPI/uvicorn into the NeMo venv.

Run with:
  /home/sai-nikhil/Dysthric_1/.venv_nemo/bin/python services/sravani_asr/serve_sravani.py
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import tempfile
import threading
import wave
from email.parser import BytesParser
from email.policy import default as email_policy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from services.sravani_asr.normalizer import restore_legal_citations  # noqa: E402

logger = logging.getLogger("nyayasetu.sravani_server")

DEFAULT_MODEL = ROOT / "models" / "sravani_trilingual_v3" / "SraVaani-Legal-IN-v3.nemo"
FALLBACK_V2 = ROOT / "models" / "sravani_trilingual" / "SraVaani-Legal-IN-v2.nemo"
FALLBACK_V1 = ROOT / "models" / "sravani_legal" / "SraVaani-Legal-IN.nemo"
FALLBACK_BASE = Path("/home/sai-nikhil/Dysthric_1/SraVaani-nemo-checkpoint.nemo")

_asr_model = None
_model_lock = threading.Lock()
_active_ckpt = ""
_device = "cpu"


def _fmt_ts(seconds: float) -> str:
    sec = max(0, int(round(seconds)))
    m, s = divmod(sec, 60)
    h, m = divmod(m, 60)
    return f"{h:02d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def _resolve_checkpoint() -> Path:
    env_p = os.getenv("SRAVANI_MODEL_PATH", "").strip()
    if env_p and Path(env_p).exists():
        return Path(env_p)
    for cand in (DEFAULT_MODEL, FALLBACK_V2, FALLBACK_V1, FALLBACK_BASE):
        if cand.exists():
            return cand
    raise FileNotFoundError(
        f"No SraVaani .nemo checkpoint found (checked SRAVANI_MODEL_PATH, {DEFAULT_MODEL}, {FALLBACK_V2}, {FALLBACK_V1}, {FALLBACK_BASE})."
    )


def _load_model():
    global _asr_model, _active_ckpt, _device
    if _asr_model is not None:
        return _asr_model
    import torch
    from nemo.collections.asr.models import EncDecHybridRNNTCTCBPEModel
    from nemo.utils import logging as nl

    nl.setLevel(logging.ERROR)
    ckpt = _resolve_checkpoint()
    req_dev = os.getenv("SRAVANI_DEVICE", "auto").lower()
    _device = "cuda" if (req_dev == "cuda" or (req_dev == "auto" and torch.cuda.is_available())) else "cpu"
    model = EncDecHybridRNNTCTCBPEModel.restore_from(str(ckpt), map_location=_device)
    model.eval()
    decoder_type = os.getenv("SRAVANI_DECODER", "rnnt")
    beam_size = int(os.getenv("SRAVANI_BEAM_SIZE", "1"))
    if beam_size > 1 and decoder_type == "rnnt":
        dec_cfg = {"strategy": "beam", "beam": {"beam_size": beam_size, "return_best_hypothesis": True, "score_norm": True}}
    else:
        dec_cfg = {"strategy": "greedy_batch", "greedy": {}}
    model.change_decoding_strategy(OmegaConf.create(dec_cfg), decoder_type=decoder_type)
    _asr_model = model
    _active_ckpt = str(ckpt)
    logger.info("Loaded SraVaani checkpoint %s on %s", ckpt, _device)
    return _asr_model


def _wav_duration(wav_path: Path) -> float:
    with wave.open(str(wav_path), "rb") as wf:
        frames = wf.getnframes()
        rate = wf.getframerate() or 16000
        return float(frames) / float(rate)


def _transcribe_sync(wav_path: Path, restore_citations: bool) -> tuple[str, list[dict], float]:
    model = _load_model()
    dur = _wav_duration(wav_path)
    out = model.transcribe([str(wav_path)], batch_size=1, verbose=False)
    raw_txt = (getattr(out[0], "text", str(out[0])) if out else "").strip()
    final_txt = restore_legal_citations(raw_txt) if restore_citations else raw_txt
    seg = {
        "start_sec": 0.0,
        "end_sec": round(dur, 2),
        "start_ts": "00:00",
        "end_ts": _fmt_ts(dur),
        "text": final_txt,
    }
    return final_txt, ([seg] if final_txt else []), dur


def _parse_multipart(content_type: str, body: bytes) -> tuple[bytes, str, str, bool]:
    raw_msg = f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("utf-8") + body
    msg = BytesParser(policy=email_policy).parsebytes(raw_msg)
    if not msg.is_multipart():
        raise ValueError("Expected multipart/form-data request")

    audio_bytes = b""
    filename = "audio.wav"
    language = "en"
    restore_citations = True
    for part in msg.iter_parts():
        name = part.get_param("name", header="content-disposition")
        payload = part.get_payload(decode=True) or b""
        if name == "file":
            audio_bytes = payload
            filename = part.get_filename() or filename
        elif name == "language":
            language = payload.decode("utf-8", errors="ignore").strip() or "en"
        elif name == "restore_citations":
            restore_citations = payload.decode("utf-8", errors="ignore").strip().lower() != "false"
    return audio_bytes, filename, language, restore_citations


class _SraVaaniHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args) -> None:  # pragma: no cover - quiet stdout
        logger.debug(fmt, *args)

    def _send_json(self, code: int, payload: dict) -> None:
        raw = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:
        if self.path.split("?")[0] != "/health":
            self._send_json(404, {"detail": "Not found"})
            return
        try:
            ckpt = str(_resolve_checkpoint())
            available = True
        except FileNotFoundError as exc:
            ckpt = str(exc)
            available = False
        self._send_json(
            200,
            {
                "status": "ok" if available else "missing_checkpoint",
                "loaded": _asr_model is not None,
                "checkpoint": ckpt,
                "device": _device,
                "model": "sravani-legal-in-v1",
            },
        )

    def do_POST(self) -> None:
        if self.path.split("?")[0] != "/transcribe":
            self._send_json(404, {"detail": "Not found"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length)
            ctype = self.headers.get("Content-Type", "")
            audio_bytes, filename, language, restore_citations = _parse_multipart(ctype, body)
        except Exception as exc:
            self._send_json(400, {"detail": f"Invalid multipart upload: {exc}"})
            return

        if not audio_bytes:
            self._send_json(400, {"detail": "Empty audio upload"})
            return

        suffix = Path(filename or "audio.wav").suffix or ".wav"
        with tempfile.TemporaryDirectory() as td:
            src_path = Path(td) / f"in{suffix}"
            wav_path = Path(td) / "norm_16k.wav"
            src_path.write_bytes(audio_bytes)
            try:
                subprocess.run(
                    ["ffmpeg", "-y", "-i", str(src_path), "-ar", "16000", "-ac", "1", str(wav_path)],
                    check=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            except Exception as exc:
                self._send_json(400, {"detail": f"ffmpeg audio decode failed: {exc}"})
                return

            with _model_lock:
                transcript, segments, duration = _transcribe_sync(wav_path, restore_citations)

        wpm = round((len(transcript.split()) / duration) * 60.0, 1) if duration > 0 else 0.0
        self._send_json(
            200,
            {
                "transcript": transcript,
                "language": language or "en",
                "duration_sec": round(duration, 2),
                "words_per_minute": wpm,
                "segments": segments,
                "provider": "iisc_sravani",
                "model": Path(_active_ckpt or DEFAULT_MODEL).stem,
            },
        )


def main() -> None:
    host = os.getenv("SRAVANI_HOST", "0.0.0.0")
    port = int(os.getenv("SRAVANI_PORT", "8010"))
    if os.getenv("SRAVANI_PRELOAD", "false").lower() == "true":
        _load_model()
    server = ThreadingHTTPServer((host, port), _SraVaaniHandler)
    print(f"[SraVaani-Server] Listening on http://{host}:{port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
