"""Host GPU Engine for IISc SraVaani-Legal-IN-v3 (Trilingual ASR) + Open-Source Indic TTS.

Runs cleanly inside `/home/sai-nikhil/Dysthric_1/.venv_nemo` on port 8010 so Docker
microservices stay slim while accessing:
  1. POST /transcribe -> Fine-tuned Trilingual SraVaani-Legal-IN-v3 (Telugu, Hindi, Indian English) (~90ms GPU)
  2. POST /tts        -> Open-source offline Meta `facebook/mms-tts-tel` VITS for Telugu (~94ms GPU)
                         + lightweight `edge-tts` neural voices (`te-IN-ShrutiNeural`,
                         `hi-IN-SwaraNeural`, `en-IN-NeerjaExpressiveNeural`)

Run with:
  SRAVANI_PRELOAD=true /home/sai-nikhil/Dysthric_1/.venv_nemo/bin/python services/sravani_asr/serve_sravani.py
"""

from __future__ import annotations

import base64
import io
import json
import logging
import os
import re
import subprocess
import sys
import tempfile
import threading
import wave
from email.parser import BytesParser
from email.policy import default as email_policy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import soundfile as sf
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[2]
PKG_DIR = ROOT / "shared" / "nyayasetu_shared"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _load_shared_submodule(mod_name: str, file_path: Path):
    import importlib.util
    import types

    if "nyayasetu_shared" not in sys.modules:
        pkg = types.ModuleType("nyayasetu_shared")
        pkg.__path__ = [str(PKG_DIR)]
        sys.modules["nyayasetu_shared"] = pkg
    spec = importlib.util.spec_from_file_location(mod_name, file_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


_load_shared_submodule("nyayasetu_shared.legal_asr_norm", PKG_DIR / "legal_asr_norm.py")
_indic_bridge = _load_shared_submodule("nyayasetu_shared.indic_bridge", PKG_DIR / "indic_bridge.py")
clean_multilingual_spoken_query = _indic_bridge.clean_multilingual_spoken_query
detect_script_language = _indic_bridge.detect_script_language
translate_legal_text = _indic_bridge.translate_legal_text

logger = logging.getLogger("nyayasetu.sravani_server")

V4_MODEL = ROOT / "models" / "sravani_sc15y_v4" / "SraVaani-Legal-IN-v4.nemo"
DEFAULT_MODEL = ROOT / "models" / "sravani_trilingual_v3" / "SraVaani-Legal-IN-v3.nemo"
FALLBACK_V2 = ROOT / "models" / "sravani_trilingual" / "SraVaani-Legal-IN-v2.nemo"
FALLBACK_V1 = ROOT / "models" / "sravani_legal" / "SraVaani-Legal-IN.nemo"
FALLBACK_BASE = Path("/home/sai-nikhil/Dysthric_1/SraVaani-nemo-checkpoint.nemo")
PROJECT_EDGE_PYTHON = Path(os.getenv("EDGE_TTS_PYTHON", str(ROOT / ".venv" / "bin" / "python")))

_asr_model = None
_model_lock = threading.Lock()
_active_ckpt = ""
_device = "cpu"

_mms_tel_tok = None
_mms_tel_model = None
_tts_lock = threading.Lock()


def _fmt_ts(seconds: float) -> str:
    sec = max(0, int(round(seconds)))
    m, s = divmod(sec, 60)
    h, m = divmod(m, 60)
    return f"{h:02d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def _resolve_checkpoint() -> Path:
    env_p = os.getenv("SRAVANI_MODEL_PATH", "").strip()
    if env_p and Path(env_p).exists():
        return Path(env_p)
    for cand in (V4_MODEL, DEFAULT_MODEL, FALLBACK_V2, FALLBACK_V1, FALLBACK_BASE):
        if cand.exists():
            return cand
    raise FileNotFoundError(
        f"No SraVaani .nemo checkpoint found (checked SRAVANI_MODEL_PATH, {V4_MODEL}, {DEFAULT_MODEL}, {FALLBACK_V2}, {FALLBACK_V1}, {FALLBACK_BASE})."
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

    # Warm up CUDA graph so live microphone queries respond quickly; auto-fallback to CPU if NVML/cuDNN errors
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as tmp_wav:
        sf.write(tmp_wav.name, np.zeros(8000, dtype=np.float32), 16000)
        try:
            model.transcribe([tmp_wav.name], batch_size=1, verbose=False)
        except Exception as exc:
            if _device == "cuda":
                logger.warning("CUDA transcribe warmup failed (%s); falling back to CPU.", exc)
                model = model.to("cpu")
                _device = "cpu"
                model.transcribe([tmp_wav.name], batch_size=1, verbose=False)

    _asr_model = model
    _active_ckpt = str(ckpt)
    logger.info("Loaded & warmed SraVaani checkpoint %s on %s", ckpt, _device)
    return _asr_model


def _load_mms_telugu():
    global _mms_tel_tok, _mms_tel_model
    if _mms_tel_model is not None and _mms_tel_tok is not None:
        return _mms_tel_tok, _mms_tel_model
    import torch
    from transformers import AutoTokenizer, VitsModel

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    _mms_tel_tok = AutoTokenizer.from_pretrained("facebook/mms-tts-tel", local_files_only=True)
    _mms_tel_model = VitsModel.from_pretrained("facebook/mms-tts-tel", local_files_only=True)
    if dev == "cuda":
        try:
            _mms_tel_model = _mms_tel_model.to("cuda")
            test_inp = _mms_tel_tok("నమస్కారం", return_tensors="pt").to("cuda")
            with torch.no_grad():
                _ = _mms_tel_model(**test_inp).waveform
        except Exception:
            _mms_tel_model = _mms_tel_model.to("cpu")
    _mms_tel_model.eval()
    return _mms_tel_tok, _mms_tel_model


_TE_ONES = [
    "సున్నా", "ఒకటి", "రెండు", "మూడు", "నాలుగు",
    "అయిదు", "ఆరు", "ఏడు", "ఎనిమిది", "తొమ్మిది",
    "పది", "పదకొండు", "పన్నెండు", "పదమూడు", "పద్నాలుగు",
    "పదిహేను", "పదహారు", "పదిహేడు", "పద్దెనిమిది", "పందొమ్మిది",
]
_TE_TENS = {
    2: "ఇరవై", 3: "ముప్పై", 4: "నలభై", 5: "యాభై",
    6: "అరవై", 7: "డెబ్బై", 8: "ఎనభై", 9: "తొంభై",
}
_LETTER_TE = {
    "a": "ఏ", "b": "బి", "c": "సి", "d": "డి", "e": "ఈ", "f": "ఎఫ్",
    "g": "జి", "h": "హెచ్", "i": "ఐ", "j": "జె", "k": "కె", "l": "ఎల్",
    "m": "ఎమ్", "n": "ఎన్", "o": "ఓ", "p": "పి", "q": "క్యూ", "r": "ఆర్",
    "s": "ఎస్", "t": "టి", "u": "యు", "v": "వి", "w": "డబ్ల్యూ",
    "x": "ఎక్స్", "y": "వై", "z": "జెడ్",
}
_LEGAL_ACRONYM_TE = {
    "BNS": "బి ఎన్ ఎస్",
    "BNSS": "బి ఎన్ ఎస్ ఎస్",
    "BSA": "బి ఎస్ ఏ",
    "IPC": "ఐ పి సి",
    "CrPC": "సి ఆర్ పి సి",
    "CRPC": "సి ఆర్ పి సి",
    "IEA": "ఐ ఈ ఏ",
    "FIR": "ఎఫ్ ఐ ఆర్",
    "SC": "సుప్రీంకోర్టు",
    "HC": "హైకోర్టు",
    "MVP": "మోటారు వాహన",
}


def _int_to_telugu(n: int) -> str:
    if n < 0:
        return " ".join(_TE_ONES[int(d)] for d in str(abs(n)))
    if n < 20:
        return _TE_ONES[n]
    if n < 100:
        t, r = divmod(n, 10)
        return _TE_TENS[t] if r == 0 else f"{_TE_TENS[t]} {_TE_ONES[r]}"
    if n < 1000:
        h, r = divmod(n, 100)
        head = "వంద" if h == 1 and r == 0 else ("నూట" if h == 1 else f"{_TE_ONES[h]} వందల")
        return head if r == 0 else f"{head} {_int_to_telugu(r)}"
    if n < 10000:
        th, r = divmod(n, 1000)
        head = "వెయ్యి" if th == 1 and r == 0 else ("వెయ్యి" if th == 1 else f"{_TE_ONES[th]} వేల")
        return head if r == 0 else f"{head} {_int_to_telugu(r)}"
    return " ".join(_TE_ONES[int(d)] for d in str(n))


def _sanitize_telugu_for_vits(text: str) -> list[str]:
    """Convert Telugu + mixed legal numbers/acronyms into clean MMS-TTS Telugu sentence chunks."""
    # Expand known Indian legal acronyms first
    t = text
    for acr, spoken in _LEGAL_ACRONYM_TE.items():
        t = re.sub(rf"\b{re.escape(acr)}\b", f" {spoken} ", t)

    # Split into natural sentences before stripping punctuation
    raw_sentences = re.split(r"[.!?\n;।]+", t)
    cleaned_chunks: list[str] = []
    for sent in raw_sentences:
        sent = sent.strip()
        if not sent:
            continue
        sent = re.sub(r"\d+", lambda m: f" {_int_to_telugu(int(m.group(0)))} ", sent)
        sent = re.sub(
            r"[A-Za-z]+",
            lambda m: " " + " ".join(_LETTER_TE.get(ch.lower(), "") for ch in m.group(0)) + " ",
            sent,
        )
        # Keep only Telugu Unicode block + space/hyphen matching mms-tts-tel vocab
        sent = re.sub(r"[^\u0c00-\u0c7f\s-]", " ", sent)
        sent = re.sub(r"\s+", " ", sent).strip()
        if sent:
            # Split very long sentences cleanly every ~18 words so VITS prosody stays natural
            words = sent.split()
            for i in range(0, len(words), 18):
                part = " ".join(words[i : i + 18]).strip()
                if part:
                    cleaned_chunks.append(part)
    return cleaned_chunks


def _synthesize_mms_telugu_sync(text: str) -> bytes:
    import torch

    tok, model = _load_mms_telugu()
    dev = next(model.parameters()).device
    sr = int(getattr(model.config, "sampling_rate", 16000))
    chunks = _sanitize_telugu_for_vits(text)
    if not chunks:
        raise ValueError("No speakable Telugu text found for MMS-TTS.")

    parts: list[np.ndarray] = []
    pause = np.zeros(int(sr * 0.14), dtype=np.float32)
    for chunk in chunks[:24]:
        inputs = tok(chunk, return_tensors="pt").to(dev)
        if inputs["input_ids"].shape[-1] == 0:
            continue
        with torch.no_grad():
            wav = model(**inputs).waveform[0].cpu().numpy().astype(np.float32)
        parts.append(wav)
        parts.append(pause)

    if not parts:
        raise ValueError("MMS-TTS generated empty waveform.")
    combined = np.concatenate(parts)
    buf = io.BytesIO()
    sf.write(buf, combined, sr, format="WAV")
    return buf.getvalue()


def _synthesize_edge_tts_sync(text: str, language: str) -> bytes:
    voice_map = {
        "te": "te-IN-ShrutiNeural",
        "hi": "hi-IN-SwaraNeural",
        "en": "en-IN-NeerjaExpressiveNeural",
    }
    voice = voice_map.get(language, "en-IN-NeerjaExpressiveNeural")
    py_exe = str(PROJECT_EDGE_PYTHON if PROJECT_EDGE_PYTHON.exists() else Path(sys.executable))
    code = (
        "import asyncio, sys, edge_tts\n"
        "async def run():\n"
        "    txt, voice = sys.stdin.read(), sys.argv[1]\n"
        "    comm = edge_tts.Communicate(txt, voice)\n"
        "    async for ch in comm.stream():\n"
        "        if ch['type'] == 'audio':\n"
        "            sys.stdout.buffer.write(ch['data'])\n"
        "asyncio.run(run())\n"
    )
    proc = subprocess.run(
        [py_exe, "-c", code, voice],
        input=text[:2400].encode("utf-8"),
        capture_output=True,
        timeout=25,
        check=True,
    )
    if not proc.stdout:
        raise RuntimeError("edge-tts returned empty audio stream.")
    return proc.stdout


def _wav_duration(wav_path: Path) -> float:
    with wave.open(str(wav_path), "rb") as wf:
        frames = wf.getnframes()
        rate = wf.getframerate() or 16000
        return float(frames) / float(rate)


def _transcribe_sync(wav_path: Path, restore_citations: bool) -> tuple[str, list[dict], float, str]:
    model = _load_model()
    dur = _wav_duration(wav_path)
    out = model.transcribe([str(wav_path)], batch_size=1, verbose=False)
    raw_txt = (getattr(out[0], "text", str(out[0])) if out else "").strip()
    final_txt = clean_multilingual_spoken_query(raw_txt) if restore_citations else raw_txt
    detected_lang = detect_script_language(final_txt)
    seg = {
        "start_sec": 0.0,
        "end_sec": round(dur, 2),
        "start_ts": "00:00",
        "end_ts": _fmt_ts(dur),
        "text": final_txt,
    }
    return final_txt, ([seg] if final_txt else []), dur, detected_lang


def _parse_multipart(content_type: str, body: bytes) -> tuple[bytes, str, str, bool]:
    raw_msg = f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("utf-8") + body
    msg = BytesParser(policy=email_policy).parsebytes(raw_msg)
    if not msg.is_multipart():
        raise ValueError("Expected multipart/form-data request")

    audio_bytes = b""
    filename = "audio.wav"
    language = "auto"
    restore_citations = True
    for part in msg.iter_parts():
        name = part.get_param("name", header="content-disposition")
        payload = part.get_payload(decode=True) or b""
        if name == "file":
            audio_bytes = payload
            filename = part.get_filename() or filename
        elif name == "language":
            language = payload.decode("utf-8", errors="ignore").strip() or "auto"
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

    def _send_audio(
        self,
        audio_bytes: bytes,
        media_type: str,
        provider: str,
        language: str,
        spoken_text: str,
    ) -> None:
        b64_text = base64.b64encode(spoken_text[:600].encode("utf-8")).decode("ascii")
        self.send_response(200)
        self.send_header("Content-Type", media_type)
        self.send_header("Content-Length", str(len(audio_bytes)))
        self.send_header("X-TTS-Provider", provider)
        self.send_header("X-TTS-Language", language)
        self.send_header("X-Translated-Text-B64", b64_text)
        self.end_headers()
        self.wfile.write(audio_bytes)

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
        mms_ready = bool(list(Path.home().glob(".cache/huggingface/hub/models--facebook--mms-tts-tel/snapshots/*/model.safetensors")))
        self._send_json(
            200,
            {
                "status": "ok" if available else "missing_checkpoint",
                "loaded": _asr_model is not None,
                "checkpoint": ckpt,
                "device": _device,
                "model": Path(_active_ckpt or DEFAULT_MODEL).stem,
                "languages": ["en", "te", "hi"],
                "tts_engines": {
                    "te_open_source_mms": mms_ready,
                    "edge_tts": PROJECT_EDGE_PYTHON.exists(),
                },
            },
        )

    def do_POST(self) -> None:
        route = self.path.split("?")[0]
        if route == "/tts":
            self._handle_tts()
            return
        if route != "/transcribe":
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
                transcript, segments, duration, detected_lang = _transcribe_sync(wav_path, restore_citations)

        out_lang = detected_lang if language in ("auto", "") else language
        wpm = round((len(transcript.split()) / duration) * 60.0, 1) if duration > 0 else 0.0
        self._send_json(
            200,
            {
                "transcript": transcript,
                "language": out_lang,
                "duration_sec": round(duration, 2),
                "words_per_minute": wpm,
                "segments": segments,
                "provider": "iisc_sravani",
                "model": Path(_active_ckpt or DEFAULT_MODEL).stem,
            },
        )

    def _handle_tts(self) -> None:
        try:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            payload = json.loads(raw.decode("utf-8"))
        except Exception as exc:
            self._send_json(400, {"detail": f"Invalid JSON payload: {exc}"})
            return

        text = str(payload.get("text") or "").strip()
        lang = str(payload.get("language") or "te").lower().split("-")[0]
        engine = str(payload.get("tts_engine") or "auto").lower()
        if not text:
            self._send_json(400, {"detail": "Text is required for TTS."})
            return
        if lang not in ("te", "hi", "en"):
            lang = "en"

        # Translate English legal text into clean Telugu / Hindi before reading aloud
        spoken_text = translate_legal_text(text, lang)

        # Telugu open-source offline MMS-TTS (`facebook/mms-tts-tel` ~94ms) or fast neural fallback
        if lang == "te" and engine in ("auto", "mms"):
            try:
                with _tts_lock:
                    wav_bytes = _synthesize_mms_telugu_sync(spoken_text)
                self._send_audio(wav_bytes, "audio/wav", "mms-tts-tel", "te", spoken_text)
                return
            except Exception as exc:
                logger.warning("Open-source mms-tts-tel failed (%s), falling back to neural edge-tts", exc)

        try:
            mp3_bytes = _synthesize_edge_tts_sync(spoken_text, lang)
            self._send_audio(mp3_bytes, "audio/mpeg", "edge-tts-neural", lang, spoken_text)
        except Exception as exc:
            self._send_json(503, {"detail": f"TTS synthesis failed: {exc}"})


def main() -> None:
    host = os.getenv("SRAVANI_HOST", "0.0.0.0")
    port = int(os.getenv("SRAVANI_PORT", "8010"))
    if os.getenv("SRAVANI_PRELOAD", "true").lower() == "true":
        _load_model()
    server = ThreadingHTTPServer((host, port), _SraVaaniHandler)
    print(f"[SraVaani-Server] Listening on http://{host}:{port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
