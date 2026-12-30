"""Lightweight multilingual Indic bridge for Telugu (te), Hindi (hi), and Indian English (en).

Keeps zero bulky weights in microservices while supporting script detection, code-mixed
legal ASR cleanup, fast Indic<->English query bridging, and concise translation for
multilingual Read Aloud.
"""

from __future__ import annotations

import os
import re
from functools import lru_cache

import httpx

from nyayasetu_shared.legal_asr_norm import restore_legal_citations

# Offline legal glossary fallback when external translation is unavailable or STRICT_LOCAL_PRIVACY=true
_OFFLINE_INDIC_TO_EN: dict[str, str] = {
    # Telugu legal & policing terms
    "పోలీసులు": "police",
    "పోలీసు": "police",
    "అరెస్టు": "arrest",
    "అరెస్ట్": "arrest",
    "నోటీసు": "notice",
    "బెయిల్": "bail",
    "ముందస్తు బెయిల్": "anticipatory bail",
    "డ్రైవింగ్ లైసెన్స్": "driving licence",
    "లైసెన్స్": "licence",
    "జరిమానా": "fine penalty",
    "చలాన్": "challan fine",
    "కేసు": "case",
    "ఫిర్యాదు": "complaint FIR",
    "న్యాయస్థానం": "court",
    "కోర్టు": "court",
    "సుప్రీంకోర్టు": "Supreme Court",
    "హైకోర్టు": "High Court",
    "శిక్ష": "punishment",
    "గోప్యత": "privacy",
    "హక్కు": "fundamental right",
    "హక్కులు": "fundamental rights",
    "భూమి": "land",
    "అద్దె": "rent lease",
    "అద్దెదారు": "tenant",
    "విడాకులు": "divorce",
    "వరకట్నం": "dowry harassment 498A",
    "లంచం": "bribe illegal gratification corruption",
    "రశీదు": "receipt challan",
    "ఇవ్వలేదు": "without receipt no complaint",
    "చెక్కు": "cheque dishonour 138",
    "ఇంటర్నెట్": "internet shutdown telecom",
    "హత్య": "murder",
    "నేరం": "offence crime",
    "సాక్ష్యం": "evidence",
    "రాజ్యాంగం": "Constitution of India",
    "ఆర్టికల్": "Article",
    "సెక్షన్": "Section",
    # Hindi legal & policing terms
    "पुलिस": "police",
    "गिरफ्तार": "arrest",
    "गिरफ्तारी": "arrest",
    "नोटिस": "notice",
    "जमानत": "bail",
    "अग्रिम जमानत": "anticipatory bail",
    "ड्राइविंग लाइसेंस": "driving licence",
    "जुर्माना": "fine penalty",
    "चालान": "challan fine",
    "रिश्वत": "bribe illegal gratification corruption",
    "पैसे": "money cash",
    "रसीद": "receipt challan",
    "चेक": "cheque dishonour 138",
    "मामला": "case",
    "शिकायत": "complaint FIR",
    "न्यायालय": "court",
    "सुप्रीम कोर्ट": "Supreme Court",
    "उच्च न्यायालय": "High Court",
    "हाई कोर्ट": "High Court",
    "निजता": "privacy",
    "अधिकार": "fundamental right",
    "किराएदार": "tenant",
    "मकान मालिक": "landlord",
    "दहेज": "dowry harassment 498A",
    "संविधान": "Constitution of India",
    "अनुच्छेद": "Article",
    "धारा": "Section",
}

_FILLERS_RE = re.compile(
    r"\b(?:uh+|um+|er+|ah+|actually|basically|hello|hi|hey)\b",
    flags=re.I,
)


def detect_script_language(text: str) -> str:
    """Detect primary language by Unicode script: 'te', 'hi', or 'en'."""
    te_count = sum(1 for ch in text if "\u0c00" <= ch <= "\u0c7f")
    hi_count = sum(1 for ch in text if "\u0900" <= ch <= "\u097f")
    if te_count >= 2 and te_count >= hi_count:
        return "te"
    if hi_count >= 2:
        return "hi"
    return "en"


def clean_multilingual_spoken_query(raw_text: str) -> str:
    """Restore spoken English legal citations while leaving Telugu/Hindi scripts intact."""
    raw = (raw_text or "").strip()
    if not raw:
        return ""
    lang = detect_script_language(raw)
    if lang == "en":
        cleaned = restore_legal_citations(raw)
        cleaned = _FILLERS_RE.sub("", cleaned)
        cleaned = re.sub(
            r"^(?:(?:hey|hi|hello)\s+)?(?:nyaya\s*setu|nyayasetu)?\s*(?:please|kindly)?\s*(?:tell me|can you|could you|find cases for|i want to know about)?\s*[,:-]*\s*",
            "",
            cleaned,
            flags=re.I,
        )
        return re.sub(r"\s+", " ", cleaned).strip()

    # Code-mixed Telugu/Hindi: restore Latin legal section/act names without stripping Unicode scripts
    cleaned = restore_legal_citations(raw)
    return re.sub(r"\s+", " ", cleaned).strip()


def _offline_indic_to_english(text: str) -> str:
    out = text
    for indic, en in sorted(_OFFLINE_INDIC_TO_EN.items(), key=lambda kv: len(kv[0]), reverse=True):
        out = out.replace(indic, f" {en} ")
    # Keep translated English keywords + numbers + ASCII tokens
    tokens = re.findall(r"[A-Za-z0-9()./-]+", out)
    return " ".join(tokens).strip() or text


@lru_cache(maxsize=512)
def _cached_translate_sync(text: str, target_lang: str, source_lang: str) -> str:
    src = (source_lang or "auto").lower()[:5]
    tgt = (target_lang or "en").lower()[:5]
    if not text.strip():
        return text

    strict_privacy = os.getenv("STRICT_LOCAL_PRIVACY", "false").lower() == "true"
    if not strict_privacy:
        try:
            with httpx.Client(timeout=8.0) as client:
                resp = client.get(
                    "https://translate.googleapis.com/translate_a/single",
                    params={
                        "client": "gtx",
                        "sl": src if src in ("te", "hi", "en", "auto") else "auto",
                        "tl": tgt,
                        "dt": "t",
                        "q": text[:2800],
                    },
                )
                if resp.status_code == 200:
                    data = resp.json()
                    if isinstance(data, list) and data and isinstance(data[0], list):
                        translated = "".join(str(seg[0]) for seg in data[0] if seg and seg[0]).strip()
                        if translated:
                            return restore_legal_citations(translated) if tgt == "en" else translated
        except Exception:
            pass

    if tgt == "en":
        return restore_legal_citations(_offline_indic_to_english(text))
    return text


def translate_legal_text(text: str, target_lang: str, source_lang: str = "auto") -> str:
    """Translate text cleanly between Telugu ('te'), Hindi ('hi'), and English ('en')."""
    clean = re.sub(r"\s+", " ", (text or "").strip())
    if not clean:
        return ""
    tgt = (target_lang or "en").lower().split("-")[0]
    src_detected = detect_script_language(clean) if source_lang in ("auto", "") else source_lang.lower().split("-")[0]
    if tgt == src_detected:
        return clean
    return _cached_translate_sync(clean, tgt, src_detected)
