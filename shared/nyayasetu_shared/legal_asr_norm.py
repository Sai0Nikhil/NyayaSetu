"""Shared Indian legal ASR text normalizer and spoken statute/case citation restorer."""

from __future__ import annotations

import re

CANONICAL_TERMS: list[tuple[str, str]] = [
    (r"\b(?:kesavananda|keswananda)\s+(?:bharati|bharti|bhararti)\b", "Kesavananda Bharati"),
    (r"\b(?:justice\s+)?(?:k\.?\s*s\.?\s+)?(?:puttaswamy|puttaswami|pottaswamy)\b", "Justice K.S. Puttaswamy"),
    (r"\bmaneka gandhi\b|\bmenaka gandhi\b", "Maneka Gandhi"),
    (r"\barnesh kumar\b|\barnes kumar\b", "Arnesh Kumar"),
    (r"\blalita kumari\b|\blalitha kumari\b", "Lalita Kumari"),
    (r"\bsushila (?:aggarwal|agarwal|agrawal)\b", "Sushila Aggarwal"),
    (r"\bshreya singhal\b|\bshreya singal\b", "Shreya Singhal"),
    (r"\barjun panditrao\b|\barjun pandit rao\b", "Arjun Panditrao"),
    (r"\banuradha bhasin\b|\banuradha basin\b", "Anuradha Bhasin"),
    (r"\bbachan singh\b|\bbachchan singh\b", "Bachan Singh"),
    (r"\bnavtej singh johar\b|\bnavtej johar\b", "Navtej Singh Johar"),
    (r"\bindra sawhney\b|\bindira sawhney\b", "Indra Sawhney"),
    (r"\bminerva mills\b", "Minerva Mills"),
    (r"\bvirsa singh\b", "Virsa Singh"),
    (r"\bshayara bano\b", "Shayara Bano"),
    (r"\bs r bommai\b|\bes ar bommai\b", "S.R. Bommai"),
    (r"\be p royappa\b", "E.P. Royappa"),
    (r"\bbharatiya nyaya sanhita\b|\bbharatia nyaya sanhita\b", "Bharatiya Nyaya Sanhita (BNS)"),
    (r"\bbharatiya nagarik suraksha sanhita\b|\bbharatia nagarik suraksha sanhita\b|\bbharatiya nagarik suraksha sanghita\b", "Bharatiya Nagarik Suraksha Sanhita (BNSS)"),
    (r"\bbharatiya sakshya adhiniyam\b|\bbharatiya sakshya adhinium\b|\bbharatiya sakshya ahiniam\b|\bbharatiya sakshya adhiniam\b", "Bharatiya Sakshya Adhiniyam (BSA)"),
    (r"\bindian penal code\b", "Indian Penal Code (IPC)"),
    (r"\bcode of criminal procedure\b", "Code of Criminal Procedure (CrPC)"),
    (r"\bindian evidence act\b", "Indian Evidence Act (IEA)"),
    (r"\bconstitution of india\b", "Constitution of India"),
    (r"\bsupreme court of india\b", "Supreme Court of India"),
    (r"\bhigh court\b", "High Court"),
    (r"\bb n s s\b|\bbnss\b", "BNSS"),
    (r"\bb n s\b|\bbns\b", "BNS"),
    (r"\bb s a\b|\bbsa\b", "BSA"),
    (r"\bi p c\b|\bipc\b", "IPC"),
    (r"\bc r p c\b|\bcrpc\b", "CrPC"),
    (r"\bi e a\b", "IEA"),
]

_ONES = {
    "zero": 0, "oh": 0, "one": 1, "two": 2, "three": 3, "four": 4,
    "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
    "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
    "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
}
_TENS = {
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}

CRITICAL_LEGAL_ENTITIES: list[str] = [
    "puttaswamy",
    "kesavananda bharati",
    "maneka gandhi",
    "arnesh kumar",
    "lalita kumari",
    "sushila aggarwal",
    "shreya singhal",
    "arjun panditrao",
    "anuradha bhasin",
    "bachan singh",
    "navtej singh johar",
    "indra sawhney",
    "minerva mills",
    "bharatiya nyaya sanhita",
    "bharatiya nagarik suraksha sanhita",
    "bharatiya sakshya adhiniyam",
    "indian penal code",
    "constitution of india",
    "article twenty one",
    "article fourteen",
    "article nineteen",
    "article thirty two",
    "quashing",
    "anticipatory bail",
    "proportionality",
    "basic structure",
    "mens rea",
    "locus standi",
    "ratio decidendi",
    "ultra vires",
    "audi alteram partem",
    "habeas corpus",
    "certiorari",
    "mandamus",
]


def normalize_asr_text(text: str) -> str:
    """Lowercase and strip punctuation to match SraVaani's singlescript_lower tokenizer."""
    t = (text or "").lower().replace("\u200c", "").replace("\u200d", "").replace("\ufeff", "")
    t = t.replace("&", " and ")
    t = re.sub(r"[^a-z0-9\s]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def _parse_spoken_section_number(words: list[str]) -> str | None:
    """Convert short spoken Indian section numbers like 'four eighty two' or 'twenty one' -> digits."""
    if not words:
        return None
    if len(words) == 1:
        w = words[0]
        if w in _ONES:
            return str(_ONES[w])
        if w in _TENS:
            return str(_TENS[w])
        return None

    if len(words) == 2:
        a, b = words
        if a in _TENS and b in _ONES and 0 < _ONES[b] < 10:
            return str(_TENS[a] + _ONES[b])
        if a in _ONES and _ONES[a] > 0 and b in _TENS:
            return f"{_ONES[a]}{_TENS[b]:02d}"
        if a in _ONES and b in _ONES and _ONES[a] > 0 and _ONES[b] == 0:
            return f"{_ONES[a]}0"
        return None

    if len(words) == 3:
        a, b, c = words
        if b == "hundred" and a in _ONES and c in _ONES:
            return str(_ONES[a] * 100 + _ONES[c])
        if a in _ONES and 1 <= _ONES[a] <= 9:
            if b in _TENS and c in _ONES and 1 <= _ONES[c] <= 9:
                return f"{_ONES[a]}{_TENS[b] + _ONES[c]}"
            if b in _ONES and _ONES[b] < 10 and c in _ONES and _ONES[c] < 10:
                return f"{_ONES[a]}{_ONES[b]}{_ONES[c]}"
    return None


def restore_legal_citations(transcript: str) -> str:
    """Restore structured Indian statute/article numbers & canonical case names for RAG/citation scoring."""
    text = re.sub(r"\s+", " ", (transcript or "").strip())
    if not text:
        return ""

    # Fix ASR 'for' / 'to' homophones immediately inside Section/Article number phrases
    text = re.sub(r"\b(section|article)\s+for\b", r"\1 four", text, flags=re.IGNORECASE)
    text = re.sub(
        r"\b(section|article)\s+((?:twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|four|five|three|two|one|six|seven|eight|nine)\s+(?:twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)\s+)to\b",
        r"\1 \2two",
        text,
        flags=re.IGNORECASE,
    )

    num_word_pat = "|".join(sorted(list(_ONES.keys()) + list(_TENS.keys()) + ["hundred"], key=len, reverse=True))
    pattern = re.compile(
        rf"\b(section|article)\s+((?:{num_word_pat})(?:\s+(?:{num_word_pat})){{0,2}})\b",
        flags=re.IGNORECASE,
    )

    def _repl(match: re.Match[str]) -> str:
        kw = match.group(1).capitalize()
        num_words = match.group(2).lower().split()
        for k in range(len(num_words), 0, -1):
            parsed = _parse_spoken_section_number(num_words[:k])
            if parsed is not None:
                rem = " ".join(num_words[k:])
                return f"{kw} {parsed}" + (f" {rem}" if rem else "")
        return match.group(0)

    text = pattern.sub(_repl, text)
    for pat, repl in CANONICAL_TERMS:
        text = re.sub(pat, repl, text, flags=re.IGNORECASE)
    # Expose canonical short code right after Section number so downstream citation regex matches cleanly
    text = re.sub(
        r"\bSection\s+(\d+[A-Za-z]?)\s+of\s+(?:the\s+)?([^()]+?\((BNS|BNSS|BSA|IPC|CrPC|IEA)\))",
        r"Section \1 \3 of the \2",
        text,
    )
    return text
