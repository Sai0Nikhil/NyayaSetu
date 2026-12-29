"""Deterministic Indian statutory registry, 1 July 2024 offence-date router, and citation verifier."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date
from typing import Optional

BNS_COMMENCEMENT_DATE = date(2024, 7, 1)


@dataclass(frozen=True)
class StatuteEntry:
    code: str
    section: str
    title: str
    legacy_equivalent: Optional[str] = None


# Core curated Indian statutory registry (expanded dynamically once Module 3 corpus is ingested)
INDIAN_STATUTE_REGISTRY: dict[tuple[str, str], StatuteEntry] = {
    # Constitution of India
    ("COI", "14"): StatuteEntry("COI", "14", "Equality before law"),
    ("COI", "19"): StatuteEntry("COI", "19", "Protection of certain rights regarding freedom of speech, etc."),
    ("COI", "20"): StatuteEntry("COI", "20", "Protection in respect of conviction for offences"),
    ("COI", "21"): StatuteEntry("COI", "21", "Protection of life and personal liberty"),
    ("COI", "22"): StatuteEntry("COI", "22", "Protection against arrest and detention in certain cases"),
    ("COI", "32"): StatuteEntry("COI", "32", "Remedies for enforcement of Fundamental Rights (Supreme Court writs)"),
    ("COI", "136"): StatuteEntry("COI", "136", "Special leave to appeal by the Supreme Court"),
    ("COI", "141"): StatuteEntry("COI", "141", "Law declared by Supreme Court to be binding on all courts"),
    ("COI", "226"): StatuteEntry("COI", "226", "Power of High Courts to issue certain writs"),
    # Bharatiya Nyaya Sanhita, 2023 (BNS) & IPC 1860 equivalents
    ("BNS", "3(5)"): StatuteEntry("BNS", "3(5)", "Acts done by several persons in furtherance of common intention", "IPC 34"),
    ("BNS", "61"): StatuteEntry("BNS", "61", "Criminal conspiracy", "IPC 120B"),
    ("BNS", "64"): StatuteEntry("BNS", "64", "Punishment for rape", "IPC 376"),
    ("BNS", "103"): StatuteEntry("BNS", "103", "Punishment for murder", "IPC 302"),
    ("BNS", "105"): StatuteEntry("BNS", "105", "Punishment for culpable homicide not amounting to murder", "IPC 304"),
    ("BNS", "106"): StatuteEntry("BNS", "106", "Causing death by negligence", "IPC 304A"),
    ("BNS", "115"): StatuteEntry("BNS", "115", "Voluntarily causing hurt", "IPC 323"),
    ("BNS", "117"): StatuteEntry("BNS", "117", "Voluntarily causing grievous hurt", "IPC 325"),
    ("BNS", "152"): StatuteEntry("BNS", "152", "Act endangering sovereignty, unity and integrity of India", "IPC 124A (repealed/replaced)"),
    ("BNS", "303"): StatuteEntry("BNS", "303", "Theft", "IPC 378/379"),
    ("BNS", "316"): StatuteEntry("BNS", "316", "Criminal breach of trust", "IPC 405/406"),
    ("BNS", "318"): StatuteEntry("BNS", "318", "Cheating", "IPC 415/420"),
    ("BNS", "351"): StatuteEntry("BNS", "351", "Criminal intimidation", "IPC 503/506"),
    ("BNS", "356"): StatuteEntry("BNS", "356", "Defamation", "IPC 499/500"),
    # Legacy IPC 1860 entries
    ("IPC", "34"): StatuteEntry("IPC", "34", "Acts done by several persons in furtherance of common intention", "BNS 3(5)"),
    ("IPC", "120B"): StatuteEntry("IPC", "120B", "Punishment of criminal conspiracy", "BNS 61"),
    ("IPC", "302"): StatuteEntry("IPC", "302", "Punishment for murder", "BNS 103"),
    ("IPC", "304"): StatuteEntry("IPC", "304", "Culpable homicide not amounting to murder", "BNS 105"),
    ("IPC", "304A"): StatuteEntry("IPC", "304A", "Causing death by negligence", "BNS 106"),
    ("IPC", "323"): StatuteEntry("IPC", "323", "Punishment for voluntarily causing hurt", "BNS 115"),
    ("IPC", "376"): StatuteEntry("IPC", "376", "Punishment for rape", "BNS 64"),
    ("IPC", "379"): StatuteEntry("IPC", "379", "Punishment for theft", "BNS 303"),
    ("IPC", "406"): StatuteEntry("IPC", "406", "Punishment for criminal breach of trust", "BNS 316"),
    ("IPC", "420"): StatuteEntry("IPC", "420", "Cheating and dishonestly inducing delivery of property", "BNS 318"),
    ("IPC", "499"): StatuteEntry("IPC", "499", "Defamation", "BNS 356"),
    # BNSS 2023 & CrPC 1973
    ("BNSS", "35"): StatuteEntry("BNSS", "35", "When police may arrest without warrant", "CrPC 41"),
    ("BNSS", "173"): StatuteEntry("BNSS", "173", "Information in cognizable cases (FIR / Zero FIR)", "CrPC 154"),
    ("BNSS", "187"): StatuteEntry("BNSS", "187", "Procedure when investigation cannot be completed in 24 hours", "CrPC 167"),
    ("BNSS", "480"): StatuteEntry("BNSS", "480", "When bail may be taken in case of non-bailable offence", "CrPC 437"),
    ("BNSS", "482"): StatuteEntry("BNSS", "482", "Direction for grant of bail to person apprehending arrest", "CrPC 438"),
    ("BNSS", "528"): StatuteEntry("BNSS", "528", "Saving of inherent powers of High Court", "CrPC 482"),
    ("CRPC", "41"): StatuteEntry("CRPC", "41", "When police may arrest without warrant", "BNSS 35"),
    ("CRPC", "154"): StatuteEntry("CRPC", "154", "Information in cognizable cases (FIR)", "BNSS 173"),
    ("CRPC", "437"): StatuteEntry("CRPC", "437", "Bail in non-bailable offence", "BNSS 480"),
    ("CRPC", "438"): StatuteEntry("CRPC", "438", "Anticipatory bail", "BNSS 482"),
    ("CRPC", "482"): StatuteEntry("CRPC", "482", "Inherent powers of High Court", "BNSS 528"),
    # BSA 2023 & IEA 1872
    ("BSA", "23"): StatuteEntry("BSA", "23", "Confession to police officer", "IEA 25-27"),
    ("BSA", "26"): StatuteEntry("BSA", "26", "Dying declaration / statements by persons who cannot be called as witness", "IEA 32"),
    ("BSA", "63"): StatuteEntry("BSA", "63", "Admissibility of electronic records", "IEA 65B"),
    ("IEA", "65B"): StatuteEntry("IEA", "65B", "Admissibility of electronic records", "BSA 63"),
}

LANDMARK_CASES: dict[str, str] = {
    "kesavananda bharati": "Kesavananda Bharati v. State of Kerala (1973) — Basic Structure Doctrine",
    "maneka gandhi": "Maneka Gandhi v. Union of India (1978) — Article 21 Fair, Just & Reasonable Procedure",
    "puttaswamy": "Justice K.S. Puttaswamy (Retd.) v. Union of India (2017) — Fundamental Right to Privacy",
    "bachan singh": "Bachan Singh v. State of Punjab (1980) — Rarest of Rare Doctrine",
    "arnesh kumar": "Arnesh Kumar v. State of Bihar (2014) — Safeguards Against Mechanical Arrest (CrPC 41 / BNSS 35)",
    "lalita kumari": "Lalita Kumari v. Govt. of U.P. (2014) — Mandatory FIR Registration in Cognizable Offences",
    "dk basu": "D.K. Basu v. State of West Bengal (1997) — Arrest & Detention Guidelines",
    "d.k. basu": "D.K. Basu v. State of West Bengal (1997) — Arrest & Detention Guidelines",
    "navtej singh": "Navtej Singh Johar v. Union of India (2018) — Constitutional Morality & Article 14/21",
    "anuradha bhasin": "Anuradha Bhasin v. Union of India (2020) — Proportionality for Speech & Internet Restrictions",
    "sushila aggarwal": "Sushila Aggarwal v. State (NCT of Delhi) (2020) — Anticipatory Bail Duration",
    "arjun panditrao": "Arjun Panditrao Khotkar v. Kailash Kushanrao Gorantyal (2020) — Electronic Evidence Certificate",
    "shreya singhal": "Shreya Singhal v. Union of India (2015) — Article 19(1)(a) & Vagueness Doctrine",
    "state of haryana v bhajan lal": "State of Haryana v. Bhajan Lal (1992) — Quashing of FIR under Inherent Powers",
    "bhajan lal": "State of Haryana v. Bhajan Lal (1992) — Quashing of FIR under Inherent Powers",
}


def resolve_code_era(offence_date_str: Optional[str]) -> str:
    """Route statutory era based on 1 July 2024 commencement of BNS/BNSS/BSA."""
    if not offence_date_str:
        return (
            "No offence date specified: cite BNS/BNSS/BSA 2023 as current law AND mention "
            "IPC/CrPC/IEA equivalents for offences committed before 1 July 2024."
        )
    try:
        parsed = date.fromisoformat(offence_date_str.strip())
    except ValueError:
        return (
            f"Unparsed offence_date '{offence_date_str}': treat BNS/BNSS/BSA 2023 as current "
            "and note IPC/CrPC/IEA applicability prior to 1 July 2024."
        )

    if parsed < BNS_COMMENCEMENT_DATE:
        return (
            f"Offence date {parsed.isoformat()} is BEFORE 1 July 2024: primary governing codes are "
            "IPC 1860, CrPC 1973, and Indian Evidence Act 1872 (plus Constitution of India)."
        )
    return (
        f"Offence date {parsed.isoformat()} is ON/AFTER 1 July 2024: primary governing codes are "
        "BNS 2023, BNSS 2023, and BSA 2023 (plus Constitution of India)."
    )


def compute_citation_score(verified: list[str], unverified: list[str]) -> float:
    """Compute deterministic 0-10 citation accuracy score from verified/unverified authority lists."""
    total = len(verified) + len(unverified)
    if total == 0:
        # No explicit citations found in spoken argument
        return 2.0
    ratio = len(verified) / total
    # Reward multiple verified authorities cleanly on a 0-10 scale
    depth_bonus = min(2.0, 0.5 * len(verified))
    return round(min(10.0, 8.0 * ratio + depth_bonus), 1)


def evaluate_citations_against_db(text: str) -> dict[str, object]:
    """Deterministically verify cited Indian sections, Articles, and landmark cases in text."""
    lower = text.lower()
    verified: list[str] = []
    unverified: list[str] = []

    # Articles of Constitution
    for art in re.findall(r"\barticle\s+(\d+[a-z]?)", lower):
        key = ("COI", art.upper())
        if key in INDIAN_STATUTE_REGISTRY:
            verified.append(f"Article {art.upper()} COI ({INDIAN_STATUTE_REGISTRY[key].title})")
        else:
            unverified.append(f"Article {art.upper()} COI (not in verified local registry)")

    # Statutory sections: e.g. "Section 103 BNS", "BNS 103", "Section 302 of IPC", "BNSS 173"
    patterns = [
        r"\b(?:section|sec\.?|s\.)\s*(\d+(?:\(\d+\))?[a-z]?)\s*(?:of\s+(?:the\s+)?)?(bns|bnss|bsa|ipc|crpc|iea)\b",
        r"\b(bns|bnss|bsa|ipc|crpc|iea)\s*(?:section|sec\.?|s\.)?\s*(\d+(?:\(\d+\))?[a-z]?)\b",
    ]
    seen_sec: set[tuple[str, str]] = set()
    for idx, pat in enumerate(patterns):
        for m in re.finditer(pat, lower):
            sec, code = (m.group(1), m.group(2)) if idx == 0 else (m.group(2), m.group(1))
            key = (code.upper(), sec.upper())
            if key in seen_sec:
                continue
            seen_sec.add(key)
            if key in INDIAN_STATUTE_REGISTRY:
                entry = INDIAN_STATUTE_REGISTRY[key]
                verified.append(f"{entry.code} Section {entry.section} ({entry.title})")
            else:
                unverified.append(f"{key[0]} Section {key[1]} (not in verified local registry)")

    # Landmark cases
    for case_key, case_full in LANDMARK_CASES.items():
        if case_key in lower:
            verified.append(case_full)

    score = compute_citation_score(verified, unverified)

    return {
        "verified": verified,
        "unverified": unverified,
        "citation_accuracy": score,
    }
