"""Deterministic metadata & section extractor for Indian Supreme Court judgments."""

from __future__ import annotations

import re
from typing import Any, Optional

CURRENT_YEAR = 2026

_CASE_NO_RE = re.compile(
    r"((?:Special Leave Petition|Criminal Appeal|Civil Appeal|Writ Petition|Transfer Petition|Contempt Petition|Review Petition|Arbitration Petition|Suo Motu|Appeal)\s*(?:\([^)]{1,25}\))?\s*No\.?\s*[A-Za-z0-9./-]+\s+of\s+\d{4})",
    re.I,
)
_OLD_ROMAN_APPEAL_RE = re.compile(r"((?:Civil|Criminal)?\s*Appeal\s+No\.?\s*[IVXLCDM0-9]+\s+of\s+\d{4})", re.I)

_FORWARDING_RE = re.compile(
    r"((?:Appeal|Petition|Reference|Application)\s+(?:by\s+special\s+leave\s+)?(?:from|against)\s+[^.]{15,320}(?:\.|(?=\n)))",
    re.I,
)
_PAREN_FROM_RE = re.compile(r"\((From\s+the\s+Judgment[^)]{15,320})\)", re.I)

_JUDGE_DELIVERED_RE = re.compile(
    r"(?:Judgment(?:\s+of\s+the\s+Court)?(?:\s+of\s+[^.]{3,90})?\s+was\s+delivered\s+by|delivered\s+by)\s*([A-Z][A-Za-z.\s,'-]{2,80}?(?:C\.J\.I\.|C\.J\.|J\.J\.|J\.))",
    re.I,
)

_COUNSEL_PET_RE = re.compile(
    r"([A-Z][A-Za-z.\s,()'&-]{3,180}?)\s*,?\s*for\s+the\s+(?:appellant|petitioner|complainant|claimant)s?",
    re.I,
)
_COUNSEL_RESP_RE = re.compile(
    r"([A-Z][A-Za-z.\s,()'&-]{3,180}?)\s*,?\s*for\s+the\s+(?:respondent|state|opposite\s+party|union\s+of\s+india)s?",
    re.I,
)

_PARTY_APPELLANT_RE = re.compile(
    r"(?:The\s+appellant|The\s+petitioner)\s*[,:]?\s+([A-Z][A-Za-z0-9.,&\s'-]{2,70}?)(?:,|is\s+the|filed|was|challenged)",
)
_PARTY_RESPONDENT_RE = re.compile(
    r"(?:The\s+respondent|State\s+of\s+[A-Z][a-zA-Z\s]{2,35}|Union\s+of\s+India)\b",
)

_SECTION_RE = re.compile(
    r"\b(?:Articles?|Art\.|Sections?|Sec\.|u/s|s\.)\s*\d+[A-Za-z]?(?:\(\d+\))?(?:\([a-z0-9]+\))?(?:\s+(?:of\s+(?:the\s+)?)?(?:Constitution|IPC|I\.P\.C\.|Cr\.?PC|Cr\.P\.C\.|BNS|BNSS|BSA|IEA|Evidence Act|Income[- ]tax Act|Contract Act|Arbitration Act|Companies Act|Motor Vehicles Act|NI Act|Negotiable Instruments Act))?",
    re.I,
)
_YEAR_RE = re.compile(r"\b(19[4-9]\d|20[0-2]\d)\b")
_ACT_YEAR_RE = re.compile(
    r"(?:Act|Code|Sanhita|Adhiniyam|Rules|Regulations|Constitution|Cr\.?P\.?C\.?|I\.?P\.?C\.?)\s*,?\s*(?:of\s+)?(19[4-9]\d|20[0-2]\d)\b",
    re.I,
)


def _clean_ocr(text: str) -> str:
    """Fix common spacing/OCR artifacts while preserving legal names and numbers."""
    text = re.sub(r"\bappel\s+lant\b", "appellant", text, flags=re.I)
    text = re.sub(r"\bdeliv\s+ered\b", "delivered", text, flags=re.I)
    text = re.sub(r"\brespon\s+dent\b", "respondent", text, flags=re.I)
    text = re.sub(r"\bivil Appeal\b", "Civil Appeal", text)
    text = re.sub(r"\biminal Appeal\b", "Criminal Appeal", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _pick_first_clean(match: re.Match[str] | None, max_len: int = 220) -> Optional[str]:
    if not match:
        return None
    val = _clean_ocr(match.group(1) if match.lastindex else match.group(0))
    val = val.strip(" .,;:'\"")
    if len(val) < 3:
        return None
    return val[:max_len]


def extract_sc_dossier_fields(raw_text: str, summary_text: str = "", default_title: Optional[str] = None) -> dict[str, Any]:
    """Extract court dossier fields strictly from text without fabricating unstated values."""
    head_raw = (raw_text or "")[:2800]
    head = _clean_ocr(head_raw)
    body_sample = _clean_ocr((raw_text or "")[:6000])

    # File / Case Number
    file_no = _pick_first_clean(_CASE_NO_RE.search(head), 100) or _pick_first_clean(_OLD_ROMAN_APPEAL_RE.search(head), 100)
    if file_no:
        file_no = re.sub(r"^Appeal No\.", "Appeal No.", file_no)

    # Judge(s)
    judge = _pick_first_clean(_JUDGE_DELIVERED_RE.search(head), 100)
    if judge:
        # Remove leading page numbers from OCR headers
        judge = re.sub(r"^\d+\s+", "", judge).strip()

    # Counsel
    pet_counsel = _pick_first_clean(_COUNSEL_PET_RE.search(head), 160)
    if pet_counsel:
        # Trim spillover after period/date if any
        pet_counsel = pet_counsel.split(". ")[-1].strip()
    resp_counsel = _pick_first_clean(_COUNSEL_RESP_RE.search(head), 160)
    if resp_counsel:
        resp_counsel = resp_counsel.split(". ")[-1].strip()

    # Lower court / forwarding chain
    forwardings = _pick_first_clean(_FORWARDING_RE.search(head), 260) or _pick_first_clean(_PAREN_FROM_RE.search(head), 260)

    # Years & Litigation Span (exclude statutory enactment years like "Act, 1973" / "CrPC, 1973")
    head_no_act_years = _ACT_YEAR_RE.sub(" ", head[:1800])
    years = sorted({int(y) for y in _YEAR_RE.findall(head_no_act_years) if 1947 <= int(y) <= CURRENT_YEAR})
    judgment_year = max(years) if years else None
    years_elapsed = (max(years) - min(years)) if len(years) >= 2 else None
    timeline = None
    if years:
        if len(years) >= 2:
            timeline = f"{' → '.join(str(y) for y in years[:4])} ({years_elapsed} yrs litigation span)"
        else:
            timeline = f"Decided / Listed in {judgment_year}"

    # Parties (best-effort from text without invention)
    petitioner: Optional[str] = None
    respondent: Optional[str] = None
    p_m = _PARTY_APPELLANT_RE.search(body_sample[:3200])
    if p_m:
        cand = p_m.group(1).strip(" ,.")
        if (
            3 <= len(cand) <= 65
            and not cand.lower().startswith(("judgment", "court", "appeal", "present", "no.", "no ", "nos"))
            and not re.match(r"^(?:no\.?\s*\d+|\d+|one|two)$", cand, re.I)
        ):
            petitioner = cand
    r_m = _PARTY_RESPONDENT_RE.search(head[:2200] + " " + body_sample[:3200])
    if r_m:
        cand_r = _clean_ocr(r_m.group(0))
        if cand_r.lower() not in ("the respondent",):
            respondent = cand_r

    # Cited Sections (keep only sections anchored to an Act/Code or Constitutional Article)
    raw_secs = _SECTION_RE.findall(body_sample + " " + (summary_text or ""))
    seen_s: set[str] = set()
    sections_cited: list[str] = []
    for s in raw_secs:
        norm_s = _clean_ocr(s).strip(" .,:;")
        key = norm_s.lower()
        has_act_context = bool(
            re.search(
                r"(?:article|constitution|ipc|i\.p\.c|crpc|cr\.p\.c|bns|bnss|bsa|iea|evidence|income|contract|arbitration|companies|motor|corruption|property|act|code)",
                key,
            )
        )
        if has_act_context and len(norm_s) >= 8 and key not in seen_s:
            seen_s.add(key)
            sections_cited.append(norm_s)
        if len(sections_cited) >= 8:
            break

    # Holdings / Summary
    holdings = _clean_ocr(summary_text) if summary_text and len(summary_text.strip()) > 30 else _clean_ocr((raw_text or "")[400:1300])
    holdings = re.sub(r"^[%#*_`\s]+", "", holdings).strip()
    if len(holdings) > 950:
        holdings = holdings[:947].rsplit(" ", 1)[0] + "..."

    # Title
    if default_title:
        case_title = default_title
    elif petitioner and respondent:
        case_title = f"{petitioner} v. {respondent}"
    elif file_no and judgment_year:
        case_title = f"Supreme Court Ruling — {file_no} ({judgment_year})"
    elif file_no:
        case_title = f"Supreme Court Ruling — {file_no}"
    else:
        case_title = f"Supreme Court of India Judgment ({judgment_year or 'Archival'})"

    return {
        "case_title": case_title,
        "file_number": file_no,
        "court": "Supreme Court of India",
        "judgment_year": judgment_year,
        "years_elapsed": years_elapsed,
        "timeline": timeline,
        "judge": judge,
        "petitioner": petitioner,
        "respondent": respondent,
        "petitioner_counsel": pet_counsel,
        "respondent_counsel": resp_counsel,
        "forwardings": forwardings,
        "sections_cited": sections_cited,
        "holdings": holdings,
    }


_STATE_STAND_RE = re.compile(
    r"((?:learned\s+(?:Government\s+Pleader|Additional\s+Advocate\s+General|Advocate\s+General|Standing\s+Counsel|Public\s+Prosecutor|Solicitor\s+General|counsel\s+for\s+the\s+(?:State|respondent|Union))|"
    r"counter[- ]?affidavit\s+filed\s+by\s+(?:the\s+)?(?:State|respondent|Department|Police)|"
    r"on\s+behalf\s+of\s+the\s+(?:State|Government|Department|respondent)[^.]{0,40})\s*(?:contended|submitted|urged|argued|stated|opposed|averred)\s+(?:that\s+)?[^.]{20,360}\.)",
    re.I,
)


def extract_state_submission(raw_text: str) -> Optional[str]:
    """Extract State Government / Govt Pleader / counter-affidavit stand separately from Court Holding."""
    body = _clean_ocr((raw_text or "")[:12000])
    m = _STATE_STAND_RE.search(body)
    if not m:
        return None
    snippet = m.group(1).strip(" .,;:")
    if len(snippet) > 420:
        snippet = snippet[:417].rsplit(" ", 1)[0] + "..."
    return snippet


_INSC_RE = re.compile(r"\b((?:19|20)\d{2})\s*[\]\)]?\s*(INSC)\s*[\[\(]?\s*(\d{1,5})\b", re.I)
_VERBATIM_ORDER_RE = re.compile(
    r"((?:In view of the (?:foregoing|above)[^.]{15,360}\.|"
    r"For the (?:reasons|aforesaid)[^.]{15,360}\.|"
    r"We are of the (?:considered\s+)?(?:view|opinion)\s+that[^.]{20,360}\.|"
    r"The (?:appeal|appeals|writ petition|petition|special leave petition)\s+(?:is|are)\s+(?:accordingly\s+)?(?:allowed|dismissed|disposed\s+of)[^.]{0,280}\.|"
    r"HELD\s*:\s*[^.]{25,380}\.))",
    re.I,
)
_CITED_CASE_RE = re.compile(
    r"\b([A-Z][A-Za-z.&'\- ]{2,42}\s+(?:v\.|vs\.?|versus)\s+[A-Z][A-Za-z.&'\- ]{2,42})(?=\s*(?:\(|\[|,|\d{4}|;|$))",
)
_PAGE_MARKER_RE = re.compile(r"\[Page\s+(\d+)\]", re.I)


def extract_legalstreet_ratio_fields(
    raw_text: str,
    holdings: str = "",
    file_number: Optional[str] = None,
    judgment_year: Optional[int] = None,
    case_title: str = "",
) -> dict[str, Any]:
    """Extract LegalStreet-style neutral citation, verbatim court order + page pinpoint, and cited authorities."""
    blob_head = f"{file_number or ''} {(raw_text or '')[:3000]} {holdings or ''}"
    insc_m = _INSC_RE.search(blob_head)
    neutral_citation = f"{insc_m.group(1)} INSC {insc_m.group(3)}" if insc_m else None

    raw = raw_text or ""
    # Search tail + holdings first for operative order ("What the Court Ordered")
    search_zone = raw[-9000:] if len(raw) > 9000 else raw
    zone_offset = max(0, len(raw) - len(search_zone))
    vm = _VERBATIM_ORDER_RE.search(_clean_ocr(search_zone))
    page_label: Optional[str] = None
    verbatim_order: Optional[str] = None

    if vm:
        verbatim_order = vm.group(1).strip()
        # Locate raw offset to detect exact [Page N] marker if stored, else estimate from char offset
        snippet_key = verbatim_order[:36]
        raw_pos = raw.find(snippet_key)
        if raw_pos < 0:
            raw_pos = zone_offset + int(len(search_zone) * 0.65)
        markers = list(_PAGE_MARKER_RE.finditer(raw[: raw_pos + 120]))
        if markers:
            page_label = f"Judgment, Page {markers[-1].group(1)}"
        else:
            est_pg = max(1, (raw_pos // 2600) + 1)
            page_label = f"Judgment, Page ~{est_pg}"
    elif holdings:
        clean_h = _clean_ocr(holdings)
        hm = _VERBATIM_ORDER_RE.search(clean_h)
        if hm:
            verbatim_order = hm.group(1).strip()
            page_label = "Judgment, Ratio Summary"
        elif len(clean_h) > 40:
            verbatim_order = clean_h[:320].rsplit(" ", 1)[0].strip() + ("..." if len(clean_h) > 320 else "")
            page_label = "Judgment, Page 1"

    if verbatim_order and len(verbatim_order) > 380:
        verbatim_order = verbatim_order[:377].rsplit(" ", 1)[0] + "..."

    title_low = (case_title or "").lower()[:24]
    authorities: list[str] = []
    seen_auth: set[str] = set()
    for m in _CITED_CASE_RE.finditer(_clean_ocr(raw[:24000])):
        cand = re.sub(r"\s+", " ", m.group(1)).strip(" .,;:")
        cand_low = cand.lower()
        if len(cand) < 10 or len(cand) > 85:
            continue
        if title_low and title_low[:12] in cand_low:
            continue
        if cand_low in seen_auth:
            continue
        seen_auth.add(cand_low)
        authorities.append(cand)
        if len(authorities) >= 6:
            break

    return {
        "neutral_citation": neutral_citation,
        "verbatim_order": verbatim_order,
        "verbatim_order_page": page_label,
        "authorities_cited": authorities,
    }


def _short_words(text: str, max_words: int = 6) -> str:
    words = [w for w in re.split(r"\s+", text.strip()) if w]
    return " ".join(words[:max_words])


def build_chronology_steps(
    *,
    case_title: str,
    file_number: Optional[str],
    judgment_year: Optional[int],
    years_elapsed: Optional[int],
    timeline: Optional[str],
    judge: Optional[str],
    forwardings: Optional[str],
    holdings: str,
    court_level: str = "supreme_court",
    court: str = "Supreme Court of India",
    state: str = "All India",
    linked_proceedings: Optional[list[dict[str, Any]]] = None,
) -> list[dict[str, Any]]:
    """Build concise chronological court tree nodes (~5-6 words per node) for SC, HC, or cross-court matters."""
    all_years = sorted(
        {
            int(y)
            for y in _YEAR_RE.findall(f"{timeline or ''} {forwardings or ''} {file_number or ''} {judgment_year or ''}")
            if 1947 <= int(y) <= CURRENT_YEAR
        }
    )
    start_yr = str(all_years[0]) if all_years else (str(judgment_year) if judgment_year else "Origin")
    end_yr = str(judgment_year or (all_years[-1] if all_years else "Decided"))

    h_low = (holdings or "").lower()
    f_low = (forwardings or "").lower()
    fn_low = (file_number or "").lower()

    if "writ petition" in fn_low or "wp/" in fn_low or "w.p" in fn_low or "writ petition" in f_low:
        start_label = "Writ Petition Filed in Court"
    elif "arrest" in h_low or "fir" in h_low or "crl" in fn_low or "criminal" in fn_low:
        start_label = "Criminal Case & FIR Initiated"
    elif "tenant" in h_low or "eviction" in h_low or "lease" in h_low:
        start_label = "Landlord Tenant Eviction Suit Filed"
    elif "tax" in h_low or "assessment" in h_low:
        start_label = "Tax Assessment Dispute Raised"
    elif "accident" in h_low or "driving" in h_low or "compensation" in h_low:
        start_label = "Motor Accident Claim Petition Filed"
    else:
        start_label = "Original Legal Dispute Filed"

    mid_yr = str(all_years[1]) if len(all_years) >= 3 else (start_yr if not all_years else str(all_years[0]))
    span_txt = f"({years_elapsed} yrs)" if years_elapsed and years_elapsed > 0 else ""

    if court_level == "high_court":
        short_court = f"{state} HC" if state and state != "All India" else "High Court"
        if years_elapsed and years_elapsed > 1:
            mid_label = _short_words(f"{short_court} Pleadings {span_txt}", 6)
        elif "state of" in (case_title or "").lower():
            mid_label = _short_words(f"State Response Filed in {short_court}", 6)
        else:
            mid_label = _short_words(f"Notices & Counter Filed {span_txt}", 6)

        if judge:
            first_judge = re.split(r"[,;&]", judge)[0].strip()
            bench_label = _short_words(f"HC Bench {first_judge}", 6)
        else:
            bench_label = _short_words(f"{short_court} Heard Matter", 6)

        order_m = re.search(r"Final Order:\s*(.+)$", holdings or "", re.I)
        if order_m:
            verdict_raw = re.sub(r"[^A-Za-z0-9\s-]", " ", order_m.group(1))
            end_label = _short_words(f"HC {verdict_raw}", 6)
        elif re.search(r"\ballowed\b", h_low):
            end_label = _short_words(f"{short_court} Allowed Petition", 6)
        elif re.search(r"\bdismissed\b|\bdismissing\b", h_low):
            end_label = _short_words(f"{short_court} Dismissed Petition", 6)
        elif re.search(r"\bdisposed\b", h_low):
            end_label = _short_words(f"{short_court} Disposed Petition", 6)
        else:
            end_label = _short_words(f"{short_court} Order Pronounced", 6)

        steps: list[dict[str, Any]] = [
            {
                "step_id": "origin",
                "year_label": start_yr,
                "stage": "Case Filed",
                "short_label": start_label,
                "detail": forwardings or f"{case_title} filed in {court} ({file_number or start_yr}).",
                "parent_id": None,
                "court_tag": short_court,
            },
            {
                "step_id": "appeals",
                "year_label": f"{start_yr}→{end_yr}" if start_yr != end_yr else mid_yr,
                "stage": f"Pleadings ({years_elapsed or 1} yrs)",
                "short_label": mid_label,
                "detail": forwardings or (timeline or f"Pleadings, State counter-affidavit, and hearings in {court}."),
                "parent_id": "origin",
                "court_tag": short_court,
            },
            {
                "step_id": "high_court",
                "year_label": end_yr,
                "stage": short_court,
                "short_label": bench_label,
                "detail": f"Heard at {court} ({file_number or 'HC Record'})" + (f" before {judge}." if judge else "."),
                "parent_id": "appeals",
                "court_tag": short_court,
            },
            {
                "step_id": "judgment",
                "year_label": end_yr,
                "stage": "HC Order",
                "short_label": end_label,
                "detail": holdings[:340] + ("..." if len(holdings) > 340 else ""),
                "parent_id": "high_court",
                "court_tag": short_court,
            },
        ]
    else:
        hc_match = re.search(r"([A-Z][a-z]+(?:\s+&\s+[A-Z][a-z]+)?)\s+High\s+Court", forwardings or "")
        if hc_match:
            hc_name = hc_match.group(1)
            mid_label = _short_words(f"{hc_name} HC Appeal {span_txt}", 6)
        elif years_elapsed and years_elapsed > 1:
            mid_label = _short_words(f"Appeals Managed Over {years_elapsed} Years", 6)
        elif "reference" in f_low:
            mid_label = "Constitution Bench Reference Heard"
        else:
            mid_label = "High Court Appeal Reviewed"

        if judge:
            first_judge = re.split(r"[,;&]", judge)[0].strip()
            sc_label = _short_words(f"SC Bench {first_judge}", 6)
        elif file_number:
            sc_label = _short_words(f"SC Heard {file_number}", 6)
        else:
            sc_label = "Supreme Court Bench Heard Arguments"

        order_m = re.search(r"Final Order:\s*(.+)$", holdings or "", re.I)
        if order_m:
            verdict_raw = re.sub(r"[^A-Za-z0-9\s-]", " ", order_m.group(1))
            end_label = _short_words(verdict_raw, 6)
        elif re.search(r"\ballowed\b", h_low):
            end_label = "Supreme Court Allowed Appeal"
        elif re.search(r"\bdismissed\b|\bdismissing\b", h_low):
            end_label = "Supreme Court Dismissed Appeal"
        elif re.search(r"\bheld\b", h_low):
            held_part = re.split(r"\bheld\b[:\s]*", holdings, maxsplit=1, flags=re.I)[-1]
            held_clean = re.sub(r"[^A-Za-z0-9\s-]", " ", held_part)
            end_label = _short_words(f"SC Held {_short_words(held_clean, 4)}", 6)
        else:
            end_label = "Supreme Court Judgment Pronounced"

        steps = [
            {
                "step_id": "origin",
                "year_label": start_yr,
                "stage": "Case Started",
                "short_label": start_label,
                "detail": forwardings or f"{case_title} originated before lower court / writ jurisdiction around {start_yr}.",
                "parent_id": None,
                "court_tag": "Origin",
            },
            {
                "step_id": "appeals",
                "year_label": f"{start_yr}→{end_yr}" if start_yr != end_yr else mid_yr,
                "stage": f"Managed ({years_elapsed or 1} yrs)",
                "short_label": mid_label,
                "detail": forwardings or (timeline or f"Managed through appellate proceedings leading up to {end_yr}."),
                "parent_id": "origin",
                "court_tag": "High Court",
            },
            {
                "step_id": "supreme_court",
                "year_label": end_yr,
                "stage": "Supreme Court",
                "short_label": sc_label,
                "detail": f"Heard at the Supreme Court of India ({file_number or 'SC Record'})" + (f" before {judge}." if judge else "."),
                "parent_id": "appeals",
                "court_tag": "Supreme Court",
            },
            {
                "step_id": "judgment",
                "year_label": end_yr,
                "stage": "Final Judgment",
                "short_label": end_label,
                "detail": holdings[:340] + ("..." if len(holdings) > 340 else ""),
                "parent_id": "supreme_court",
                "court_tag": "Supreme Court",
            },
        ]

    # Attach linked cross-court proceedings as branching DAG nodes when present
    if linked_proceedings:
        for idx, lp in enumerate(linked_proceedings[:2]):
            steps.append(
                {
                    "step_id": str(lp.get("proc_id") or f"branch_{idx}"),
                    "year_label": str(lp.get("decision_year") or lp.get("filing_year") or end_yr),
                    "stage": str(lp.get("relation_type") or "Parallel Branch").replace("_", " ").title(),
                    "short_label": _short_words(str(lp.get("summary_label") or lp.get("court_name") or "Related Court Order"), 6),
                    "detail": str(lp.get("detail") or f"{lp.get('court_name', '')} ({lp.get('case_no', '')})").strip(),
                    "parent_id": str(lp.get("parent_proc_id") or ("supreme_court" if court_level == "supreme_court" else "appeals")),
                    "court_tag": str(lp.get("court_name") or "Linked Court"),
                }
            )
    return steps


