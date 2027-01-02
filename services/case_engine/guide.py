"""Careful Legal Guide Persona & Short-Query Clarity Gate for NyayaSetu.

Keeps ordinary citizens safe and un-overwhelmed while saving Gemini / local inference:
- Rejects vague 1–2 word queries before spending cloud tokens or pulling noisy judgments.
- Formats answers in a fixed 4-part plain guide ("What this looks like", "What you can do now",
  "What the law says", "When to get a lawyer" + NALSA 15100), plus clean Read Aloud prose
  free of raw case-citation jargon.
"""

from __future__ import annotations

import re
from typing import Any

from nyayasetu_shared.schemas import CourtCaseDossier, StatuteMatch
from services.case_engine.issue_router import LegalIssueSpec

_EXPLICIT_CITATION_RE = re.compile(
    r"(?:\b(?:section|sec|article|art|bns|bnss|bsa|ipc|crpc|insc|air|scc|arnesh|puttaswamy|shreya|lalita|anuradha|sushila)\b|\b\d+[a-z]?\b)",
    re.IGNORECASE,
)

_RECENCY_RE = re.compile(
    r"\b(?:latest|recent|today|newest|current|2026|2027|this month|this week)\b",
    re.IGNORECASE,
)

_TOPIC_SUGGESTIONS: tuple[tuple[tuple[str, ...], list[str]], ...] = (
    (
        ("artificial intelligence", "ai", "chatgpt", "deepfake", "bot"),
        [
            "Someone made a fake AI video or photo of me online to harass or extort money.",
            "Opponent submitted AI-generated or fake court case citations in an Indian court.",
            "Someone copied or used my voice, image, or creative work using AI without consent.",
        ],
    ),
    (
        ("police", "arrest", "fir", "station", "custody"),
        [
            "Police arrested a family member without written notice in a dispute punishable under 7 years.",
            "Police refused to register my FIR at the local station even though it is a cognizable offence.",
            "Police stopped me without driving licence and asked cash on spot without e-challan receipt.",
        ],
    ),
    (
        ("bail", "anticipatory", "jail"),
        [
            "I fear arrest in a false complaint and want anticipatory bail until end of trial.",
            "Police already arrested my relative in a bailable or under-7-year offence without notice.",
        ],
    ),
    (
        ("builder", "flat", "house", "property", "rent", "landlord", "tenant"),
        [
            "Builder delayed flat handover by 3 years — can I seek refund and compensation?",
            "Landlord asked me to vacate without proper lease notice or refused security deposit refund.",
        ],
    ),
    (
        ("cyber", "upi", "otp", "scam", "fraud", "bank"),
        [
            "Someone stole money from my bank account via OTP / UPI phishing fraud today.",
            "Someone hacked my social media / email account and is threatening my contacts.",
        ],
    ),
)

_ISSUE_GUIDANCE: dict[str, dict[str, Any]] = {
    "public_servant_bribe_demand": {
        "looks_like": (
            "Generally, demanding cash without giving an official e-challan or receipt raises two distinct issues: "
            "the underlying traffic rule violation (if any) and an unlawful demand for bribe/extortion by a public servant. "
            "One detail changes the applicable statute: whether this happened before or after 1 July 2024 (old IPC/CrPC vs. new BNS/BNSS 2023)."
        ),
        "steps": [
            "Do not pay cash without an official e-challan or numbered government receipt; note the officer's name/badge, time, and location.",
            "Save dashcam/phone video, UPI/bank proof if already paid, or call 112 immediately if threatened or detained unlawfully.",
            "Report an unlawful bribe demand to your State Anti-Corruption Bureau (ACB) / Vigilance helpline or Superintendent of Police, and contest traffic challans via the official Parivahan e-Challan portal or Lok Adalat.",
        ],
        "helpline": "Emergency / Police: 112 · Free Legal Aid (NALSA): 15100",
        "domain_note": "State Motor Vehicles Rules and state ACB procedures vary by state; also verify state notifications alongside central Bare Acts.",
        "lawyer": "Consult a criminal/traffic advocate or visit your District Legal Services Authority (NALSA 15100) before paying compounded fines or filing a formal ACB complaint.",
    },
    "driving_licence_traffic_challan": {
        "looks_like": (
            "Generally, driving without a physical licence or documents attracts a monetary penalty or compounding fee under the Motor Vehicles Act, "
            "provided an official e-challan or receipt is generated (digital copies on DigiLocker / mParivahan are valid across India)."
        ),
        "steps": [
            "Show valid digital documents via DigiLocker or mParivahan if available, and always insist on an official e-challan or machine receipt.",
            "Verify any issued challan on echallan.parivahan.gov.in before paying — never transfer fines to a personal UPI ID.",
            "You can contest an incorrect challan online or settle eligible challans at a scheduled Traffic Lok Adalat.",
        ],
        "helpline": "Emergency / Police: 112 · Free Legal Aid (NALSA): 15100",
        "domain_note": "Exact compounding fine amounts and Lok Adalat schedules depend on State Government Motor Vehicles Rules, which are outside this central Supreme Court archive.",
        "lawyer": "For routine challans you usually only need an advocate if your licence is suspended, your vehicle is seized, or a criminal rash-driving FIR is registered.",
    },
    "arbitrary_arrest_no_notice": {
        "looks_like": (
            "Generally, for offences punishable with imprisonment up to 7 years (including many matrimonial Section 498A IPC / Section 85 BNS complaints), "
            "police must issue a written appearance notice first and record written necessity reasons before making an arrest. "
            "Whether BNSS 2023 or CrPC 1973 governs depends on when the FIR/offence occurred (before vs. on/after 1 July 2024)."
        ),
        "steps": [
            "Ask politely for the FIR number, sections invoked, and whether a written Section 35(3) BNSS / Section 41A CrPC notice was served; inform a trusted family member immediately.",
            "If an arrest occurs without recorded reasons, alert the Magistrate at first remand (within 24 hours) — judges check compliance with Supreme Court Arnesh Kumar guidelines.",
            "Call 112 if safety is at risk, or contact your District Legal Services Authority (NALSA 15100) for an immediate remand/duty advocate.",
        ],
        "helpline": "Emergency / Police: 112 · Women Helpline: 181 · Free Legal Aid (NALSA): 15100",
        "domain_note": None,
        "lawyer": "Engage a criminal lawyer immediately (or request a free Remand Advocate at the Magistrate court via NALSA 15100) to challenge mechanical arrest or apply for bail.",
    },
    "anticipatory_bail": {
        "looks_like": (
            "Generally, anticipatory bail protects you from arrest before or during investigation when you have a genuine fear of being framed or arrested in a non-bailable case. "
            "Whether you file under Section 482 BNSS 2023 or Section 438 CrPC 1973 depends on when the FIR was registered."
        ),
        "steps": [
            "Collect proof showing your side (messages, travel/work records, CCTV, prior complaints) and confirm whether an FIR has already been registered.",
            "Do not ignore a police appearance notice — appear only after consulting counsel or seeking interim protection from the Sessions Court or High Court.",
            "Remember the Supreme Court clarified that anticipatory bail need not automatically expire on a fixed number of days unless the court specifies conditions.",
        ],
        "helpline": "Emergency / Police: 112 · Free Legal Aid (NALSA): 15100",
        "domain_note": "Certain special statutes (such as SC/ST Act bars or specific state amendments) restrict anticipatory bail depending on state High Court interpretation.",
        "lawyer": "Speak with a criminal advocate promptly to prepare a Sessions Court or High Court anticipatory bail petition — or call NALSA 15100 if you cannot afford fees.",
    },
    "cyber_identity_fraud": {
        "looks_like": (
            "Generally, unauthorized UPI/OTP transfers, identity theft, or online impersonation are cyber offences punishable under the Information Technology Act and BNS cheating/impersonation rules. "
            "Acting within the first few hours sharply improves the chance of freezing the stolen money."
        ),
        "steps": [
            "Call Cyber Crime Helpline 1930 immediately AND file a complaint on cybercrime.gov.in so banks can put a lien on the fraudster's account.",
            "Call your bank's fraud helpline in writing/email to dispute the unauthorized transaction (RBI zero/limited-liability rules depend heavily on how fast you report).",
            "Preserve screenshots, UTR/transaction IDs, caller numbers, and phishing links — never delete chats or SMS alerts.",
        ],
        "helpline": "URGENT Cyber Fraud Helpline: 1930 (cybercrime.gov.in) · Emergency: 112 · Free Legal Aid (NALSA): 15100",
        "domain_note": "Bank refund timelines depend on RBI circulars and Banking Ombudsman adjudication, which sit outside Supreme Court judgments.",
        "lawyer": "Report on 1930 first; consult an advocate if the police refuse an FIR or a bank rejects a timely unauthorized-debit claim.",
    },
    "consumer_deficiency_dispute": {
        "looks_like": (
            "Generally, a builder delaying possession far beyond the promised contract date or delivering defective services can constitute 'deficiency in service' under the Consumer Protection Act, 2019, "
            "allowing homebuyers to seek refund with interest or delay compensation unless force majeure applies."
        ),
        "steps": [
            "Collect your Builder-Buyer Agreement, payment receipts, allotment letter, and all written promises of handover dates.",
            "Send a written legal/demand notice to the developer by speed post and email giving a clear deadline (typically 15–30 days) to refund or compensate.",
            "Watch the 2-year limitation period under Section 69 CPA 2019 (counted from the cause of action); you can file on e-Daakhil or before RERA depending on your relief goal.",
        ],
        "helpline": "National Consumer Helpline: 1915 · Free Legal Aid (NALSA): 15100",
        "domain_note": "Note: Builder disputes often turn heavily on your State RERA Authority orders and NCDRC/State Consumer Commission decisions, which are NOT indexed inside this Supreme Court-only judgment archive.",
        "lawyer": "Consult a consumer/RERA lawyer before choosing between RERA and Consumer Commission (you generally cannot pursue the exact same compensation claim in both simultaneously).",
    },
    "landlord_tenant_eviction": {
        "looks_like": (
            "Generally, a landlord cannot forcibly throw out a lawful tenant without proper notice and due legal process; notice periods depend on whether a written lease exists and which State Rent Control Act applies."
        ),
        "steps": [
            "Check your signed lease agreement for the exact notice clause (often 15 days for month-to-month leases under Section 106 Transfer of Property Act, unless your State Rent Act says otherwise).",
            "Keep rent receipts, UPI/bank transfer records, and security deposit proof; communicate key notices in writing or speed post.",
            "If threatened with illegal lockouts, utility cuts, or force, call 112 and record evidence.",
        ],
        "helpline": "Emergency / Police: 112 · Free Legal Aid (NALSA): 15100",
        "domain_note": "Tenancy and eviction rules vary substantially by State Rent Control / Tenancy Acts, which may apply over the general Transfer of Property Act.",
        "lawyer": "Consult a local civil advocate (or NALSA 15100) if you receive a formal eviction notice or civil suit summons.",
    },
    "police_fir_refusal": {
        "looks_like": (
            "Generally, when information discloses a cognizable offence, police cannot refuse to register an FIR — and under Section 173 BNSS 2023 (Zero FIR), any station can record it even if the incident happened outside its jurisdiction."
        ),
        "steps": [
            "Submit your complaint in writing and obtain a dated receiving stamp or General Diary (GD) / e-complaint acknowledgement.",
            "If the Station House Officer refuses, send your signed complaint by registered post to the Superintendent of Police / DCP under Section 173(4) BNSS / Section 154(3) CrPC.",
            "If no action follows, you can apply before the jurisdictional Judicial Magistrate (Section 175(3) BNSS / Section 156(3) CrPC) for an order directing investigation.",
        ],
        "helpline": "Emergency / Police: 112 · Free Legal Aid (NALSA): 15100",
        "domain_note": None,
        "lawyer": "Consult a criminal advocate (or NALSA 15100) to draft the SP representation and Magistrate application cleanly with supporting dates and proof.",
    },
}


def assess_query_clarity(query: str, matched_issues: list[LegalIssueSpec]) -> dict[str, Any] | None:
    """Block 1–2 word vague fragments before wasting Gemini tokens or pulling noisy cases."""
    clean = re.sub(r"\s+", " ", (query or "").strip())
    if not clean:
        return {
            "analysis": "Please describe what happened in 1 or 2 plain sentences so NyayaSetu can help without guessing.",
            "prompts": [
                "Police arrested a family member without notice in a dispute.",
                "Someone took money from my bank account via UPI phishing today.",
                "Builder delayed flat possession for 3 years — can I get a refund?",
            ],
        }

    words = re.findall(r"[^\s.,;!?/]+", clean)
    has_explicit_cite = bool(_EXPLICIT_CITATION_RE.search(clean))
    has_action_issue = bool(matched_issues) and len(words) >= 3

    is_too_short = (
        len(words) <= 2 and not has_explicit_cite
    ) or (
        len(clean) < 16 and not has_explicit_cite and not has_action_issue
    ) or (
        len(words) == 3 and not has_explicit_cite and not has_action_issue
    )

    if not is_too_short:
        return None

    low = clean.lower()
    prompts = [
        "Explain what happened, roughly when it happened, and whether police/court action has started.",
        "Police arrested someone without written notice in a family dispute.",
        "Builder delayed flat handover for 3 years — refund and compensation options.",
    ]
    for triggers, cand in _TOPIC_SUGGESTIONS:
        if any(t in low for t in triggers):
            prompts = cand
            break

    return {
        "analysis": (
            f'"{clean}" is too short to understand your legal situation clearly. '
            "No cloud tokens were spent and no random court cases were pulled yet. "
            "Please share 1–2 sentences on what happened (who, what notice/action, and approximate date) or pick one of the options below:"
        ),
        "prompts": prompts,
    }


def build_careful_legal_guide(
    query: str,
    matched_issues: list[LegalIssueSpec],
    statutes: list[StatuteMatch],
    dossiers: list[CourtCaseDossier],
    newest_judgment_date: str | None = None,
) -> dict[str, Any]:
    """Build Claude's 4-part Careful Legal Guide response grounded strictly in retrieved sources."""
    primary_id = matched_issues[0].issue_id if matched_issues else None
    tpl = _ISSUE_GUIDANCE.get(primary_id or "", {})

    if tpl:
        what_looks = tpl["looks_like"]
        steps = list(tpl["steps"])
        helpline = tpl["helpline"]
        domain_note = tpl.get("domain_note")
        when_lawyer = tpl["lawyer"]
    else:
        issue_label = matched_issues[0].label if matched_issues else "your legal question"
        what_looks = (
            f"Generally, matters relating to {issue_label} depend on the exact facts, written agreements or notices, and dates involved. "
            "One detail often matters early: whether the incident happened before or after 1 July 2024 (when BNS/BNSS/BSA 2023 replaced IPC/CrPC/IEA)."
        )
        steps = [
            "Write down exact dates, names, and keep copies of all notices, receipts, FIRs, chats, or contracts in one folder.",
            "Do not sign blank papers or make informal cash settlements without an official receipt or legal advice.",
            "Check the relevant statute summary below and verify whether a state tribunal or local rule also applies.",
        ]
        helpline = "Emergency / Police: 112 · Cyber Fraud: 1930 · Free Legal Aid (NALSA): 15100"
        domain_note = "State-specific rules, tribunals (such as RERA, NCDRC, or Labour Courts), and High Court rulings may apply in addition to central Supreme Court judgments."
        when_lawyer = "Speak with a qualified advocate if you have received a court summons, police notice, arrest threat, or approaching filing deadline — or call NALSA 15100 for free legal aid."

    # Build grounded "What the law says" strictly from retrieved statutes & cases
    law_parts: list[str] = []
    if statutes:
        sec_names = "; ".join(f"{s.section} ({s.title})" for s in statutes[:2])
        law_parts.append(f"Retrieved Indian statutes most relevant here include: {sec_names}.")
    if dossiers:
        top = dossiers[0]
        yr = f" ({top.judgment_year})" if top.judgment_year else ""
        ratio_snip = (top.holdings or "").strip()
        if len(ratio_snip) > 210:
            ratio_snip = ratio_snip[:207].rsplit(" ", 1)[0] + "..."
        law_parts.append(
            f"In our indexed Supreme Court archive, {top.case_title}{yr} addresses a related point: {ratio_snip}"
        )
    else:
        law_parts.append(
            "No close Supreme Court judgment matched your exact wording in this archive — avoid relying on unrelated rulings and add specific facts or section numbers to narrow the search."
        )
    what_law = " ".join(law_parts)

    # Combine explicit coverage + domain disclaimer cleanly
    disc_parts: list[str] = []
    if domain_note:
        disc_parts.append(domain_note)
    if newest_judgment_date:
        recency_hit = bool(_RECENCY_RE.search(query))
        if recency_hit:
            disc_parts.append(
                f"Supreme Court judgments: newest in our database is {newest_judgment_date} (eSCR reporting lag). Recent rulings may have changed the position — check sci.gov.in."
            )
        else:
            disc_parts.append(
                f"Newest SC judgment in database: {newest_judgment_date}. Always verify recent updates on sci.gov.in before relying on a result."
            )
    coverage_disclaimer = " ".join(disc_parts) if disc_parts else None

    # Clean Read-Aloud script: short plain sentences, NO raw citation numbers like 2026 INSC 1315
    speech_sentences = [
        what_looks,
        "Here is what you can do now.",
        *steps[:3],
        when_lawyer,
    ]
    if newest_judgment_date and _RECENCY_RE.search(query):
        speech_sentences.append(
            f"Please note our Supreme Court archive currently runs up to {newest_judgment_date}. Check the Supreme Court website for newer orders."
        )
    read_aloud_plain = " ".join(s.strip() for s in speech_sentences if s and s.strip())

    return {
        "guide_what_it_looks_like": what_looks,
        "guide_what_to_do_now": steps,
        "guide_what_law_says": what_law,
        "guide_when_to_get_lawyer": when_lawyer,
        "urgent_helpline": helpline,
        "read_aloud_plain_text": read_aloud_plain,
        "coverage_disclaimer": coverage_disclaimer,
    }
