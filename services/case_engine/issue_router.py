"""Deterministic + Semantic Legal Issue Classifier & Query Structurer (Zero-VRAM CPU default + optional Qwen Ollama hook).

Maps noisy conversational stories (e.g., "police caught me without license and asked 2000 cash without challan")
to structured Indian legal issues, statutory provisions, expanded legal search queries, and off-topic exclusion
penalties before searching the 16,472 SC judgment index and 53 Bare Acts.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from typing import Optional

import httpx
import numpy as np


@dataclass(frozen=True)
class LegalIssueSpec:
    issue_id: str
    label: str
    prototype: str
    triggers: tuple[str, ...]
    statute_keywords: tuple[str, ...]
    expanded_queries: tuple[str, ...]
    exclude_terms: tuple[str, ...]
    flag_note: str = ""


ISSUE_CATALOG: tuple[LegalIssueSpec, ...] = (
    LegalIssueSpec(
        issue_id="public_servant_bribe_demand",
        label="Unlawful Spot Cash / Bribe Demand by Public Servant",
        prototype="police officer or public servant demanding bribe illegal gratification or unrecorded cash on spot instead of official challan receipt",
        triggers=(
            "bribe", "gratification", "corruption", "extortion", "on spot", "without receipt",
            "no receipt", "no challan", "not registered", "portal", "under the table",
            "asked money", "forced to pay", "pocketed", "లంచం", "रिश्वत",
        ),
        statute_keywords=("prevention of corruption", "section 200", "motor vehicles", "308 bns", "198 bns", "173 bnss"),
        expanded_queries=(
            "illegal gratification demanded by police officer public servant Prevention of Corruption Act",
            "spot compounding traffic offence official e-challan receipt Motor Vehicles Act Section 200",
        ),
        exclude_terms=("prostitution", "brothel", "immoral traffic", "call girl"),
        flag_note="PC Act Section 8 protection: if coerced into paying an undue advantage, report to the Anti-Corruption Bureau / Magistrate within 7 days.",
    ),
    LegalIssueSpec(
        issue_id="driving_licence_traffic_challan",
        label="Driving Licence & Motor Vehicles Enforcement / Challan",
        prototype="caught driving without valid driving licence insurance documents traffic police stop motor vehicles act fine challan",
        triggers=(
            "driving licen", "driver licen", "motor vehicle", "challan", "traffic", "helmet",
            "uninsured", "rc book", "drunk driving", "breathalyzer", "డ్రైవింగ్ లైసెన్స్", "చలాన్", "लाइसेंस", "चालान",
        ),
        statute_keywords=("motor vehicles act", "section 3", "section 181", "section 130", "section 200", "section 196"),
        expanded_queries=(
            "driving motor vehicle without valid driving licence Section 3 Section 181 Motor Vehicles Act",
            "duty to produce driving licence traffic compounding challan receipt Section 130 Section 200",
        ),
        exclude_terms=("prostitution", "brothel", "immoral traffic", "tobacco"),
    ),
    LegalIssueSpec(
        issue_id="arbitrary_arrest_no_notice",
        label="Arrest Without Mandatory Notice (Section 35(3) BNSS / 41A CrPC)",
        prototype="police arrested person without notice in criminal complaint matrimonial 498A offence under seven years custody",
        triggers=(
            "without notice", "no notice", "arrested", "arrest", "41a", "35(3)", "arnesh kumar",
            "handcuff", "remand", "custody", "అరెస్టు", "నోటీసు", "गिरफ्तार", "नोटिस",
        ),
        statute_keywords=("35(3) bnss", "41a crpc", "173 bnss", "article 21", "498a", "85 bns"),
        expanded_queries=(
            "Arnesh Kumar v State of Bihar mandatory notice Section 41A CrPC Section 35(3) BNSS arrest guidelines",
            "police arrest without notice matrimonial cruelty Section 498A IPC Section 85 BNS",
        ),
        exclude_terms=("prostitution", "brothel", "customs"),
    ),
    LegalIssueSpec(
        issue_id="anticipatory_bail",
        label="Anticipatory Bail & Pre-Arrest Protection (Section 482 BNSS / 438 CrPC)",
        prototype="apprehending arrest seeking anticipatory bail conditions duration sushila aggarwal satender kumar antil",
        triggers=("anticipatory bail", "pre-arrest", "438", "482 bnss", "528 bnss", "regular bail", "bail", "ముందస్తు బెయిల్", "బెయిల్", "अग्रिम जमानत", "जमानत"),
        statute_keywords=("482 bnss", "438 crpc", "article 21"),
        expanded_queries=(
            "Sushila Aggarwal anticipatory bail duration Section 438 CrPC Section 482 BNSS",
            "Satender Kumar Antil bail guidelines cognizable offence",
        ),
        exclude_terms=(),
    ),
    LegalIssueSpec(
        issue_id="cheque_dishonour_138",
        label="Cheque Dishonour & Quashing (Section 138 NI Act)",
        prototype="dishonour of cheque bounced payment insufficiency of funds notice criminal complaint quashing 138 negotiable instruments",
        triggers=("cheque", "check bounce", "dishonour", "dishonor", "138 ni", "negotiable instruments", "mini trial", "చెక్కు", "चेक"),
        statute_keywords=("138", "negotiable instruments", "528 bnss"),
        expanded_queries=(
            "Section 138 Negotiable Instruments Act dishonour of cheque insufficiency of funds quashing",
        ),
        exclude_terms=(),
    ),
    LegalIssueSpec(
        issue_id="landlord_tenant_eviction",
        label="Landlord–Tenant Lease & Eviction Dispute",
        prototype="landlord tenant rent arrears lease agreement notice to quit eviction transfer of property act",
        triggers=("landlord", "tenant", "lease", "rent", "evict", "eviction", "tenancy", "notice to quit", "అద్దె", "किराएदार", "मकान मालिक"),
        statute_keywords=("transfer of property", "106", "111"),
        expanded_queries=(
            "landlord tenant lease agreement eviction notice to quit Transfer of Property Act Section 106 Section 111",
        ),
        exclude_terms=(),
    ),
    LegalIssueSpec(
        issue_id="internet_shutdown_free_speech",
        label="Internet Suspension & Free Speech (Article 19(1)(a))",
        prototype="government ordered prolonged internet shutdown telecom suspension freedom of speech expression proportionality article 19",
        triggers=("internet shutdown", "telecom suspension", "freedom of speech", "article 19", "144 crpc", "163 bnss", "66a", "censorship"),
        statute_keywords=("article 19", "163 bnss", "66a"),
        expanded_queries=(
            "Anuradha Bhasin internet shutdown proportionality Article 19(1)(a) Section 144 CrPC",
            "Shreya Singhal freedom of speech Section 66A IT Act",
        ),
        exclude_terms=(),
    ),
    LegalIssueSpec(
        issue_id="privacy_fundamental_right",
        label="Fundamental Right to Privacy (Article 21)",
        prototype="right to privacy fundamental right aadhaar surveillance bodily autonomy proportionality puttaswamy article 21",
        triggers=("privacy", "puttaswamy", "surveillance", "aadhaar", "personal liberty", "article 21", "గోప్యత", "निजता"),
        statute_keywords=("article 21", "article 14", "article 19"),
        expanded_queries=(
            "Justice K.S. Puttaswamy right to privacy fundamental right Article 21 proportionality test",
        ),
        exclude_terms=(),
    ),
    LegalIssueSpec(
        issue_id="cyber_identity_fraud",
        label="Cyber Fraud & Identity Impersonation (IT Act)",
        prototype="online scam otp fraud upi phishing identity theft impersonation computer resource 66c 66d information technology act",
        triggers=("cyber", "otp", "upi", "phishing", "impersonation", "identity theft", "online fraud", "66c", "66d"),
        statute_keywords=("66c", "66d", "information technology act", "63 bsa"),
        expanded_queries=(
            "Section 66C Section 66D Information Technology Act identity theft cheating by personation electronic evidence",
        ),
        exclude_terms=(),
    ),
    LegalIssueSpec(
        issue_id="matrimonial_dowry_cruelty",
        label="Matrimonial Cruelty & Dowry Harassment (498A IPC / 85 BNS)",
        prototype="wife husband dowry harassment cruelty matrimonial dispute 498a ipc 85 bns domestic violence",
        triggers=("498a", "85 bns", "dowry", "cruelty", "matrimonial", "domestic violence", "వరకట్నం", "दहेज"),
        statute_keywords=("85 bns", "498a", "35(3) bnss"),
        expanded_queries=(
            "Section 498A IPC Section 85 BNS matrimonial cruelty dowry harassment Arnesh Kumar",
        ),
        exclude_terms=(),
    ),
    LegalIssueSpec(
        issue_id="property_municipal_tax",
        label="Property / Municipal Tax & Assessment",
        prototype="municipal property tax deduction assessment claim income tax act annual value local authority",
        triggers=("property tax", "municipal tax", "municipal property", "income tax", "assessment", "tax deduction"),
        statute_keywords=("income tax", "article 265"),
        expanded_queries=(
            "municipal property tax deduction claim annual value Income Tax Act assessment",
        ),
        exclude_terms=(),
    ),
    LegalIssueSpec(
        issue_id="rash_negligent_driving_accident",
        label="Motor Accident & Rash/Negligent Driving (106 BNS / MACT)",
        prototype="road accident fatal collision hit and run rash and negligent driving compensation tribunal claim 106 bns 304a ipc",
        triggers=("accident", "knocked down", "hit and run", "compensation", "tribunal", "304a", "106 bns", "fatal"),
        statute_keywords=("106 bns", "304a", "motor vehicles"),
        expanded_queries=(
            "rash and negligent driving motor accident compensation Section 304A IPC Section 106 BNS",
        ),
        exclude_terms=(),
    ),
    LegalIssueSpec(
        issue_id="consumer_deficiency_dispute",
        label="Consumer Deficiency in Service & Unfair Trade Practice (CPA 2019)",
        prototype="defective product refund builder delay flat handover medical negligence insurance claim rejected consumer forum commission",
        triggers=("consumer", "defective", "deficiency in service", "unfair trade", "builder delay", "rera", "warranty", "refund refused", "medical negligence", "insurance claim"),
        statute_keywords=("consumer protection", "deficiency", "product liability"),
        expanded_queries=(
            "Consumer Protection Act 2019 deficiency in service unfair trade practice compensation",
            "builder flat delay possession refund consumer commission Supreme Court",
        ),
        exclude_terms=(),
    ),
    LegalIssueSpec(
        issue_id="contract_breach_damages",
        label="Breach of Contract & Damages / Specific Performance (Contract Act 1872)",
        prototype="breach of contract agreement cancelled earnest money forfeiture liquidated damages specific performance indemnity",
        triggers=("breach of contract", "contract", "agreement", "earnest money", "liquidated damages", "specific performance", "indemnity", "penalty clause"),
        statute_keywords=("indian contract act", "section 73", "section 74"),
        expanded_queries=(
            "Indian Contract Act Section 73 Section 74 breach of contract compensation liquidated damages",
        ),
        exclude_terms=(),
    ),
    LegalIssueSpec(
        issue_id="arbitration_dispute",
        label="Arbitration Clause, Appointment & Award Challenge (Arbitration Act 1996)",
        prototype="arbitration clause dispute appoint arbitrator section 11 challenge arbitral award section 34 stay execution",
        triggers=("arbitration", "arbitrator", "arbitral award", "section 11", "section 34", "section 9 arbitration"),
        statute_keywords=("arbitration", "section 11", "section 34"),
        expanded_queries=(
            "Arbitration and Conciliation Act 1996 Section 11 appointment arbitrator Section 34 setting aside award",
        ),
        exclude_terms=(),
    ),
    LegalIssueSpec(
        issue_id="matrimonial_divorce_maintenance",
        label="Divorce, Alimony & Maintenance (Hindu Marriage Act / 144 BNSS)",
        prototype="divorce petition cruelty desertion wife maintenance alimony custody restitution conjugal rights hindu marriage act",
        triggers=("divorce", "alimony", "maintenance", "desertion", "judicial separation", "child custody", "125 crpc", "144 bnss"),
        statute_keywords=("hindu marriage act", "144 bnss", "125 crpc", "section 13", "section 24"),
        expanded_queries=(
            "Hindu Marriage Act 1955 Section 13 divorce cruelty Section 24 maintenance alimony",
            "maintenance wife Section 125 CrPC Section 144 BNSS Supreme Court",
        ),
        exclude_terms=(),
    ),
    LegalIssueSpec(
        issue_id="police_fir_refusal",
        label="Refusal to Register FIR in Cognizable Offence (173 BNSS / Lalita Kumari)",
        prototype="police station refused to register FIR cognizable offence zero fir magistrate direction lalita kumari 154 crpc 173 bnss",
        triggers=("refused to register fir", "not registering fir", "zero fir", "154 crpc", "173 bnss", "156(3)", "175(3)", "lalita kumari"),
        statute_keywords=("173 bnss", "154 crpc", "175 bnss"),
        expanded_queries=(
            "Lalita Kumari mandatory registration of FIR cognizable offence Section 154 CrPC Section 173 BNSS",
        ),
        exclude_terms=(),
    ),
)

_ISSUE_BY_ID: dict[str, LegalIssueSpec] = {spec.issue_id: spec for spec in ISSUE_CATALOG}


def _try_ollama_issue_json(query: str) -> Optional[str]:
    """Optional Qwen JSON classifier via local Ollama when ENABLE_OLLAMA_STRUCTURER=true."""
    if os.getenv("ENABLE_OLLAMA_STRUCTURER", "false").lower() != "true":
        return None
    ollama_url = os.getenv("OLLAMA_URL", "http://host.docker.internal:11434").rstrip("/")
    model = os.getenv("OLLAMA_MODEL", "qwen2.5:7b")
    valid_ids = ", ".join(s.issue_id for s in ISSUE_CATALOG) + ", other"
    prompt = (
        f"Classify this Indian legal story into ONE issue_id from [{valid_ids}]. "
        'Return strict JSON: {"issue_id": "..."}.'
    )
    try:
        with httpx.Client(timeout=4.0) as client:
            resp = client.post(
                f"{ollama_url}/api/chat",
                json={
                    "model": model,
                    "stream": False,
                    "format": "json",
                    "options": {"temperature": 0, "num_predict": 48},
                    "messages": [
                        {"role": "system", "content": prompt},
                        {"role": "user", "content": query[:800]},
                    ],
                },
            )
            if resp.status_code == 200:
                content = resp.json().get("message", {}).get("content", "")
                parsed = json.loads(content)
                iid = str(parsed.get("issue_id") or "").strip()
                if iid in _ISSUE_BY_ID:
                    return iid
    except Exception:
        return None
    return None


def route_legal_issues(
    query: str,
    q_vec: Optional[np.ndarray] = None,
    proto_matrix: Optional[np.ndarray] = None,
) -> list[LegalIssueSpec]:
    """Match conversational query to top 1–2 structured Indian legal issues (fast CPU + optional Qwen)."""
    q_low = (query or "").lower()
    scored: list[tuple[float, LegalIssueSpec]] = []

    ollama_iid = _try_ollama_issue_json(query)

    for idx, spec in enumerate(ISSUE_CATALOG):
        score = 0.0
        if ollama_iid == spec.issue_id:
            score += 4.0

        # Lexical trigger matching
        hits = 0
        for trig in spec.triggers:
            if trig in q_low:
                hits += 1
                score += 1.6 if " " in trig else 1.15

        # Semantic cosine boost from precomputed prototype matrix when available
        if q_vec is not None and proto_matrix is not None and idx < len(proto_matrix):
            sim = float(proto_matrix[idx] @ q_vec)
            if sim > 0.56:
                score += (sim - 0.50) * 4.5

        if hits > 0 or score >= 0.85:
            scored.append((score, spec))

    scored.sort(key=lambda x: x[0], reverse=True)
    if not scored:
        return []
    top_score = scored[0][0]
    out = [scored[0][1]]
    if len(scored) > 1 and scored[1][0] >= max(1.15, top_score * 0.65):
        out.append(scored[1][1])
    return out
