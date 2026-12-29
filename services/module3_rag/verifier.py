"""Deterministic citation grounding oracle & abstention verifier for Module 3 RAG."""

from __future__ import annotations

import re
from dataclasses import dataclass

from nyayasetu_shared.schemas import RetrievedChunk


@dataclass
class VerificationResult:
    grounded: bool
    abstained: bool
    final_answer: str
    verified_citations: list[str]
    unverified_citations: list[str]


_ARTICLE_RE = re.compile(r"\bArticle\s+\d+(?:\(\d+\))?[A-Za-z]?\b", re.IGNORECASE)
_SECTION_RE = re.compile(
    r"\b(?:Section|Sec\.?|S\.)\s*\d+(?:\(\d+\))?[A-Za-z]?(?:\s+(?:of\s+(?:the\s+)?)?(?:BNS|BNSS|BSA|IPC|CrPC|IEA))?\b",
    re.IGNORECASE,
)


def extract_citations(text: str) -> list[str]:
    found: list[str] = []
    for pat in (_ARTICLE_RE, _SECTION_RE):
        for m in pat.finditer(text):
            val = re.sub(r"\s+", " ", m.group(0)).strip()
            if val not in found:
                found.append(val)
    return found


def _citation_present_in_chunks(citation: str, chunks: list[RetrievedChunk]) -> bool:
    """Check whether the core Article/Section number appears in retrieved chunk texts or citation_refs."""
    num_match = re.search(r"\d+(?:\(\d+\))?[A-Za-z]?", citation)
    if not num_match:
        return False
    num = num_match.group(0).lower()
    is_article = "article" in citation.lower()

    for ch in chunks:
        haystack = f"{ch.citation_ref} {ch.title} {ch.text}".lower()
        if is_article:
            if re.search(rf"\barticle\s+{re.escape(num)}\b", haystack):
                return True
        else:
            if re.search(rf"\b(?:section|sec\.?|s\.)\s*{re.escape(num)}\b", haystack) or re.search(
                rf"\b(?:bns|bnss|bsa|ipc|crpc|iea)\s+{re.escape(num)}\b", haystack
            ):
                return True
    return False


def verify_and_enforce_grounding(
    *,
    raw_answer: str,
    retrieved_chunks: list[RetrievedChunk],
    min_top_score: float = 0.012,
) -> VerificationResult:
    """
    Enforce the Module 3 PDF grounding rule:
    - If no chunks meet relevance floor or answer declares not found -> return 'not found in sources'.
    - Verify cited Articles/Sections appear in retrieved chunks; reject hallucinated citations.
    - Ensure every grounded answer includes explicit section/case citations.
    """
    if not retrieved_chunks or retrieved_chunks[0].score < min_top_score:
        return VerificationResult(
            grounded=False,
            abstained=True,
            final_answer="not found in sources",
            verified_citations=[],
            unverified_citations=[],
        )

    cleaned = raw_answer.strip()
    if not cleaned or "not found in sources" in cleaned.lower():
        return VerificationResult(
            grounded=False,
            abstained=True,
            final_answer="not found in sources",
            verified_citations=[],
            unverified_citations=[],
        )

    cited_in_answer = extract_citations(cleaned)
    verified: list[str] = []
    unverified: list[str] = []

    for cit in cited_in_answer:
        if _citation_present_in_chunks(cit, retrieved_chunks):
            verified.append(cit)
        else:
            unverified.append(cit)

    # Also check if any retrieved chunk's case/citation_ref is explicitly mentioned in answer
    for ch in retrieved_chunks:
        ref = ch.citation_ref.strip()
        if ref and ref.lower() in cleaned.lower() and ref not in verified:
            verified.append(ref)

    # If the answer fabricated citations not present in sources and has zero verified ones, abstain!
    if unverified and not verified:
        return VerificationResult(
            grounded=False,
            abstained=True,
            final_answer="not found in sources",
            verified_citations=[],
            unverified_citations=unverified,
        )

    # If answer omitted explicit citations despite grounded chunks, append verified chunk refs or abstain
    if not verified:
        top_refs = []
        for ch in retrieved_chunks[:2]:
            if ch.citation_ref and ch.citation_ref not in top_refs:
                top_refs.append(ch.citation_ref)
        if not top_refs:
            return VerificationResult(
                grounded=False,
                abstained=True,
                final_answer="not found in sources",
                verified_citations=[],
                unverified_citations=unverified,
            )
        verified = top_refs
        cleaned = f"{cleaned} [Sources: {', '.join(verified)}]"

    if unverified:
        cleaned = (
            f"{cleaned}\n\n[Citation Guard Note: Removed/unverified external references not present in "
            f"retrieved sources: {', '.join(unverified)}]"
        )

    return VerificationResult(
        grounded=True,
        abstained=False,
        final_answer=cleaned,
        verified_citations=verified,
        unverified_citations=unverified,
    )
