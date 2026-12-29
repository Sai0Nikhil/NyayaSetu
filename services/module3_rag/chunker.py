"""StrucChunk & Speaker-Role-Aware Indian Legal Document Chunkers."""

from __future__ import annotations

import csv
import io
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pymupdf
from bs4 import BeautifulSoup


@dataclass
class LegalChunk:
    chunk_id: str
    source_id: str
    source_type: str  # bare_act | judgment | commentary | qa_record | lecture_transcript
    file_format: str  # json | pdf | html | csv | txt
    title: str
    citation_ref: str
    code_era: str  # bns_2023 | ipc_1860 | constitutional | cross_era
    speaker_role: str  # statute_provision | court_holding | counsel_submission | quoted_precedent | facts | commentary | lecture_transcript
    text: str


_TAG_TO_ROLE = {
    "FACTS": "facts",
    "COUNSEL_SUBMISSION_PETITIONER": "counsel_submission",
    "COUNSEL_SUBMISSION_RESPONDENT": "counsel_submission",
    "COUNSEL_SUBMISSION": "counsel_submission",
    "QUOTED_PRECEDENT": "quoted_precedent",
    "COURT_HOLDING": "court_holding",
    "FINAL_ORDER": "court_holding",
    "STATUTE": "statute_provision",
}


def infer_speaker_role(paragraph: str) -> str:
    """Lightweight discourse tagger separating counsel submissions from court holdings."""
    low = paragraph.lower()
    if any(
        cue in low
        for cue in (
            "learned counsel submitted",
            "counsel for the appellant",
            "counsel for the petitioner",
            "counsel for the respondent",
            "it was contended by",
            "it is argued that",
            "submissions of",
        )
    ):
        return "counsel_submission"
    if any(
        cue in low
        for cue in (
            "we hold that",
            "this court holds",
            "we are of the considered view",
            "ratio decidendi",
            "appeal is dismissed",
            "appeal is allowed",
            "accordingly, the petition",
            "it is well settled by this court",
        )
    ):
        return "court_holding"
    if any(cue in low for cue in ("relied upon", "referred to the decision in", "in the case of")):
        return "quoted_precedent"
    return "facts"


def chunk_bare_act_json(raw_json: str, *, source_id: str, file_format: str = "json") -> list[LegalChunk]:
    """Parse structured Bare Act JSON preserving Article/Section/Sub-section/Proviso boundaries."""
    data = json.loads(raw_json)
    act_name = data.get("act_name", "Indian Statute")
    default_era = data.get("code_era", "bns_2023")
    chunks: list[LegalChunk] = []

    for idx, sec in enumerate(data.get("sections", [])):
        sec_num = str(sec["number"]).strip()
        heading = str(sec.get("heading", "")).strip()
        body = str(sec.get("text", "")).strip()
        era = sec.get("code_era", default_era)
        equiv = sec.get("legacy_equivalent") or sec.get("bns_equivalent")
        citation_ref = sec.get("citation_ref") or f"{data.get('short_code', act_name)} Section {sec_num}"

        header = f"[{act_name} — {citation_ref}: {heading}]"
        if equiv:
            header += f" (Crosswalk: {equiv})"

        full_text = f"{header}\n{body}".strip()
        # Keep short/normal sections intact; if unusually long, split on sub-section/Proviso/Explanation boundaries
        if len(full_text) <= 1400:
            chunks.append(
                LegalChunk(
                    chunk_id=f"{source_id}::sec_{sec_num}_{idx}",
                    source_id=source_id,
                    source_type="bare_act",
                    file_format=file_format,
                    title=f"{act_name} - {citation_ref}",
                    citation_ref=citation_ref,
                    code_era=era,
                    speaker_role="statute_provision",
                    text=full_text,
                )
            )
        else:
            parts = re.split(r"(?=\n?\(\d+\)|\n?Provided that|\n?Explanation)", body)
            buf = header
            part_idx = 0
            for part in parts:
                part = part.strip()
                if not part:
                    continue
                if len(buf) + len(part) + 1 > 1200 and buf != header:
                    chunks.append(
                        LegalChunk(
                            chunk_id=f"{source_id}::sec_{sec_num}_{idx}_{part_idx}",
                            source_id=source_id,
                            source_type="bare_act",
                            file_format=file_format,
                            title=f"{act_name} - {citation_ref}",
                            citation_ref=citation_ref,
                            code_era=era,
                            speaker_role="statute_provision",
                            text=buf.strip(),
                        )
                    )
                    part_idx += 1
                    buf = f"{header}\n{part}"
                else:
                    buf = f"{buf}\n{part}"
            if buf.strip() != header:
                chunks.append(
                    LegalChunk(
                        chunk_id=f"{source_id}::sec_{sec_num}_{idx}_{part_idx}",
                        source_id=source_id,
                        source_type="bare_act",
                        file_format=file_format,
                        title=f"{act_name} - {citation_ref}",
                        citation_ref=citation_ref,
                        code_era=era,
                        speaker_role="statute_provision",
                        text=buf.strip(),
                    )
                )
    return chunks


def chunk_judgment_text(
    raw_text: str,
    *,
    source_id: str,
    title: str,
    citation_ref: str,
    code_era: str = "cross_era",
    file_format: str = "txt",
) -> list[LegalChunk]:
    """Parse Indian judgment text preserving speaker & rhetorical roles."""
    chunks: list[LegalChunk] = []
    # Check for explicit structured role blocks: [ROLE_NAME] ...
    block_pattern = re.compile(
        r"\[(FACTS|COUNSEL_SUBMISSION_PETITIONER|COUNSEL_SUBMISSION_RESPONDENT|COUNSEL_SUBMISSION|QUOTED_PRECEDENT|COURT_HOLDING|FINAL_ORDER)\]\s*(.*?)(?=\n\[(?:FACTS|COUNSEL_SUBMISSION|QUOTED_PRECEDENT|COURT_HOLDING|FINAL_ORDER)|\Z)",
        re.DOTALL,
    )
    matches = list(block_pattern.finditer(raw_text))

    if matches:
        for idx, m in enumerate(matches):
            tag = m.group(1)
            role = _TAG_TO_ROLE.get(tag, "facts")
            body = m.group(2).strip()
            if not body:
                continue
            chunks.append(
                LegalChunk(
                    chunk_id=f"{source_id}::j_{idx}",
                    source_id=source_id,
                    source_type="judgment",
                    file_format=file_format,
                    title=title,
                    citation_ref=citation_ref,
                    code_era=code_era,
                    speaker_role=role,
                    text=f"[{title} | {citation_ref} | Role: {role}]\n{body}",
                )
            )
        return chunks

    # Fallback: paragraph-level discourse attribution
    paras = [p.strip() for p in re.split(r"\n\s*\n", raw_text) if len(p.strip()) > 30]
    for idx, para in enumerate(paras):
        role = infer_speaker_role(para)
        chunks.append(
            LegalChunk(
                chunk_id=f"{source_id}::p_{idx}",
                source_id=source_id,
                source_type="judgment",
                file_format=file_format,
                title=title,
                citation_ref=citation_ref,
                code_era=code_era,
                speaker_role=role,
                text=f"[{title} | {citation_ref} | Role: {role}]\n{para}",
            )
        )
    return chunks


def chunk_html_commentary(
    raw_html: str, *, source_id: str, title: str, citation_ref: str, code_era: str = "cross_era"
) -> list[LegalChunk]:
    """Parse Indian legal commentary HTML pages by heading sections."""
    soup = BeautifulSoup(raw_html, "html.parser")
    for tag in soup(["script", "style", "nav", "footer"]):
        tag.decompose()

    chunks: list[LegalChunk] = []
    headings = soup.find_all(["h1", "h2", "h3"])
    if headings:
        for idx, h in enumerate(headings):
            sec_title = h.get_text(" ", strip=True)
            texts: list[str] = []
            for sib in h.find_next_siblings():
                if sib.name in ("h1", "h2", "h3"):
                    break
                txt = sib.get_text(" ", strip=True)
                if txt:
                    texts.append(txt)
            body = " ".join(texts).strip()
            if len(body) < 25:
                continue
            chunks.append(
                LegalChunk(
                    chunk_id=f"{source_id}::html_{idx}",
                    source_id=source_id,
                    source_type="commentary",
                    file_format="html",
                    title=f"{title} — {sec_title}",
                    citation_ref=citation_ref,
                    code_era=code_era,
                    speaker_role="commentary",
                    text=f"[Commentary: {title} | {sec_title}]\n{body}",
                )
            )
    if not chunks:
        full_text = soup.get_text(" ", strip=True)
        if full_text:
            chunks.append(
                LegalChunk(
                    chunk_id=f"{source_id}::html_0",
                    source_id=source_id,
                    source_type="commentary",
                    file_format="html",
                    title=title,
                    citation_ref=citation_ref,
                    code_era=code_era,
                    speaker_role="commentary",
                    text=full_text[:1500],
                )
            )
    return chunks


def chunk_csv_qa(raw_csv: str, *, source_id: str, title: str) -> list[LegalChunk]:
    """Parse CSV spreadsheet of Indian Bar/BNS Q&A records."""
    reader = csv.DictReader(io.StringIO(raw_csv))
    chunks: list[LegalChunk] = []
    for idx, row in enumerate(reader):
        q = (row.get("question") or "").strip()
        a = (row.get("answer") or "").strip()
        cit = (row.get("citation_ref") or "Indian Law").strip()
        era = (row.get("code_era") or "cross_era").strip()
        if not q or not a:
            continue
        chunks.append(
            LegalChunk(
                chunk_id=f"{source_id}::qa_{idx}",
                source_id=source_id,
                source_type="qa_record",
                file_format="csv",
                title=title,
                citation_ref=cit,
                code_era=era,
                speaker_role="statute_provision",
                text=f"[Q&A Record | {cit}]\nQuestion: {q}\nAnswer: {a}",
            )
        )
    return chunks


def chunk_lecture_transcript(
    raw_text: str, *, source_id: str, title: str, citation_ref: str, code_era: str = "cross_era"
) -> list[LegalChunk]:
    """Parse timestamped Indian procedure lecture transcripts."""
    lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]
    chunks: list[LegalChunk] = []
    buf: list[str] = []
    for ln in lines:
        buf.append(ln)
        if sum(len(x) for x in buf) >= 650:
            idx = len(chunks)
            chunks.append(
                LegalChunk(
                    chunk_id=f"{source_id}::lec_{idx}",
                    source_id=source_id,
                    source_type="lecture_transcript",
                    file_format="txt",
                    title=title,
                    citation_ref=citation_ref,
                    code_era=code_era,
                    speaker_role="lecture_transcript",
                    text=f"[Lecture Transcript: {title}]\n" + "\n".join(buf),
                )
            )
            buf = []
    if buf:
        idx = len(chunks)
        chunks.append(
            LegalChunk(
                chunk_id=f"{source_id}::lec_{idx}",
                source_id=source_id,
                source_type="lecture_transcript",
                file_format="txt",
                title=title,
                citation_ref=citation_ref,
                code_era=code_era,
                speaker_role="lecture_transcript",
                text=f"[Lecture Transcript: {title}]\n" + "\n".join(buf),
            )
        )
    return chunks


def chunk_pdf_bytes(
    pdf_bytes: bytes,
    *,
    source_id: str,
    source_type: str,
    title: str,
    citation_ref: str,
    code_era: str = "cross_era",
) -> list[LegalChunk]:
    """Extract PDF pages via PyMuPDF and apply speaker-role / structure-aware chunking."""
    doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    chunks: list[LegalChunk] = []
    for page_idx, page in enumerate(doc, start=1):
        txt = page.get_text("text").strip()
        if not txt:
            continue
        sub = chunk_judgment_text(
            txt,
            source_id=f"{source_id}_p{page_idx}",
            title=f"{title} (Page {page_idx})",
            citation_ref=f"{citation_ref}, p.{page_idx}",
            code_era=code_era,
            file_format="pdf",
        )
        for c in sub:
            c.source_type = source_type
        chunks.extend(sub)
    return chunks


def chunk_plain_fixed(
    raw_text: str,
    *,
    source_id: str,
    source_type: str,
    file_format: str,
    title: str,
    citation_ref: str,
    code_era: str = "cross_era",
    chunk_size: int = 420,
    overlap: int = 60,
) -> list[LegalChunk]:
    """Naive fixed-window chunker used as ablation baseline in evaluate.py."""
    chunks: list[LegalChunk] = []
    step = max(100, chunk_size - overlap)
    for idx, start in enumerate(range(0, len(raw_text), step)):
        seg = raw_text[start : start + chunk_size].strip()
        if not seg:
            continue
        chunks.append(
            LegalChunk(
                chunk_id=f"{source_id}::plain_{idx}",
                source_id=source_id,
                source_type=source_type,
                file_format=file_format,
                title=title,
                citation_ref=citation_ref,
                code_era=code_era,
                speaker_role="unknown",
                text=seg,
            )
        )
    return chunks
