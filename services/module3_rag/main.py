"""Module 3 Service: Statute-Grounded Indian Legal RAG with Speaker-Role & Offence-Date Routing."""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Optional

from fastapi import Depends, FastAPI, File, Form, HTTPException, Response, UploadFile
from pydantic import BaseModel

from nyayasetu_shared.auth import CurrentUser, require_roles
from nyayasetu_shared.errors import register_json_error_handlers
from nyayasetu_shared.llm_router import LLMFallbackRouter
from nyayasetu_shared.schemas import RAGQueryRequest, RAGQueryResponse, RetrievedChunk

from chunker import (
    chunk_bare_act_json,
    chunk_csv_qa,
    chunk_html_commentary,
    chunk_judgment_text,
    chunk_lecture_transcript,
    chunk_pdf_bytes,
)
from corpus_loader import load_corpus_chunks
from retriever import HybridLegalRetriever
from verifier import extract_citations, verify_and_enforce_grounding

logger = logging.getLogger("nyayasetu.module3")


class _RAGAnswerDraft(BaseModel):
    answer: str


def _default_corpus_dir() -> Path:
    env_dir = os.getenv("CORPUS_DIR")
    if env_dir:
        return Path(env_dir)
    for candidate in (Path("/app/data/corpus"), Path(__file__).resolve().parent.parent.parent / "data" / "corpus"):
        if candidate.exists():
            return candidate
    return Path("./data/corpus")


_retriever: HybridLegalRetriever | None = None
_router = LLMFallbackRouter()


def get_retriever() -> HybridLegalRetriever:
    if _retriever is None:
        raise RuntimeError("Module 3 retriever not initialized.")
    return _retriever


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global _retriever
    use_ephemeral = os.getenv("MODULE3_USE_EPHEMERAL", "false").lower() == "true"
    persist_dir = os.getenv("CHROMA_PERSIST_DIR")
    _retriever = HybridLegalRetriever(
        use_ephemeral_chroma=use_ephemeral,
        persist_dir=persist_dir,
    )
    if _retriever.count() == 0:
        corpus_dir = _default_corpus_dir()
        if corpus_dir.exists():
            chunks = load_corpus_chunks(corpus_dir, plain_baseline=False)
            added = _retriever.add_chunks(chunks)
            logger.info("Auto-ingested %d Indian legal chunks from %s", added, corpus_dir)
    yield


app = FastAPI(
    title="NyayaSetu Module 3: Statute-Grounded Indian Legal RAG",
    version="0.1.0",
    lifespan=lifespan,
)
register_json_error_handlers(app)


@app.get("/health")
async def health() -> dict[str, object]:
    ret = get_retriever()
    return {
        "status": "ok",
        "service": "module3-service",
        "indexed_chunks": ret.count(),
    }


@app.get("/m3/sources")
async def list_sources(
    _user: CurrentUser = Depends(require_roles("student", "faculty", "admin")),
) -> dict[str, object]:
    ret = get_retriever()
    if ret._bm25 is None and ret.count() > 0:
        ret._rebuild_bm25()

    by_source: dict[str, dict[str, Any]] = {}
    for ch in ret._chunks_by_id.values():
        entry = by_source.setdefault(
            ch.source_id,
            {
                "source_id": ch.source_id,
                "source_type": ch.source_type,
                "file_format": ch.file_format,
                "title": ch.title,
                "code_eras": set(),
                "speaker_roles": set(),
                "chunk_count": 0,
            },
        )
        entry["code_eras"].add(ch.code_era)
        entry["speaker_roles"].add(ch.speaker_role)
        entry["chunk_count"] += 1

    sources_list = [
        {
            **v,
            "code_eras": sorted(v["code_eras"]),
            "speaker_roles": sorted(v["speaker_roles"]),
        }
        for v in by_source.values()
    ]
    return {"total_chunks": ret.count(), "total_sources": len(sources_list), "sources": sources_list}


def _extractive_fallback_answer(question: str, chunks: list[RetrievedChunk]) -> str:
    """Grounded deterministic synthesis when external LLM APIs are temporarily unavailable."""
    top = chunks[0]
    refs = []
    for c in chunks[:3]:
        if c.citation_ref and c.citation_ref not in refs:
            refs.append(c.citation_ref)
    snippet = top.text.split("\n", 1)[-1].strip()[:450]
    return (
        f"Based on {top.title} ({', '.join(refs)}): {snippet} "
        f"[Grounded in: {', '.join(refs)}]"
    )


@app.post("/m3/query", response_model=RAGQueryResponse)
async def query_statute_rag(
    body: RAGQueryRequest,
    response: Response,
    _user: CurrentUser = Depends(require_roles("student", "faculty", "admin")),
) -> RAGQueryResponse:
    ret = get_retriever()
    chunks, era = ret.search(
        query=body.question,
        top_k=body.top_k,
        offence_date=body.offence_date,
        speaker_filter=body.speaker_filter,
        source_types=body.source_types,
        mode="hybrid_full",
    )

    if not chunks:
        return RAGQueryResponse(
            answer="not found in sources",
            grounded=False,
            abstained=True,
            citations=[],
            offence_era_applied=era,
            retrieved_chunks=[],
            sources=[],
        )

    context_block = "\n\n".join(
        f"[Chunk {i} | Source: {c.title} | Ref: {c.citation_ref} | Era: {c.code_era} | Role: {c.speaker_role}]\n{c.text}"
        for i, c in enumerate(chunks, start=1)
    )
    era_note = (
        "Offence date is BEFORE 1 July 2024: prioritize IPC 1860 / CrPC 1973 / IEA 1872."
        if era == "ipc_1860"
        else "Offence date is ON/AFTER 1 July 2024: prioritize BNS 2023 / BNSS 2023 / BSA 2023."
        if era == "bns_2023"
        else "No offence date specified: cite applicable Indian BNS/BNSS/BSA and IPC/CrPC/IEA / Constitution authorities present in sources."
    )
    prompt = (
        f"Question: {body.question}\n"
        f"Era Routing Note: {era_note}\n"
        f"Response Language: {body.language}\n\n"
        f"Retrieved Indian Legal Sources:\n{context_block}\n\n"
        "Answer ONLY using the retrieved sources above. Every claim MUST explicitly cite a Section, Article, or Case "
        "from the retrieved sources. If the sources do not answer the question, reply with the exact string: "
        "'not found in sources'."
    )

    provider_header = "extractive-fallback"
    try:
        res = await _router.generate_structured(
            prompt=prompt,
            system_instruction=(
                "You are NyayaSetu's Statute-Grounded Indian Legal RAG engine. Never rely on outside memory. "
                "Cite exact Indian Articles/Sections/Cases from the retrieved chunks, or reply 'not found in sources'."
            ),
            schema_cls=_RAGAnswerDraft,
            modality="text",
            allow_external=True,
            temperature=0.0,
        )
        raw_answer = res.data.answer
        provider_header = f"{res.provider}/{res.model}"
    except Exception as exc:  # noqa: BLE001
        logger.warning("RAG LLM generation fell back to extractive synthesis: %s", exc)
        raw_answer = _extractive_fallback_answer(body.question, chunks)

    ver = verify_and_enforce_grounding(raw_answer=raw_answer, retrieved_chunks=chunks)
    sources = list(dict.fromkeys(f"{c.title} [{c.file_format.upper()}] ({c.citation_ref})" for c in chunks))

    response.headers["X-Provider-Used"] = provider_header
    return RAGQueryResponse(
        answer=ver.final_answer,
        grounded=ver.grounded,
        abstained=ver.abstained,
        citations=ver.verified_citations,
        offence_era_applied=era,
        retrieved_chunks=chunks,
        sources=sources,
    )


@app.get("/m3/verify-citation")
async def verify_citation(
    citation: str,
    _user: CurrentUser = Depends(require_roles("student", "faculty", "admin")),
) -> dict[str, object]:
    """Deterministic endpoint for UI live citation-thread & Module 1 verification."""
    ret = get_retriever()
    chunks, _ = ret.search(query=citation, top_k=3, speaker_filter="court_and_statute")
    extracted = extract_citations(citation) or [citation]
    ver = verify_and_enforce_grounding(
        raw_answer=f"Verified reference: {', '.join(extracted)}",
        retrieved_chunks=chunks,
    )
    return {
        "query": citation,
        "verified": ver.grounded,
        "matched_citations": ver.verified_citations,
        "supporting_chunks": [c.model_dump() for c in chunks[:2]],
    }


@app.post("/m3/admin/reingest")
async def admin_reingest(
    _user: CurrentUser = Depends(require_roles("admin")),
) -> dict[str, object]:
    ret = get_retriever()
    corpus_dir = _default_corpus_dir()
    if not corpus_dir.exists():
        raise HTTPException(status_code=404, detail=f"Corpus directory not found: {corpus_dir}")
    chunks = load_corpus_chunks(corpus_dir, plain_baseline=False)
    count = ret.reset_and_index(chunks)
    return {"status": "reindexed", "chunks_indexed": count}


@app.post("/m3/admin/sources")
async def admin_upload_source(
    file: UploadFile = File(...),
    source_type: str = Form(default="judgment"),
    title: str = Form(default="Uploaded Indian Legal Source"),
    citation_ref: str = Form(default="Uploaded Legal Source"),
    code_era: str = Form(default="cross_era"),
    _user: CurrentUser = Depends(require_roles("admin")),
) -> dict[str, object]:
    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded source file is empty.")

    filename = file.filename or "document.txt"
    ext = Path(filename).suffix.lower()
    source_id = Path(filename).stem

    if ext == ".json":
        chunks = chunk_bare_act_json(raw_bytes.decode("utf-8"), source_id=source_id, file_format="json")
    elif ext == ".pdf":
        chunks = chunk_pdf_bytes(
            raw_bytes,
            source_id=source_id,
            source_type=source_type,
            title=title,
            citation_ref=citation_ref,
            code_era=code_era,
        )
    elif ext in (".html", ".htm"):
        chunks = chunk_html_commentary(
            raw_bytes.decode("utf-8"),
            source_id=source_id,
            title=title,
            citation_ref=citation_ref,
            code_era=code_era,
        )
    elif ext == ".csv":
        chunks = chunk_csv_qa(raw_bytes.decode("utf-8"), source_id=source_id, title=title)
    elif source_type == "lecture_transcript":
        chunks = chunk_lecture_transcript(
            raw_bytes.decode("utf-8"),
            source_id=source_id,
            title=title,
            citation_ref=citation_ref,
            code_era=code_era,
        )
    else:
        chunks = chunk_judgment_text(
            raw_bytes.decode("utf-8"),
            source_id=source_id,
            title=title,
            citation_ref=citation_ref,
            code_era=code_era,
            file_format="txt",
        )

    ret = get_retriever()
    added = ret.add_chunks(chunks)
    return {"status": "ingested", "source_id": source_id, "chunks_added": added, "total_chunks": ret.count()}
