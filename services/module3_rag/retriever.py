"""Hybrid CPU Legal Retriever: FastEmbed (BGE-small) + ChromaDB + BM25 RRF + Offence-Date & Speaker Routing."""

from __future__ import annotations

import logging
import os
import re
from datetime import date
from typing import Any, Literal, Optional

import chromadb
from fastembed import TextEmbedding
from rank_bm25 import BM25Okapi

from nyayasetu_shared.schemas import RetrievedChunk

from chunker import LegalChunk

logger = logging.getLogger("nyayasetu.module3.retriever")

BNS_COMMENCEMENT_DATE = date(2024, 7, 1)


_QUERY_STOPWORDS = frozenset(
    {
        "what",
        "is",
        "are",
        "was",
        "were",
        "the",
        "in",
        "of",
        "and",
        "for",
        "to",
        "a",
        "an",
        "under",
        "how",
        "does",
        "did",
        "do",
        "which",
        "who",
        "when",
        "where",
        "why",
        "explain",
        "summarize",
        "state",
        "with",
        "on",
        "by",
        "be",
        "from",
        "into",
        "about",
    }
)


def _tokenize_legal(text: str) -> list[str]:
    """Tokenize preserving statutory numbers like 103, 302, 3(5), 65b, article21."""
    return [
        t
        for t in re.findall(r"[a-z0-9]+(?:\(\d+\))?", text.lower())
        if t not in _QUERY_STOPWORDS
    ]


def parse_offence_era(offence_date_str: Optional[str]) -> str:
    """Return 'ipc_1860' for < 2024-07-01, 'bns_2023' for >= 2024-07-01, or 'both'."""
    if not offence_date_str:
        return "both"
    try:
        parsed = date.fromisoformat(offence_date_str.strip())
    except ValueError:
        return "both"
    return "ipc_1860" if parsed < BNS_COMMENCEMENT_DATE else "bns_2023"


class HybridLegalRetriever:
    """Hybrid Dense (FastEmbed + ChromaDB) + Sparse (BM25) RRF retriever with Indian legal routing."""

    def __init__(
        self,
        *,
        collection_name: str = "nyayasetu_indian_law",
        use_ephemeral_chroma: bool = False,
        persist_dir: Optional[str] = None,
    ) -> None:
        self.collection_name = collection_name
        self.embed_model_name = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
        self._embedder: TextEmbedding | None = None

        if use_ephemeral_chroma:
            self._chroma = chromadb.EphemeralClient()
        elif persist_dir:
            self._chroma = chromadb.PersistentClient(path=persist_dir)
        else:
            host = os.getenv("CHROMA_HOST", "chromadb")
            port = int(os.getenv("CHROMA_PORT", "8000"))
            try:
                self._chroma = chromadb.HttpClient(host=host, port=port)
                self._chroma.heartbeat()
            except Exception:  # noqa: BLE001
                local_path = os.getenv("CHROMA_PERSIST_DIR", "./chroma_data")
                logger.info("Chroma HTTP unavailable; using local PersistentClient at %s", local_path)
                self._chroma = chromadb.PersistentClient(path=local_path)

        self._collection = self._chroma.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        self._chunks_by_id: dict[str, LegalChunk] = {}
        self._bm25_ids: list[str] = []
        self._bm25: BM25Okapi | None = None

    def _get_embedder(self) -> TextEmbedding:
        if self._embedder is None:
            # Keep embeddings strictly on CPU so 6 GB GPU remains reserved for LLM training/inference
            self._embedder = TextEmbedding(model_name=self.embed_model_name)
        return self._embedder

    def _embed(self, texts: list[str]) -> list[list[float]]:
        embedder = self._get_embedder()
        return [vec.tolist() for vec in embedder.embed(texts)]

    def reset_and_index(self, chunks: list[LegalChunk]) -> int:
        """Replace collection contents cleanly and rebuild BM25 lexical index."""
        try:
            self._chroma.delete_collection(name=self.collection_name)
        except Exception:  # noqa: BLE001
            pass
        self._collection = self._chroma.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        self._chunks_by_id.clear()
        self._bm25_ids.clear()
        self._bm25 = None
        return self.add_chunks(chunks)

    def add_chunks(self, chunks: list[LegalChunk]) -> int:
        if not chunks:
            return 0
        # Deduplicate by chunk_id
        unique: dict[str, LegalChunk] = {c.chunk_id: c for c in chunks}
        batch = list(unique.values())

        texts = [c.text for c in batch]
        embeddings = self._embed(texts)
        metadatas = [
            {
                "source_id": c.source_id,
                "source_type": c.source_type,
                "file_format": c.file_format,
                "title": c.title,
                "citation_ref": c.citation_ref,
                "code_era": c.code_era,
                "speaker_role": c.speaker_role,
            }
            for c in batch
        ]
        self._collection.upsert(
            ids=[c.chunk_id for c in batch],
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas,
        )

        for c in batch:
            self._chunks_by_id[c.chunk_id] = c

        self._rebuild_bm25()
        return len(batch)

    def _rebuild_bm25(self) -> None:
        if not self._chunks_by_id:
            # Hydrate from Chroma if restarting against existing persistent volume
            existing = self._collection.get(include=["documents", "metadatas"])
            for cid, doc, meta in zip(
                existing.get("ids", []),
                existing.get("documents", []),
                existing.get("metadatas", []),
            ):
                self._chunks_by_id[cid] = LegalChunk(
                    chunk_id=cid,
                    source_id=str(meta.get("source_id", "")),
                    source_type=str(meta.get("source_type", "bare_act")),
                    file_format=str(meta.get("file_format", "txt")),
                    title=str(meta.get("title", "")),
                    citation_ref=str(meta.get("citation_ref", "")),
                    code_era=str(meta.get("code_era", "cross_era")),
                    speaker_role=str(meta.get("speaker_role", "statute_provision")),
                    text=str(doc),
                )

        self._bm25_ids = list(self._chunks_by_id.keys())
        if self._bm25_ids:
            tokenized = [_tokenize_legal(self._chunks_by_id[cid].text) for cid in self._bm25_ids]
            self._bm25 = BM25Okapi(tokenized)

    def count(self) -> int:
        return self._collection.count()

    def search(
        self,
        *,
        query: str,
        top_k: int = 5,
        offence_date: Optional[str] = None,
        speaker_filter: Literal["court_and_statute", "all", "counsel_only"] = "court_and_statute",
        source_types: Optional[list[str]] = None,
        mode: Literal["hybrid_full", "dense_only", "hybrid_no_filters"] = "hybrid_full",
    ) -> tuple[list[RetrievedChunk], str]:
        if self._bm25 is None and self.count() > 0:
            self._rebuild_bm25()

        if not self._chunks_by_id:
            return [], parse_offence_era(offence_date)

        era = parse_offence_era(offence_date)
        fetch_n = min(len(self._chunks_by_id), max(25, top_k * 5))

        # 1. Dense search via ChromaDB
        q_vec = self._embed([query])[0]
        dense_res = self._collection.query(
            query_embeddings=[q_vec],
            n_results=fetch_n,
            include=["distances"],
        )
        dense_ids = dense_res.get("ids", [[]])[0]
        dense_dists = dense_res.get("distances", [[]])[0]
        dense_sim_map = {cid: max(0.0, 1.0 - float(dist)) for cid, dist in zip(dense_ids, dense_dists)}

        # 2. BM25 sparse search
        bm25_rank_map: dict[str, int] = {}
        bm25_raw_map: dict[str, float] = {}
        if mode != "dense_only" and self._bm25 is not None:
            q_toks = _tokenize_legal(query)
            scores = self._bm25.get_scores(q_toks)
            ranked_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:fetch_n]
            for rank_pos, idx in enumerate(ranked_indices, start=1):
                cid = self._bm25_ids[idx]
                bm25_rank_map[cid] = rank_pos
                bm25_raw_map[cid] = float(scores[idx])

        dense_rank_map = {cid: rank_pos for rank_pos, cid in enumerate(dense_ids, start=1)}
        candidate_ids = list(dict.fromkeys(list(dense_ids) + list(bm25_rank_map.keys())))

        # Extract exact query section/article numbers & content tokens for lexical precision
        q_content_toks = set(_tokenize_legal(query))
        q_nums = set(re.findall(r"\b\d+(?:\(\d+\))?[a-z]?\b", query.lower()))

        scored_chunks: list[tuple[float, LegalChunk]] = []
        rrf_k = 60.0

        for cid in candidate_ids:
            ch = self._chunks_by_id.get(cid)
            if ch is None:
                continue

            if source_types and ch.source_type not in source_types:
                continue

            # Speaker-role filtering (Cassie-Juris voice-purity guard)
            if mode == "hybrid_full":
                if speaker_filter == "court_and_statute" and ch.speaker_role == "counsel_submission":
                    continue
                if speaker_filter == "counsel_only" and ch.speaker_role != "counsel_submission":
                    continue

            # RRF base score
            d_rank = dense_rank_map.get(cid)
            b_rank = bm25_rank_map.get(cid)
            rrf_score = (1.0 / (rrf_k + d_rank) if d_rank else 0.0) + (
                1.0 / (rrf_k + b_rank) if b_rank else 0.0
            )

            sim = dense_sim_map.get(cid, 0.0)
            bm25_raw = bm25_raw_map.get(cid, 0.0)
            ch_toks = set(_tokenize_legal(ch.text))
            overlap = len(q_content_toks & ch_toks) / max(1, len(q_content_toks))

            if mode == "hybrid_full":
                # Calibrated two-signal abstention gate: rejects out-of-domain / foreign law queries
                if sim < 0.675:
                    continue
                if overlap < 0.22 and bm25_raw < 12.4:
                    continue
            else:
                if sim < 0.32 and bm25_raw < 1.5:
                    continue

            # Exact section/article number bonus
            if q_nums:
                ref_low = f"{ch.citation_ref} {ch.title}".lower()
                if any(re.search(rf"\b{re.escape(num)}\b", ref_low) for num in q_nums):
                    rrf_score *= 1.35

            # Offence-date code era routing multiplier
            if mode == "hybrid_full" and era != "both":
                if ch.code_era == era:
                    rrf_score *= 1.35
                elif ch.code_era in ("ipc_1860", "bns_2023") and ch.code_era != era:
                    rrf_score *= 0.55

            # Prioritize court holdings & statutes over facts/quoted_precedent
            if mode == "hybrid_full" and ch.speaker_role in ("court_holding", "statute_provision"):
                rrf_score *= 1.15

            scored_chunks.append((rrf_score, ch))

        scored_chunks.sort(key=lambda item: item[0], reverse=True)
        out: list[RetrievedChunk] = []
        for score, ch in scored_chunks[:top_k]:
            out.append(
                RetrievedChunk(
                    chunk_id=ch.chunk_id,
                    source_id=ch.source_id,
                    source_type=ch.source_type,
                    file_format=ch.file_format,
                    title=ch.title,
                    citation_ref=ch.citation_ref,
                    code_era=ch.code_era,
                    speaker_role=ch.speaker_role,
                    score=round(score, 5),
                    text=ch.text,
                )
            )
        return out, era
