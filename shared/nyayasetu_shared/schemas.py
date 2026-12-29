"""Strict Pydantic v2 schemas for Auth, Error Handling, and Module 1-4 contracts."""

from typing import Any, Literal, Optional
from pydantic import BaseModel, Field

UserRole = Literal["student", "faculty", "admin"]


class ErrorResponse(BaseModel):
    """Consistent JSON error envelope returned by every microservice on 4xx/5xx."""

    error: str
    message: str
    status_code: int
    details: Optional[Any] = None


# ---------------------------------------------------------------------------
# Auth & JWT Schemas
# ---------------------------------------------------------------------------


class LoginRequest(BaseModel):
    email: str = Field(..., min_length=3, max_length=255)
    password: str = Field(..., min_length=4, max_length=256)


class RefreshRequest(BaseModel):
    refresh_token: str = Field(..., min_length=10)


class UserPublic(BaseModel):
    id: str
    email: str
    full_name: str
    role: UserRole


class TokenPair(BaseModel):
    access_token: str
    refresh_token: str
    token_type: str = "bearer"
    expires_in: int
    user: UserPublic


# ---------------------------------------------------------------------------
# Module 1: Existing AI + Multimodal Strict Schemas (SDP_Project_1.pdf)
# ---------------------------------------------------------------------------


class TextQueryRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=4000)
    language: str = Field(
        default="en",
        description="ISO/Indic language code (e.g. en, hi, ta, te, bn, kn, mr, gu).",
    )
    offence_date: Optional[str] = Field(
        default=None,
        description="Optional ISO date (YYYY-MM-DD) to route pre-2024-07-01 IPC/CrPC/IEA vs BNS/BNSS/BSA.",
    )


class TextQueryResponse(BaseModel):
    explanation: str
    applicable_sections: list[str]
    landmark_case: str
    memory_hook: str


class AudioEvaluationResponse(BaseModel):
    transcript: str
    reasoning_score: float = Field(..., ge=0.0, le=10.0)
    structure_score: float = Field(..., ge=0.0, le=10.0)
    citation_accuracy: float = Field(..., ge=0.0, le=10.0)
    feedback: list[str]


class MCQItem(BaseModel):
    question: str
    options: list[str] = Field(..., min_length=2, max_length=6)
    answer: str
    timestamp: str


class VideoLectureResponse(BaseModel):
    summary: str
    mcqs: list[MCQItem]


class JudgmentPageResponse(BaseModel):
    """Single scanned judgment page schema. Nullable fields prevent hallucination when a page lacks ratio/order."""

    parties: list[str] = Field(default_factory=list)
    issue: Optional[str] = None
    ratio: Optional[str] = None
    final_order: Optional[str] = None


# ---------------------------------------------------------------------------
# Module 3: Statute-Grounded Indian Legal RAG Schemas
# ---------------------------------------------------------------------------


class RAGQueryRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=4000)
    top_k: int = Field(default=5, ge=1, le=20)
    offence_date: Optional[str] = Field(
        default=None,
        description="Optional ISO YYYY-MM-DD date to route pre-2024-07-01 IPC/CrPC/IEA vs BNS/BNSS/BSA.",
    )
    speaker_filter: Literal["court_and_statute", "all", "counsel_only"] = "court_and_statute"
    source_types: Optional[list[str]] = None
    language: str = "en"


class RetrievedChunk(BaseModel):
    chunk_id: str
    source_id: str
    source_type: str
    file_format: str
    title: str
    citation_ref: str
    code_era: str
    speaker_role: str
    score: float
    text: str


class RAGQueryResponse(BaseModel):
    answer: str
    grounded: bool
    abstained: bool
    citations: list[str] = Field(default_factory=list)
    offence_era_applied: str
    retrieved_chunks: list[RetrievedChunk] = Field(default_factory=list)
    sources: list[str] = Field(default_factory=list)

