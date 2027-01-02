"""Strict Pydantic v2 schemas for Auth, Error Handling, and Dual-Engine Indian Case Finder."""

from typing import Any, Literal, Optional
from pydantic import BaseModel, Field

UserRole = Literal["user", "student", "faculty", "admin"]


class ErrorResponse(BaseModel):
    """Consistent JSON error envelope returned by every microservice on 4xx/5xx."""

    error: str
    message: str
    status_code: int
    details: Optional[Any] = None


# ---------------------------------------------------------------------------
# Public Sign Up & JWT Auth Schemas
# ---------------------------------------------------------------------------


class SignupRequest(BaseModel):
    full_name: str = Field(..., min_length=2, max_length=120)
    email: str = Field(..., min_length=3, max_length=255)
    password: str = Field(..., min_length=6, max_length=256)


class LoginRequest(BaseModel):
    email: str = Field(..., min_length=3, max_length=255)
    password: str = Field(..., min_length=4, max_length=256)


class RefreshRequest(BaseModel):
    refresh_token: str = Field(..., min_length=10)


class UserPublic(BaseModel):
    id: str
    email: str
    full_name: str
    role: UserRole = "user"


class TokenPair(BaseModel):
    access_token: str
    refresh_token: str
    token_type: str = "bearer"
    expires_in: int
    user: UserPublic


# ---------------------------------------------------------------------------
# Dual-Engine Indian Legal Case Finder Schemas (NyayaSetu AI vs. Gemini)
# ---------------------------------------------------------------------------


class CaseSearchRequest(BaseModel):
    query: str = Field(..., min_length=2, max_length=4000)
    top_k: int = Field(default=6, ge=1, le=15)
    language: str = Field(default="auto", max_length=16)
    court_filter: Literal["all", "supreme_court", "high_court"] = "all"
    state_filter: str = Field(default="all", max_length=64)


class StatuteMatch(BaseModel):
    section: str
    act_name: str
    title: str
    summary: str
    era: str = "indian_law"


class ChronologyStep(BaseModel):
    step_id: str
    year_label: str
    stage: str
    short_label: str
    detail: str
    parent_id: Optional[str] = None
    court_tag: Optional[str] = None


class CitationLink(BaseModel):
    case_id: str
    case_title: str
    judgment_year: Optional[int] = None
    file_number: Optional[str] = None
    match_type: str = "case_name"


class CourtCaseDossier(BaseModel):
    """Structured court record extracted from Supreme Court or High Court judgments and bare acts."""

    case_id: str
    case_title: str
    file_number: Optional[str] = None
    court: str = "Supreme Court of India"
    court_level: str = "supreme_court"
    state: str = "All India"
    binding_scope: str = "Binding Pan-India (Article 141)"
    judgment_year: Optional[int] = None
    years_elapsed: Optional[int] = None
    timeline: Optional[str] = None
    judge: Optional[str] = None
    petitioner: Optional[str] = None
    respondent: Optional[str] = None
    petitioner_counsel: Optional[str] = None
    respondent_counsel: Optional[str] = None
    forwardings: Optional[str] = None
    state_submission: Optional[str] = None
    matter_id: Optional[str] = None
    neutral_citation: Optional[str] = None
    verbatim_order: Optional[str] = None
    verbatim_order_page: Optional[str] = None
    authorities_cited: list[str] = Field(default_factory=list)
    cites_count: int = 0
    cited_by_count: int = 0
    pagerank_score: float = 0.0
    cites_cases: list[CitationLink] = Field(default_factory=list)
    cited_by_cases: list[CitationLink] = Field(default_factory=list)
    sections_cited: list[str] = Field(default_factory=list)
    holdings: str
    chronology: list[ChronologyStep] = Field(default_factory=list)
    source_label: str = "Supreme Court Judgment Corpus"
    citation_verified: bool = True
    download_txt_url: Optional[str] = None
    download_pdf_url: Optional[str] = None
    relevance_score: Optional[float] = None


class CaseSearchResponse(BaseModel):
    engine: Literal["nyayasetu", "gemini"]
    query: str
    analysis: str
    needs_clarification: bool = False
    clarification_prompts: list[str] = Field(default_factory=list)
    guide_what_it_looks_like: Optional[str] = None
    guide_what_to_do_now: list[str] = Field(default_factory=list)
    guide_what_law_says: Optional[str] = None
    guide_when_to_get_lawyer: Optional[str] = None
    urgent_helpline: Optional[str] = None
    read_aloud_plain_text: Optional[str] = None
    coverage_disclaimer: Optional[str] = None
    applicable_sections: list[str] = Field(default_factory=list)
    statutes: list[StatuteMatch] = Field(default_factory=list)
    cases: list[CourtCaseDossier] = Field(default_factory=list)
    total_sources_searched: int = 0
    downloadable_papers_count: int = 0
    latency_ms: int = 0
    notice: Optional[str] = None
    transcript: Optional[str] = None
    asr_provider: Optional[str] = None
    detected_language: Optional[str] = None
    translated_query: Optional[str] = None
    fallback_trace: list[str] = Field(default_factory=list)


class CorpusStatsResponse(BaseModel):
    total_judgments: int
    total_statute_sections: int
    total_downloadable_files: int
    years_covered: str
    gemini_configured: bool
    supreme_court_count: int = 0
    high_court_count: int = 0
    newest_judgment_date: Optional[str] = None
    last_synced_at: Optional[str] = None
