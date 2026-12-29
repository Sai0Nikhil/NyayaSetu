"""NyayaSetu shared contracts, JWT RBAC dependencies, JSON error handlers, and LLM fallback router."""

from nyayasetu_shared.auth import CurrentUser, get_current_user, require_roles
from nyayasetu_shared.errors import register_json_error_handlers
from nyayasetu_shared.schemas import (
    AudioEvaluationResponse,
    ErrorResponse,
    JudgmentPageResponse,
    LoginRequest,
    MCQItem,
    RAGQueryRequest,
    RAGQueryResponse,
    RefreshRequest,
    RetrievedChunk,
    TextQueryRequest,
    TextQueryResponse,
    TokenPair,
    UserPublic,
    UserRole,
    VideoLectureResponse,
)

__all__ = [
    "AudioEvaluationResponse",
    "CurrentUser",
    "ErrorResponse",
    "JudgmentPageResponse",
    "LoginRequest",
    "MCQItem",
    "RAGQueryRequest",
    "RAGQueryResponse",
    "RefreshRequest",
    "RetrievedChunk",
    "TextQueryRequest",
    "TextQueryResponse",
    "TokenPair",
    "UserPublic",
    "UserRole",
    "VideoLectureResponse",
    "get_current_user",
    "register_json_error_handlers",
    "require_roles",
]
