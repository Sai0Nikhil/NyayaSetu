"""NyayaSetu shared contracts, JWT authentication, and JSON error handlers."""

from nyayasetu_shared.auth import CurrentUser, get_current_user, require_roles
from nyayasetu_shared.errors import register_json_error_handlers
from nyayasetu_shared.schemas import (
    CaseSearchRequest,
    CaseSearchResponse,
    ChronologyStep,
    CorpusStatsResponse,
    CourtCaseDossier,
    ErrorResponse,
    LoginRequest,
    RefreshRequest,
    SignupRequest,
    StatuteMatch,
    TokenPair,
    UserPublic,
    UserRole,
)

__all__ = [
    "CaseSearchRequest",
    "CaseSearchResponse",
    "ChronologyStep",
    "CorpusStatsResponse",
    "CourtCaseDossier",
    "CurrentUser",
    "ErrorResponse",
    "LoginRequest",
    "RefreshRequest",
    "SignupRequest",
    "StatuteMatch",
    "TokenPair",
    "UserPublic",
    "UserRole",
    "get_current_user",
    "register_json_error_handlers",
    "require_roles",
]
