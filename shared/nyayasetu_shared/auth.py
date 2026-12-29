"""Shared JWT validation and Role-Based Access Control (RBAC) FastAPI dependency."""

import os
from functools import lru_cache
from typing import Callable

import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel

from nyayasetu_shared.schemas import UserRole

bearer_scheme = HTTPBearer(auto_error=False)


class CurrentUser(BaseModel):
    user_id: str
    email: str
    role: UserRole


@lru_cache(maxsize=1)
def _jwt_config() -> tuple[str, str]:
    secret = os.getenv("JWT_SECRET_KEY", "dev-insecure-secret-change-in-production")
    algorithm = os.getenv("JWT_ALGORITHM", "HS256")
    return secret, algorithm


def decode_access_token(token: str) -> CurrentUser:
    """Validate signature, expiry, token_type='access', and role claim."""
    secret, algorithm = _jwt_config()
    try:
        payload = jwt.decode(token, secret, algorithms=[algorithm])
    except jwt.ExpiredSignatureError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Access token has expired.",
        ) from exc
    except jwt.InvalidTokenError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid authentication token.",
        ) from exc

    if payload.get("type") != "access":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Token is not an access token.",
        )

    role = payload.get("role", "user")
    user_id = payload.get("sub")
    email = payload.get("email", "")
    if role not in ("user", "student", "faculty", "admin") or not user_id:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Token missing required identity or role claim.",
        )

    return CurrentUser(user_id=user_id, email=email, role=role)


async def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
) -> CurrentUser:
    """FastAPI dependency returning the authenticated user or raising 401."""
    if credentials is None or not credentials.credentials:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing Bearer authentication token.",
        )
    return decode_access_token(credentials.credentials)


def require_roles(*allowed_roles: UserRole) -> Callable[..., CurrentUser]:
    """Dependency factory enforcing JWT authentication and role authorization (401/403)."""

    async def _role_dependency(user: CurrentUser = Depends(get_current_user)) -> CurrentUser:
        if user.role not in allowed_roles:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Role '{user.role}' is not authorized. Required: {', '.join(allowed_roles)}.",
            )
        return user

    return _role_dependency
