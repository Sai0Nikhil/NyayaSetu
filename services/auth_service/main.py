"""Auth Service: Public Sign Up, Login, Argon2 password hashing, JWT tokens, and MongoDB user store."""

from __future__ import annotations

import os
import re
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from typing import Any

import jwt
from fastapi import Depends, FastAPI, HTTPException, status
from motor.motor_asyncio import AsyncIOMotorClient, AsyncIOMotorDatabase
from pwdlib import PasswordHash

from nyayasetu_shared.auth import CurrentUser, get_current_user
from nyayasetu_shared.errors import register_json_error_handlers
from nyayasetu_shared.schemas import (
    LoginRequest,
    RefreshRequest,
    SignupRequest,
    TokenPair,
    UserPublic,
    UserRole,
)

password_hash = PasswordHash.recommended()
EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


class _InMemoryCollection:
    """Test-only async collection shim when AUTH_USE_INMEMORY=true."""

    def __init__(self) -> None:
        self._docs: list[dict[str, Any]] = []

    async def find_one(self, query: dict[str, Any]) -> dict[str, Any] | None:
        for doc in self._docs:
            if all(doc.get(k) == v for k, v in query.items()):
                return dict(doc)
        return None

    async def insert_one(self, doc: dict[str, Any]) -> None:
        self._docs.append(dict(doc))


class _InMemoryDB:
    def __init__(self) -> None:
        self._cols: dict[str, _InMemoryCollection] = {}

    def __getitem__(self, name: str) -> _InMemoryCollection:
        if name not in self._cols:
            self._cols[name] = _InMemoryCollection()
        return self._cols[name]


class AuthSettings:
    def __init__(self) -> None:
        self.jwt_secret = os.getenv("JWT_SECRET_KEY", "dev-insecure-secret-change-in-production")
        self.jwt_algorithm = os.getenv("JWT_ALGORITHM", "HS256")
        self.access_minutes = int(os.getenv("JWT_ACCESS_EXPIRE_MINUTES", "60"))
        self.refresh_days = int(os.getenv("JWT_REFRESH_EXPIRE_DAYS", "7"))
        self.mongo_uri = os.getenv("MONGO_URI", "mongodb://mongodb:27017")
        self.mongo_db = os.getenv("MONGO_DB_NAME", "nyayasetu")
        self.use_inmemory = os.getenv("AUTH_USE_INMEMORY", "false").lower() == "true"


settings = AuthSettings()
_mongo_client: AsyncIOMotorClient | None = None
_db: AsyncIOMotorDatabase | _InMemoryDB | None = None


def get_db() -> AsyncIOMotorDatabase | _InMemoryDB:
    if _db is None:
        raise RuntimeError("Auth database is not initialized.")
    return _db


def _create_token(*, user_id: str, email: str, role: UserRole, token_type: str, ttl: timedelta) -> str:
    now = datetime.now(timezone.utc)
    payload = {
        "sub": user_id,
        "email": email,
        "role": role,
        "type": token_type,
        "jti": str(uuid.uuid4()),
        "iat": int(now.timestamp()),
        "exp": int((now + ttl).timestamp()),
    }
    return jwt.encode(payload, settings.jwt_secret, algorithm=settings.jwt_algorithm)


def _issue_token_pair(user_doc: dict[str, Any]) -> TokenPair:
    user_id = str(user_doc["user_id"])
    email = str(user_doc["email"])
    role: UserRole = user_doc.get("role", "user")
    access_ttl = timedelta(minutes=settings.access_minutes)
    refresh_ttl = timedelta(days=settings.refresh_days)

    access_token = _create_token(
        user_id=user_id,
        email=email,
        role=role,
        token_type="access",
        ttl=access_ttl,
    )
    refresh_token = _create_token(
        user_id=user_id,
        email=email,
        role=role,
        token_type="refresh",
        ttl=refresh_ttl,
    )
    return TokenPair(
        access_token=access_token,
        refresh_token=refresh_token,
        expires_in=int(access_ttl.total_seconds()),
        user=UserPublic(
            id=user_id,
            email=email,
            full_name=str(user_doc["full_name"]),
            role=role,
        ),
    )


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global _mongo_client, _db
    if settings.use_inmemory:
        _db = _InMemoryDB()
    else:
        _mongo_client = AsyncIOMotorClient(settings.mongo_uri, serverSelectionTimeoutMS=5000)
        _db = _mongo_client[settings.mongo_db]
    yield
    if _mongo_client is not None:
        _mongo_client.close()


app = FastAPI(
    title="NyayaSetu Auth Service",
    version="0.2.0",
    lifespan=lifespan,
)
register_json_error_handlers(app)


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok", "service": "auth-service"}


@app.post("/auth/signup", response_model=TokenPair, status_code=status.HTTP_201_CREATED)
async def signup(body: SignupRequest) -> TokenPair:
    """Register a new user account and immediately return JWT access & refresh tokens."""
    email = body.email.strip().lower()
    full_name = body.full_name.strip()
    if not EMAIL_RE.match(email):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Please enter a valid email address.",
        )
    if not full_name:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Full name cannot be blank.",
        )

    db = get_db()
    existing = await db["users"].find_one({"email": email})
    if existing is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="An account with this email already exists. Please log in instead.",
        )

    user_doc: dict[str, Any] = {
        "user_id": str(uuid.uuid4()),
        "email": email,
        "full_name": full_name,
        "role": "user",
        "password_hash": password_hash.hash(body.password),
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    await db["users"].insert_one(user_doc)
    return _issue_token_pair(user_doc)


@app.post("/auth/login", response_model=TokenPair)
async def login(body: LoginRequest) -> TokenPair:
    db = get_db()
    user_doc = await db["users"].find_one({"email": body.email.strip().lower()})
    if user_doc is None or not password_hash.verify(body.password, user_doc["password_hash"]):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password.",
        )
    return _issue_token_pair(user_doc)


@app.post("/auth/refresh", response_model=TokenPair)
async def refresh_tokens(body: RefreshRequest) -> TokenPair:
    try:
        payload = jwt.decode(
            body.refresh_token,
            settings.jwt_secret,
            algorithms=[settings.jwt_algorithm],
        )
    except jwt.ExpiredSignatureError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Refresh token has expired.",
        ) from exc
    except jwt.InvalidTokenError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid refresh token.",
        ) from exc

    if payload.get("type") != "refresh":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Provided token is not a refresh token.",
        )

    db = get_db()
    user_doc = await db["users"].find_one({"user_id": payload.get("sub")})
    if user_doc is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="User no longer exists.",
        )
    return _issue_token_pair(user_doc)


@app.get("/auth/me", response_model=UserPublic)
async def me(current_user: CurrentUser = Depends(get_current_user)) -> UserPublic:
    db = get_db()
    user_doc = await db["users"].find_one({"user_id": current_user.user_id})
    if user_doc is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="User not found.")
    return UserPublic(
        id=str(user_doc["user_id"]),
        email=str(user_doc["email"]),
        full_name=str(user_doc["full_name"]),
        role=user_doc.get("role", "user"),
    )
