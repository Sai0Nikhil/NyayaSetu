"""Auth Service: Argon2 password hashing, JWT access/refresh tokens, MongoDB user store, and demo seeding."""

from __future__ import annotations

import os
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
    TokenPair,
    UserPublic,
    UserRole,
)

password_hash = PasswordHash.recommended()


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

    async def update_one(self, query: dict[str, Any], update: dict[str, Any]) -> None:
        for doc in self._docs:
            if all(doc.get(k) == v for k, v in query.items()):
                if "$set" in update:
                    doc.update(update["$set"])
                return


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
        self.access_minutes = int(os.getenv("JWT_ACCESS_EXPIRE_MINUTES", "15"))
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
    role: UserRole = user_doc["role"]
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


async def seed_demo_users(db: AsyncIOMotorDatabase | _InMemoryDB) -> None:
    """Seed student, faculty, and admin demo credentials if not already present."""
    demos = [
        (
            os.getenv("DEMO_STUDENT_EMAIL", "student@nyayasetu.in"),
            os.getenv("DEMO_STUDENT_PASSWORD", "Student@2026"),
            "Aarav Sharma (LL.B. Moot Scholar)",
            "student",
        ),
        (
            os.getenv("DEMO_FACULTY_EMAIL", "faculty@nyayasetu.in"),
            os.getenv("DEMO_FACULTY_PASSWORD", "Faculty@2026"),
            "Prof. Meera Deshmukh (Moot Bench Faculty)",
            "faculty",
        ),
        (
            os.getenv("DEMO_ADMIN_EMAIL", "admin@nyayasetu.in"),
            os.getenv("DEMO_ADMIN_PASSWORD", "Admin@2026"),
            "Vikram Rao (NyayaSetu Admin)",
            "admin",
        ),
    ]
    users_col = db["users"]
    for email, raw_pw, full_name, role in demos:
        existing = await users_col.find_one({"email": email})
        if existing is None:
            await users_col.insert_one(
                {
                    "user_id": str(uuid.uuid4()),
                    "email": email,
                    "full_name": full_name,
                    "role": role,
                    "password_hash": password_hash.hash(raw_pw),
                    "created_at": datetime.now(timezone.utc).isoformat(),
                }
            )


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global _mongo_client, _db
    if settings.use_inmemory:
        _db = _InMemoryDB()
    else:
        _mongo_client = AsyncIOMotorClient(settings.mongo_uri, serverSelectionTimeoutMS=5000)
        _db = _mongo_client[settings.mongo_db]
    await seed_demo_users(_db)
    yield
    if _mongo_client is not None:
        _mongo_client.close()


app = FastAPI(
    title="NyayaSetu Auth Service",
    version="0.1.0",
    lifespan=lifespan,
)
register_json_error_handlers(app)


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok", "service": "auth-service"}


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
        role=user_doc["role"],
    )
