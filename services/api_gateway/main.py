"""API Gateway: Torch-free unified reverse proxy and aggregated health endpoint."""

from __future__ import annotations

import os
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from nyayasetu_shared.errors import register_json_error_handlers
from nyayasetu_shared.schemas import ErrorResponse

SERVICE_ROUTES: dict[str, str] = {
    "auth": os.getenv("AUTH_SERVICE_URL", "http://auth-service:8001"),
    "m1": os.getenv("MODULE1_SERVICE_URL", "http://module1-service:8002"),
    "m2": os.getenv("MODULE2_SERVICE_URL", "http://module2-service:8003"),
    "m3": os.getenv("MODULE3_SERVICE_URL", "http://module3-service:8004"),
    "m4": os.getenv("MODULE4_SERVICE_URL", "http://module4-service:8005"),
    "audio": os.getenv("AUDIO_WORKER_URL", "http://audio-viva-worker:8006"),
    "frontend": os.getenv("FRONTEND_URL", "http://frontend:80"),
}

_http_client: httpx.AsyncClient | None = None


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global _http_client
    _http_client = httpx.AsyncClient(timeout=120.0)
    yield
    if _http_client is not None:
        await _http_client.aclose()


app = FastAPI(title="NyayaSetu API Gateway", version="0.1.0", lifespan=lifespan)
register_json_error_handlers(app)

app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("CORS_ORIGINS", "*").split(","),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok", "service": "api-gateway"}


@app.get("/api/health/all")
async def health_all() -> dict[str, object]:
    """Fan out health checks across all downstream microservices."""
    assert _http_client is not None
    results: dict[str, object] = {"gateway": {"status": "ok"}}
    for name, base_url in SERVICE_ROUTES.items():
        probe_path = "/" if name == "frontend" else "/health"
        try:
            resp = await _http_client.get(f"{base_url}{probe_path}", timeout=3.0)
            if resp.status_code == 200:
                try:
                    results[name] = resp.json()
                except ValueError:
                    results[name] = {"status": "ok", "service": name}
            else:
                results[name] = {"status": "degraded", "code": resp.status_code}
        except Exception as exc:  # noqa: BLE001
            results[name] = {"status": "unreachable", "detail": str(exc)}
    return results


async def _proxy(request: Request, target_base: str, stripped_path: str) -> Response:
    assert _http_client is not None
    url = f"{target_base}{stripped_path}"
    if request.url.query:
        url = f"{url}?{request.url.query}"

    headers = {
        k: v
        for k, v in request.headers.items()
        if k.lower() not in ("host", "content-length", "connection")
    }
    body = await request.body()
    try:
        upstream = await _http_client.request(
            method=request.method,
            url=url,
            headers=headers,
            content=body,
        )
    except httpx.RequestError as exc:
        err = ErrorResponse(
            error="upstream_unavailable",
            message=f"Downstream service unavailable: {exc}",
            status_code=503,
        )
        return JSONResponse(status_code=503, content=err.model_dump())

    excluded = {"content-encoding", "transfer-encoding", "connection"}
    resp_headers = {k: v for k, v in upstream.headers.items() if k.lower() not in excluded}
    return Response(
        content=upstream.content,
        status_code=upstream.status_code,
        headers=resp_headers,
        media_type=upstream.headers.get("content-type"),
    )


@app.api_route("/api/auth/{path:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE"])
async def proxy_auth(request: Request, path: str) -> Response:
    return await _proxy(request, SERVICE_ROUTES["auth"], f"/auth/{path}")


@app.api_route("/api/m1/{path:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE"])
async def proxy_m1(request: Request, path: str) -> Response:
    return await _proxy(request, SERVICE_ROUTES["m1"], f"/m1/{path}")


@app.api_route("/api/m2/{path:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE"])
async def proxy_m2(request: Request, path: str) -> Response:
    return await _proxy(request, SERVICE_ROUTES["m2"], f"/m2/{path}")


@app.api_route("/api/m3/{path:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE"])
async def proxy_m3(request: Request, path: str) -> Response:
    return await _proxy(request, SERVICE_ROUTES["m3"], f"/m3/{path}")


@app.api_route("/api/m4/{path:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE"])
async def proxy_m4(request: Request, path: str) -> Response:
    return await _proxy(request, SERVICE_ROUTES["m4"], f"/m4/{path}")


@app.api_route("/{path:path}", methods=["GET", "HEAD"])
async def proxy_frontend(request: Request, path: str) -> Response:
    target = f"/{path}" if path else "/"
    return await _proxy(request, SERVICE_ROUTES["frontend"], target)

