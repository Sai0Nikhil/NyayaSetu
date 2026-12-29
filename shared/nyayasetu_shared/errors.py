"""Centralized JSON exception handlers so FastAPI services always emit ErrorResponse JSON."""

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from nyayasetu_shared.schemas import ErrorResponse


def register_json_error_handlers(app: FastAPI) -> None:
    """Attach HTTP, validation, and fallback exception handlers returning ErrorResponse JSON."""

    @app.exception_handler(HTTPException)
    async def http_exception_handler(_request: Request, exc: HTTPException) -> JSONResponse:
        detail_str = exc.detail if isinstance(exc.detail, str) else "Request failed"
        details = None if isinstance(exc.detail, str) else exc.detail
        payload = ErrorResponse(
            error="http_error",
            message=detail_str,
            status_code=exc.status_code,
            details=details,
        )
        return JSONResponse(status_code=exc.status_code, content=payload.model_dump())

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        _request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        payload = ErrorResponse(
            error="validation_error",
            message="Request payload failed schema validation.",
            status_code=422,
            details=exc.errors(),
        )
        return JSONResponse(status_code=422, content=payload.model_dump())

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(_request: Request, exc: Exception) -> JSONResponse:
        payload = ErrorResponse(
            error="internal_server_error",
            message=str(exc) or "An unexpected internal error occurred.",
            status_code=500,
        )
        return JSONResponse(status_code=500, content=payload.model_dump())
