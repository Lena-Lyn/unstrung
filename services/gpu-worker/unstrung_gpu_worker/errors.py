"""Structured fail-fast errors returned by the UNSTRUNG GPU worker."""

from __future__ import annotations

from typing import Any

from fastapi import Request
from fastapi.responses import JSONResponse


class WorkerError(Exception):
    """Base HTTP error emitting structured JSON matching unstrung-protocol ApiErrorPayload."""

    def __init__(
        self,
        status_code: int,
        code: str,
        message: str,
        detail: str | None = None,
        install_hint: str | None = None,
        capability: str | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message
        self.detail = detail
        self.install_hint = install_hint
        self.capability = capability

    def to_payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "ok": False,
            "code": self.code,
            "message": self.message,
        }
        if self.capability:
            payload["capability"] = self.capability
        if self.detail:
            payload["detail"] = self.detail
        if self.install_hint:
            payload["actionHint"] = self.install_hint
        return payload


class CapabilityNotInstalledError(WorkerError):
    """Raised with HTTP 501 when an optional heavy ML backend or URL is not installed/configured."""

    def __init__(
        self,
        capability: str,
        message: str,
        install_hint: str,
        detail: str | None = None,
    ) -> None:
        super().__init__(
            status_code=501,
            code="CAPABILITY_NOT_INSTALLED",
            message=message,
            detail=detail or f"Missing optional capability: {capability}",
            install_hint=install_hint,
            capability=capability,
        )


async def worker_error_handler(_request: Request, exc: WorkerError) -> JSONResponse:
    """FastAPI exception handler serializing WorkerError without masking status codes."""
    return JSONResponse(status_code=exc.status_code, content=exc.to_payload())
