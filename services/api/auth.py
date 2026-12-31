"""Scoped API-key authentication and Collector-to-FastAPI identity verification.

Security rules:
  - API keys are stored only as SHA-256 hashes in PostgreSQL.
  - Never log raw API keys or collector tokens.
  - Client-supplied `app_id` can NEVER override an authenticated API key's app.
  - A shared `X-Collector-Token` proves trusted Collector origin ONLY; each
    `ResourceSpans` entry must independently resolve to a registered application.
"""

from __future__ import annotations

import hmac
from collections.abc import Callable

from fastapi import Depends, HTTPException, Request, status

from common.models import ApiScope, ApplicationRecord, AuthContext, IdentitySource
from services.api.repositories import PostgresRepository

_SCOPE_LEVEL: dict[ApiScope, int] = {
    "ingest": 1,
    "read": 1,
    "admin": 2,
}


def get_pg_repo(request: Request) -> PostgresRepository:
    return request.app.state.pg_repo


def verify_collector_token(provided: str | None, expected: str) -> bool:
    """Constant-time verification of the internal Collector shared token."""
    if not provided or not expected:
        return False
    return hmac.compare_digest(provided.encode("utf-8"), expected.encode("utf-8"))


def has_scope(actual: ApiScope, required: ApiScope) -> bool:
    if actual == "admin":
        return True
    return actual == required and _SCOPE_LEVEL[actual] >= _SCOPE_LEVEL[required]


def require_scope(required: ApiScope) -> Callable[..., AuthContext]:
    """FastAPI dependency enforcing valid `X-API-Key` and required scope."""

    def _dependency(
        request: Request,
        pg_repo: PostgresRepository = Depends(get_pg_repo),  # noqa: B008
    ) -> AuthContext:
        raw_key = request.headers.get("X-API-Key")
        if not raw_key:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Missing X-API-Key header",
            )
        ctx = pg_repo.authenticate_api_key(raw_key)
        if ctx is None:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid or revoked API key",
            )
        if not has_scope(ctx.scope, required):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"API key scope '{ctx.scope}' lacks required '{required}' permission",
            )
        return ctx

    return _dependency


def resolve_resource_application(
    *,
    pg_repo: PostgresRepository,
    collector_trusted: bool,
    direct_auth: AuthContext | None,
    claimed_app_id: str | None,
) -> tuple[ApplicationRecord | None, IdentitySource | None, str | None]:
    """Resolve authoritative application for a single OTLP `ResourceSpans` entry.

    Returns `(application, identity_source, error_reason)`.
    """
    # Case 1: Authenticated API key (either direct SDK->API or forwarded via Collector).
    if direct_auth is not None:
        if claimed_app_id and claimed_app_id != direct_auth.app.app_key:
            return None, None, "app_id_mismatch"
        source: IdentitySource = (
            "collector_forwarded_key" if collector_trusted else "direct_api_key"
        )
        return direct_auth.app, source, None

    # Case 2: Trusted Collector without forwarded API key (e.g. after tail_sampling rebatch).
    # Must resolve strictly from per-ResourceSpans `tracelens.app_id` against active registry.
    if collector_trusted:
        if not claimed_app_id:
            return None, None, "missing_app_id"
        app = pg_repo.get_application_by_key(claimed_app_id)
        if app is None:
            return None, None, "unknown_app_id"
        return app, "collector_resource", None

    return None, None, "unauthenticated"
