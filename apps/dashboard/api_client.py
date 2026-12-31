"""Reusable, read-only HTTP client for the TraceLens authenticated FastAPI REST API.

Security guarantees:
  - Reads base URL and API key strictly from environment variables (or explicit injection).
  - Never connects directly to PostgreSQL or ClickHouse.
  - Never logs raw API keys, headers, prompts, completions, or embedding vectors.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

import httpx


class TraceLensAPIError(RuntimeError):
    """Raised when an API call fails, times out, or returns a non-2xx status."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


@dataclass(frozen=True)
class DashboardConfig:
    """Configuration for the Streamlit dashboard."""

    api_base_url: str
    api_key: str
    timeout_seconds: float = 10.0
    cache_ttl_seconds: int = 30

    @classmethod
    def from_env(cls) -> DashboardConfig:
        base_url = os.environ.get("TRACELENS_API_URL", "http://127.0.0.1:8000").rstrip("/")
        api_key = os.environ.get("TRACELENS_DASHBOARD_API_KEY") or os.environ.get(
            "TRACELENS_API_KEY", ""
        )
        timeout = float(os.environ.get("TRACELENS_DASHBOARD_TIMEOUT_SECONDS", "10.0"))
        ttl = int(os.environ.get("TRACELENS_DASHBOARD_CACHE_TTL_SECONDS", "30"))
        return cls(
            api_base_url=base_url,
            api_key=api_key,
            timeout_seconds=timeout,
            cache_ttl_seconds=ttl,
        )


class TraceLensAPIClient:
    """Thin authenticated REST client wrapping existing Phase 2–5 FastAPI endpoints."""

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        timeout_seconds: float = 10.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self._api_key = api_key
        self._timeout = timeout_seconds
        self._transport = transport

    def _headers(self, *, authenticated: bool = True) -> dict[str, str]:
        headers = {"Accept": "application/json"}
        if authenticated and self._api_key:
            headers["X-API-Key"] = self._api_key
        return headers

    def _get(
        self,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        authenticated: bool = True,
    ) -> dict[str, Any]:
        if authenticated and not self._api_key:
            raise TraceLensAPIError(
                "No API key configured. Set TRACELENS_DASHBOARD_API_KEY or enter a read key "
                "in the sidebar.",
                status_code=401,
            )
        clean_params = {k: v for k, v in (params or {}).items() if v is not None and v != ""}
        url = f"{self.base_url}{path}"
        try:
            with httpx.Client(timeout=self._timeout, transport=self._transport) as client:
                resp = client.get(
                    url, params=clean_params, headers=self._headers(authenticated=authenticated)
                )
        except httpx.TimeoutException as exc:
            raise TraceLensAPIError(f"Request timed out calling {path}") from exc
        except httpx.HTTPError as exc:
            raise TraceLensAPIError(
                f"Connection error calling {path}: {type(exc).__name__}"
            ) from exc

        if resp.status_code == 401:
            raise TraceLensAPIError(
                "Authentication failed (401). Check that your read API key is valid and active.",
                status_code=401,
            )
        if resp.status_code == 403:
            raise TraceLensAPIError(
                "Access denied (403). This API key lacks permission for the requested resource.",
                status_code=403,
            )
        if resp.status_code == 404:
            raise TraceLensAPIError(f"Resource not found (404) at {path}.", status_code=404)
        if resp.status_code >= 400:
            raise TraceLensAPIError(
                f"API returned HTTP {resp.status_code} for {path}.",
                status_code=resp.status_code,
            )

        try:
            data = resp.json()
        except ValueError as exc:
            raise TraceLensAPIError(f"Invalid JSON returned from {path}.") from exc

        if not isinstance(data, dict):
            raise TraceLensAPIError(f"Unexpected response shape from {path}.")
        return data

    def health_ready(self) -> dict[str, Any]:
        return self._get("/health/ready", authenticated=False)

    def list_apps(self) -> dict[str, Any]:
        return self._get("/v1/apps")

    def list_traces(
        self,
        *,
        user_id: str | None = None,
        provider: str | None = None,
        model: str | None = None,
        status: str | None = None,
        trace_id: str | None = None,
        start_time: str | None = None,
        end_time: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> dict[str, Any]:
        return self._get(
            "/v1/traces",
            params={
                "user_id": user_id,
                "provider": provider,
                "model": model,
                "status": status,
                "trace_id": trace_id,
                "start_time": start_time,
                "end_time": end_time,
                "limit": limit,
                "offset": offset,
            },
        )

    def get_trace_detail(self, trace_id: str) -> dict[str, Any]:
        return self._get(f"/v1/traces/{trace_id}")

    def get_costs(
        self,
        *,
        user_id: str | None = None,
        provider: str | None = None,
        model: str | None = None,
        start_time: str | None = None,
        end_time: str | None = None,
    ) -> dict[str, Any]:
        return self._get(
            "/v1/costs",
            params={
                "user_id": user_id,
                "provider": provider,
                "model": model,
                "start_time": start_time,
                "end_time": end_time,
            },
        )

    def list_evals(
        self,
        *,
        user_id: str | None = None,
        framework: str | None = None,
        metric_name: str | None = None,
        eval_status: str | None = None,
        trace_id: str | None = None,
        start_time: str | None = None,
        end_time: str | None = None,
        limit: int = 200,
        offset: int = 0,
    ) -> dict[str, Any]:
        return self._get(
            "/v1/evals",
            params={
                "user_id": user_id,
                "framework": framework,
                "metric_name": metric_name,
                "eval_status": eval_status,
                "trace_id": trace_id,
                "start_time": start_time,
                "end_time": end_time,
                "limit": limit,
                "offset": offset,
            },
        )

    def get_evals_for_trace(self, trace_id: str) -> dict[str, Any]:
        return self._get(f"/v1/evals/{trace_id}")

    def get_current_drift(self) -> dict[str, Any]:
        return self._get("/v1/drift")

    def get_drift_history(
        self,
        *,
        category: str | None = None,
        metric_name: str | None = None,
        status: str | None = None,
        start_time: str | None = None,
        end_time: str | None = None,
        limit: int = 200,
        offset: int = 0,
    ) -> dict[str, Any]:
        return self._get(
            "/v1/drift/history",
            params={
                "category": category,
                "metric_name": metric_name,
                "status": status,
                "start_time": start_time,
                "end_time": end_time,
                "limit": limit,
                "offset": offset,
            },
        )

    def get_drift_baselines(self) -> dict[str, Any]:
        return self._get("/v1/drift/baselines")

    def list_alerts(
        self,
        *,
        severity: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> dict[str, Any]:
        return self._get(
            "/v1/alerts",
            params={"severity": severity, "limit": limit, "offset": offset},
        )
