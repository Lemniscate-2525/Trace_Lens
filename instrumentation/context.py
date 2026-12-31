"""Request-scoped attribution and nested-instrumentation context helpers."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

_current_user_id: ContextVar[str | None] = ContextVar("tracelens_user_id", default=None)
_current_session_id: ContextVar[str | None] = ContextVar("tracelens_session_id", default=None)
_active_provider_depth: ContextVar[int] = ContextVar("tracelens_provider_depth", default=0)


def get_current_user_id() -> str | None:
    return _current_user_id.get()


def get_current_session_id() -> str | None:
    return _current_session_id.get()


def is_provider_span_active() -> bool:
    """Return True when executing inside a provider-level generation span."""
    return _active_provider_depth.get() > 0


@contextmanager
def user_context(
    *,
    user_id: str | None = None,
    session_id: str | None = None,
) -> Iterator[None]:
    """Attach end-user and optional session attribution to all spans in scope."""
    user_token = _current_user_id.set(user_id) if user_id is not None else None
    sess_token = _current_session_id.set(session_id) if session_id is not None else None
    try:
        yield
    finally:
        if user_token is not None:
            _current_user_id.reset(user_token)
        if sess_token is not None:
            _current_session_id.reset(sess_token)


@contextmanager
def enter_provider_span() -> Iterator[None]:
    """Mark execution inside a canonical provider-level generation span."""
    token = _active_provider_depth.set(_active_provider_depth.get() + 1)
    try:
        yield
    finally:
        _active_provider_depth.reset(token)
