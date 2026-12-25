"""Requester identity for one library call.

The layer that owns the chat turn — the daemon's HTTP surface today, a chat adapter tomorrow —
binds the caller before it calls into the library; tools called without a binding (CLI, MCP on
the operator's machine) are treated as a local operator surface. This replaces the gateway's
``HERMES_SESSION_*`` contextvars: same contract, no host import.
"""

from __future__ import annotations

import contextvars
import os

# Under these the caller is the operator at the console, not a member of any room.
NON_MESSAGING_SURFACES = frozenset({"", "cli", "tui", "desktop", "local", "mcp", "api"})

_CONTEXT: contextvars.ContextVar[dict[str, str] | None] = contextvars.ContextVar(
    "danta_session", default=None)


def bind(**values: str | None):
    """Bind the caller for this turn; returns the token ``reset`` takes."""
    return _CONTEXT.set({str(k): str(v) for k, v in values.items() if v is not None})


def reset(token) -> None:
    _CONTEXT.reset(token)


def get_session_env(name: str) -> str:
    bound = _CONTEXT.get() or {}
    if name in bound:
        return bound[name]
    return os.environ.get(name, "")


def current() -> dict[str, str]:
    """The caller as the library sees it: platform/chat_type/user_id/chat_id."""
    return {
        "platform": get_session_env("DANTA_SESSION_PLATFORM")
                    or get_session_env("DANTA_SESSION_SOURCE"),
        "chat_type": get_session_env("DANTA_SESSION_CHAT_TYPE"),
        "user_id": get_session_env("DANTA_SESSION_USER_ID"),
        "chat_id": get_session_env("DANTA_SESSION_CHAT_ID"),
    }
