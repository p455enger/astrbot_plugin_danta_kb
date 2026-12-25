"""Agent-facing library calls that carry the caller with them.

The stdio MCP surface has no idea who is asking — an MCP server sees a process, not a chat — so
it can only ever mean "the local operator". A chat adapter therefore cannot go through it when
the answer depends on who asked. This module is the other door: the adapter posts the platform,
room and user of the message it is answering, the call binds that identity into the kb plugin's
session for the duration of one request, and the plugin's own tools resolve access exactly the
way they do for a locally bound caller (see ``caller_scope`` in ``plugins/kb``).

The rendering is the plugin's too: ``tool_kb_search`` / ``tool_kb_read`` / ``tool_kb_collections``
produce the text the model reads, so a book listed here is a book a search can reach, and the
citation/scope notes stay in one place instead of being re-invented per adapter.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from . import members

CALLER_FIELDS = ("platform", "chat_type", "user_id", "chat_id")
CHAT_TYPES = ("private", "group", "guild")


class AgentError(Exception):
    """Bad request from an adapter; the HTTP layer maps ``code`` to a status."""

    def __init__(self, message: str, *, code: str = "bad_request"):
        super().__init__(message)
        self.code = code


# ---------------------------------------------------------------------- caller


def normalize_caller(payload: Any) -> dict[str, str]:
    """Validate one ``caller`` object. ``chat_id`` defaults to the user for a private chat."""
    if not isinstance(payload, dict):
        raise AgentError("caller 必须是对象")
    who = {key: str(payload.get(key) or "").strip() for key in CALLER_FIELDS}
    if not who["platform"]:
        raise AgentError("caller.platform 不能为空")
    if who["chat_type"] not in CHAT_TYPES:
        raise AgentError("caller.chat_type 只能是 private / group / guild")
    if not who["user_id"]:
        raise AgentError("caller.user_id 不能为空")
    who["chat_id"] = who["chat_id"] or who["user_id"]
    return who


def _bind(engine, who: dict[str, str]):
    """Bind the caller for this one call; the caller must reset the token in a ``finally``.

    The kb plugin reads its identity through ``plugins.kb.session`` (contextvars), which is why
    this works in the daemon's HTTP thread without touching global state.
    """
    engine.kb  # registers danta_plugin_kb before submodule imports
    from danta_plugin_kb import session

    return session.bind(
        DANTA_SESSION_PLATFORM=who["platform"],
        DANTA_SESSION_CHAT_TYPE=who["chat_type"],
        DANTA_SESSION_USER_ID=who["user_id"],
        DANTA_SESSION_CHAT_ID=who["chat_id"],
    )


def _reset(token) -> None:
    from danta_plugin_kb import session

    session.reset(token)


def _scope(engine) -> dict:
    from danta_plugin_kb import caller_scope

    try:
        scope = caller_scope(engine.config)
    except Exception:
        scope = {"admin": False, "visible": [], "notes": "", "notes_source": ""}
    return {
        "admin": bool(scope.get("admin")),
        "visible": list(scope.get("visible") or []),
        "notes": str(scope.get("notes") or ""),
        "notes_source": str(scope.get("notes_source") or ""),
    }


def _args(payload: dict, *names: str) -> dict[str, Any]:
    return {name: payload[name] for name in names if name in payload}


# ----------------------------------------------------------------------- tools


def search(engine, caller: Any, payload: dict | None = None) -> dict[str, Any]:
    """``kb_search`` for a bound caller: same ranking, same rendering, caller-scoped."""
    import danta_plugin_kb as kb

    payload = payload or {}
    who = normalize_caller(caller)
    query = str(payload.get("query") or "").strip()
    if not query:
        raise AgentError("query 不能为空")
    token = _bind(engine, who)
    try:
        text = kb.tool_kb_search(_args(payload, "query", "k", "collections", "collection"))
        return {"ok": True, "text": text, "scope": _scope(engine)}
    finally:
        _reset(token)


def read(engine, caller: Any, payload: dict | None = None) -> dict[str, Any]:
    """``kb_read`` for a bound caller — the doc must be inside that caller's scope.

    ``hit`` is the 1-based index from a previous ``kb_search`` (``[1]``, ``[2]`` …) and is the
    normal way in: the rendering no longer shows doc_id/ordinal, so the adapter has nothing else
    to pass. The pair stays accepted for MCP-style callers that already know a document.
    """
    import danta_plugin_kb as kb

    payload = payload or {}
    who = normalize_caller(caller)
    try:
        index = int(payload.get("hit") or 0)
        doc_id = int(payload.get("doc_id") or 0)
        ordinal = int(payload.get("ordinal") or 0)
        span = max(0, min(4, int(payload.get("span") or 2)))
    except (TypeError, ValueError):
        raise AgentError("hit / doc_id / ordinal / span 得是整数") from None
    if not index and (not doc_id or not ordinal):
        raise AgentError("需要 hit（来自 kb_search 的 [1][2]），或者 doc_id 与 ordinal")
    token = _bind(engine, who)
    try:
        text = kb.tool_kb_read(
            {"hit": index, "doc_id": doc_id, "ordinal": ordinal, "span": span}
        )
        return {"ok": True, "text": text, "scope": _scope(engine)}
    finally:
        _reset(token)


def collections(engine, caller: Any, payload: dict | None = None) -> dict[str, Any]:
    """``kb_collections`` for a bound caller: the inventory of what this caller may read."""
    import danta_plugin_kb as kb

    who = normalize_caller(caller)
    token = _bind(engine, who)
    try:
        # ``collection`` asks about one shelf by name. The default listing skips empty shelves,
        # so without forwarding it a freshly created collection (and the description written for
        # the model) stays unreachable until the first book lands in it.
        text = kb.tool_kb_collections(payload or {})
        return {"ok": True, "text": text, "scope": _scope(engine)}
    finally:
        _reset(token)


def ingest(engine, caller: Any, payload: dict | None = None) -> dict[str, Any]:
    """Add one local file to the library on behalf of a caller that is allowed to upload.

    The adapter downloads the attachment it was sent and hands the temp path here; the file is
    the adapter's to delete afterwards (``engine.ingest`` may keep a copy in ``knowledge/``).
    """
    import danta_plugin_kb as kb

    payload = payload or {}
    who = normalize_caller(caller)
    token = _bind(engine, who)
    try:
        scope = _scope(engine)
        config = engine.config
        try:
            allowed = bool(scope["admin"]) or bool(kb._is_uploader(config, who))
        except Exception:
            allowed = bool(scope["admin"])
        if not allowed:
            raise AgentError("这个账号不在上传名单里", code="forbidden")
        raw = str(payload.get("path") or "").strip()
        if not raw:
            raise AgentError("path 不能为空")
        path = Path(raw).expanduser()
        if not path.is_absolute() or not path.is_file():
            raise AgentError(f"path 必须是存在的绝对文件路径：{raw}")
        result = engine.ingest(str(path), collection=str(payload.get("collection") or ""))
        return {"ok": True, "result": result, "scope": scope}
    finally:
        _reset(token)


def identify(engine, caller: Any, payload: dict | None = None) -> dict[str, Any]:
    """Cache the nickname an adapter saw for this user, so the console can show names.

    Adapters call this on every message (the module only writes when the name actually changed).
    The value is display-only: uploader permissions resolve to openids through ``members.resolve``,
    the same index ``plugins.kb`` uses for ``/kb uploader add <nickname>``.
    """
    payload = payload or {}
    who = normalize_caller(caller)
    return members.record(engine, who, payload.get("name"))
