"""Per-request collection visibility for the web panel.

The panel can be opened by remote accounts limited to a whitelist of collections. Threading a
``collections`` parameter through every admin/reading/backup function would touch a dozen
signatures and every caller; instead the HTTP layer binds the request's visible set into a
ContextVar, and the modules that read or write docs consult it.

Contract:

- ``bind(None)`` means "no restriction" (owner, daemon token, CLI/MCP paths). Nothing filters.
- ``bind(collections)`` means the request may only see those collection names. An empty set means
  "nothing visible", which is different from unrestricted and must not be treated as "no filter".
- The ContextVar is per-thread/per-task; ``reset(token)`` in a ``finally`` keeps requests isolated.
"""

from __future__ import annotations

from contextvars import ContextVar, Token
from typing import Any, Iterable

_visible: ContextVar[frozenset[str] | None] = ContextVar("danta_scope_visible", default=None)
_account: ContextVar[str] = ContextVar("danta_scope_account", default="")
_hidden: ContextVar[frozenset[str]] = ContextVar("danta_scope_hidden", default=frozenset())
_default: ContextVar[bool] = ContextVar("danta_scope_default", default=False)


def bind(collections: Iterable[str] | None, *, account: str = "",
         hidden: Iterable[str] = (), default: bool = False) -> tuple[Token, ...]:
    """Bind this request's visible collections (``None`` = unrestricted).

    ``hidden`` names are refused even for an account whose whitelist is ``None`` (it may still
    upload into a brand-new collection, but never into a privacy collection). ``default`` marks
    an account with no whitelist, so writes into collections it cannot see yet are allowed.
    """
    value = None if collections is None else frozenset(str(name) for name in collections)
    return (_visible.set(value),
            _account.set(str(account or "")),
            _hidden.set(frozenset(str(name) for name in hidden)),
            _default.set(bool(default)))


def reset(tokens: tuple[Token, ...]) -> None:
    for name, token in zip(("_visible", "_account", "_hidden", "_default"), tokens):
        globals()[name].reset(token)


def visible() -> frozenset[str] | None:
    """The visible collection names, or ``None`` when this request is unrestricted."""
    return _visible.get()


def restricted() -> bool:
    return _visible.get() is not None


def account() -> str:
    """The logged-in account name (``""`` for token/disabled/CLI)."""
    return _account.get()


def allows(collection: Any) -> bool:
    name = str(collection or "")
    if name and name in _hidden.get():
        return False
    current = _visible.get()
    return current is None or name in current


def allows_write(collection: Any) -> bool:
    """Whether this account may write into ``collection``.

    A whitelisted account is limited to its whitelist (plus the uncategorised bucket). An account
    without a whitelist sees every non-hidden collection and may also upload into a collection that
    does not exist yet, so the name is not rejected merely because it is not in the snapshot.
    """
    name = str(collection or "")
    if name and name in _hidden.get():
        return False
    current = _visible.get()
    if current is None or _default.get():
        return True
    return name in current or name == ""


def filter_rows(rows: Iterable[dict], *, key: str = "collection") -> list[dict]:
    current = _visible.get()
    if current is None:
        return list(rows)
    return [row for row in rows if str(row.get(key) or "") in current]


def effective(requested: Iterable[str] = ()) -> list[str] | None:
    """The collection filter to hand to a query: ``None`` when unrestricted.

    ``requested`` is the caller's own filter (e.g. the panel checkbox). A restricted request may
    only narrow it; an empty requested list becomes the full visible set.
    """
    current = _visible.get()
    if current is None:
        return [str(item) for item in requested if str(item).strip()] or None
    wanted = [str(item) for item in requested if str(item).strip()]
    if not wanted:
        return sorted(current)
    return [name for name in wanted if name in current]
