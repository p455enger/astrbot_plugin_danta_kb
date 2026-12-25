"""MCP stdio proxy: the transport DSH spawns, forwarding to the local daemon.

Spawning a fresh Python process per chat session is cheap; rebuilding the vector matrix per
process is not. DSH keeps the stdio contract — one JSON-RPC line in, one line out — and the
daemon behind it owns the library (one process, one matrix, one writer lock).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from .http import DEFAULT_HOST, DEFAULT_PORT
from .launcher import ensure_daemon
from .runtime import load_token, request_json


class RemoteEngine:
    """The read/write surface ``MCPHandler`` expects, backed by ``/api/*`` over loopback."""

    def __init__(self, home: str | os.PathLike, *, host: str = DEFAULT_HOST,
                 port: int = DEFAULT_PORT, token: str = ""):
        self.home = Path(home).expanduser().resolve()
        self.host = host
        self.port = port
        self.token = token or load_token(self.home)

    def _get(self, path: str, **params: str | int) -> dict[str, Any]:
        query = "&".join(f"{key}={_quote(value)}" for key, value in params.items())
        return request_json("GET", f"{path}?{query}" if query else path,
                            host=self.host, port=self.port, token=self.token)

    def _post(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        return request_json("POST", path, host=self.host, port=self.port,
                            token=self.token, body=body)

    def status(self) -> dict[str, Any]:
        return self._get("/api/status")

    def collections(self) -> list[dict[str, Any]]:
        return list(self._get("/api/collections").get("collections") or [])

    def search(self, query: str, *, k: int = 6, collections: list[str] | None = None,
               admin: bool = True) -> dict[str, Any]:
        return self._get("/api/search", q=query, k=max(1, min(int(k or 6), 12)),
                         collections=",".join(collections or []), admin="1" if admin else "0")

    def read(self, doc_id: int, ordinal: int, span: int = 2) -> dict[str, Any]:
        return self._get("/api/read", doc_id=int(doc_id), ordinal=int(ordinal),
                         span=max(0, min(int(span), 4)))

    def ingest(self, path: str, *, collection: str = "", on_duplicate: str = "skip") -> dict[str, Any]:
        return self._post("/api/ingest", {"path": path, "collection": collection,
                                          "on_duplicate": on_duplicate})


def _quote(value: str | int) -> str:
    from urllib.parse import quote

    return quote(str(value), safe="")


def serve_proxy(home: str | os.PathLike, *, host: str = DEFAULT_HOST, port: int = DEFAULT_PORT,
                wait: float = 20.0) -> None:
    """Ensure the daemon is up, then speak MCP on stdio until the client closes the pipe."""
    from .mcp import serve_stdio

    payload, error = ensure_daemon(home, host=host, port=port, wait=wait)
    if not payload:
        raise SystemExit(f"danta-core: {error}")
    serve_stdio(RemoteEngine(home, host=host, port=port))
