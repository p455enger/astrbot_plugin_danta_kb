"""MCP stdio server for danta-core.

Newline-delimited JSON-RPC 2.0, the transport every MCP client speaks: one request per line,
one response per line, notifications get no response. Tool results are JSON text so the model
reads facts (title, page, chunk id), not prose the adapter invented.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Callable

from .engine import DantaEngine

PROTOCOL_VERSION = "2024-11-05"
SERVER_NAME = "danta-core"
AUDIT_TAIL_LINES = 2000
AUDIT_MAX_BYTES = 2 * 1024 * 1024

TOOLS: list[dict[str, Any]] = [
    {
        "name": "kb_search",
        "description": (
            "在本地书库里检索。返回命中片段、书名、页码/块号与 doc_id。"
            "回答时必须写清书名与页码/块号；资料里没有就直说，不要用常识补。"
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "检索词或原话"},
                "k": {"type": "integer", "description": "返回几条，默认 6，最多 12"},
                "collections": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "限定集合，空表示全部可见集合",
                },
            },
            "required": ["query"],
        },
    },
    {
        "name": "kb_read",
        "description": "读出某段命中前后各若干块，用于把引文补完整。doc_id 与 ordinal 来自 kb_search。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "doc_id": {"type": "integer"},
                "ordinal": {"type": "integer"},
                "span": {"type": "integer", "description": "前后各读几块，默认 2，最大 4"},
            },
            "required": ["doc_id", "ordinal"],
        },
    },
    {
        "name": "kb_collections",
        "description": "列出书库里的集合、文档数、字符数与可见性。",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "kb_ingest",
        "description": "把一个本地文件入库（PDF/EPUB/TXT/MD/DOCX/HTML）。返回入库结果或跳过原因。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "绝对路径"},
                "collection": {"type": "string", "description": "目标集合，空则用默认上传集合"},
            },
            "required": ["path"],
        },
    },
    {
        "name": "kb_status",
        "description": "书库状态：文档数、块数、待嵌入、嵌入模型与库文件位置。",
        "inputSchema": {"type": "object", "properties": {}},
    },
]


def _policy_path(engine) -> Path:
    return Path(engine.home) / ".runtime" / "mcp-tools.json"


def _audit_path(engine) -> Path:
    return Path(engine.home) / "logs" / "mcp-calls.jsonl"


def load_policy(engine) -> dict[str, Any]:
    """Read <home>/.runtime/mcp-tools.json; a missing or broken file means "all tools on"."""
    try:
        data = json.loads(_policy_path(engine).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"disabled": [], "updated_at": 0.0}
    return {"disabled": [str(name) for name in (data.get("disabled") or []) if str(name)],
            "updated_at": float(data.get("updated_at") or 0.0)}


def enabled_tools(engine) -> list[dict[str, Any]]:
    disabled = set(load_policy(engine)["disabled"])
    return [tool for tool in TOOLS if tool["name"] not in disabled]


def _summarize(args: dict[str, Any]) -> str:
    text = json.dumps(args, ensure_ascii=False, sort_keys=True)
    return text if len(text) <= 200 else text[:199] + "…"


def record_call(engine, tool: str, ok: bool, ms: float, error: str = "",
                args: dict[str, Any] | None = None) -> None:
    """Append one line to <home>/logs/mcp-calls.jsonl, rotating by size.

    Every tool call lands here — the 服务 page is the only reader. A failing audit write must
    never break the tool call itself, so OSError is swallowed.
    """
    row = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "tool": tool, "ok": bool(ok),
           "ms": round(ms, 1), "error": error, "args": _summarize(args or {})}
    path = _audit_path(engine)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists() and path.stat().st_size > AUDIT_MAX_BYTES:
            lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
            path.write_text("\n".join(lines[-AUDIT_TAIL_LINES:]) + "\n", encoding="utf-8")
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    except OSError:
        pass


class MCPHandler:
    def __init__(self, engine: DantaEngine):
        self.engine = engine
        self._tools: dict[str, Callable[[dict[str, Any]], Any]] = {
            "kb_search": self._search,
            "kb_read": self._read,
            "kb_collections": self._collections,
            "kb_ingest": self._ingest,
            "kb_status": self._status,
        }

    def handle(self, message: dict[str, Any]) -> dict[str, Any] | None:
        method = message.get("method")
        msg_id = message.get("id")
        if method is None:
            return None
        if msg_id is None and str(method).startswith("notifications/"):
            return None
        try:
            if method == "initialize":
                result = {
                    "protocolVersion": PROTOCOL_VERSION,
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": {"name": SERVER_NAME, "version": self.engine.status()["version"]},
                }
            elif method == "ping":
                result = {}
            elif method == "tools/list":
                result = {"tools": enabled_tools(self.engine)}
            elif method == "tools/call":
                result = self._call(message.get("params") or {})
            else:
                return _error(msg_id, -32601, f"unsupported method: {method}")
            return {"jsonrpc": "2.0", "id": msg_id, "result": result}
        except Exception as exc:
            return _error(msg_id, -32000, f"{type(exc).__name__}: {exc}")

    # -- tools --------------------------------------------------------------

    def _call(self, params: dict[str, Any]) -> dict[str, Any]:
        name = str(params.get("name") or "")
        args = params.get("arguments") or {}
        handler = self._tools.get(name)
        if handler is None:
            raise ValueError(f"unknown tool: {name}")
        if name in load_policy(self.engine)["disabled"]:
            record_call(self.engine, name, False, 0.0, "工具已禁用", args)
            raise ValueError(f"工具已禁用：{name}（在后台「服务」页打开）")
        started = time.perf_counter()
        try:
            value = handler(args)
        except Exception as exc:
            record_call(self.engine, name, False, (time.perf_counter() - started) * 1000.0,
                        f"{type(exc).__name__}: {exc}", args)
            raise
        record_call(self.engine, name, True, (time.perf_counter() - started) * 1000.0, "", args)
        text = json.dumps(value, ensure_ascii=False, indent=1)
        return {"content": [{"type": "text", "text": text}], "isError": False}

    def _search(self, args: dict[str, Any]) -> dict[str, Any]:
        return self.engine.search(
            str(args.get("query") or ""),
            k=int(args.get("k") or 6),
            collections=[str(c) for c in (args.get("collections") or [])],
        )

    def _read(self, args: dict[str, Any]) -> dict[str, Any]:
        return self.engine.read(
            int(args.get("doc_id") or 0),
            int(args.get("ordinal") or 0),
            span=int(args.get("span") or 2),
        )

    def _collections(self, args: dict[str, Any]) -> list[dict[str, Any]]:
        return self.engine.collections()

    def _ingest(self, args: dict[str, Any]) -> dict[str, Any]:
        return self.engine.ingest(str(args.get("path") or ""), collection=str(args.get("collection") or ""))

    def _status(self, args: dict[str, Any]) -> dict[str, Any]:
        return self.engine.status()


def _error(msg_id: Any, code: int, message: str) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": msg_id, "error": {"code": code, "message": message}}


def serve_stdio(engine: DantaEngine) -> None:
    handler = MCPHandler(engine)
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            message = json.loads(line)
        except Exception:
            sys.stdout.write(json.dumps(_error(None, -32700, "parse error"), ensure_ascii=False) + "\n")
            sys.stdout.flush()
            continue
        response = handler.handle(message)
        if response is not None:
            sys.stdout.write(json.dumps(response, ensure_ascii=False) + "\n")
            sys.stdout.flush()
