"""HTTP JSON surface for danta-core.

Standard library only: the service must start on a bare Python with just the kb engine's own
dependencies, not on whatever web framework a plugin happens to bundle.
"""

from __future__ import annotations

import json
import os
import re
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, quote, unquote, urlparse

from . import admin as admin_mod
from . import auth as auth_mod
from . import onboard as onboard_mod
from . import ocr_remote as ocr_remote_mod
from . import privacy as privacy_mod
from . import scope as scope_mod
from . import trans as trans_mod
from . import trans_files as trans_files_mod
from .engine import DantaEngine
from .runtime import clear_pid, runtime_dir, write_pid

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8931
STARTED_FILENAME = "daemon.started"

# 五期后台模块（control/reading/service/backup/auth）全部惰性加载：某个模块缺失时只有它自己的
# 路由返回 500，daemon 不会因为新功能没落地而起不来。
_STATUS_BY_CODE = {
    "bad_request": 400, "bad_json": 400, "bad_credentials": 401, "unauthorized": 401,
    "forbidden": 403, "password_change_required": 403, "not_found": 404, "conflict": 409,
    "too_large": 413, "too_many_attempts": 429, "quota": 429,
    "internal": 500, "search_failed": 502, "no_space": 507,
}

# 每个 JSON 路由要求的能力（见 auth.CAPS_ALL）。None = 登录即可；开放路由在拦截器更早处放行。
# 角色本身不再出现在网关里：要 editor 的功能查 library.write，要 owner 的查 privacy。
_CAP_GET = {
    "/api/status": "library.read",
    "/api/collections": "library.read",
    "/api/search": "library.read",
    "/api/read": "library.read",
    "/api/files": "library.read",
    "/api/admin/overview": "library.read",
    "/api/admin/library": "library.read",
    "/api/admin/collections": "library.read",
    "/api/admin/categories": "library.read",
    "/api/admin/uploads": "library.read",
    "/api/admin/ocr-langs": "library.upload",
    "/api/admin/ocr-tasks": "library.upload",
    "/api/admin/maintenance": "maintenance",
    "/api/admin/config": "config.read",
    "/api/admin/config/backups": "config.read",
    "/api/admin/config/diff": "privacy",
    "/api/admin/service": "service",
    "/api/admin/mcp": "service",
    "/api/admin/service/log": "privacy",
    "/api/admin/mcp/audit": "privacy",
    "/api/admin/members": "privacy",
    "/api/admin/uploaders": "privacy",
    "/api/admin/audit": "privacy",
    "/api/admin/backups": "backup",
    "/api/admin/backups/jobs": "backup",
    "/api/admin/uploads/scan": "backup",
    "/api/admin/export/library": "export",
}

_CAP_POST = {
    "/api/auth/user": "accounts",
    "/api/ingest": "library.upload",
    "/api/files/record": "library.read",
    "/api/files/mark": "library.read",
    "/api/admin/library": "library.write",
    "/api/admin/collection": "collections.write",
    "/api/admin/uploader": "privacy",
    "/api/admin/quota": "privacy",
    "/api/admin/maintenance": "maintenance",
    "/api/admin/config": "config.write",
    "/api/admin/config/rollback": "privacy",
    "/api/admin/service": "service",
    "/api/admin/mcp": "service",
    "/api/admin/backups": "backup",
    "/api/admin/uploads/clean": "backup",
    "/api/admin/uploads/trash/delete": "backup",
    "/api/reload": "service",
    "/api/shutdown": "service",
    "/api/admin/upload": "library.upload",
    "/api/admin/uploads/cancel": "library.upload",
    "/api/admin/ocr-tasks/cancel": "library.upload",
}

_CAP_PREFIX_GET = (("/api/doc/", "library.read"), ("/api/admin/doc/", "library.read"),
                   ("/api/admin/export/doc/", "export"), ("/api/ocr/", "library.upload"),
                   ("/api/trans/", "library.read"))
_CAP_PREFIX_POST = (("/api/agent/", "library.read"), ("/api/ocr/", "library.upload"),
                    ("/api/trans/", "library.write"))

#: 403 文案里的人类可读能力名。
_CAP_LABELS = {
    "library.read": "阅读书库", "library.write": "修改书库", "library.upload": "上传",
    "collections.write": "修改集合", "maintenance": "维护", "export": "导出",
    "config.read": "查看配置", "config.write": "修改配置", "service": "服务控制",
    "backup": "备份", "accounts": "账号管理", "privacy": "本机隐私信息",
}


def _content_disposition(name: Any, fallback: str) -> str:
    """RFC 6266 header: ASCII fallback for old clients, RFC 5987 ``filename*`` for the
    real name. Quotes, backslashes and CR/LF never reach the header."""
    from urllib.parse import quote
    raw = "".join(ch for ch in str(name or "") if ch.isprintable()).strip() or fallback
    raw = raw.replace('"', "_").replace("\\", "_")
    plain = "".join(ch if 32 <= ord(ch) < 127 else "_" for ch in raw) or fallback
    return f'attachment; filename="{plain}"; filename*=UTF-8\'\'{quote(raw, safe="")}'


def _route_capability(path: str, method: str = "GET") -> str | None:
    """The capability a route needs, or None when being signed in is enough."""
    table, prefixes = ((_CAP_GET, _CAP_PREFIX_GET) if method == "GET"
                       else (_CAP_POST, _CAP_PREFIX_POST))
    need = table.get(path)
    if need:
        return need
    for prefix, cap in prefixes:
        if path.startswith(prefix):
            if method == "POST" and path == "/api/agent/ingest":
                return "library.upload"
            return cap
    return None


def _require_caps(ident: dict[str, Any], path: str, method: str) -> tuple[bool, dict[str, Any]]:
    """Gate one request by capability; returns (allowed, ready-to-send error payload)."""
    if ident.get("via") in ("disabled", "missing"):
        # 没有鉴权模块或口令未启用：本机面板保持原行为，能力闸不参与。
        return True, {}
    if ident.get("via") == "cookie" and _adapter_only(path, method):
        return False, _error("forbidden", "这个接口只给适配器用，面板不经过它")
    need = _route_capability(path, method)
    if not need or need in (ident.get("caps") or ()):
        return True, {}
    label = _CAP_LABELS.get(need, need)
    return False, _error("forbidden", f"这个操作需要「{label}」权限")


def _hidden_collections(engine) -> set[str]:
    """Collections no external account may see: chat notes, plus optional extra names."""
    config = getattr(engine, "config", None) or {}
    hidden = {str(config.get("chat_notes_collection") or "群聊记录")}
    extra = config.get("hidden_collections") or ()
    if isinstance(extra, (list, tuple, set)):
        hidden.update(str(item) for item in extra if str(item).strip())
    return hidden


def _known_collections(engine) -> set[str]:
    names: set[str] = set()
    try:
        for row in engine.conn.execute("SELECT name FROM collections"):
            names.add(str(row[0]))
        for row in engine.conn.execute(
                "SELECT DISTINCT collection FROM docs WHERE collection <> ''"):
            names.add(str(row[0]))
    except Exception:  # a fresh DB may not have the tables yet
        return names
    return names


def _visible_collections(app, ident: dict[str, Any] | None) -> frozenset[str] | None:
    """The collection whitelist of this request, or None for an unrestricted identity."""
    if ident is None or ident.get("via") in ("token", "disabled") or privacy_mod.is_owner(ident):
        return None
    hidden = _hidden_collections(app.engine)
    wanted = ident.get("collections")
    if wanted is None:
        return frozenset(name for name in _known_collections(app.engine) if name not in hidden)
    return frozenset(str(name) for name in wanted if str(name) not in hidden)


def _bind_scope(app, ident: dict[str, Any] | None):
    account = ""
    privileged = (ident is None or ident.get("via") in ("token", "disabled")
                  or privacy_mod.is_owner(ident))
    if ident is not None and ident.get("via") == "cookie":
        account = str(ident.get("name") or "")
    visible = _visible_collections(app, ident)
    hidden = () if privileged else _hidden_collections(app.engine)
    default = bool(visible is not None and not privileged
                   and ident.get("collections") is None)
    return scope_mod.bind(visible, account=account, hidden=hidden, default=default)


# Engine-level endpoints the chat adapters call with X-Danta-Token. A browser session has no
# caller identity (openid / group), so those paths must not be reachable with a cookie.
_ADAPTER_ONLY_GET = ("/api/search", "/api/read", "/api/collections", "/api/files")
_ADAPTER_ONLY_GET_PREFIX = ("/api/doc/", "/api/files/")
_ADAPTER_ONLY_POST = ("/api/ingest",)
_ADAPTER_ONLY_POST_PREFIX = ("/api/agent/", "/api/files/")


def _adapter_only(path: str, method: str) -> bool:
    if method == "GET":
        return path in _ADAPTER_ONLY_GET or path.startswith(_ADAPTER_ONLY_GET_PREFIX)
    return path in _ADAPTER_ONLY_POST or path.startswith(_ADAPTER_ONLY_POST_PREFIX)


def _status_for(app, payload: dict[str, Any], ident: dict[str, Any] | None) -> dict[str, Any]:
    """``/api/status`` without the operator's home paths, counted over visible collections."""
    out = dict(payload or {})
    out.pop("home", None)
    out.pop("db", None)
    engine = app.engine
    conn = engine.conn
    visible = scope_mod.visible()
    if visible is None:
        hidden = _hidden_collections(engine)
        names = sorted(name for name in _known_collections(engine) if name not in hidden)
    else:
        names = sorted(visible)
    if names:
        marks = ",".join("?" * len(names))
        docs = int(conn.execute(f"SELECT COUNT(*) FROM docs WHERE collection IN ({marks})",
                                names).fetchone()[0])
        chunks = int(conn.execute(f"SELECT COUNT(*) FROM chunks WHERE collection IN ({marks})",
                                  names).fetchone()[0])
        pending = int(conn.execute(
            f"SELECT COUNT(*) FROM chunks WHERE embedded = 0 AND collection IN ({marks})",
            names).fetchone()[0])
    else:
        docs = chunks = pending = 0
    out.update(docs=docs, chunks=chunks, pending_embeddings=pending, collections=len(names))
    return out


def _redact_get(app, path: str, payload: Any, ident: dict[str, Any] | None) -> Any:
    """Owner-only fields are replaced before a non-owner response leaves the process."""
    if not isinstance(payload, dict):
        return payload
    if path == "/api/status":
        return _status_for(app, payload, ident)
    if path == "/api/admin/overview":
        out = dict(payload)
        if isinstance(out.get("status"), dict):
            out["status"] = _status_for(app, out["status"], ident)
        return out
    if path == "/api/admin/service":
        return privacy_mod.redact_service(payload)
    if path == "/api/admin/mcp":
        return privacy_mod.redact_mcp(payload)
    if path == "/api/admin/config":
        out = dict(payload)
        out["path"] = privacy_mod.REDACTED
        for key in ("values", "raw"):
            if isinstance(out.get(key), dict):
                out[key] = privacy_mod.redact_config(out[key])
        return out
    return payload


def _stage(name: str):
    import importlib

    return importlib.import_module(f"danta_core.{name}")


def _failure(exc: Exception) -> tuple[int, dict[str, Any]]:
    """Map a stage module's ``*Error`` (it carries ``.code``) to an HTTP status and JSON body."""
    code = str(getattr(exc, "code", "") or "")
    status = _STATUS_BY_CODE.get(code)
    if status is None:
        return 500, _error("internal", f"{type(exc).__name__}: {exc}")
    return status, _error(code, str(exc))


def _cookie_value(header: str, name: str) -> str:
    for part in (header or "").split(";"):
        key, _, value = part.strip().partition("=")
        if key == name:
            return value.strip()
    return ""


# 改口令与登录是唯一允许「待改密」账号调用的写接口；其余接口在改密前一律 403。
_MUST_CHANGE_EXEMPT_POST = ("/api/auth/password", "/api/auth/logout")
_MUST_CHANGE_EXEMPT_GET = ("/api/auth/whoami", "/api/auth/status", "/api/health")


def _loopback(peer: str) -> bool:
    return peer in ("127.0.0.1", "::1", "::ffff:127.0.0.1")


def _client_ip(headers, peer: str) -> str:
    """真实来源：直连时是 socket 地址；经 tailscale serve 转发时取 X-Forwarded-For 末项。

    末项是最后一跳代理追加的，客户端自己伪造不了；但只有在 peer 是本机时才可信。
    """
    peer = str(peer or "")
    if _loopback(peer):
        forwarded = str(headers.get("x-forwarded-for") or "")
        last = forwarded.split(",")[-1].strip()
        if last:
            return last
    return peer


def _behind_https(headers) -> bool:
    return str(headers.get("x-forwarded-proto") or "").strip().lower() == "https"


def _cookie_header(headers, name: str, value: str, max_age: int) -> str:
    header = f"{name}={value}; Path=/; HttpOnly; SameSite=Lax; Max-Age={int(max_age)}"
    if _behind_https(headers):
        header += "; Secure"
    return header


def _same_origin(headers, peer: str = "") -> bool:
    """Reject a cross-site POST that carries an Origin; non-browser clients send none.

    Behind `tailscale serve` the browser's Origin is the ts.net name while Host may still be the
    loopback address, so a loopback proxy's X-Forwarded-Host is accepted as an alias.
    """
    origin = str(headers.get("origin") or "").strip()
    if not origin:
        return True
    hosts = [str(headers.get("host") or "").strip()]
    forwarded = str(headers.get("x-forwarded-host") or "").split(",")[-1].strip()
    if forwarded and _loopback(peer):
        hosts.append(forwarded)
    try:
        origin_netloc = urlparse(origin).netloc.lower()
    except ValueError:
        return False
    return any(host and origin_netloc == host.lower() for host in hosts)


def write_started(home, host: str, port: int) -> None:
    """Marker the service tab reads for uptime; rewritten on every daemon start."""
    try:
        path = runtime_dir(home) / STARTED_FILENAME
        path.write_text(json.dumps({"pid": os.getpid(), "started_at": time.time(),
                                    "host": host, "port": port}), encoding="utf-8")
    except OSError:
        pass


def clear_started(home) -> None:
    try:
        path = runtime_dir(home) / STARTED_FILENAME
        if json.loads(path.read_text(encoding="utf-8")).get("pid") == os.getpid():
            path.unlink(missing_ok=True)
    except (OSError, ValueError):
        pass

# Translation panel routes. Kept as plain regexes so the stdlib-only server keeps working on a
# bare Python (no router dependency).
_TRANS_BOOK_RE = re.compile(r"^/api/trans/book/(\d+)(?:/([\w/]+))?$")
_TRANS_TERM_RE = re.compile(r"^/api/trans/term/(\d+)$")
_TRANS_SEGMENT_RE = re.compile(r"^/api/trans/segment/(\d+)/(candidates|decide)$")
_TRANS_STATIC = {"/trans": ("trans.html", "text/html; charset=utf-8"),
                 "/trans.js": ("trans.js", "text/javascript; charset=utf-8"),
                 "/trans.css": ("trans.css", "text/css; charset=utf-8")}


class _Server(ThreadingHTTPServer):
    """Exclusive loopback bind.

    Windows' SO_REUSEADDR lets a second process bind a port that is already listening, so two
    daemons could silently share 8931 and serve different snapshots of the library. Exclusive
    address use makes the second bind fail, which is what single-instance finally means.
    """

    allow_reuse_address = False
    daemon_threads = True

    def server_bind(self) -> None:
        if os.name == "nt":
            try:
                self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            except OSError:
                pass
        super().server_bind()


def _as_bool(value: str | None, default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _tri(value: str | None) -> bool | None:
    """Three-state query flag: absent/empty = "follow the config", 1/true = on, 0/false = off."""
    if value is None or not value.strip():
        return None
    return value.strip().lower() in {"1", "true", "yes", "on"}


class DantaHTTP:
    def __init__(self, engine: DantaEngine, *, token: str = ""):
        self.engine = engine
        self.token = token
        self.stopped = threading.Event()
        self.started_at = time.time()

    def make_server(self, host: str = DEFAULT_HOST, port: int = DEFAULT_PORT) -> ThreadingHTTPServer:
        handler = _make_handler(self)
        server = _Server((host, port), handler)
        server.daemon_threads = True
        return server

    # -- route helpers ------------------------------------------------------

    def dispatch_get(self, path: str, query: dict[str, list[str]],
                     headers: dict[str, str] | None = None,
                     ident: dict[str, Any] | None = None) -> tuple[int, dict[str, Any]]:
        one = lambda key, default="": (query.get(key) or [default])[0]
        if path == "/api/health":
            return 200, {"ok": True, "version": self.engine.status()["version"]}
        if path == "/api/status":
            return 200, self.engine.status()
        if path == "/api/collections":
            return 200, {"collections": self.engine.collections()}
        if path == "/api/search":
            collections = [c for c in one("collections").split(",") if c.strip()]
            return 200, self.engine.search(
                one("q"),
                k=int(one("k", "6") or 6),
                collections=collections,
                admin=_as_bool(one("admin", "1"), True),
            )
        if path == "/api/read":
            return 200, self.engine.read(
                int(one("doc_id", "0") or 0),
                int(one("ordinal", "0") or 0),
                span=int(one("span", "2") or 2),
            )
        if path == "/api/files":
            return 200, {"files": self.engine.ledger.recent(
                platform=one("platform"),
                chat=one("chat"),
                user=one("user"),
                limit=int(one("limit", "10") or 10),
                include_done=_as_bool(one("include_done", "0"), False),
            )}
        if path.startswith("/api/doc/"):
            return self._doc(int(path.rsplit("/", 1)[-1]))
        if path == "/api/admin/overview":
            return 200, admin_mod.overview(self.engine)
        if path == "/api/admin/ocr-langs":
            return 200, admin_mod.ocr_languages(self.engine)
        if path == "/api/admin/ocr-tasks":
            return 200, admin_mod.ocr_remote_status(self.engine)
        if path.startswith("/api/ocr/tasks/") and path.endswith("/source"):
            who = ident if ident is not None else (self.identity(headers or {}) or {})
            task_id = path.split("/")[4]
            try:
                file, name = ocr_remote_mod.source(self.engine, task_id,
                                                   worker=str(who.get("name") or ""))
            except ocr_remote_mod.TaskError as exc:
                return _task_status(exc), _error(exc.code, str(exc))
            return 200, {"_bytes": file.read_bytes(),
                         "_content_type": "application/octet-stream",
                         "_filename": name}
        if path == "/api/admin/library":
            return 200, admin_mod.library_rows(
                self.engine,
                query=one("q"),
                collections=[c for c in one("collections").split(",") if c.strip()],
                kind=one("kind"),
                language=one("language"),
                sort=one("sort", "added"),
                trash=_as_bool(one("trash", "0"), False),
                limit=int(one("limit", "500") or 500),
                offset=int(one("offset", "0") or 0),
            )
        if path == "/api/admin/collections":
            return 200, {"collections": admin_mod.collections(self.engine)}
        if path == "/api/admin/categories":
            return 200, {"categories": admin_mod.categories(self.engine)}
        if path == "/api/admin/uploads":
            return 200, {"jobs": admin_mod.uploads_state()}
        if path == "/api/admin/uploaders":
            return 200, admin_mod.uploaders(self.engine)
        if path == "/api/admin/members":
            return 200, admin_mod.members(self.engine)
        if path == "/api/admin/audit":
            return 200, admin_mod.audit_rows(
                self.engine,
                limit=int(one("limit", "200") or 200),
                event=one("event"),
            )
        if path == "/api/admin/maintenance":
            return 200, admin_mod.maintenance_status(self.engine)

        # ---- ① 配置台
        if path == "/api/admin/config":
            return 200, _stage("control").read_config(self.engine)
        if path == "/api/admin/config/backups":
            return 200, _stage("control").list_backups(self.engine)
        if path == "/api/admin/config/diff":
            return 200, _stage("control").diff(self.engine, one("name"))

        # ---- ② 阅读与试检索
        if path.startswith("/api/admin/doc/"):
            return self._reading_doc(path, query)
        if path == "/api/admin/search":
            return 200, _stage("reading").search_debug(
                self.engine,
                one("q"),
                k=int(one("k", "6") or 6),
                collections=[c for c in one("collections").split(",") if c.strip()],
                rerank=_tri(one("rerank")),
                like_mode=(one("like") or "auto"),
                doc_aggregate=_tri(one("aggregate")),
                with_text=_as_bool(one("text", "1"), True),
            )

        # ---- ③ 服务与 MCP 控制
        if path == "/api/admin/service":
            return 200, _stage("service").info(self.engine)
        if path == "/api/admin/service/log":
            return 200, _stage("service").log_tail(self.engine,
                                                   lines=int(one("lines", "200") or 200))
        if path == "/api/admin/mcp":
            return 200, _stage("service").mcp_policy(self.engine)
        if path == "/api/admin/mcp/audit":
            return 200, _stage("service").mcp_audit(self.engine,
                                                    limit=int(one("limit", "200") or 200))

        # ---- ④ 备份与导出
        if path == "/api/admin/backups":
            return 200, _stage("backup").backups(self.engine)
        if path == "/api/admin/backups/jobs":
            return 200, _stage("backup").jobs(self.engine)
        if path == "/api/admin/uploads/scan":
            return 200, _stage("backup").uploads_scan(
                self.engine, older_than_minutes=int(one("older_than", "60") or 60))
        if path == "/api/admin/export/library":
            return 200, self._as_download(_stage("backup").export_library(
                self.engine,
                q=one("q"),
                collections=[c for c in one("collections").split(",") if c.strip()],
                trash=_as_bool(one("trash", "0"), False),
                fmt=one("fmt", "csv") or "csv",
            ))
        if path.startswith("/api/admin/export/doc/"):
            doc_id = int(path.rsplit("/", 1)[-1])
            return 200, self._as_download(
                _stage("backup").export_doc(self.engine, doc_id, fmt=one("fmt", "md") or "md"))

        # ---- ⑤ 登录与角色（登录前的端点，免身份）
        if path == "/api/auth/status":
            return 200, _stage("auth").status(self.engine)
        if path == "/api/auth/whoami":
            cookie = _cookie_value((headers or {}).get("Cookie", ""), "danta_admin")
            return 200, {"user": _stage("auth").whoami(self.engine, cookie)}

        if path.startswith("/api/trans"):
            try:
                return 200, self._trans_get(path, query)
            except trans_mod.TransError as exc:
                return 400, _error(exc.code, str(exc))
        return 404, _error("not_found", f"没有这个端点：{path}")

    def _trans_get(self, path: str, query: dict[str, list[str]]) -> dict[str, Any]:
        one = lambda key, default="": (query.get(key) or [default])[0]
        match = _TRANS_BOOK_RE.match(path)
        if path == "/api/trans/books":
            return trans_mod.books(self.engine)
        if path == "/api/trans/people":
            return trans_mod.people(self.engine)
        if path == "/api/trans/metrics":
            return trans_mod.metrics(self.engine, days=int(one("days", "30") or 30))
        if path == "/api/trans/calibration":
            return trans_mod.calibration(self.engine, limit=int(one("limit", "30") or 30))
        if match:
            book_id = int(match.group(1))
            sub = match.group(2) or ""
            if sub == "terms":
                return trans_mod.list_terms(self.engine, book_id)
            if sub == "segments":
                risk = one("risk", "")
                return trans_mod.list_segments(
                    self.engine, book_id,
                    chapter=int(one("chapter", "0") or 0),
                    status=one("status", ""),
                    risk=None if risk == "" else _as_bool(risk, True),
                    limit=int(one("limit", "200") or 200),
                    offset=int(one("offset", "0") or 0),
                )
            return trans_mod.book_detail(self.engine, book_id)
        raise trans_mod.TransError(f"没有这个端点：{path}", code="not_found")

    def _trans_post(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        try:
            match = _TRANS_BOOK_RE.match(path)
            term = _TRANS_TERM_RE.match(path)
            seg = _TRANS_SEGMENT_RE.match(path)
            if path == "/api/trans/books":
                return trans_files_mod.import_book(
                    self.engine,
                    str(body.get("path") or ""),
                    title=str(body.get("title") or ""),
                    owner=str(body.get("owner") or ""),
                )
            if term:
                return trans_mod.update_term(
                    self.engine, int(term.group(1)),
                    str(body.get("action") or ""),
                    dst=str(body.get("dst") or ""),
                    note=str(body.get("note") or ""),
                )
            if seg:
                segment_id = int(seg.group(1))
                if seg.group(2) == "candidates":
                    conn = trans_mod.connect(self.engine.home)
                    try:
                        result = trans_mod.generate_segment(
                            self.engine, conn, segment_id,
                            constraint=str(body.get("constraint") or ""))
                    finally:
                        conn.close()
                    return result
                return trans_mod.decide(
                    self.engine, segment_id,
                    str(body.get("decision") or ""),
                    constraint=str(body.get("constraint") or ""),
                    who=str(body.get("who") or body.get("actor") or ""),
                )
            if match:
                book_id = int(match.group(1))
                sub = match.group(2) or ""
                if sub == "owner":
                    return trans_mod.set_owner(self.engine, book_id, str(body.get("openid") or ""))
                if sub == "outline":
                    return trans_mod.save_outline(
                        self.engine, book_id,
                        list(body.get("chapters") or []),
                        order=list(body.get("order") or []),
                    )
                if sub == "terms/extract":
                    return trans_mod.extract_terms(self.engine, book_id)
                if sub == "trial/start":
                    return trans_mod.trial_start(self.engine, book_id)
                if sub == "trial/review":
                    return trans_mod.trial_review(
                        self.engine, book_id,
                        str(body.get("verdict") or ""),
                        note=str(body.get("note") or ""),
                    )
                if sub == "export":
                    return trans_files_mod.export_book(
                        self.engine, book_id, str(body.get("format") or "md"))
            raise trans_mod.TransError(f"没有这个端点：{path}", code="not_found")
        except trans_mod.TransError:
            raise

    def _reading_doc(self, path: str, query: dict[str, list[str]]) -> tuple[int, dict[str, Any]]:
        one = lambda key, default="": (query.get(key) or [default])[0]
        reading = _stage("reading")
        parts = path[len("/api/admin/doc/"):].split("/")
        try:
            doc_id = int(parts[0])
        except ValueError:
            raise reading.ReadingError("doc_id 必须是整数") from None
        if len(parts) == 1:
            return 200, reading.doc_detail(self.engine, doc_id)
        if parts[1] == "chunks":
            return 200, reading.doc_chunks(self.engine, doc_id,
                                           offset=int(one("offset", "0") or 0),
                                           limit=int(one("limit", "20") or 20))
        if parts[1] == "chunk" and len(parts) == 3:
            return 200, reading.chunk_text(self.engine, doc_id, int(parts[2]),
                                           span=int(one("span", "0") or 0))
        return 404, _error("not_found", f"没有这个端点：{path}")

    @staticmethod
    def _as_download(payload: dict[str, Any]) -> dict[str, Any]:
        """Mark a text payload for the handler: written as a file, not as JSON."""
        return {"_raw": payload.get("text", ""),
                "_content_type": payload.get("content_type", "text/plain; charset=utf-8"),
                "_filename": payload.get("filename", "download.txt")}

    def panel_html(self, token: str) -> str:
        """Single-page admin UI; with a token the page calls /api/* without a login.

        登录开启后不再注入 token：页面靠同源 session cookie 调接口，角色由服务端判定。
        """
        path = Path(__file__).with_name("web") / "panel.html"
        return path.read_text(encoding="utf-8").replace("__DANTA_TOKEN__", token)

    def login_html(self) -> str:
        path = Path(__file__).with_name("web") / "login.html"
        return path.read_text(encoding="utf-8")

    def auth_enabled(self) -> bool:
        try:
            return bool(_stage("auth").status(self.engine).get("enabled"))
        except Exception:
            return False

    def identity(self, headers) -> dict[str, Any] | None:
        """Who is calling: daemon token, session cookie, or admin when auth is disabled.

        A password-disabled install still requires the daemon token on JSON APIs; the panel page
        gets it injected, so the browser keeps working while a bare local process does not.
        """
        low = {str(k).lower(): v for k, v in (headers or {}).items()}
        try:
            auth = _stage("auth")
        except Exception:
            # No auth module at all: the panel runs token-less against the local engine, exactly
            # as before. The capability gate skips "missing" callers for the same reason.
            return {"name": "", "role": "admin", "via": "missing", "owner": True, "caps": []}
        try:
            cookie_name = str(auth.status(self.engine).get("cookie_name") or "danta_admin")
        except Exception:
            cookie_name = "danta_admin"
        raw = str(low.get("x-danta-token", "") or "")
        token = raw if self.token and raw == self.token else ""
        if token:
            # Daemon token always means admin; auth.check would compare it to .runtime/token and
            # reject explicit tokens that never reached that file (tests, --token-only setups).
            return {"name": "token", "role": "admin", "via": "token", "owner": True,
                    "caps": sorted(auth.CAPS_ALL)}
        try:
            who = auth.check(self.engine,
                             cookie=_cookie_value(str(low.get("cookie", "") or ""), cookie_name),
                             token=token)
        except Exception as exc:
            if getattr(exc, "code", "") in ("unauthorized", "forbidden", "bad_credentials"):
                return None
            raise
        if who.get("via") == "disabled":
            return None
        return who

    def trans_asset(self, route: str) -> tuple[bytes, str]:
        """Static translation panel assets, read from web/ next to this module."""
        name, ctype = _TRANS_STATIC[route]
        return (Path(__file__).with_name("web") / name).read_bytes(), ctype

    def dispatch_post(self, path: str, body: dict[str, Any],
                      ident: dict[str, Any] | None = None) -> tuple[int, dict[str, Any]]:
        if path == "/api/ocr/tasks/claim":
            who = str((ident or {}).get("name") or body.get("worker") or "")
            try:
                task = ocr_remote_mod.claim(self.engine, worker=who)
            except ocr_remote_mod.TaskError as exc:
                return _task_status(exc), _error(exc.code, str(exc))
            return 200, {"task": task}
        if path.startswith("/api/ocr/tasks/"):
            parts = path.strip("/").split("/")
            # /api/ocr/tasks/<id>/fail|release
            if len(parts) == 5 and parts[4] in ("fail", "release"):
                task_id = parts[3]
                who = str((ident or {}).get("name") or body.get("worker") or "")
                try:
                    if parts[4] == "fail":
                        task = ocr_remote_mod.fail(self.engine, task_id,
                                                   str(body.get("error") or ""), worker=who)
                    else:
                        task = ocr_remote_mod.release(self.engine, task_id, worker=who)
                except ocr_remote_mod.TaskError as exc:
                    return _task_status(exc), _error(exc.code, str(exc))
                return 200, {"ok": True, "task": task}
        if path == "/api/ingest":
            result = self.engine.ingest(
                str(body.get("path") or ""),
                collection=str(body.get("collection") or ""),
                on_duplicate=str(body.get("on_duplicate") or "skip"),
            )
            ledger_id = str(body.get("ledger_id") or "")
            if ledger_id and self.engine.ledger.get(ledger_id) is not None:
                doc_id = result.get("doc_id")
                self.engine.ledger.mark(
                    ledger_id,
                    state="ingested" if doc_id else "handed",
                    doc_id=doc_id,
                    note=str(result.get("reason") or "")[:200],
                )
            return 200, result
        if path == "/api/files/record":
            item = self.engine.ledger.record(
                platform=str(body.get("platform") or ""),
                chat=str(body.get("chat") or ""),
                user=str(body.get("user") or ""),
                name=str(body.get("name") or "文件"),
                size=int(body.get("size") or 0),
                ref=dict(body.get("ref") or {}),
                user_name=str(body.get("user_name") or ""),
                chat_name=str(body.get("chat_name") or ""),
            )
            return 200, {"file": item}
        if path == "/api/files/mark":
            item = self.engine.ledger.mark(
                str(body.get("id") or ""),
                state=str(body.get("state") or ""),
                doc_id=body.get("doc_id"),
                note=str(body.get("note") or ""),
            )
            if item is None:
                return 404, _error("not_found", "没有这条账本记录")
            return 200, {"file": item}
        if path == "/api/admin/uploads/cancel":
            try:
                return 200, admin_mod.cancel_upload(self.engine, str(body.get("id") or ""))
            except (admin_mod.AdminError, ValueError) as exc:
                return _admin_status(exc), _error(getattr(exc, "code", "bad_request"), str(exc))
        if path == "/api/admin/ocr-tasks/cancel":
            try:
                task = ocr_remote_mod.cancel_task(self.engine, str(body.get("id") or ""))
            except ocr_remote_mod.TaskError as exc:
                return _task_status(exc), _error(exc.code, str(exc))
            job_id = str(task.get("job_id") or "")
            if job_id:
                try:
                    admin_mod.cancel_upload(self.engine, job_id)
                except admin_mod.AdminError:
                    pass  # the job may already be gone; the task is cancelled either way
            return 200, {"ok": True, "task": task}
        if path == "/api/admin/library":
            try:
                return 200, admin_mod.library_action(self.engine, body)
            except (admin_mod.AdminError, ValueError) as exc:
                code = getattr(exc, "code", "bad_request")
                return 400, _error(code, str(exc))
        if path == "/api/admin/collection":
            action = str(body.get("action") or "").strip()
            try:
                if action == "create":
                    return 200, admin_mod.collection_create(self.engine, body)
                if action == "update":
                    return 200, admin_mod.collection_update(self.engine, body)
            except (admin_mod.AdminError, ValueError) as exc:
                code = getattr(exc, "code", "bad_request")
                return 400, _error(code, str(exc))
            return 400, _error("bad_request", "action 只能是 create / update")
        if path == "/api/admin/uploader":
            try:
                return 200, admin_mod.set_uploaders(self.engine, body)
            except (admin_mod.AdminError, ValueError) as exc:
                return 400, _error(getattr(exc, "code", "bad_request"), str(exc))
        if path == "/api/admin/quota":
            try:
                return 200, admin_mod.set_quota(self.engine, body)
            except (admin_mod.AdminError, ValueError) as exc:
                return 400, _error(getattr(exc, "code", "bad_request"), str(exc))
        if path == "/api/admin/maintenance":
            try:
                return 200, admin_mod.maintenance_action(self.engine, body)
            except (admin_mod.AdminError, ValueError) as exc:
                return 400, _error(getattr(exc, "code", "bad_request"), str(exc))

        # ---- ⑥ 供聊天适配器携带调用者身份的书库工具（/api/agent/*）
        #
        # 调用方是 AstrBot 这类消息适配器：它按收到的消息把 platform/chat/user 一起发来，
        # 这里把身份绑进 plugins.kb 的 session，再由插件自己的工具判可见范围。stdio MCP 没有
        # 调用者概念，只能代表本机操作者，所以远程聊天不走 MCP 而走这里。
        if path.startswith("/api/agent/"):
            agent = _stage("agent")
            caller = body.get("caller")
            if path == "/api/agent/search":
                return 200, agent.search(self.engine, caller, body)
            if path == "/api/agent/read":
                return 200, agent.read(self.engine, caller, body)
            if path == "/api/agent/collections":
                return 200, agent.collections(self.engine, caller, body)
            if path == "/api/agent/ingest":
                return 200, agent.ingest(self.engine, caller, body)
            if path == "/api/agent/identify":
                return 200, agent.identify(self.engine, caller, body)
            return 404, _error("not_found", f"没有这个端点：{path}")

        # ---- ① 配置台
        if path == "/api/admin/config":
            updates = body.get("updates")
            if not isinstance(updates, dict):
                raise _stage("control").ControlError("updates 必须是对象")
            return 200, _stage("control").write_config(
                self.engine, updates, note=str(body.get("note") or ""))
        if path == "/api/admin/config/rollback":
            return 200, _stage("control").rollback(self.engine, str(body.get("name") or ""))

        # ---- ③ 服务与 MCP 控制
        if path == "/api/admin/service":
            return 200, _stage("service").action(self.engine, body)
        if path == "/api/admin/mcp":
            return 200, _stage("service").set_mcp_policy(self.engine, body)

        # ---- ④ 备份、导出与 uploads 清理
        if path == "/api/admin/backups":
            backup = _stage("backup")
            action = str(body.get("action") or "create")
            if action == "create":
                return 200, backup.create(self.engine, str(body.get("label") or ""))
            if action == "remove":
                return 200, backup.remove(self.engine, str(body.get("name") or ""))
            raise ValueError("action 只能是 create / remove")
        if path == "/api/admin/uploads/clean":
            return 200, _stage("backup").clean_uploads(
                self.engine,
                older_than_minutes=int(body.get("older_than_minutes") or 60),
                dry_run=bool(body.get("dry_run", True)),
            )
        if path == "/api/admin/uploads/trash/delete":
            return 200, _stage("backup").delete_uploads_trash(
                self.engine, str(body.get("name") or ""))

        if path.startswith("/api/trans"):
            try:
                return 200, self._trans_post(path, body)
            except trans_mod.TransError as exc:
                return 400, _error(exc.code, str(exc))
        if path == "/api/reload":
            self.engine.reload_config()
            return 200, {"ok": True}
        if path == "/api/shutdown":
            self.stopped.set()
            return 200, {"ok": True, "stopping": True}
        return 404, _error("not_found", f"没有这个端点：{path}")

    def _doc(self, doc_id: int) -> tuple[int, dict[str, Any]]:
        if doc_id <= 0:
            return 400, _error("bad_request", "doc_id 必须是正整数")
        row = self.engine.conn.execute("SELECT * FROM docs WHERE id = ?", (doc_id,)).fetchone()
        if row is None:
            return 404, _error("not_found", f"没有 doc {doc_id}")
        chunks = self.engine.conn.execute(
            "SELECT COUNT(*) FROM chunks WHERE doc_id = ?", (doc_id,)
        ).fetchone()[0]
        return 200, {
            "id": int(row["id"]),
            "title": row["title"],
            "collection": row["collection"],
            "source": row["source"],
            "source_type": row["source_type"],
            "pages": int(row["pages"] or 0),
            "chars": int(row["chars"] or 0),
            "chunks": int(chunks),
            "added_at": row["added_at"],
        }


def _task_status(exc: Any) -> int:
    return {"not_found": 404, "forbidden": 403, "conflict": 409,
            "too_large": 413, "bad_request": 400}.get(getattr(exc, "code", ""), 400)


def _admin_status(exc: Any) -> int:
    return {"not_found": 404, "forbidden": 403, "conflict": 409,
            "bad_request": 400}.get(getattr(exc, "code", ""), 400)


def _error(code: str, message: str) -> dict[str, Any]:
    return {"error": {"code": code, "message": message}}


def _make_handler(app: DantaHTTP):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args) -> None:  # keep stdout for MCP mode
            if os.environ.get("DANTA_CORE_HTTP_LOG"):
                super().log_message(fmt, *args)

        def _scope_off(self) -> None:
            tokens = getattr(self, "_scope_tokens", None)
            if tokens is not None:
                self._scope_tokens = None
                scope_mod.reset(tokens)

        def _scope_on(self, ident: dict[str, Any] | None) -> None:
            self._scope_off()
            self._scope_tokens = _bind_scope(app, ident)

        def _send(self, status: int, payload: dict[str, Any],
                  headers: dict[str, str] | None = None) -> None:
            self._scope_off()
            if isinstance(payload, dict) and "_bytes" in payload:
                data = bytes(payload.get("_bytes") or b"")
                self.send_response(status)
                self.send_header("Content-Type", str(payload.get("_content_type")
                                                   or "application/octet-stream"))
                self.send_header("Content-Disposition",
                                 _content_disposition(payload.get("_filename"),
                                                      "download.bin"))
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(data)))
                for key, value in (headers or {}).items():
                    self.send_header(key, value)
                self.end_headers()
                self.wfile.write(data)
                return
            if isinstance(payload, dict) and "_raw" in payload:
                data = str(payload.get("_raw") or "").encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", str(payload.get("_content_type")
                                                   or "text/plain; charset=utf-8"))
                self.send_header("Content-Disposition",
                                 _content_disposition(payload.get("_filename"),
                                                      "download.txt"))
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(data)))
                for key, value in (headers or {}).items():
                    self.send_header(key, value)
                self.end_headers()
                self.wfile.write(data)
                return
            data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            for key, value in (headers or {}).items():
                self.send_header(key, value)
            self.end_headers()
            self.wfile.write(data)

        def _html(self, text: str) -> None:
            self._scope_off()
            data = text.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _ident(self) -> dict[str, Any] | None:
            return app.identity({k: v for k, v in self.headers.items()})

        def do_GET(self) -> None:  # noqa: N802 (http.server API)
            parsed = urlparse(self.path)
            if parsed.path in _TRANS_STATIC:
                # The console is not public any more: the translation pages read the same
                # books the panel does, so they need a signed-in account with library.read.
                who = self._ident()
                if who is None:
                    self._send(401, _error("unauthorized", "需要登录：先打开 /login"))
                    return
                if who.get("must_change"):
                    self._send(403, _error("password_change_required",
                                           "临时口令必须先改掉：打开 /panel 会提示"))
                    return
                if "library.read" not in (who.get("caps") or ()):
                    self._send(403, _error("forbidden", "这个操作需要「阅读书库」权限"))
                    return
                self._scope_on(who)
                body, ctype = app.trans_asset(parsed.path)
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if parsed.path == "/api/auth/one-time":
                self._one_time(parse_qs(parsed.query))
                return
            if parsed.path == "/api/onboard/bundle":
                self._bundle(parse_qs(parsed.query))
                return
            if parsed.path == "/login":
                self._html(app.login_html())
                return
            if parsed.path in ("/panel", "/"):
                # 未设口令时保持原行为：页面内注入 daemon token，本机浏览器直开即可。
                # 设了口令后页面不再带 token，改用同源会话 cookie，角色由服务端判定。
                asked = (parse_qs(parsed.query).get("token") or [""])[0]
                if asked and app.token and asked != app.token:
                    self._send(401, _error("unauthorized", "错误的 ?token="))
                    return
                if app.auth_enabled() and not asked and self._ident() is None:
                    self._html(app.login_html())
                    return
                page = app.panel_html(asked or ("" if app.auth_enabled() else app.token))
                # _html lengths the encoded bytes; len(page) is characters and truncated every
                # CJK page by one byte per non-ASCII character.
                self._html(page)
                return
            # 登录前的端点与翻译面板免身份；其余接口要 daemon token 或已登录会话。
            open_path = parsed.path in ("/api/health", "/api/auth/status",
                                        "/api/auth/whoami")
            ident: dict[str, Any] | None = None
            if not open_path:
                ident = self._ident()
                if ident is None:
                    self._send(401, _error("unauthorized", "需要登录：先打开 /login"))
                    return
                if ident.get("must_change") and parsed.path not in _MUST_CHANGE_EXEMPT_GET:
                    self._send(403, _error("password_change_required",
                                           "临时口令必须先改掉：打开 /panel 会提示"))
                    return
                allowed, refusal = _require_caps(ident, parsed.path, "GET")
                if not allowed:
                    self._send(403, refusal)
                    return
                self._scope_on(ident)
            try:
                status, payload = app.dispatch_get(parsed.path, parse_qs(parsed.query),
                                                   {k: v for k, v in self.headers.items()}, ident)
            except Exception as exc:  # a failed query must not kill the server
                status, payload = _failure(exc)
            if status == 200 and ident is not None and not privacy_mod.is_owner(ident):
                try:
                    payload = _redact_get(app, parsed.path, payload, ident)
                except Exception:  # noqa: BLE001 - a redaction bug must not drop the connection
                    status, payload = 500, _error("internal_error", "响应脱敏失败，已拒绝返回")
            self._send(status, payload)

        def _one_time(self, query) -> None:
            """Consume an invite token, drop a session cookie, and land on the panel."""
            token = (query.get("token") or [""])[0]
            try:
                result = onboard_mod.login_once(app.engine, token)
            except onboard_mod.OnboardError as exc:
                self._send(400, _error(exc.code, str(exc)))
                return
            session = result["session"]
            header = _cookie_header(self.headers, auth_mod.COOKIE_NAME,
                                    str(session["cookie"]), int(session["max_age"]))
            self.send_response(302)
            self.send_header("Location", "/panel")
            self.send_header("Set-Cookie", header)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def _bundle(self, query) -> None:
            token = (query.get("token") or [""])[0]
            try:
                bundle, filename = onboard_mod.bundle_for(app.engine, token)
                data = bundle.read_bytes()
            except onboard_mod.OnboardError as exc:
                self._send(400, _error(exc.code, str(exc)))
                return
            except OSError as exc:
                self._send(500, _error("internal_error", f"仓库包读不到：{exc}"))
                return
            self._send(200, {"_bytes": data, "_content_type": "application/zip",
                             "_filename": filename})

        def _upload(self, parsed) -> None:
            """Stream one raw upload body to disk, then hand it to the ingest job queue."""
            query = parse_qs(parsed.query)
            one = lambda key, default="": (query.get(key) or [default])[0]
            raw_name = one("filename") or self.headers.get("X-Danta-Filename") or "上传文件"
            try:
                name = unquote(raw_name)
            except Exception:
                name = "上传文件"
            length = int(self.headers.get("Content-Length") or 0)
            if length <= 0:
                self._send(400, _error("bad_request", "缺少 Content-Length 或文件为空"))
                return
            if length > admin_mod.MAX_UPLOAD_BYTES:
                self._send(413, _error("too_large", "文件超过 2 GB 上限"))
                return
            who = one("who")
            peer = one("peer")
            by_account = False
            if not who:
                # 面板里登录的远程账号上传：按账号名记上传者，不把 openid 名单牵进来。
                current = self._ident() or {}
                if current.get("via") == "cookie" and current.get("name"):
                    who = str(current["name"])
                    by_account = True
                    peer = peer or _client_ip(
                        self.headers,
                        self.client_address[0] if self.client_address else "")
            if who and not by_account:
                try:
                    admin_mod.admit_upload(app.engine, uploader=who, peer=peer, size=length)
                except admin_mod.AdminError as exc:
                    status = {"forbidden": 403, "too_large": 413, "quota": 429}.get(exc.code, 400)
                    self._send(status, _error(exc.code, str(exc)))
                    return
            job_id, path = admin_mod.open_upload(app.engine, name)
            remaining = length
            try:
                with open(path, "wb") as out:
                    while remaining > 0:
                        chunk = self.rfile.read(min(1024 * 1024, remaining))
                        if not chunk:
                            raise OSError("上传中断：连接提前关闭")
                        out.write(chunk)
                        remaining -= len(chunk)
                payload = admin_mod.enqueue_upload(
                    app.engine,
                    job_id=job_id,
                    path=path,
                    name=name,
                    collection=one("collection"),
                    on_duplicate=one("on_duplicate", "skip"),
                    uploader=who,
                    peer=peer,
                    ocr_lang=one("ocr_lang"),
                    ocr_remote=_as_bool(one("ocr_remote", "0"), False),
                )
            except Exception as exc:
                try:
                    path.unlink(missing_ok=True)
                except OSError:
                    pass
                self._send(400, _error("bad_request", f"{type(exc).__name__}: {exc}"))
                return
            self._send(202, payload)

        def _ocr_result(self, path: str, ident: dict[str, Any] | None) -> None:
            """A worker sent the OCR markdown back; hand it to the waiting upload job."""
            parts = path.strip("/").split("/")
            # /api/ocr/tasks/<id>/result
            task_id = parts[3] if len(parts) == 5 else ""
            length = int(self.headers.get("Content-Length") or 0)
            if length <= 0:
                self._send(400, _error("bad_request", "缺少 Content-Length 或文件为空"))
                return
            if length > 200 * 1024 * 1024:
                self._send(413, _error("too_large", "OCR 结果超过 200 MB 上限"))
                return
            data = self.rfile.read(length)
            who = str((ident or {}).get("name") or "")
            try:
                task = ocr_remote_mod.complete(app.engine, task_id, data, worker=who)
            except ocr_remote_mod.TaskError as exc:
                self._send(_task_status(exc), _error(exc.code, str(exc)))
                return
            self._send(200, {"ok": True, "task": task})

        def do_POST(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = parsed.path
            open_path = path in ("/api/auth/login", "/api/auth/logout",
                                 "/api/auth/bootstrap")
            ident: dict[str, Any] | None = None
            if not open_path:
                ident = self._ident()
                if ident is None:
                    self._send(401, _error("unauthorized", "需要登录：先打开 /login"))
                    return
                if ident.get("must_change") and path not in _MUST_CHANGE_EXEMPT_POST:
                    self._send(403, _error("password_change_required",
                                           "先改口令：POST /api/auth/password"))
                    return
                # 按能力放行：editor 拿到的是 library.write 这类能力，owner 才有 privacy。
                allowed, refusal = _require_caps(ident, path, "POST")
                if not allowed:
                    self._send(403, refusal)
                    return
                self._scope_on(ident)
            if path == "/api/admin/upload":
                self._upload(parsed)
                return
            if path.startswith("/api/ocr/tasks/") and path.endswith("/result"):
                self._ocr_result(path, ident)
                return
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(length) if length else b""
            try:
                body = json.loads(raw.decode("utf-8")) if raw else {}
            except Exception:
                self._send(400, _error("bad_json", "请求体不是 JSON"))
                return
            if (path == "/api/admin/config" and ident is not None
                    and not privacy_mod.is_owner(ident)
                    and isinstance(body.get("updates"), dict)
                    and any(key in body["updates"]
                            for key in privacy_mod.hidden_config_keys())):
                self._send(403, _error("forbidden", "这个配置项只有 owner 能改"))
                return
            try:
                if path == "/api/auth/login":
                    if not _same_origin(self.headers, self.client_address[0] if self.client_address else ""):
                        self._send(403, _error("forbidden", "跨站登录请求被拒绝"))
                        return
                    auth = _stage("auth")
                    result = auth.authenticate(
                        app.engine, str(body.get("name") or ""),
                        str(body.get("password") or ""),
                        ip=_client_ip(self.headers,
                                      self.client_address[0] if self.client_address else ""))
                    cookie_name = auth.status(app.engine).get("cookie_name") or "danta_admin"
                    cookie = _cookie_header(self.headers, cookie_name, result["cookie"],
                                            result["max_age"])
                    self._send(200, {"ok": True, "user": result["user"],
                                     "must_change": bool(result.get("must_change"))},
                               headers={"Set-Cookie": cookie})
                    return
                if path == "/api/auth/password":
                    if ident is None:
                        self._send(401, _error("unauthorized", "需要登录"))
                        return
                    if not _same_origin(self.headers, self.client_address[0] if self.client_address else ""):
                        self._send(403, _error("forbidden", "跨站改口令请求被拒绝"))
                        return
                    auth = _stage("auth")
                    result = auth.change_password(
                        app.engine, str(ident.get("name") or ""),
                        str(body.get("old") or body.get("old_password") or ""),
                        str(body.get("new") or body.get("new_password") or ""))
                    cookie_name = auth.status(app.engine).get("cookie_name") or "danta_admin"
                    cookie = _cookie_header(self.headers, cookie_name, result["cookie"],
                                            result["max_age"])
                    self._send(200, {"ok": True, "user": result["user"],
                                     "must_change": bool(result.get("must_change"))},
                               headers={"Set-Cookie": cookie})
                    return
                if path == "/api/auth/logout":
                    cleared = _stage("auth").clear_cookie()
                    if _behind_https(self.headers):
                        cleared += "; Secure"
                    self._send(200, {"ok": True}, headers={"Set-Cookie": cleared})
                    return
                if path == "/api/auth/bootstrap":
                    self._send(200, _stage("auth").bootstrap(
                        app.engine, {k: body[k] for k in ("name", "password") if k in body}))
                    return
                if path == "/api/auth/user":
                    auth = _stage("auth")
                    action = str(body.get("action") or "")
                    payload = {k: body[k] for k in ("name", "password", "role") if k in body}
                    handlers = {
                        "add": auth.add_user,
                        "remove": auth.remove_user,
                        "set_password": auth.set_password,
                        "set_role": auth.set_role,
                        "set_disabled": auth.set_disabled,
                        "set_collections": auth.set_collections,
                    }
                    handler = handlers.get(action)
                    if handler is None:
                        self._send(400, _error(
                            "bad_request",
                            "action 只能是 add / remove / set_password / set_role / "
                            "set_disabled / set_collections"))
                        return
                    if action == "set_disabled":
                        payload["disabled"] = bool(body.get("disabled", True))
                    if action == "set_collections":
                        wanted = body.get("collections")
                        if wanted is not None and not isinstance(wanted, list):
                            self._send(400, _error("bad_request",
                                                   "collections 必须是数组或 null"))
                            return
                        hidden = _hidden_collections(app.engine)
                        blocked = [str(name) for name in (wanted or [])
                                   if str(name) in hidden]
                        if blocked:
                            self._send(400, _error(
                                "bad_request",
                                f"这些集合对非 owner 永远隐藏，不能加入白名单：{blocked}"))
                            return
                        payload["collections"] = wanted
                    self._send(200, handler(app.engine, payload))
                    return
                status, payload = app.dispatch_post(path, body, ident)
            except Exception as exc:
                status, payload = _failure(exc)
            self._send(status, payload)
            if isinstance(payload, dict) and payload.get("daemon") in ("restart", "stop"):
                # 响应已写出；serve() 的 handle_request 循环下一轮就退出。
                app.stopped.set()

    return Handler


def serve(engine: DantaEngine, *, host: str = DEFAULT_HOST, port: int = DEFAULT_PORT,
          token: str = "") -> None:
    app = DantaHTTP(engine, token=token)
    dropped = ocr_remote_mod.prune(engine, admin_mod.live_job_ids())
    if dropped:
        print(f"danta-core: {dropped} 个远程 OCR 任务随上次上传结束而作废", flush=True)
    recovered = admin_mod.resume_uploads(engine)
    if recovered["resumed"] or recovered["adopted"]:
        print(f"danta-core: 重启后继续 {recovered['resumed']} 个上传任务、"
              f"重新排队 {recovered['adopted']} 个残留文件", flush=True)
    try:
        server = app.make_server(host, port)
    except OSError as exc:
        print(f"danta-core: {host}:{port} 绑定失败（{exc}），本进程退出", flush=True)
        return
    server.timeout = 0.5
    write_pid(engine.home)
    write_started(engine.home, host, port)
    print(f"danta-core: http://{host}:{port}  home={engine.home}", flush=True)
    from .autofill import start as start_autofill

    start_autofill(engine)
    try:
        # handle_request() in a loop (not serve_forever) so /api/shutdown can stop this thread's
        # own loop without a second thread calling shutdown() — no self-join deadlock.
        while not app.stopped.is_set():
            server.handle_request()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        clear_started(engine.home)
        clear_pid(engine.home)
        print("danta-core: 已退出", flush=True)
