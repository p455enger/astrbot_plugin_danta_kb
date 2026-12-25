"""Service and MCP control for the admin panel: daemon info, restart/stop, tool policy, audit.

Everything here is a plain function over the daemon's runtime files (``<home>/.runtime`` and
``<home>/logs``); http.py maps ``ServiceError.code`` to a status code and writes the payload.

Restart never kills the daemon from inside its own request handler. A detached helper
(``pythonw -m danta_core --restart-wait ...``) waits for /api/health to disappear and then starts
a fresh daemon, so the HTTP response can still be written before this process exits. Because the
helper runs detached, its stdout has no console to inherit — it is appended to the daemon log.
"""

from __future__ import annotations

import json
import os
import secrets
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from .mcp import TOOLS
from .runtime import (DEFAULT_HOST, DEFAULT_PORT, load_token, log_path, pid_path, read_pid,
                      runtime_dir, token_path)

_RUN_KEY = r"Software\Microsoft\Windows\CurrentVersion\Run"
_RUN_VALUE = "danta-core-daemon"
_STARTED_FILENAME = "daemon.started"
_MCP_TOOLS_FILENAME = "mcp-tools.json"
_AUDIT_REL = Path("logs") / "mcp-calls.jsonl"
_TAIL_BYTES = 256 * 1024


class ServiceError(Exception):
    def __init__(self, message: str, *, code: str = "bad_request"):
        super().__init__(message)
        self.code = code


# ------------------------------------------------------------------ helpers


def _home(engine) -> Path:
    return Path(str(engine.home)).expanduser().resolve()


def _size(path: Path) -> int:
    try:
        return int(path.stat().st_size)
    except OSError:
        return 0


def _mtime(path: Path) -> float:
    try:
        return float(path.stat().st_mtime)
    except OSError:
        return 0.0


def _package_version() -> str:
    try:
        from . import __version__
    except Exception:
        return "0"
    return str(__version__)


def _tail_text(path: Path, max_bytes: int = _TAIL_BYTES) -> str:
    """Last ``max_bytes`` of a text file; the leading partial line is dropped when truncated."""
    try:
        size = path.stat().st_size
        with path.open("rb") as handle:
            handle.seek(max(0, size - max_bytes))
            block = handle.read().decode("utf-8", errors="replace")
    except OSError:
        return ""
    if size > max_bytes and "\n" in block:
        block = block.split("\n", 1)[1]
    return block


def _started_marker(home: Path) -> dict[str, Any]:
    """``daemon.started`` as written by http.write_started: {pid, started_at, host, port}."""
    try:
        raw = (runtime_dir(home) / _STARTED_FILENAME).read_text(encoding="utf-8").strip()
    except OSError:
        return {}
    if not raw:
        return {}
    try:
        payload = json.loads(raw)
    except ValueError:
        try:
            return {"started_at": float(raw)}
        except ValueError:
            return {}
    return payload if isinstance(payload, dict) else {}


def _host_port(marker: dict[str, Any]) -> tuple[str, int]:
    host = str(marker.get("host") or DEFAULT_HOST)
    try:
        port = int(marker.get("port") or DEFAULT_PORT)
    except (TypeError, ValueError):
        port = DEFAULT_PORT
    return host, port


def _started_at(home: Path, marker: dict[str, Any] | None = None) -> float:
    marker = _started_marker(home) if marker is None else marker
    try:
        started_at = float(marker.get("started_at") or 0)
    except (TypeError, ValueError):
        started_at = 0.0
    # Older daemons wrote no marker: the pid file is created at startup, so its mtime stands in.
    return started_at if started_at > 0 else _mtime(pid_path(home))


def _atomic_write(path: Path, text: str, *, mode: int | None = None) -> None:
    """Same-directory temp file + os.replace, so a reader never sees half a token or config."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
        if mode is not None:
            os.chmod(tmp, mode)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _autostart(home: Path) -> dict[str, Any]:
    """Read-only HKCU\\...\\Run lookup; installing/removing is launcher's job."""
    from . import launcher  # launcher imports http, so keep it out of module import time

    value = ""
    installed = False
    winreg = None
    if os.name == "nt":
        import winreg  # noqa: PLC0415 - Windows-only stdlib module
    if winreg is not None:
        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, _RUN_KEY, 0, winreg.KEY_READ) as key:
                raw, _kind = winreg.QueryValueEx(key, _RUN_VALUE)
                value = str(raw or "")
                installed = bool(value)
        except (FileNotFoundError, OSError):
            pass
    return {"installed": installed, "value": value,
            "cmd": str(launcher.daemon_cmd_path(home))}


def _open_log(home: Path):
    path = log_path(home)
    path.parent.mkdir(parents=True, exist_ok=True)
    return open(path, "a", encoding="utf-8", errors="replace")


def _spawn_restart_helper(home: Path) -> int:
    """Detached ``--restart-wait`` helper; returns its pid so the panel can show it."""
    from . import launcher  # lazy: launcher imports http, and service must not import it

    marker = _started_marker(home)
    host, port = _host_port(marker)
    package_dir = Path(__file__).resolve().parents[1]          # .../danta-core
    env = dict(os.environ)
    env["DANTA_HOME"] = str(home)
    env["PYTHONIOENCODING"] = "utf-8"
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(package_dir) + (os.pathsep + existing if existing else "")
    args = [launcher._python_for_daemon(), "-m", "danta_core", "--restart-wait",
            "--home", str(home), "--host", host, "--port", str(port)]
    flags = 0
    if os.name == "nt":
        flags = 0x00000008 | 0x08000000      # DETACHED_PROCESS | CREATE_NO_WINDOW
    try:
        log = _open_log(home)
    except OSError as exc:
        raise ServiceError(f"打不开 daemon 日志：{exc}", code="internal") from exc
    try:
        process = subprocess.Popen(args, cwd=str(home), env=env, stdin=subprocess.DEVNULL,
                                   stdout=log, stderr=subprocess.STDOUT,
                                   creationflags=flags, close_fds=True)
    except OSError as exc:
        raise ServiceError(f"拉起重启辅助进程失败：{exc}", code="internal") from exc
    finally:
        log.close()
    return int(process.pid)


# ------------------------------------------------------------------ service info


def info(engine) -> dict:
    home = _home(engine)
    from . import launcher  # launcher imports http; keep the cycle out of module import time

    marker = _started_marker(home)
    host, port = _host_port(marker)
    base = launcher.daemon_info(home, host=host, port=port)
    pid = int(base.get("pid") or 0) or os.getpid()
    log_file = log_path(home)
    try:
        db = str(engine.kb._db_path(engine.config))
    except Exception:
        db = ""
    token = load_token(home)
    started_at = _started_at(home, marker)
    uptime = max(0, int(time.time() - started_at)) if started_at > 0 else 0
    return {
        "running": True,                    # this endpoint only answers while the daemon runs
        "pid": pid,
        "started_at": started_at,
        "uptime_s": uptime,
        "host": host,
        "port": port,
        "version": str(base.get("version") or _package_version()),
        "home": str(home),
        "db": db,
        "python": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        "executable": sys.executable,
        "log": str(base.get("log") or log_file),
        "log_size": _size(log_file),
        "token": {"set": bool(token), "length": len(token), "path": str(token_path(home))},
        "autostart": _autostart(home),
        "daemon_cmd": str(launcher.daemon_cmd_path(home)),
        "heartbeat": {"pid": read_pid(home), "written_at": _mtime(pid_path(home))},
    }


def log_tail(engine, *, lines: int = 200) -> dict:
    home = _home(engine)
    lines = max(1, min(int(lines or 200), 2000))
    path = log_path(home)
    rows = _tail_text(path).splitlines()[-lines:]
    return {"path": str(path), "size": _size(path), "lines": len(rows), "rows": rows}


# ------------------------------------------------------------------ daemon actions


def action(engine, payload: dict) -> dict:
    payload = payload if isinstance(payload, dict) else {}
    name = str(payload.get("action") or "").strip()
    home = _home(engine)
    if name == "restart":
        helper_pid = _spawn_restart_helper(home)
        return {"ok": True, "restarting": True, "daemon": "restart", "helper_pid": helper_pid}
    if name == "stop":
        # http.py reads ``daemon`` and stops its own request loop; nothing to kill from here.
        return {"ok": True, "stopping": True, "daemon": "stop"}
    if name in ("autostart-install", "autostart-remove"):
        from . import launcher

        try:
            if name == "autostart-install":
                launcher.install_autostart(home)
            else:
                launcher.uninstall_autostart()
        except (ImportError, OSError) as exc:
            raise ServiceError(f"登录自启操作失败：{exc}", code="internal") from exc
        return {"ok": True, "autostart": _autostart(home)}
    if name == "rotate-token":
        token = secrets.token_hex(16)
        try:
            _atomic_write(token_path(home), token + "\n", mode=0o600)
        except OSError as exc:
            raise ServiceError(f"写入新 token 失败：{exc}", code="internal") from exc
        helper_pid = _spawn_restart_helper(home)
        return {"ok": True, "token_length": len(token), "daemon": "restart",
                "restarting": True, "helper_pid": helper_pid}
    raise ServiceError(f"未知服务动作：{name or '(空)'}")


# ------------------------------------------------------------------ MCP policy


def _tools_path(home: Path) -> Path:
    return runtime_dir(home) / _MCP_TOOLS_FILENAME


def _audit_path(home: Path) -> Path:
    return home / _AUDIT_REL


def _audit_row(row: dict[str, Any]) -> dict[str, Any]:
    try:
        ms = int(row.get("ms") or 0)
    except (TypeError, ValueError):
        ms = 0
    error = row.get("error")
    args = row.get("args")
    return {
        "ts": str(row.get("ts") or ""),
        "tool": str(row.get("tool") or ""),
        "ok": bool(row.get("ok")),
        "ms": ms,
        "error": "" if error is None else str(error),
        "args": "" if args is None else str(args),
    }


def _audit_rows(path: Path) -> list[dict[str, Any]]:
    """Rows in file order (oldest first); malformed lines are skipped, never fatal."""
    rows: list[dict[str, Any]] = []
    for line in _tail_text(path).splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row, dict):
            rows.append(_audit_row(row))
    return rows


def _disabled_tools(path: Path) -> set[str]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return set()
    raw = payload.get("disabled") if isinstance(payload, dict) else None
    if not isinstance(raw, list):
        return set()
    return {str(item) for item in raw}


def mcp_policy(engine) -> dict:
    home = _home(engine)
    path = _tools_path(home)
    disabled = _disabled_tools(path)
    tools = []
    for tool in TOOLS:
        name = str(tool.get("name") or "")
        tools.append({"name": name, "description": str(tool.get("description") or ""),
                      "enabled": name not in disabled})
    calls: dict[str, dict[str, Any]] = {}
    for row in _audit_rows(_audit_path(home)):
        name = row["tool"]
        if not name:
            continue
        stat = calls.setdefault(name, {"count": 0, "errors": 0, "last_ts": "", "last_ms": 0})
        stat["count"] += 1
        if not row["ok"]:
            stat["errors"] += 1
        stat["last_ts"] = row["ts"]           # earlier rows are older; the last one wins
        stat["last_ms"] = row["ms"]
    return {"path": str(path), "tools": tools, "audit_path": str(_audit_path(home)),
            "calls": calls}


def set_mcp_policy(engine, payload: dict) -> dict:
    payload = payload if isinstance(payload, dict) else {}
    raw = payload.get("disabled")
    if not isinstance(raw, list):
        raise ServiceError("disabled 必须是工具名列表")
    known = [str(tool.get("name") or "") for tool in TOOLS]
    wanted = [str(item).strip() for item in raw if str(item).strip()]
    unknown = sorted({name for name in wanted if name not in known})
    if unknown:
        raise ServiceError(f"未知工具名：{'、'.join(unknown)}")
    home = _home(engine)
    body = {"disabled": sorted(set(wanted)), "updated_at": time.time()}
    try:
        _atomic_write(_tools_path(home), json.dumps(body, ensure_ascii=False, indent=1))
    except OSError as exc:
        raise ServiceError(f"写入工具开关失败：{exc}", code="internal") from exc
    return mcp_policy(engine)


def mcp_audit(engine, *, limit: int = 200) -> dict:
    limit = max(1, min(int(limit or 200), 2000))
    home = _home(engine)
    path = _audit_path(home)
    rows = _audit_rows(path)
    rows.reverse()
    return {"path": str(path), "total": len(rows), "rows": rows[:limit]}
