"""Runtime files of the local danta-core daemon: token, pid, log, health probe.

The daemon listens on loopback only, but "loopback" is still reachable by every local process,
so it always runs with a token. The token lives beside the data (``<home>/.runtime/token``,
created on first use) and the stdio proxy reads the same file — no secret in config.yaml, no
secret on the command line where a process list would expose it.
"""

from __future__ import annotations

import json
import os
import secrets
import urllib.error
import urllib.request
from pathlib import Path

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8931
_RUNTIME = ".runtime"


def clean_no_proxy(value: str) -> str:
    """Drop the square brackets around IPv6 entries in ``NO_PROXY``.

    httpx turns every ``NO_PROXY`` entry into a URL pattern; ``[::1]`` becomes
    ``all://*[::1]``, which its parser rejects with ``InvalidURL: Invalid port: ':1]'``
    before a single byte is sent. Proxy clients commonly write that bracketed form into the
    shell environment, and the daemon then reports "嵌入失败" for an embedding endpoint that
    is actually healthy — so the value is cleaned instead of trusted.
    """
    items = [item.strip() for item in str(value or "").split(",")]
    cleaned = [item[1:-1] if item.startswith("[") and item.endswith("]") else item
               for item in items if item]
    return ",".join(dict.fromkeys(cleaned))


def sanitize_proxy_env() -> None:
    """Rewrite inherited ``NO_PROXY`` (any case variant) in place; empty values are dropped."""
    for key in [key for key in os.environ if key.lower() == "no_proxy"]:
        cleaned = clean_no_proxy(os.environ[key])
        if cleaned:
            os.environ[key] = cleaned
        else:
            del os.environ[key]


def runtime_dir(home: str | os.PathLike) -> Path:
    path = Path(home) / _RUNTIME
    path.mkdir(parents=True, exist_ok=True)
    return path


def token_path(home: str | os.PathLike) -> Path:
    return runtime_dir(home) / "token"


def ensure_token(home: str | os.PathLike) -> str:
    """Create the token once, atomically: concurrent daemon starts must agree on one token."""
    path = token_path(home)
    for _ in range(4):
        if path.is_file():
            text = path.read_text(encoding="utf-8").strip()
            if text:
                return text
        token = secrets.token_hex(16)
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError:
            continue
        try:
            os.write(fd, (token + "\n").encode("utf-8"))
        finally:
            os.close(fd)
        return token
    return load_token(home)


def load_token(home: str | os.PathLike) -> str:
    path = token_path(home)
    try:
        return path.read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def pid_path(home: str | os.PathLike) -> Path:
    return runtime_dir(home) / "daemon.pid"


def log_path(home: str | os.PathLike) -> Path:
    return runtime_dir(home) / "daemon.log"


def read_pid(home: str | os.PathLike) -> int:
    try:
        return int(pid_path(home).read_text(encoding="utf-8").strip() or 0)
    except (OSError, ValueError):
        return 0


def write_pid(home: str | os.PathLike, pid: int | None = None) -> None:
    pid_path(home).write_text(f"{pid or os.getpid()}\n", encoding="utf-8")


def clear_pid(home: str | os.PathLike) -> None:
    try:
        pid_path(home).unlink()
    except OSError:
        pass


def health(home: str | os.PathLike, *, host: str = DEFAULT_HOST, port: int = DEFAULT_PORT,
           timeout: float = 1.5) -> dict | None:
    """The daemon's health payload, or None when nothing answers *this* service."""
    url = f"http://{host}:{port}/api/health"
    request = urllib.request.Request(url)
    token = load_token(home)
    if token:
        request.add_header("X-Danta-Token", token)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = json.loads(response.read().decode("utf-8"))
        return payload if payload.get("ok") else None
    except (urllib.error.URLError, OSError, ValueError):
        return None


def request_json(method: str, path: str, *, host: str = DEFAULT_HOST, port: int = DEFAULT_PORT,
                 token: str = "", body: dict | None = None, timeout: float = 120.0) -> dict:
    """One JSON call against the daemon. Raises RuntimeError with the server's message."""
    url = f"http://{host}:{port}{path}"
    data = None if body is None else json.dumps(body, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(url, data=data, method=method)
    request.add_header("Content-Type", "application/json; charset=utf-8")
    if token:
        request.add_header("X-Danta-Token", token)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", "replace")
        try:
            message = json.loads(raw)["error"]["message"]
        except Exception:
            message = raw or f"HTTP {exc.code}"
        raise RuntimeError(message) from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"danta-core daemon 不可达（{host}:{port}）：{exc.reason}") from exc
