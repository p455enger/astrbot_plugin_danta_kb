"""daemon 进程管理与 HTTP 探测。

- daemon_url = http://127.0.0.1:<插件 daemon_port>；
- token 在 <home>/.runtime/token（daemon 首次 --serve 时自动生成，0600）；
- 启动方式：插件自己 detached 拉起
  `python -m danta_core --serve --home <home> --host 127.0.0.1 --port <port>`
  （cwd=vendor/danta-core、PYTHONPATH 指向同目录），这样自定义端口能生效
  （danta_core.launcher 的 --start 自启脚本只传 --home，端口固定 8931，不使用）；
- health / status / shutdown 都带 X-Danta-Token 头。
"""

from __future__ import annotations

import json
import os
import subprocess
import time
import urllib.error
import urllib.request
from typing import Any

from .bootstrap import Paths

_LOG_TAIL_LINES = 15


def read_token(paths: Paths) -> str:
    try:
        return paths.token_path.read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def _request(
    url: str,
    *,
    method: str = "GET",
    token: str = "",
    body: dict[str, Any] | None = None,
    timeout: float = 5.0,
) -> tuple[int, dict[str, Any]]:
    data = None
    if body is not None:
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=data, method=method)
    req.add_header("Content-Type", "application/json; charset=utf-8")
    if token:
        req.add_header("X-Danta-Token", token)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", "replace")
            try:
                payload = json.loads(raw)
            except ValueError:
                payload = {"raw": raw[:500]}
            return resp.status, payload if isinstance(payload, dict) else {"raw": raw[:500]}
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", "replace")
        try:
            payload = json.loads(raw)
        except ValueError:
            payload = {"raw": raw[:500]}
        return exc.code, payload if isinstance(payload, dict) else {"raw": raw[:500]}
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        return 0, {"error": {"code": "unreachable", "message": str(getattr(exc, "reason", exc))}}


def health(paths: Paths, timeout: float = 1.5) -> dict[str, Any] | None:
    status, payload = _request(
        paths.daemon_url + "/api/health",
        token=read_token(paths),
        timeout=timeout,
    )
    if status == 200 and payload.get("ok"):
        return payload
    return None


def _log_path(paths: Paths):
    return paths.home / ".runtime" / "daemon.log"


def log_tail(paths: Paths, lines: int = _LOG_TAIL_LINES) -> str:
    try:
        text = _log_path(paths).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    return " | ".join(text.splitlines()[-lines:])


def _popen_detached(cmd: list[str], cwd, env: dict[str, str], log_path) -> subprocess.Popen:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log = open(log_path, "a", encoding="utf-8", errors="replace")
    kwargs = dict(
        cwd=str(cwd),
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=log,
        stderr=subprocess.STDOUT,
        close_fds=True,
    )
    try:
        if os.name == "nt":
            base = 0x00000008 | 0x08000000  # DETACHED_PROCESS | CREATE_NO_WINDOW
            try:
                return subprocess.Popen(cmd, creationflags=base | 0x01000000, **kwargs)
            except OSError:
                return subprocess.Popen(cmd, creationflags=base, **kwargs)
        return subprocess.Popen(cmd, start_new_session=True, **kwargs)
    finally:
        log.close()


def start_daemon(paths: Paths, wait: float = 30.0) -> tuple[bool, str]:
    """用插件 venv 的 Python 直接 detached 启动 vendored daemon，并等待 health 就绪。"""
    cwd = paths.vendor / "danta-core"
    if not (cwd / "danta_core" / "__main__.py").is_file():
        return False, f"vendor 不完整：缺少 {cwd / 'danta_core'}"
    if not paths.venv_python.is_file():
        return False, f"venv 未就绪：{paths.venv_python}"
    if health(paths):
        return True, "daemon 已在运行"

    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    env["DANTA_HOME"] = str(paths.home)
    pkg = str(cwd)
    old = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = pkg + (os.pathsep + old if old else "")
    cmd = [
        str(paths.venv_python),
        "-m",
        "danta_core",
        "--serve",
        "--home",
        str(paths.home),
        "--host",
        "127.0.0.1",
        "--port",
        str(paths.port),
    ]
    try:
        proc = _popen_detached(cmd, cwd, env, _log_path(paths))
    except Exception as exc:
        return False, f"拉起 daemon 进程异常：{exc}"

    deadline = time.time() + max(2.0, wait)
    while time.time() < deadline:
        if proc.poll() is not None:
            # 进程退出了（端口冲突/配置错误等），读日志尾部
            time.sleep(0.2)
            return False, f"daemon 进程退出（code={proc.returncode}）：{log_tail(paths) or '无日志'}"
        if health(paths):
            return True, f"daemon 已启动（pid={proc.pid}）"
        time.sleep(0.3)
    return False, f"daemon {wait:g} 秒内未通过 /api/health 探测（日志 {_log_path(paths)}）：{log_tail(paths)}"


def ensure_daemon(paths: Paths, wait: float = 30.0) -> tuple[bool, str]:
    if health(paths):
        return True, "daemon 已在运行"
    return start_daemon(paths, wait=wait)


def fetch_status(paths: Paths) -> dict[str, Any]:
    """GET /api/status（用于测试与 /danta status）。"""
    status, payload = _request(
        paths.daemon_url + "/api/status",
        token=read_token(paths),
        timeout=10,
    )
    return {"http_status": status, "payload": payload}


def shutdown(paths: Paths, timeout: float = 10.0) -> tuple[bool, str]:
    """POST /api/shutdown 停掉 daemon。"""
    status, payload = _request(
        paths.daemon_url + "/api/shutdown",
        method="POST",
        token=read_token(paths),
        body={},
        timeout=timeout,
    )
    if status == 200 and payload.get("ok"):
        return True, "已请求停止"
    return False, f"停止失败：HTTP {status} {json.dumps(payload, ensure_ascii=False)[:300]}"
