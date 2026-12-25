"""OCR 后端环境管理。

- MinerU 4.2.3 的 `mineru parse` 只是客户端，使用前必须有本地常驻的 `mineru server`
  （否则报 "Local mineru server is not running"）；这里负责探测与按需启动。
- PaddleOCR 走独立 venv（默认 plugin_data/paddle-venv），避免 paddlepaddle 与书库 venv 依赖冲突；
  安装体量约 700 MB，本机阶段先不装，需要 paddle / auto 后端时再调用。
- tesseract 不再作为插件支持的后端：ocr_backend 只接受 mineru / paddle / auto。
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

from .bootstrap import Paths


def _run(cmd: list[str], timeout: float = 60.0, env: dict[str, str] | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        env=env,
    )


def mineru_server_running(exe: str, timeout: float = 15.0) -> tuple[bool, str]:
    """`mineru server status` 是否显示运行中。"""
    if not exe:
        return False, "未配置 MinerU 可执行文件"
    try:
        proc = _run([exe, "server", "status"], timeout=timeout)
    except Exception as exc:
        return False, f"mineru server status 调用失败：{exc}"
    text = (proc.stdout or "") + "\n" + (proc.stderr or "")
    low = text.lower()
    running = "running" in low and "not running" not in low
    return running, text.strip()[:400]


def ensure_mineru_server(
    exe: str,
    *,
    model_source: str = "modelscope",
    start_timeout: float = 120.0,
) -> tuple[bool, str]:
    """确保本地 MinerU server 在跑；不在就 `mineru server start` 并复核。"""
    if not exe or not Path(exe).is_file():
        return False, f"未找到 MinerU 可执行文件（{exe or '空'}）"
    running, detail = mineru_server_running(exe)
    if running:
        return True, "MinerU server 已在运行"

    env = dict(os.environ)
    if model_source:
        env["MINERU_MODEL_SOURCE"] = model_source
    try:
        # 不能用管道捕获输出：mineru server start 拉起的后台服务会继承 stdout/stderr 管道，
        # subprocess.run 会一直等到管道关闭（直到超时）。直接丢 DEVNULL，用 status 复核即可。
        proc = subprocess.run(
            [exe, "server", "start"],
            timeout=start_timeout,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except Exception as exc:
        return False, f"mineru server start 失败：{exc}"
    if proc.returncode != 0:
        return False, f"mineru server start 返回 {proc.returncode}：{detail}"

    deadline = time.time() + min(180.0, max(60.0, start_timeout))
    while time.time() < deadline:
        running, _ = mineru_server_running(exe)
        if running:
            return True, "MinerU server 已启动"
        time.sleep(0.5)
    return False, "mineru server start 已返回，但 60 秒内 status 仍未显示运行中"


def ensure_paddle_venv(
    paths: Paths,
    pip_index_url: str = "",
    *,
    timeout: float = 1800.0,
) -> tuple[bool, str]:
    """建 paddle-venv 并安装 paddleocr + paddlepaddle<3.3（可选，体积约 700 MB）。"""
    venv = paths.paddle_venv
    py = paths.paddle_python
    if not py.is_file():
        try:
            proc = _run([sys.executable, "-m", "venv", str(venv)], timeout=300)
        except Exception as exc:
            return False, f"创建 paddle-venv 失败：{exc}"
        if proc.returncode != 0 or not py.is_file():
            tail = ((proc.stderr or proc.stdout or "").strip())[-400:]
            return False, f"创建 paddle-venv 失败（code={proc.returncode}）：{tail}"

    marker = venv / ".danta_paddle.json"
    if marker.is_file():
        try:
            import json

            data = json.loads(marker.read_text(encoding="utf-8"))
            if data.get("ok"):
                return True, "paddle-venv 已就绪"
        except Exception:
            pass

    cmd = [
        str(py),
        "-m",
        "pip",
        "install",
        "--disable-pip-version-check",
        "--no-input",
        "paddleocr",
        "paddlepaddle<3.3",
    ]
    if pip_index_url.strip():
        cmd += ["-i", pip_index_url.strip()]
    try:
        proc = _run(cmd, timeout=timeout)
    except Exception as exc:
        return False, f"paddleocr 安装异常：{exc}"
    if proc.returncode != 0:
        tail = ((proc.stderr or proc.stdout or "").strip())[-500:]
        return False, f"paddleocr 安装失败（code={proc.returncode}）：{tail}"
    try:
        import json

        marker.write_text(
            json.dumps({"ok": True, "installed_at": time.strftime("%Y-%m-%d %H:%M:%S")}, ensure_ascii=False),
            encoding="utf-8",
        )
    except OSError:
        pass
    return True, "paddle-venv 依赖安装完成"
