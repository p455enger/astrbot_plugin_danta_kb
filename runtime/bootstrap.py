"""首次初始化。

职责：
- 由插件配置与 plugin_data 推导 venv / home / paddle-venv / token 路径；
- 用当前 Python（AstrBot 的解释器）建独立 venv，并按 requirements 哈希决定是否 pip 安装；
- 首次生成 home/config.yaml（plugins.kb 段，OCR 只用 mineru/paddle，不写 tesseract）与
  home/.env（0600，写 SILICONFLOW_API_KEY）；已有 config.yaml 不覆盖。
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class Paths:
    plugin_data: Path
    vendor: Path
    home: Path
    venv: Path
    paddle_venv: Path
    requirements: Path
    port: int

    @property
    def venv_python(self) -> Path:
        if os.name == "nt":
            return self.venv / "Scripts" / "python.exe"
        return self.venv / "bin" / "python"

    @property
    def paddle_python(self) -> Path:
        if os.name == "nt":
            return self.paddle_venv / "Scripts" / "python.exe"
        return self.paddle_venv / "bin" / "python"

    @property
    def token_path(self) -> Path:
        return self.home / ".runtime" / "token"

    @property
    def daemon_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"


def vendor_dir() -> Path:
    return Path(__file__).resolve().parent.parent / "vendor"


def _venv_python(venv: Path) -> Path:
    if os.name == "nt":
        return venv / "Scripts" / "python.exe"
    return venv / "bin" / "python"


def resolve_paths(cfg: dict[str, Any], plugin_data: Path) -> Paths:
    """推导运行路径并确保 home 目录存在。"""
    plugin_data = Path(plugin_data)
    raw_home = str(cfg.get("data_home") or "").strip()
    home = Path(os.path.expanduser(raw_home)) if raw_home else plugin_data / "home"
    home.mkdir(parents=True, exist_ok=True)
    try:
        port = int(cfg.get("daemon_port") or 8931)
    except (TypeError, ValueError):
        port = 8931
    vendor = vendor_dir()
    raw_venv = str(cfg.get("venv_dir") or "").strip()
    venv = Path(os.path.expanduser(raw_venv)) if raw_venv else plugin_data / "venv"
    return Paths(
        plugin_data=plugin_data,
        vendor=vendor,
        home=home,
        venv=venv,
        paddle_venv=plugin_data / "paddle-venv",
        requirements=vendor / "requirements.txt",
        port=port,
    )


def detect_mineru_exe(cfg: dict[str, Any]) -> str:
    """MinerU CLI 路径：插件配置 > 环境变量 MINERU_EXE > PATH > 常见路径。"""
    candidates = [
        str(cfg.get("ocr_mineru_exe") or "").strip(),
        str(os.environ.get("MINERU_EXE") or "").strip(),
    ]
    which = shutil.which("mineru")
    if which:
        candidates.append(which)
    candidates.append(str(Path.home() / "mineru" / ".venv" / "Scripts" / "mineru.exe"))
    local = os.environ.get("LOCALAPPDATA")
    if local:
        candidates.append(str(Path(local) / "Programs" / "MinerU" / "mineru.exe"))
    for raw in candidates:
        if raw and Path(os.path.expanduser(raw)).is_file():
            return str(Path(os.path.expanduser(raw)).resolve())
    return ""


def _venv_works(py: Path) -> bool:
    try:
        proc = subprocess.run(
            [str(py), "-c", "import sys;print(sys.version.split()[0])"],
            capture_output=True,
            text=True,
            timeout=30,
        )
        return proc.returncode == 0 and bool(proc.stdout.strip())
    except Exception:
        return False


def ensure_venv(venv: Path) -> Path:
    py = _venv_python(venv)
    if py.is_file() and (venv / "pyvenv.cfg").is_file() and _venv_works(py):
        return py
    if venv.exists():
        # 上次遗留的半成品/损坏 venv（例如基础解释器不完整）：清掉重建一次
        shutil.rmtree(venv, ignore_errors=True)
    venv.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        [sys.executable, "-m", "venv", str(venv)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=300,
    )
    if proc.returncode != 0 or not py.is_file():
        tail = (proc.stderr or proc.stdout or "").strip()[-500:]
        raise RuntimeError(f"创建 venv 失败（code={proc.returncode}）：{tail}")
    if not _venv_works(py):
        raise RuntimeError(
            f"新建的 venv 解释器无法运行：{py}（基础解释器 {sys.executable} 可能不完整，请用完整的 Python 3.10+ 运行 AstrBot）"
        )
    return py


def ensure_venv_and_deps(paths: Paths, pip_index_url: str) -> tuple[bool, str]:
    """建 venv 并安装 requirements；哈希一致则跳过。返回 (ok, 说明)。"""
    try:
        py = ensure_venv(paths.venv)
    except Exception as exc:
        return False, f"建 venv 失败：{exc}"

    req_text = paths.requirements.read_text(encoding="utf-8")
    digest = hashlib.sha256(req_text.encode("utf-8")).hexdigest()
    pyver = subprocess.run(
        [str(py), "-c", "import sys;print('%d.%d' % sys.version_info[:2])"],
        capture_output=True,
        text=True,
    ).stdout.strip()
    marker = paths.venv / ".danta_deps.json"
    try:
        old = json.loads(marker.read_text(encoding="utf-8"))
        if old.get("hash") == digest and old.get("python") == pyver and old.get("ok"):
            return True, "依赖已就绪，跳过安装"
    except Exception:
        pass

    cmd = [
        str(py),
        "-m",
        "pip",
        "install",
        "--disable-pip-version-check",
        "--no-input",
        "-r",
        str(paths.requirements),
    ]
    if pip_index_url.strip():
        cmd += ["-i", pip_index_url.strip()]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=900,
        )
    except Exception as exc:
        return False, f"pip 安装异常：{exc}"
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout or "").strip()[-600:]
        return False, f"pip 安装失败（code={proc.returncode}）：{tail}"
    marker.write_text(
        json.dumps(
            {
                "hash": digest,
                "python": pyver,
                "ok": True,
                "installed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return True, "依赖安装完成"


def _q(value: str) -> str:
    """YAML 单引号标量：反斜杠按字面保留（Windows 路径不能放进双引号）。"""
    return "'" + str(value).replace("'", "''") + "'"


def _render_kb_config(cfg: dict[str, Any], paths: Paths, mineru_exe: str) -> str:
    embed_mode = str(cfg.get("embed_mode") or "siliconflow").strip().lower()
    if embed_mode == "ollama":
        base_url = str(cfg.get("ollama_base_url") or "http://127.0.0.1:11434/v1").strip()
        model = str(cfg.get("ollama_model") or "bge-m3").strip()
        model_id = model
        api_key = ""
    else:
        base_url = "https://api.siliconflow.cn/v1"
        model = "BAAI/bge-m3"
        model_id = "bge-m3"
        api_key = "${SILICONFLOW_API_KEY}"
    ocr_backend = str(cfg.get("ocr_backend") or "mineru").strip().lower()
    if ocr_backend not in ("mineru", "paddle", "auto"):
        ocr_backend = "mineru"
    ocr_lang = str(cfg.get("ocr_lang") or "chi_sim").strip()
    paddle_py = str(cfg.get("ocr_paddle_python") or "").strip() or str(paths.paddle_python)
    lines = [
        "# danta 书库配置（由 astrbot_plugin_danta_kb 首次生成；之后可在面板修改）",
        "plugins:",
        "  kb:",
        f"    embed_base_url: {_q(base_url)}",
        f"    embed_model: {_q(model)}",
        f"    embed_model_id: {_q(model_id)}",
        f"    embed_api_key: {_q(api_key)}",
        f"    vector_precision: {_q('fp16')}",
        "    warm_groups: []",
        "    rerank_enabled: false",
        f"    ocr_backend: {_q(ocr_backend)}",
        f"    ocr_lang: {_q(ocr_lang)}",
        f"    ocr_mineru_exe: {_q(mineru_exe)}",
        f"    ocr_mineru_tier: {_q('flash')}",
        f"    ocr_mineru_model_source: {_q('modelscope')}",
        f"    ocr_paddle_python: {_q(paddle_py)}",
        f"    like_mode: {_q('auto')}",
        "    synonym_rewrite: true",
    ]
    return "\n".join(lines) + "\n"


def _write_env(paths: Paths, api_key: str) -> str:
    key = api_key.strip()
    if not key:
        return "未提供 SILICONFLOW_API_KEY（跳过 .env 写入）"
    env_path = paths.home / ".env"
    lines: list[str] = []
    if env_path.is_file():
        try:
            lines = env_path.read_text(encoding="utf-8").splitlines()
        except OSError:
            lines = []
    replaced = False
    for i, line in enumerate(lines):
        if line.strip().split("=", 1)[0].strip() == "SILICONFLOW_API_KEY":
            lines[i] = f"SILICONFLOW_API_KEY={key}"
            replaced = True
            break
    if not replaced:
        lines.append(f"SILICONFLOW_API_KEY={key}")
    env_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    try:
        os.chmod(env_path, 0o600)
    except OSError:
        pass
    return "已写入 .env 的 SILICONFLOW_API_KEY"


def ensure_home_config(paths: Paths, cfg: dict[str, Any]) -> dict[str, str]:
    """首次生成 config.yaml；同步 .env；已有 config.yaml 不覆盖。"""
    info: dict[str, str] = {}
    cfg_path = paths.home / "config.yaml"
    mineru_exe = detect_mineru_exe(cfg)
    if cfg_path.is_file():
        info["config"] = f"已存在，未覆盖：{cfg_path}"
    else:
        cfg_path.write_text(_render_kb_config(cfg, paths, mineru_exe), encoding="utf-8")
        info["config"] = f"已生成：{cfg_path}"
    if str(cfg.get("embed_mode") or "").strip().lower() == "ollama":
        info["env"] = "embed_mode=ollama，不需要 .env 密钥"
    else:
        info["env"] = _write_env(paths, str(cfg.get("siliconflow_api_key") or ""))
    (paths.home / "knowledge").mkdir(parents=True, exist_ok=True)
    (paths.home / ".runtime").mkdir(parents=True, exist_ok=True)
    info["mineru_exe"] = mineru_exe or "未找到（扫描件 OCR 不可用；文本类不受影响）"
    return info
