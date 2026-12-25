"""桌面快捷方式（Windows）。

- 在桌面创建/覆写「蛋挞书库.lnk」，指向管理面板 URL；
- 桌面路径用 PowerShell [Environment]::GetFolderPath('Desktop') 解析（兼容 OneDrive 重定向）；
- 非 Windows、或找不到桌面目录时跳过并返回 None（不抛错）。
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

SHORTCUT_NAME = "蛋挞书库"


def desktop_dir() -> Path | None:
    """当前用户的桌面目录；非 Windows 或不可得时返回 None。"""
    if os.name != "nt":
        return None
    try:
        proc = subprocess.run(
            [
                "powershell",
                "-NoProfile",
                "-NonInteractive",
                "-Command",
                "[Environment]::GetFolderPath('Desktop')",
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=20,
        )
        out = (proc.stdout or "").strip().splitlines()
        if out and out[0].strip():
            p = Path(out[0].strip())
            if p.is_dir():
                return p
    except Exception:
        pass
    fallback = Path.home() / "Desktop"
    return fallback if fallback.is_dir() else None


def shortcut_path(name: str = SHORTCUT_NAME, desktop: Path | None = None) -> Path | None:
    d = Path(desktop) if desktop else desktop_dir()
    if d is None:
        return None
    return d / f"{name}.lnk"


def create_desktop_shortcut(
    panel_url: str,
    name: str = SHORTCUT_NAME,
    desktop: Path | None = None,
) -> Path | None:
    """幂等创建/覆写 .lnk；返回 .lnk 路径，跳过时返回 None。"""
    lnk = shortcut_path(name, desktop)
    if lnk is None:
        return None
    if os.name != "nt":
        return None
    lnk.parent.mkdir(parents=True, exist_ok=True)
    url = str(panel_url).replace("'", "''")
    target = str(lnk).replace("'", "''")
    ps = (
        "$ErrorActionPreference = 'Stop'; "
        "$ws = New-Object -ComObject WScript.Shell; "
        f"$s = $ws.CreateShortcut('{target}'); "
        f"$s.TargetPath = '{url}'; "
        "$s.Description = 'danta 书库管理面板'; "
        "$s.Save()"
    )
    try:
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", ps],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
        )
    except Exception:
        return None
    if proc.returncode != 0 or not lnk.is_file():
        return None
    return lnk
