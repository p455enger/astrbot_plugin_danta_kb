"""Start/stop the local danta-core daemon, and wait until it answers.

One daemon per data home. Everything that talks to the library goes through it: the long-lived
HTTP server builds the 600k-chunk vector matrix once instead of once per process, and it gives
the MCP stdio transport (spawned by DSH) a cheap, stateless front door.

The daemon must outlive its callers. DSH starts the MCP proxy per session and tears that process
tree down when it restarts, so a daemon spawned by the proxy would die with DSH. On Windows the
daemon is therefore created through WMI (``Win32_Process.Create``): its parent is
``WmiPrvSE.exe``, never the caller, and it keeps running when the caller's tree is killed. A
plain detached spawn remains as the fallback for environments where WMI is unavailable.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from .http import DEFAULT_HOST, DEFAULT_PORT
from .runtime import (clean_no_proxy, clear_pid, ensure_token, health, load_token, log_path,
                      pid_path, read_pid, request_json)

_RUN_KEY = r"Software\Microsoft\Windows\CurrentVersion\Run"
_RUN_VALUE = "danta-core-daemon"

_CREATE_NO_WINDOW = 0x08000000
_DETACHED_PROCESS = 0x00000008
_CREATE_BREAKAWAY_FROM_JOB = 0x01000000


def _python_for_daemon() -> str:
    """Prefer pythonw.exe so the detached daemon has no console window of its own."""
    exe = Path(sys.executable)
    windowless = exe.with_name("pythonw.exe")
    return str(windowless) if windowless.is_file() else str(exe)


def _popen(args: list[str], *, env: dict, log, cwd: Path) -> subprocess.Popen:
    """Start the daemon outside the caller's process tree where the OS allows it.

    ``CREATE_BREAKAWAY_FROM_JOB`` keeps the daemon out of a kill-on-close job object (DSH and
    other launchers use those); a job that forbids breakaway makes CreateProcess fail with
    access denied, in which case the plain detached start is still better than nothing.
    """
    if os.name != "nt":
        return subprocess.Popen(args, cwd=str(cwd), env=env, stdin=subprocess.DEVNULL,
                                stdout=log, stderr=subprocess.STDOUT, close_fds=True)
    flags = _DETACHED_PROCESS | _CREATE_NO_WINDOW
    try:
        return subprocess.Popen(args, cwd=str(cwd), env=env, stdin=subprocess.DEVNULL,
                                stdout=log, stderr=subprocess.STDOUT, close_fds=True,
                                creationflags=flags | _CREATE_BREAKAWAY_FROM_JOB)
    except OSError:
        return subprocess.Popen(args, cwd=str(cwd), env=env, stdin=subprocess.DEVNULL,
                                stdout=log, stderr=subprocess.STDOUT, close_fds=True,
                                creationflags=flags)


def _spawn(home: Path, *, host: str, port: int, token: str) -> subprocess.Popen:
    """Fallback: start the daemon as this process's child (used only when WMI is unavailable)."""
    package_dir = Path(__file__).resolve().parents[1]          # .../danta-core
    env = dict(os.environ)
    for key in [key for key in env if key.lower() == "no_proxy"]:
        cleaned = clean_no_proxy(env[key])
        if cleaned:
            env[key] = cleaned
        else:
            del env[key]
    env["DANTA_HOME"] = str(home)
    env["PYTHONIOENCODING"] = "utf-8"
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(package_dir) + (os.pathsep + existing if existing else "")
    args = [_python_for_daemon(), "-m", "danta_core", "--serve",
            "--host", host, "--port", str(port), "--token", token]
    log = open(log_path(home), "a", encoding="utf-8", errors="replace")
    try:
        return _popen(args, env=env, log=log, cwd=home)
    finally:
        log.close()


# ------------------------------------------------------------------ decoupled start

def launch_script_path(home: str | os.PathLike) -> Path:
    return Path(home).expanduser().resolve() / "bin" / "danta-launch.py"


def write_launch_script(home: str | os.PathLike) -> Path:
    """The entry point WMI runs: no console, its own log, no dependency on the caller's env."""
    home = Path(home).expanduser().resolve()
    package_dir = Path(__file__).resolve().parents[1]
    path = launch_script_path(home)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        '"""Run the daemon detached from whoever asked for it.\n\n'
        'Created by danta_core.launcher; the parent of this process is WmiPrvSE.exe, so killing\n'
        "the caller's process tree (a DSH MCP proxy, a shell) does not touch the daemon.\n"
        '"""\n'
        "import os\n"
        "import sys\n"
        "from pathlib import Path\n"
        "\n"
        f"PACKAGE = {str(package_dir)!r}\n"
        "\n"
        "\n"
        "def main() -> int:\n"
        "    home = Path(sys.argv[1]).resolve()\n"
        "    sys.path.insert(0, PACKAGE)\n"
        "    log = open(home / '.runtime' / 'daemon.log', 'a', encoding='utf-8', errors='replace')\n"
        "    sys.stdout = log\n"
        "    sys.stderr = log\n"
        "    os.environ['DANTA_HOME'] = str(home)\n"
        "    os.environ['PYTHONIOENCODING'] = 'utf-8'\n"
        "    from danta_core.__main__ import main\n"
        "    return main(['--serve', '--home', str(home)])\n"
        "\n"
        "\n"
        "if __name__ == '__main__':\n"
        "    sys.exit(main())\n",
        encoding="utf-8")
    return path


def _wmi_create(command_line: str, cwd: str) -> tuple[bool, str]:
    """Create a process through WMI; returns ``(ok, reason)``.

    ``Win32_Process.Create`` makes the new process a child of ``WmiPrvSE.exe``. Only the command
    line and working directory cross over — the caller's environment, console and job object do
    not, which is exactly the isolation wanted here.
    """
    if os.name != "nt":
        return False, "仅 Windows 支持 WMI 启动"
    script = (
        "$ErrorActionPreference = 'Stop';"
        "$r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments "
        "@{ CommandLine = $env:DANTA_START_CMD; CurrentDirectory = $env:DANTA_START_CWD };"
        "exit [int]$r.ReturnValue"
    )
    env = dict(os.environ)
    env["DANTA_START_CMD"] = command_line
    env["DANTA_START_CWD"] = cwd
    flags = _CREATE_NO_WINDOW if os.name == "nt" else 0
    try:
        result = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", script],
                                capture_output=True, text=True, timeout=60, env=env,
                                creationflags=flags)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return False, str(exc)
    if result.returncode == 0:
        return True, ""
    detail = [line for line in (result.stderr or result.stdout or "").splitlines() if line.strip()]
    return False, (detail[-1] if detail else f"powershell 返回 {result.returncode}")


def start_outside_tree(home: str | os.PathLike) -> tuple[bool, str]:
    """Start the daemon so it is not a child of the caller. Returns ``(ok, reason)``."""
    home = Path(home).expanduser().resolve()
    script = write_launch_script(home)
    command_line = f'"{_python_for_daemon()}" "{script}" "{home}"'
    return _wmi_create(command_line, str(home))


def _wait_for_health(home: Path, *, host: str, port: int, wait: float) -> tuple[dict | None, str]:
    deadline = time.time() + max(1.0, wait)
    while time.time() < deadline:
        payload = health(home, host=host, port=port)
        if payload:
            return payload, ""
        time.sleep(0.25)
    return None, f"daemon {wait:g} 秒内没有响应（日志 {log_path(home)}）：{_log_tail(home)}"


def ensure_daemon(home: str | os.PathLike, *, host: str = DEFAULT_HOST, port: int = DEFAULT_PORT,
                  wait: float = 20.0) -> tuple[dict | None, str]:
    """Return ``(health, "")`` for a running daemon, starting it and waiting for /api/health."""
    home = Path(home).expanduser().resolve()
    current = health(home, host=host, port=port)
    if current:
        return current, ""
    started, why = start_outside_tree(home)
    if started:
        return _wait_for_health(home, host=host, port=port, wait=wait)
    # WMI 不可用才退回「作为本进程的子进程启动」：这条路会被调用方的进程树带走，
    # 但总比完全起不来好；错误信息里带上 WMI 的失败原因和日志尾部。
    token = ensure_token(home)
    try:
        process = _spawn(home, host=host, port=port, token=token)
    except OSError as exc:
        return None, (f"WMI 启动失败（{why}），直接启动也失败：{exc}"
                      f"（日志 {log_path(home)}）")
    deadline = time.time() + max(1.0, wait)
    while time.time() < deadline:
        if process.poll() is not None and health(home, host=host, port=port) is None:
            return None, f"daemon 进程退出（code={process.returncode}）：{_log_tail(home)}"
        payload = health(home, host=host, port=port)
        if payload:
            return payload, ""
        time.sleep(0.25)
    return None, f"daemon {wait:g} 秒内没有响应（日志 {log_path(home)}）：{_log_tail(home)}"


def _log_tail(home: Path, lines: int = 12) -> str:
    try:
        text = log_path(home).read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return ""
    return " | ".join(text[-lines:])


def stop_daemon(home: str | os.PathLike, *, host: str = DEFAULT_HOST,
                port: int = DEFAULT_PORT) -> tuple[bool, str]:
    """Ask the daemon to exit, then fall back to terminating the process."""
    home = Path(home).expanduser().resolve()
    pid = read_pid(home)
    if not health(home, host=host, port=port):
        clear_pid(home)
        return True, "daemon 本来就没在运行"
    token = load_token(home)
    try:
        request_json("POST", "/api/shutdown", host=host, port=port, token=token, timeout=5.0)
    except RuntimeError as exc:
        if pid:
            try:
                os.kill(pid, signal.SIGTERM)
            except OSError as kill_exc:
                return False, f"请求关闭失败（{exc}），按 pid 结束也失败：{kill_exc}"
        else:
            return False, f"请求关闭失败且没有 pid 文件：{exc}"
    deadline = time.time() + 10.0
    while time.time() < deadline:
        if health(home, host=host, port=port) is None:
            clear_pid(home)
            return True, "daemon 已退出"
        time.sleep(0.25)
    return False, "daemon 10 秒内没有退出"


def daemon_info(home: str | os.PathLike, *, host: str = DEFAULT_HOST,
                port: int = DEFAULT_PORT) -> dict:
    home = Path(home).expanduser().resolve()
    payload = health(home, host=host, port=port)
    return {
        "running": bool(payload),
        "host": host,
        "port": port,
        "pid": read_pid(home),
        "pid_file": str(pid_path(home)),
        "log": str(log_path(home)),
        "version": (payload or {}).get("version", ""),
    }


def daemon_cmd_path(home: str | os.PathLike) -> Path:
    return Path(home).expanduser().resolve() / "bin" / "danta-daemon.cmd"


def write_daemon_cmd(home: str | os.PathLike) -> Path:
    """A login-time wrapper: pythonw.exe from the venv, env that makes ``-m danta_core`` resolve."""
    home = Path(home).expanduser().resolve()
    package_dir = Path(__file__).resolve().parents[1]
    path = daemon_cmd_path(home)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "@echo off",
        'set "PYTHONIOENCODING=utf-8"',
        f'set "PYTHONPATH={package_dir}"',
        f'start "" "{_python_for_daemon()}" -m danta_core --serve --home "{home}"',
    ]
    path.write_text("\r\n".join(lines) + "\r\n", encoding="utf-8")
    return path


def install_autostart(home: str | os.PathLike) -> Path:
    """HKCU Run entry; no admin rights, no Windows service."""
    import winreg

    cmd = write_daemon_cmd(home)
    with winreg.OpenKey(winreg.HKEY_CURRENT_USER, _RUN_KEY, 0, winreg.KEY_SET_VALUE) as key:
        winreg.SetValueEx(key, _RUN_VALUE, 0, winreg.REG_SZ, f'"{cmd}"')
    return cmd


def uninstall_autostart() -> bool:
    """Remove the HKCU Run entry; the daemon keeps running until stopped explicitly."""
    import winreg

    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, _RUN_KEY, 0, winreg.KEY_SET_VALUE) as key:
            winreg.DeleteValue(key, _RUN_VALUE)
        return True
    except FileNotFoundError:
        return False
