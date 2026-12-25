"""Onboard a friend's machine: account, one-time link, Tailscale key and a ready-to-run script.

The operator runs ``python -m danta_core --onboard --name xiaoming``. That creates the
account, mints a 24-hour single-use token, asks Tailscale for a pre-authorised auth key and
renders ``invite-xiaoming.ps1``. The friend runs the script once: it joins the tailnet,
installs Python/Tesseract, fetches this repo, registers the OCR worker and finally opens a
one-time link that lands in the panel already signed in.

Tokens are stored as sha256 digests, so the file on disk cannot be replayed if it leaks;
only the invite file carries the plaintext, and the script deletes itself when done.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import secrets
import subprocess
import threading
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

from . import auth as auth_mod

TOKEN_VERSION = 1
DEFAULT_TTL_HOURS = 24
DEFAULT_SESSION_DAYS = 30
STORE_NAME = "onboard-tokens.json"
BUNDLE_NAME = "danta-repo.zip"
TS_API = "https://api.tailscale.com/api/v2"
TEMPLATE = Path(__file__).resolve().parent / "web" / "onboard.ps1.tmpl"
TS_KEY_NAME = "tailscale.json"
_LOCK = threading.RLock()
_KEY_RE = re.compile(r"[^A-Za-z0-9_-]")
# 账号名会进文件名（invite-<name>.ps1）、cmdkey 和目标机器上的日志，所以只收
# 字母/数字/中文/点/下划线/连字符：不留空格与路径分隔符，也不会撞上 Windows 的禁用字符。
ACCOUNT_NAME_RE = re.compile(r"^[\w][\w.-]{0,63}$")


class OnboardError(Exception):
    """Anything the operator or the invitee has to fix, with a stable code for HTTP."""

    def __init__(self, message: str, code: str = "bad_request") -> None:
        super().__init__(message)
        self.code = code


# ------------------------------------------------------------------ token store


def _runtime(engine) -> Path:
    return Path(engine.home) / ".runtime"


def _store_path(engine) -> Path:
    return _runtime(engine) / STORE_NAME


def _digest(token: str) -> str:
    return hashlib.sha256(str(token or "").encode("utf-8")).hexdigest()


def _load(engine) -> dict[str, Any]:
    path = _store_path(engine)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        data = {}
    if not isinstance(data, dict):
        data = {}
    tokens = data.get("tokens")
    if not isinstance(tokens, dict):
        tokens = {}
    data = {"version": TOKEN_VERSION, "tokens": tokens}
    return data


def _save(engine, data: dict[str, Any]) -> None:
    path = _store_path(engine)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp-" + secrets.token_hex(4))
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                   encoding="utf-8")
    try:
        os.chmod(tmp, 0o600)
    except OSError:
        pass
    os.replace(tmp, path)


def mint(engine, name: str, *, ttl_hours: int = DEFAULT_TTL_HOURS) -> dict[str, Any]:
    """Create a fresh invite token for *name*; only this one is ever returned in plaintext."""
    name = _check_name(name)
    ttl = auth_mod._valid_ttl(int(ttl_hours or DEFAULT_TTL_HOURS)) or DEFAULT_TTL_HOURS
    now = time.time()
    token = secrets.token_urlsafe(32)
    with _LOCK:
        data = _load(engine)
        data["tokens"] = {key: rec for key, rec in data["tokens"].items()
                          if isinstance(rec, dict)
                          and float(rec.get("expires_at") or 0) > now
                          and not rec.get("used_at")}
        data["tokens"][_digest(token)] = {
            "name": name,
            "created_at": now,
            "expires_at": now + ttl * 3600,
            "used_at": 0.0,
            "bundle": "",
        }
        _save(engine, data)
    return {"token": token, "name": name, "expires_at": now + ttl * 3600}


def _lookup(engine, token: str, *, consume: bool) -> dict[str, Any]:
    """Validate *token*; when *consume* is true it becomes unusable after this call."""
    key = _digest(token)
    with _LOCK:
        data = _load(engine)
        record = data["tokens"].get(key)
        if not isinstance(record, dict):
            raise OnboardError("这个链接无效，或者已经用过一次", code="invalid_token")
        now = time.time()
        if float(record.get("expires_at") or 0) <= now:
            data["tokens"].pop(key, None)
            _save(engine, data)
            raise OnboardError("这个链接已经过期，让管理员重新生成一个", code="expired_token")
        if consume and record.get("used_at"):
            raise OnboardError("这个登录链接已经用过了", code="used_token")
        if consume:
            record["used_at"] = now
            data["tokens"][key] = record
            _save(engine, data)
        return dict(record)


def revoke_tokens(engine, name: str) -> int:
    with _LOCK:
        data = _load(engine)
        keep = {key: rec for key, rec in data["tokens"].items()
                if not isinstance(rec, dict) or rec.get("name") != name}
        removed = len(data["tokens"]) - len(keep)
        data["tokens"] = keep
        _save(engine, data)
    return removed


# ------------------------------------------------------------------ tailscale


def _ts_key_path(engine) -> Path:
    return _runtime(engine) / TS_KEY_NAME


def save_ts_key(engine, api_key: str) -> None:
    api_key = str(api_key or "").strip()
    if len(api_key) < 20:
        raise OnboardError("Tailscale API key 看起来不对（太短）", code="bad_request")
    path = _ts_key_path(engine)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"api_key": api_key}) + "\n", encoding="utf-8")
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass


def ts_key(engine) -> str:
    key = str(os.environ.get("TS_API_KEY") or "").strip()
    if key:
        return key
    try:
        data = json.loads(_ts_key_path(engine).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        data = {}
    key = str((data or {}).get("api_key") or "").strip()
    if not key:
        raise OnboardError(
            "没有 Tailscale API key：先跑 `python -m danta_core --onboard-key tskey-api-...`"
            "（在 Tailscale 管理台 Settings → Keys 生成）", code="missing_api_key")
    return key


def _ts_request(engine, method: str, path: str, *, body: dict | None = None) -> Any:
    data = None
    headers = {"Authorization": f"Bearer {ts_key(engine)}",
               "Accept": "application/json"}
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    request = urllib.request.Request(TS_API + path, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            raw = response.read()
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")[:300]
        raise OnboardError(f"Tailscale API 拒绝了请求（{exc.code}）：{detail}",
                           code="tailscale_error") from exc
    except urllib.error.URLError as exc:
        raise OnboardError(f"连不上 Tailscale API：{exc.reason}", code="tailscale_error") from exc
    if not raw:
        return {}
    try:
        return json.loads(raw.decode("utf-8"))
    except ValueError:
        return {}


def ts_create_authkey(engine, description: str, *, ttl_seconds: int = 86400) -> dict[str, Any]:
    """One pre-authorised key with no tag, so the device joins as a plain member."""
    payload = {
        "capabilities": {"devices": {"create": {
            "reusable": False,
            "ephemeral": False,
            "preauthorized": True,
        }}},
        "expirySeconds": int(ttl_seconds),
        "description": description[:80],
    }
    created = _ts_request(engine, "POST", "/tailnet/-/keys", body=payload)
    key = str(created.get("key") or "")
    if not key:
        raise OnboardError("Tailscale 没有返回 auth key", code="tailscale_error")
    return {"key": key, "id": str(created.get("id") or ""),
            "expires": str(created.get("expires") or "")}


def ts_delete_authkey(engine, key_id: str) -> None:
    if not key_id:
        return
    try:
        _ts_request(engine, "DELETE", f"/tailnet/-/keys/{key_id}")
    except OnboardError:
        pass


# ------------------------------------------------------------------ repo bundle


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _bundle_entries(root: Path):
    """Only what a worker needs: the CLI package and the kb plugin it imports."""
    include = ["danta-core", "plugins", "VERSION", "README.md", "LICENSE"]
    skip_dirs = {".venv", "__pycache__", ".git", "egg-info", "scratch", "data", "dist"}
    for name in include:
        base = root / name
        if not base.exists():
            continue
        if base.is_file():
            yield base
            continue
        for path in base.rglob("*"):
            if not path.is_file():
                continue
            parts = set(path.relative_to(root).parts)
            if parts & skip_dirs:
                continue
            if path.suffix in (".pyc", ".pyo"):
                continue
            if path.name.endswith(".egg-info"):
                continue
            yield path


def build_bundle(engine) -> Path:
    """Zip the repo once per invite; it is served only to a valid token."""
    root = repo_root()
    target = _runtime(engine) / "onboard" / BUNDLE_NAME
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".tmp-" + secrets.token_hex(4))
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in _bundle_entries(root):
            archive.write(path, path.relative_to(root).as_posix())
    os.replace(tmp, target)
    return target


# ------------------------------------------------------------------ invite


def _detect_serve_base() -> str:
    """Best effort: the tailnet DNS name of this machine, from the local tailscale CLI."""
    for exe in (Path(os.environ.get("ProgramFiles", "C:/Program Files")) / "Tailscale" / "tailscale.exe",
                Path(os.environ.get("ProgramFiles(x86)", "C:/Program Files (x86)")) / "Tailscale" / "tailscale.exe"):
        if not exe.is_file():
            continue
        try:
            done = subprocess.run([str(exe), "status", "--json"], capture_output=True,
                                  timeout=15, check=False)
            data = json.loads(done.stdout.decode("utf-8", "replace") or "{}")
        except (OSError, ValueError, subprocess.SubprocessError):
            continue
        name = str(((data or {}).get("Self") or {}).get("DNSName") or "").strip().rstrip(".")
        if name:
            return "https://" + name
    return ""


def _check_name(name: str) -> str:
    name = str(name or "").strip()
    if not ACCOUNT_NAME_RE.match(name):
        raise OnboardError("账号名只能用字母、数字、中文、点、下划线、连字符（1-64 位）")
    return name


def _ts_description(name: str) -> str:
    """Tailscale 的 auth key description 只收 ASCII（中文名会被 400 拒）；
    非 ASCII 名字改成 danta-onboard-account-<6 位哈希>，既不丢账号又能对上号。"""
    slug = re.sub(r"[^A-Za-z0-9._-]", "", name) or "account"
    if slug != name:
        slug = f"{slug}-{hashlib.sha1(name.encode('utf-8')).hexdigest()[:6]}"
    return f"danta-onboard-{slug}"


def _random_password() -> str:
    # 24 characters, plenty above MIN_PASSWORD, and no shell-hostile punctuation.
    return secrets.token_urlsafe(18)


def _now_text(ts: float) -> str:
    return time.strftime("%Y-%m-%d %H:%M", time.localtime(ts))


def _encode_params(params: dict[str, Any]) -> str:
    raw = json.dumps(params, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return base64.b64encode(raw).decode("ascii")


def make_invite(engine, *, name: str, role: str = "admin", worker: bool = True,
                ttl_hours: int = DEFAULT_TTL_HOURS, out_dir: str | Path | None = None,
                serve_base: str = "", tailscale: bool = True,
                force: bool = False,
                session_days: int = DEFAULT_SESSION_DAYS) -> dict[str, Any]:
    """Create the account (or reset it with *force*), then render the Windows invite."""
    name = _check_name(name)
    role = role if role in auth_mod.ROLES else "admin"
    home = Path(engine.home)
    base = str(serve_base or "").strip().rstrip("/")
    if not base:
        base = _detect_serve_base()
    if not base:
        raise OnboardError("看不出这台机器的 Tailscale 域名：加 --serve-base "
                           "https://<机器>.<tailnet>.ts.net")
    out = Path(out_dir) if out_dir else home / ".runtime"
    out.mkdir(parents=True, exist_ok=True)

    known = {str(row.get("name") or ""): row for row in auth_mod.status(engine)["users"]}
    if name in known and known[name].get("owner"):
        raise OnboardError("这个账号是 owner，不能拿来做邀请：换一个名字", code="conflict")

    session_hours = max(1, int(session_days or DEFAULT_SESSION_DAYS)) * 24
    password = _random_password()

    # Asking Tailscale for a key is the step most likely to fail, and it needs no local
    # state: do it first so a failure leaves neither an account nor a token behind.
    authkey = {"key": "", "id": ""}
    if tailscale:
        authkey = ts_create_authkey(engine, _ts_description(name))

    created = False
    try:
        try:
            auth_mod.create_account(
                engine, name=name, password=password, role=role,
                must_change=False, session_ttl_hours=session_hours)
            created = True
        except auth_mod.AuthError as exc:
            if not force:
                raise OnboardError(f"{exc}；要重置这个账号的口令和角色请加 --force",
                                   code="account_exists") from exc
            auth_mod.set_password(engine, {"name": name, "password": password})
            auth_mod.set_role(engine, {"name": name, "role": role})
            auth_mod.set_disabled(engine, {"name": name, "disabled": False})
            auth_mod.set_account_ttl(engine, name, session_hours)
        token = mint(engine, name, ttl_hours=ttl_hours)
    except BaseException:
        if authkey["id"]:
            ts_delete_authkey(engine, authkey["id"])
        raise
    invite = authkey["key"]
    key_id = authkey["id"]

    bundle = build_bundle(engine)
    data = _load(engine)
    entry = data["tokens"].get(_digest(token["token"]))
    if isinstance(entry, dict):
        entry["bundle"] = str(bundle)
        entry["role"] = role
        data["tokens"][_digest(token["token"])] = entry
        _save(engine, data)

    login_url = f"{base}/api/auth/one-time?token={token['token']}"
    bundle_url = f"{base}/api/onboard/bundle?token={token['token']}"
    params = {
        "server": base,
        "loginUrl": login_url,
        "bundleUrl": bundle_url,
        "account": name,
        "password": password,
        "role": role,
        "worker": bool(worker),
        "authkey": invite,
        "expiresAt": _now_text(token["expires_at"]),
        "version": "1",
    }
    template = TEMPLATE.read_text(encoding="utf-8")
    script = template.replace("__PARAMS_B64__", _encode_params(params))
    if "__PARAMS_B64__" in script:
        raise OnboardError("模板没有替换成功", code="internal_error")
    target = out / f"invite-{name}.ps1"
    target.write_text(script, encoding="utf-8-sig")
    if key_id:
        remember_key(engine, name, key_id)
    return {
        "ok": True,
        "account": name,
        "role": role,
        "created": created,
        "password": password,
        "token_expires_at": token["expires_at"],
        "token_expires_text": _now_text(token["expires_at"]),
        "script": str(target),
        "bundle": str(bundle),
        "bundle_bytes": bundle.stat().st_size,
        "login_url": login_url,
        "bundle_url": bundle_url,
        "serve_base": base,
        "tailscale_key_id": key_id,
        "worker": bool(worker),
    }


# ------------------------------------------------------------------ serving


def login_once(engine, token: str) -> dict[str, Any]:
    """Trade a token for a session; the token burns only when the session really exists."""
    record = _lookup(engine, token, consume=True)
    name = str(record.get("name") or "")
    try:
        session = auth_mod.session_for(engine, name)
    except auth_mod.AuthError as exc:
        with _LOCK:
            data = _load(engine)
            entry = data["tokens"].get(_digest(token))
            if isinstance(entry, dict):
                entry["used_at"] = 0.0
                data["tokens"][_digest(token)] = entry
                _save(engine, data)
        code = "session_failed"
        raise OnboardError(str(exc), code=code) from exc
    return {"name": name, "session": session}


def bundle_for(engine, token: str) -> tuple[Path, str]:
    record = _lookup(engine, token, consume=False)
    path = Path(str(record.get("bundle") or ""))
    if not path.is_file():
        path = build_bundle(engine)
        data = _load(engine)
        entry = data["tokens"].get(_digest(token))
        if isinstance(entry, dict):
            entry["bundle"] = str(path)
            _save(engine, data)
    return path, BUNDLE_NAME


def revoke_account(engine, name: str, *, keys: bool = True) -> dict[str, Any]:
    name = _check_name(name)
    removed_tokens = revoke_tokens(engine, name)
    key_id = ""
    try:
        data = json.loads((_runtime(engine) / "onboard-keys.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        data = {}
    key_id = str((data or {}).get(name) or "")
    if keys and key_id:
        ts_delete_authkey(engine, key_id)
        data.pop(name, None)
        (_runtime(engine) / "onboard-keys.json").write_text(
            json.dumps(data) + "\n", encoding="utf-8")
    result: dict[str, Any] = {"ok": True, "name": name, "tokens_removed": removed_tokens}
    try:
        auth_mod.remove_user(engine, {"name": name})
        result["account_removed"] = True
    except auth_mod.AuthError as exc:
        result["account_removed"] = False
        result["account_note"] = str(exc)
    return result


def remember_key(engine, name: str, key_id: str) -> None:
    path = _runtime(engine) / "onboard-keys.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        data = {}
    if not isinstance(data, dict):
        data = {}
    data[name] = key_id
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
