"""Login and roles for the admin panel: password hashes, sessions, access checks.

The panel is loopback-only, but a local process is not the same as the local user, so the
panel can optionally be put behind a password. State lives beside the rest of the runtime
files: ``<home>/.runtime/admin.json`` (users, ``0600``) and ``<home>/.runtime/admin-secret``
(the HMAC key for the session cookie, created once with ``O_EXCL``).

A session cookie is a signed, self-contained value::

    danta_admin = b64url(json{"name","role","exp","v"?}) + "." + hmac_sha256_hex(secret, payload)

The role in the cookie is only a hint: ``whoami`` re-reads the role from admin.json, so a
demotion takes effect on the next request. ``v`` carries the account's ``session_epoch``; a
password change (by the user or by an admin) or a role change bumps the epoch, which retires
every cookie issued before it. Passwords are stored as scrypt hashes, never in plain text.
Accounts created by an admin start with ``must_change`` so the first sign-in has to replace
the temporary password; a failed-login table in memory throttles guessing.

When the panel is not enabled (no admin.json, or no users) ``check`` reports ``via="disabled"``
and keeps the historical behaviour: no password means direct local use.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
import threading
import time
from pathlib import Path
from typing import Any

COOKIE_NAME = "danta_admin"
ADMIN_FILE = "admin.json"
SECRET_FILE = "admin-secret"

STATE_VERSION = 2
DEFAULT_TTL_HOURS = 12
ROLES = ("admin", "editor", "viewer")
ROLE_LABELS = {"admin": "管理员", "editor": "编辑", "viewer": "只读"}

# 能力（capability）按角色叠加；http.py 只查能力，不再问角色。privacy 只给 owner：
# 本机路径、日志、成员 openid、群聊记录、配置里的 openid 名单与运维无关，不随 admin 一起发出去。
CAPS_ALL = frozenset({
    "library.read", "library.write", "library.upload", "collections.write",
    "maintenance", "export", "config.read", "config.write", "service", "backup",
    "accounts", "privacy",
})
CAPS_VIEWER = frozenset({"library.read"})
CAPS_EDITOR = CAPS_VIEWER | frozenset({
    "library.write", "library.upload", "collections.write", "maintenance", "export",
})
CAPS_ADMIN = CAPS_EDITOR | frozenset({
    "config.read", "config.write", "service", "backup", "accounts",
})


def caps_for(role: str, *, owner: bool = False) -> list[str]:
    """Sorted capability list for a role; only an owner also gets ``privacy``."""
    base = {"admin": CAPS_ADMIN, "editor": CAPS_EDITOR}.get(role, CAPS_VIEWER)
    caps = CAPS_ALL if owner else base
    return sorted(caps)

# 登录限流：同一来源 IP + 用户名在窗口内失败够次数，就锁同一时长。表在内存里，重启即清零。
LOGIN_WINDOW_SECONDS = 900
LOGIN_MAX_FAILS = 5
LOGIN_LOCK_SECONDS = 900

# scrypt cost: n=2**14, r=8 needs 16 MiB per hash, which is fine for a local daemon.
SCRYPT_N = 2 ** 14
SCRYPT_R = 8
SCRYPT_P = 1
SCRYPT_DKLEN = 32
SCRYPT_SALT_BYTES = 16
# Informational only (the sample format in docs/ADMIN.md carries it); scrypt n/r/p are the
# real parameters. Kept so admin.json files stay self-describing.
HASH_ITERATIONS = 200000

MIN_PASSWORD = 8
MAX_NAME = 64


class AuthError(Exception):
    """Rejected auth operation; the HTTP layer maps ``code`` to a status code."""

    def __init__(self, message: str, *, code: str = "bad_request"):
        super().__init__(message)
        self.code = code


# ------------------------------------------------------------------ paths


def _runtime_dir(engine) -> Path:
    path = Path(engine.home) / ".runtime"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _admin_path(engine) -> Path:
    return _runtime_dir(engine) / ADMIN_FILE


def _secret_path(engine) -> Path:
    return _runtime_dir(engine) / SECRET_FILE


_STATE_LOCK = threading.RLock()


def _lock(engine):
    # Admin state has its own lock. Ingest holds the engine write lock for the whole
    # OCR wait (minutes), and a login must not queue behind that.
    return _STATE_LOCK


def _chmod_private(path: Path) -> None:
    # POSIX honours 0600; Windows only clears the read-only bit, so this is best-effort.
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass


def _atomic_write(path: Path, text: str) -> None:
    """Replace *path* with *text*: temp file created 0600, then os.replace (atomic)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp-{os.getpid()}-{secrets.token_hex(4)}")
    fd = os.open(tmp, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    try:
        os.write(fd, text.encode("utf-8"))
    finally:
        os.close(fd)
    try:
        os.replace(tmp, path)
    except OSError:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise
    _chmod_private(path)


# ------------------------------------------------------------------ state


def _empty_state() -> dict[str, Any]:
    return {"version": STATE_VERSION, "session_ttl_hours": DEFAULT_TTL_HOURS, "users": {}}


def _normalise_record(record: dict[str, Any]) -> dict[str, Any]:
    """Fill the v2 fields an older admin.json lacks; nothing is written until the next write."""
    record = dict(record)
    record["role"] = _role_of(record)
    created = record.get("created_at")
    record["created_at"] = (float(created) if isinstance(created, (int, float))
                            and not isinstance(created, bool) else 0.0)
    record["session_epoch"] = _epoch(record)
    record["must_change"] = bool(record.get("must_change"))
    record["disabled"] = bool(record.get("disabled"))
    record["owner"] = bool(record.get("owner"))
    collections = record.get("collections")
    record["collections"] = ([str(item) for item in collections]
                             if isinstance(collections, list) else None)
    ttl = _valid_ttl(record.get("session_ttl_hours"))
    if ttl:
        record["session_ttl_hours"] = ttl
    else:
        record.pop("session_ttl_hours", None)
    last = record.get("last_login_at")
    if "last_login_at" in record and not (isinstance(last, (int, float))
                                          and not isinstance(last, bool)):
        record.pop("last_login_at", None)
    return record


def _adopt_owner(users: dict[str, Any]) -> None:
    """A v1 file never had an owner: the earliest admin (or the only one) becomes the owner."""
    if any(bool(record.get("owner")) for record in users.values()):
        return
    admins = [name for name, record in users.items() if _role_of(record) == "admin"]
    if not admins:
        return
    admins.sort(key=lambda name: (float(users[name].get("created_at") or 0.0), name))
    users[admins[0]]["owner"] = True


def _read_state(engine) -> dict[str, Any]:
    """admin.json as a dict; a missing or unreadable file is the disabled state."""
    try:
        text = _admin_path(engine).read_text(encoding="utf-8")
    except OSError:
        return _empty_state()
    try:
        data = json.loads(text)
    except ValueError:
        return _empty_state()
    if not isinstance(data, dict):
        return _empty_state()
    users = data.get("users")
    if not isinstance(users, dict):
        users = {}
    data["users"] = {str(name): _normalise_record(record)
                     for name, record in users.items() if isinstance(record, dict)}
    ttl = data.get("session_ttl_hours")
    if not isinstance(ttl, int) or isinstance(ttl, bool) or ttl <= 0:
        data["session_ttl_hours"] = DEFAULT_TTL_HOURS
    data["version"] = STATE_VERSION
    _adopt_owner(data["users"])
    return data


def _write_state(engine, data: dict[str, Any]) -> None:
    _atomic_write(_admin_path(engine),
                  json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n")


def _enabled(data: dict[str, Any]) -> bool:
    return bool(data.get("users"))


def _ttl_hours(data: dict[str, Any]) -> int:
    ttl = data.get("session_ttl_hours")
    if isinstance(ttl, bool) or not isinstance(ttl, int) or ttl <= 0:
        return DEFAULT_TTL_HOURS
    return ttl


MAX_TTL_HOURS = 24 * 90


def _valid_ttl(value: Any) -> int:
    """An account-level session lifetime; 0 means \"whatever admin.json says\"."""
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        return 0
    return min(value, MAX_TTL_HOURS)


def _record_ttl(data: dict[str, Any], record: dict[str, Any]) -> int:
    return _valid_ttl(record.get("session_ttl_hours")) or _ttl_hours(data)


def _secret(engine) -> bytes:
    """The HMAC key, created once atomically; concurrent first logins agree on one key."""
    path = _secret_path(engine)
    for _ in range(4):
        try:
            text = path.read_text(encoding="utf-8").strip()
        except OSError:
            text = ""
        if text:
            try:
                key = bytes.fromhex(text)
            except ValueError:
                raise AuthError("签名密钥文件损坏，请删除 .runtime/admin-secret 后重新登录",
                                code="conflict") from None
            if not key:
                raise AuthError("签名密钥文件损坏", code="conflict")
            return key
        value = secrets.token_hex(32)
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError:
            continue
        try:
            os.write(fd, (value + "\n").encode("utf-8"))
        finally:
            os.close(fd)
        _chmod_private(path)
        return bytes.fromhex(value)
    try:
        return bytes.fromhex(path.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        raise AuthError("无法读取签名密钥", code="conflict") from None


def _daemon_token(engine) -> str:
    # Same file the stdio proxy uses (danta_core.runtime.token_path); read directly so this
    # module depends on nothing but the standard library.
    try:
        return (Path(engine.home) / ".runtime" / "token").read_text(
            encoding="utf-8").strip()
    except OSError:
        return ""


# ------------------------------------------------------------------ passwords


def _hash_password(password: str) -> dict[str, Any]:
    salt = secrets.token_bytes(SCRYPT_SALT_BYTES)
    digest = hashlib.scrypt(password.encode("utf-8"), salt=salt, n=SCRYPT_N, r=SCRYPT_R,
                            p=SCRYPT_P, dklen=SCRYPT_DKLEN)
    return {
        "salt": salt.hex(),
        "hash": digest.hex(),
        "iterations": HASH_ITERATIONS,
    }


def _verify_password(password: str, record: dict[str, Any]) -> bool:
    try:
        salt = bytes.fromhex(str(record.get("salt") or ""))
        expected = str(record.get("hash") or "")
    except ValueError:
        return False
    if not salt or not expected:
        return False
    try:
        digest = hashlib.scrypt(password.encode("utf-8"), salt=salt, n=SCRYPT_N, r=SCRYPT_R,
                                p=SCRYPT_P, dklen=SCRYPT_DKLEN)
    except (ValueError, MemoryError):
        return False
    return hmac.compare_digest(digest.hex(), expected)


# ------------------------------------------------------------------ validation


def _name(payload: dict[str, Any]) -> str:
    name = str((payload or {}).get("name") or "").strip()
    if not name:
        raise AuthError("缺少用户名")
    if len(name) > MAX_NAME:
        raise AuthError(f"用户名太长（最多 {MAX_NAME} 个字符）")
    if any(ord(ch) < 32 or ch == "/" for ch in name):
        raise AuthError("用户名含非法字符")
    return name


def _password(payload: dict[str, Any]) -> str:
    password = (payload or {}).get("password")
    if not isinstance(password, str) or len(password) < MIN_PASSWORD:
        raise AuthError(f"口令至少 {MIN_PASSWORD} 位")
    return password


def _role(payload: dict[str, Any], *, default: str = "") -> str:
    role = str((payload or {}).get("role") or default).strip()
    if role not in ROLES:
        raise AuthError("角色只能是 admin / editor / viewer")
    return role


def _user_name(payload: dict[str, Any]) -> str:
    return _name({"name": (payload or {}).get("name")})


def _public(name: str, record: dict[str, Any]) -> dict[str, Any]:
    role = str(record.get("role") or "viewer")
    if role not in ROLES:
        role = "viewer"
    created = record.get("created_at")
    row = {
        "name": name,
        "role": role,
        "created_at": float(created) if isinstance(created, (int, float)) else 0.0,
        "must_change": _must_change(record),
        "disabled": bool(record.get("disabled")),
        "owner": _owner(record),
        "collections": record.get("collections"),
    }
    ttl = _valid_ttl(record.get("session_ttl_hours"))
    if ttl:
        row["session_ttl_hours"] = ttl
    last = record.get("last_login_at")
    if isinstance(last, (int, float)) and not isinstance(last, bool):
        row["last_login_at"] = float(last)
    return row


def _users(data: dict[str, Any]) -> dict[str, Any]:
    users = data.get("users")
    return users if isinstance(users, dict) else {}


def _role_of(record: dict[str, Any]) -> str:
    role = str(record.get("role") or "viewer")
    return role if role in ROLES else "viewer"


def _epoch(record: dict[str, Any]) -> int:
    value = record.get("session_epoch")
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return 0
    return value


def _must_change(record: dict[str, Any]) -> bool:
    return bool(record.get("must_change"))


def _owner(record: dict[str, Any]) -> bool:
    return bool(record.get("owner"))


def _admin_count(users: dict[str, Any]) -> int:
    return sum(1 for record in users.values()
               if isinstance(record, dict) and _role_of(record) == "admin")


def _require_user(users: dict[str, Any], name: str) -> dict[str, Any]:
    record = users.get(name)
    if not isinstance(record, dict):
        raise AuthError(f"用户不存在：{name}", code="not_found")
    return record


def _require_enabled(data: dict[str, Any]) -> None:
    if not _enabled(data):
        raise AuthError("后台尚未初始化，请先创建第一个管理员", code="conflict")


# ------------------------------------------------------------------ sessions


def _b64url(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _unb64url(text: str) -> bytes:
    if not text or "=" in text or len(text) % 4 == 1:
        raise ValueError("bad base64url")
    padded = text + "=" * (-len(text) % 4)
    return base64.urlsafe_b64decode(padded.encode("ascii"))


def _make_cookie(secret: bytes, name: str, role: str, exp: int, *,
                 epoch: int = 0) -> str:
    payload: dict[str, Any] = {"name": name, "role": role, "exp": exp}
    if epoch:
        # Absent means epoch 0, which is what a cookie issued before the upgrade carries too.
        payload["v"] = int(epoch)
    raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    body = _b64url(raw)
    signature = hmac.new(secret, body.encode("ascii"), hashlib.sha256).hexdigest()
    return f"{body}.{signature}"


def _read_cookie(secret: bytes, cookie: str) -> dict[str, Any] | None:
    raw = str(cookie or "").strip()
    if not raw:
        return None
    if raw.startswith(COOKIE_NAME + "="):
        raw = raw.split("=", 1)[1].strip()
    parts = raw.split(".")
    if len(parts) != 2:
        return None
    body, signature = parts
    try:
        expected = hmac.new(secret, body.encode("ascii"), hashlib.sha256).hexdigest()
    except UnicodeEncodeError:
        return None
    if not hmac.compare_digest(expected, signature):
        return None
    try:
        payload = json.loads(_unb64url(body).decode("utf-8"))
    except (ValueError, UnicodeDecodeError):
        return None
    if not isinstance(payload, dict):
        return None
    name = payload.get("name")
    exp = payload.get("exp")
    if not isinstance(name, str) or not name:
        return None
    if isinstance(exp, bool) or not isinstance(exp, (int, float)):
        return None
    if float(exp) <= time.time():
        return None
    role = payload.get("role")
    if role not in ROLES:
        role = "viewer"
    epoch = payload.get("v")
    if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 0:
        epoch = 0
    return {"name": name, "role": role, "exp": float(exp), "epoch": epoch}


# ------------------------------------------------------------------ reads


def status(engine) -> dict[str, Any]:
    data = _read_state(engine)
    users = _users(data)
    rows = [_public(name, record) for name, record in users.items()
            if isinstance(record, dict)]
    rows.sort(key=lambda row: row["name"])
    return {
        "enabled": _enabled(data),
        "path": str(_admin_path(engine)),
        "session_ttl_hours": _ttl_hours(data),
        "cookie_name": COOKIE_NAME,
        "users": rows,
    }


def whoami(engine, cookie: str) -> dict[str, Any] | None:
    """The signed-in user, or None for a missing, forged, expired or retired session."""
    data = _read_state(engine)
    if not _enabled(data):
        return None
    session = _read_cookie(_secret(engine), cookie)
    if session is None:
        return None
    record = _users(data).get(session["name"])
    if not isinstance(record, dict):
        return None
    if record.get("disabled"):
        return None
    if _epoch(record) != session["epoch"]:
        # Issued before the password or role changed: the epoch bump retired it.
        return None
    role = _role_of(record)
    owner = _owner(record)
    return {
        "name": session["name"],
        "role": role,
        "owner": owner,
        "caps": caps_for(role, owner=owner),
        "expires_at": session["exp"],
        "must_change": _must_change(record),
        "collections": record.get("collections"),
    }


def check(engine, *, cookie: str = "", token: str = "", need_role: str = "") -> dict:
    """Who is calling: daemon token, session cookie, or the panel running without a password."""
    token = str(token or "")
    if token:
        daemon_token = _daemon_token(engine)
        if daemon_token and hmac.compare_digest(token, daemon_token):
            # The daemon token is the machine owner: it implies every capability, privacy included.
            return {"name": "token", "role": "admin", "via": "token", "owner": True,
                    "caps": sorted(CAPS_ALL)}
    data = _read_state(engine)
    if not _enabled(data):
        return {"name": "", "role": "admin", "via": "disabled", "owner": True,
                "caps": sorted(CAPS_ALL)}
    session = whoami(engine, cookie)
    if session is None:
        raise AuthError("未登录或会话已过期", code="unauthorized")
    if need_role == "admin" and session["role"] != "admin":
        raise AuthError("需要管理员角色", code="forbidden")
    return {"name": session["name"], "role": session["role"], "via": "cookie",
            "owner": bool(session.get("owner")),
            "caps": list(session.get("caps") or []),
            "must_change": bool(session.get("must_change")),
            "collections": session.get("collections")}


def set_collections(engine, payload: dict) -> dict:
    """Replace an account's collection whitelist; ``null`` means all non-hidden collections."""
    name = _user_name(payload)
    raw = payload.get("collections")
    if raw is None:
        wanted: list[str] | None = None
    elif isinstance(raw, (list, tuple, set)):
        names = [str(item).strip() for item in raw if str(item).strip()]
        if not names:
            raise AuthError("可见集合不能是空列表：留空表示全部", code="bad_request")
        wanted = sorted(set(names))
    else:
        raise AuthError("collections 必须是数组或 null", code="bad_request")
    with _lock(engine):
        data = _read_state(engine)
        _require_enabled(data)
        record = _require_user(_users(data), name)
        record["collections"] = wanted
        _write_state(engine, data)
    return {"ok": True, "user": _public(name, record)}


def grant_collection(engine, name: str, collection: str) -> None:
    """Add one collection to a whitelisted account; a ``None`` whitelist already sees it all."""
    target = str(collection or "").strip()
    if not target:
        return
    with _lock(engine):
        data = _read_state(engine)
        users = _users(data)
        record = users.get(str(name or ""))
        if not isinstance(record, dict):
            return
        current = record.get("collections")
        if current is None:
            return
        merged = sorted({str(item) for item in current if str(item)} | {target})
        if merged != list(current):
            record["collections"] = merged
            _write_state(engine, data)

def clear_cookie() -> str:
    """The Set-Cookie value that drops the session cookie."""
    return f"{COOKIE_NAME}=; Path=/; Max-Age=0; HttpOnly; SameSite=Lax"


# ------------------------------------------------------------------ login throttle


_throttle_lock = threading.Lock()
_fails: dict[tuple[str, str], list[float]] = {}
_locked_until: dict[tuple[str, str], float] = {}


def _throttle_key(ip: str, name: str) -> tuple[str, str]:
    return (str(ip or "").strip(), str(name or "").strip())


def _lock_remaining(key: tuple[str, str], now: float) -> int:
    until = _locked_until.get(key)
    if not until:
        return 0
    if until <= now:
        _locked_until.pop(key, None)
        _fails.pop(key, None)
        return 0
    return int(until - now) + 1


def _refuse_locked(key: tuple[str, str], now: float) -> None:
    with _throttle_lock:
        remaining = _lock_remaining(key, now)
    if remaining:
        raise AuthError(f"登录失败次数过多，请 {remaining} 秒后再试", code="too_many_attempts")


def _note_failure(key: tuple[str, str], now: float) -> None:
    with _throttle_lock:
        hits = [stamp for stamp in _fails.get(key, [])
                if now - stamp <= LOGIN_WINDOW_SECONDS]
        hits.append(now)
        if len(hits) >= LOGIN_MAX_FAILS:
            _locked_until[key] = now + LOGIN_LOCK_SECONDS
            _fails.pop(key, None)
        else:
            _fails[key] = hits


def _forget_failures(key: tuple[str, str]) -> None:
    with _throttle_lock:
        _fails.pop(key, None)
        _locked_until.pop(key, None)


def reset_login_limits() -> None:
    """Tests and the CLI use this; restarting the daemon clears the in-memory table too."""
    with _throttle_lock:
        _fails.clear()
        _locked_until.clear()


# ------------------------------------------------------------------ writes


def bootstrap(engine, payload: dict) -> dict:
    """Create the first admin; only valid while the panel has no users at all."""
    name = _name(payload)
    password = _password(payload)
    with _lock(engine):
        data = _read_state(engine)
        if _enabled(data):
            raise AuthError("后台已启用，不能重复初始化", code="conflict")
        record = _hash_password(password)
        record.update({"role": "admin", "created_at": time.time(),
                       "session_epoch": 0, "must_change": False, "disabled": False,
                       "owner": True, "collections": None})
        data["users"] = {name: record}
        data["session_ttl_hours"] = DEFAULT_TTL_HOURS
        _write_state(engine, data)
    return {"ok": True, "user": _public(name, record)}


def add_user(engine, payload: dict) -> dict:
    """A new account starts with ``must_change``: the first sign-in has to replace the password."""
    name = _name(payload)
    password = _password(payload)
    role = _role(payload, default="viewer")
    with _lock(engine):
        data = _read_state(engine)
        _require_enabled(data)
        users = _users(data)
        if name in users:
            raise AuthError(f"用户已存在：{name}", code="conflict")
        record = _hash_password(password)
        record.update({"role": role, "created_at": time.time(), "session_epoch": 0,
                       "must_change": True, "disabled": False, "owner": False,
                       "collections": None})
        users[name] = record
        data["users"] = users
        _write_state(engine, data)
    return {"ok": True, "user": _public(name, record)}


def remove_user(engine, payload: dict) -> dict:
    name = _user_name(payload)
    with _lock(engine):
        data = _read_state(engine)
        _require_enabled(data)
        users = _users(data)
        record = _require_user(users, name)
        if _owner(record):
            raise AuthError("owner 账号不能删除", code="conflict")
        if _role_of(record) == "admin" and _admin_count(users) <= 1:
            raise AuthError("不能删除最后一个管理员", code="conflict")
        del users[name]
        data["users"] = users
        _write_state(engine, data)
    return {"ok": True, "name": name}


def set_password(engine, payload: dict) -> dict:
    """Admin reset: the new password works immediately, every older session of that user dies."""
    name = _user_name(payload)
    password = _password(payload)
    with _lock(engine):
        data = _read_state(engine)
        _require_enabled(data)
        users = _users(data)
        record = _require_user(users, name)
        record.update(_hash_password(password))
        record["role"] = _role_of(record)
        record["session_epoch"] = _epoch(record) + 1
        record["password_changed_at"] = time.time()
        users[name] = record
        data["users"] = users
        _write_state(engine, data)
    return {"ok": True, "user": _public(name, record)}


def set_role(engine, payload: dict) -> dict:
    name = _user_name(payload)
    role = _role(payload)
    with _lock(engine):
        data = _read_state(engine)
        _require_enabled(data)
        users = _users(data)
        record = _require_user(users, name)
        if _owner(record) and role != "admin":
            raise AuthError("owner 账号必须保持管理员", code="conflict")
        if _role_of(record) == "admin" and role != "admin" and _admin_count(users) <= 1:
            raise AuthError("不能降级最后一个管理员", code="conflict")
        record["role"] = role
        users[name] = record
        data["users"] = users
        _write_state(engine, data)
    return {"ok": True, "user": _public(name, record)}


def set_disabled(engine, payload: dict) -> dict:
    """Stop or resume an account; stopping retires every session it holds right away."""
    name = _user_name(payload)
    disabled = bool((payload or {}).get("disabled", True))
    with _lock(engine):
        data = _read_state(engine)
        _require_enabled(data)
        users = _users(data)
        record = _require_user(users, name)
        if _owner(record) and disabled:
            raise AuthError("owner 账号不能停用", code="conflict")
        record["disabled"] = disabled
        if disabled:
            record["session_epoch"] = _epoch(record) + 1
        users[name] = record
        data["users"] = users
        _write_state(engine, data)
    return {"ok": True, "user": _public(name, record)}


def _session_result(engine, data: dict[str, Any], name: str,
                    record: dict[str, Any], *, ttl_hours: int = 0) -> dict:
    role = _role_of(record)
    ttl = _valid_ttl(ttl_hours) or _record_ttl(data, record)
    exp = int(time.time()) + ttl * 3600
    cookie = _make_cookie(_secret(engine), name, role, exp, epoch=_epoch(record))
    return {
        "user": {"name": name, "role": role},
        "must_change": _must_change(record),
        "cookie": cookie,
        "max_age": ttl * 3600,
        "expires_at": float(exp),
    }


def authenticate(engine, user: str, password: str, *, ip: str = "") -> dict:
    """Check a password; repeated failures for the same (ip, name) lock it for a while."""
    name = str(user or "").strip()
    key = _throttle_key(ip, name)
    now = time.time()
    _refuse_locked(key, now)
    data = _read_state(engine)
    record = _users(data).get(name)
    if not isinstance(record, dict) or not _verify_password(str(password or ""), record):
        _note_failure(key, now)
        raise AuthError("用户名或口令不对", code="bad_credentials")
    if record.get("disabled"):
        _note_failure(key, now)
        raise AuthError("这个账号已被停用", code="forbidden")
    _forget_failures(key)
    # last_login_at is informational; it must not decide whether the sign-in succeeds.
    with _lock(engine):
        latest = _read_state(engine)
        record = _users(latest).get(name)
        if isinstance(record, dict):
            record["last_login_at"] = now
            if str(ip or "").strip():
                record["last_login_ip"] = str(ip).strip()
            latest["users"][name] = record
            _write_state(engine, latest)
    if not isinstance(record, dict):
        raise AuthError("这个账号刚被删除", code="bad_credentials")
    return _session_result(engine, latest, name, record)


def create_account(engine, *, name: str, password: str, role: str = "admin",
                   must_change: bool = False, session_ttl_hours: int = 0) -> dict:
    """Create an account for onboarding: no forced password change, optional long session."""
    payload = {"name": name, "password": password, "role": role}
    name = _name(payload)
    password = _password(payload)
    role = _role(payload, default="admin")
    ttl = _valid_ttl(int(session_ttl_hours or 0))
    with _lock(engine):
        data = _read_state(engine)
        users = _users(data)
        if not users:
            raise AuthError("后台还没有 owner：先用 bootstrap 建第一个账号", code="conflict")
        if name in users:
            raise AuthError(f"用户已存在：{name}", code="conflict")
        record = _hash_password(password)
        record.update({"role": role, "created_at": time.time(), "session_epoch": 0,
                       "must_change": bool(must_change), "disabled": False, "owner": False,
                       "collections": None})
        if ttl:
            record["session_ttl_hours"] = ttl
        users[name] = record
        data["users"] = users
        _write_state(engine, data)
    return {"ok": True, "user": _public(name, record)}


def set_account_ttl(engine, name: str, hours: int) -> dict:
    """Per-account session lifetime; 0 removes the override and falls back to the global one."""
    who = str(name or "").strip()
    ttl = _valid_ttl(int(hours or 0))
    with _lock(engine):
        data = _read_state(engine)
        _require_enabled(data)
        users = _users(data)
        record = _require_user(users, who)
        if ttl:
            record["session_ttl_hours"] = ttl
        else:
            record.pop("session_ttl_hours", None)
        users[who] = record
        data["users"] = users
        _write_state(engine, data)
    return {"ok": True, "user": _public(who, record)}


def session_for(engine, name: str, *, ttl_hours: int = 0) -> dict:
    """Issue a session for *name* without a password: only onboarding tokens reach this."""
    name = str(name or "").strip()
    with _lock(engine):
        data = _read_state(engine)
        _require_enabled(data)
        record = _require_user(_users(data), name)
    if record.get("disabled"):
        raise AuthError("这个账号已被停用", code="forbidden")
    data = _read_state(engine)
    return _session_result(engine, data, name, record, ttl_hours=ttl_hours)


def change_password(engine, name: str, old: str, new: str) -> dict:
    """Signed in: replace your own password. Every session issued before this is retired."""
    new_password = str(new or "")
    if len(new_password) < MIN_PASSWORD:
        raise AuthError(f"口令至少 {MIN_PASSWORD} 位")
    who = str(name or "").strip()
    with _lock(engine):
        data = _read_state(engine)
        _require_enabled(data)
        users = _users(data)
        record = _require_user(users, who)
        if record.get("disabled"):
            raise AuthError("这个账号已被停用", code="forbidden")
        if not _verify_password(str(old or ""), record):
            raise AuthError("旧口令不对", code="bad_credentials")
        if _verify_password(new_password, record):
            raise AuthError("新口令不能与旧口令相同")
        record.update(_hash_password(new_password))
        record["must_change"] = False
        record["session_epoch"] = _epoch(record) + 1
        record["password_changed_at"] = time.time()
        users[who] = record
        data["users"] = users
        _write_state(engine, data)
    return _session_result(engine, data, who, record)
