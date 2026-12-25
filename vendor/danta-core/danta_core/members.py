"""Member nicknames for the console.

The library treats ``plugins.kb.uploaders`` as openids: openids are what the platform hands the
bot and what a permission list must store, because a nickname can change or be shared. But an
operator looking at the roster sees 32 hex characters and cannot tell who is who, and the same
operator cannot paste a nickname into a field that refuses anything but hex.

The kb plugin already knows this file: ``_name_cache_path()`` reads
``<home>/platforms/qqbot/member-names.json`` and turns unique nicknames back into openids (that is
how ``/kb uploader add <nickname>`` works). So this module only owns the write side of that same
file for the console: chat adapters report ``(room, user, nickname)`` as messages arrive, and the
console resolves a pasted nickname through the very index the library uses.

File shape, kept identical to the one the qqbot plugin writes so ``plugins.kb`` reads it
unchanged::

    {"members": {"<chat>|<openid>": {"name": "...", "ts": 1761...}},
     "groups": {"<chat>": {"name": "..."}},
     "updated_at": 1761...}

Only ``members`` is written here; ``groups`` and anything else already in the file is preserved.
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
from pathlib import Path
from typing import Any

MAX_NAMES = 2000  # same bound the qqbot plugin uses, so a busy group cannot grow the file forever
MAX_NAME_CHARS = 40
OPENID_RE = re.compile(r"^[0-9A-Fa-f]{32}$")
_CONTROL = re.compile(r"[\x00-\x1f\x7f]")
# Chat adapters, the console and the MCP path can all report a nickname at once. Reading,
# merging and writing under one lock is what keeps the last writer from dropping the other.
_STORE_LOCK = threading.Lock()


class MembersError(Exception):
    """Bad nickname request; the HTTP layer maps ``code`` to a status."""

    def __init__(self, message: str, *, code: str = "bad_request"):
        super().__init__(message)
        self.code = code


# ---------------------------------------------------------------------- paths


def names_path(home: Any) -> Path:
    """Where the kb plugin looks for nicknames (``_name_cache_path`` in ``plugins/kb``）。"""
    return Path(str(home)) / "platforms" / "qqbot" / "member-names.json"


def _home(engine: Any) -> Path:
    return Path(str(getattr(engine, "home", engine)))


# ---------------------------------------------------------------------- store


def read_store(home: Any) -> dict[str, Any]:
    """The file as a dict; a missing or broken file reads as ``{"members": {}}``."""
    path = names_path(home)
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raw = {}
    store = raw if isinstance(raw, dict) else {}
    members = store.get("members")
    if not isinstance(members, dict):
        store["members"] = {}
    groups = store.get("groups")
    if not isinstance(groups, dict):
        store["groups"] = {}
    return store


def write_store(home: Any, store: dict[str, Any]) -> Path:
    """Replace the file atomically and keep it bounded; returns the path written."""
    members = store.get("members")
    if not isinstance(members, dict):
        members = {}
        store["members"] = members
    if len(members) > MAX_NAMES:
        newest = sorted(members, key=lambda key: float(_entry_ts(members[key])), reverse=True)
        for stale in newest[MAX_NAMES:]:
            members.pop(stale, None)
    store["updated_at"] = time.time()
    path = names_path(home)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f"{path.suffix}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps(store, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, path)
    return path


def _entry_ts(entry: Any) -> float:
    if isinstance(entry, dict):
        try:
            return float(entry.get("ts") or 0)
        except (TypeError, ValueError):
            return 0.0
    return 0.0


# ------------------------------------------------------------------ reading


def names(home: Any) -> dict[str, str]:
    """``{openid: nickname}``; the newest entry for a user wins across rooms."""
    best: dict[str, tuple[float, str]] = {}
    for key, entry in read_store(home)["members"].items():
        openid = str(key).rsplit("|", 1)[-1].strip().lower()
        name = str((entry or {}).get("name") if isinstance(entry, dict) else entry or "").strip()
        if not OPENID_RE.match(openid) or not name:
            continue
        ts = _entry_ts(entry)
        if openid not in best or ts >= best[openid][0]:
            best[openid] = (ts, name)
    return {openid: name for openid, (_, name) in best.items()}


def rows(home: Any) -> list[dict[str, Any]]:
    """One row per known user, newest first: ``{id, name, chat_id, ts, chats}``."""
    seen: dict[str, dict[str, Any]] = {}
    for key, entry in read_store(home)["members"].items():
        chat, _, openid = str(key).partition("|")
        openid = openid.strip().lower() or chat.strip().lower()
        chat = chat.strip()
        name = str((entry or {}).get("name") if isinstance(entry, dict) else entry or "").strip()
        if not OPENID_RE.match(openid) or not name:
            continue
        ts = _entry_ts(entry)
        row = seen.get(openid)
        if row is None:
            seen[openid] = {"id": openid, "name": name, "ts": ts, "chats": [chat] if chat else []}
        else:
            if ts > row["ts"]:
                row["name"], row["ts"] = name, ts
            if chat and chat not in row["chats"]:
                row["chats"].append(chat)
    ordered = sorted(seen.values(), key=lambda row: (-float(row["ts"]), row["name"]))
    for row in ordered:
        row["name"] = row["name"][:MAX_NAME_CHARS]
    return ordered


def _loose(text: str) -> str:
    """Nickname comparison key: no spaces, no case; matches how ``plugins.kb`` looks names up."""
    return "".join(str(text or "").split()).casefold()


def resolve(home: Any, token: str) -> str:
    """Turn one pasted token into an openid: 32 hex passes through, otherwise a unique nickname.

    Returns the lowercase openid. Raises ``MembersError`` when the nickname is unknown (nobody the
    bot has seen) or shared by more than one person — guessing there is how access goes wrong.
    """
    text = str(token or "").strip()
    if not text:
        raise MembersError("没有给出昵称或 openid")
    if OPENID_RE.match(text):
        return text.lower()
    wanted = _loose(text)
    matches = [row for row in rows(home) if _loose(row["name"]) == wanted]
    if len(matches) == 1:
        return matches[0]["id"]
    if not matches:
        raise MembersError(
            f"没有哪个见过的成员叫「{text}」——让他先给机器人发一条消息，或直接贴 openid")
    same = "；".join(f"「{row['name']}」{row['id']}" for row in matches[:5])
    raise MembersError(f"「{text}」有多个同名成员（{same}），没法确定是谁 —— 请直接贴 openid")


# ------------------------------------------------------------------ writing


def clean_name(raw: Any) -> str:
    """Compact a display name: trim, drop control characters, collapse whitespace, cap length."""
    text = _CONTROL.sub("", str(raw or "").replace("\u200b", "").replace("\ufeff", ""))
    text = " ".join(text.split())
    return text[:MAX_NAME_CHARS]


def record(engine: Any, caller: dict[str, Any], name: Any) -> dict[str, Any]:
    """Store one nickname reported by a chat adapter; only writes when it actually changed.

    ``caller`` already passed ``agent.normalize_caller`` in the HTTP path. The key is
    ``<chat_id>|<openid>`` because that is the pair the qqbot plugin caches and ``plugins.kb``
    splits on the last ``|``; a private chat therefore caches ``<user_id>|<user_id>``.
    """
    who = caller if isinstance(caller, dict) else {}
    openid = str(who.get("user_id") or "").strip().lower()
    chat = str(who.get("chat_id") or "").strip().lower() or openid
    label = clean_name(name)
    if not OPENID_RE.match(openid):
        raise MembersError(f"user_id 不是 openid：{openid or '（空）'}")
    if not label:
        raise MembersError("昵称不能为空")
    home = _home(engine)
    key = f"{chat}|{openid}"
    with _STORE_LOCK:
        return _record_locked(home, key, openid, label)


def _record_locked(home: Any, key: str, openid: str, label: str) -> dict[str, Any]:
    store = read_store(home)
    members = store["members"]
    current = members.get(key)
    if isinstance(current, dict) and str(current.get("name") or "") == label:
        return {"ok": True, "changed": False, "id": openid, "name": label,
                "path": str(names_path(home))}
    members[key] = {"name": label, "ts": time.time()}
    path = write_store(home, store)
    return {"ok": True, "changed": True, "id": openid, "name": label, "key": key,
            "path": str(path)}
