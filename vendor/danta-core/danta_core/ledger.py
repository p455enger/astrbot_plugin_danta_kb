"""Per-chat file ledger shared by every front end.

AstrBot notices, DSH uploads and the QQ gateway all report "this person put a file in this
chat". The ledger keeps just enough to answer "which of my recent files can I hand to the
library?" without holding the file: platform, chat, sender, name, size, an opaque ref the
front end can re-resolve into a download, and the入库 outcome.

Storage is one JSON file under the runtime home. Core is a single process, so a module lock is
enough; writers must go through ``record``/``mark`` which persist atomically.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any, Iterable

DEFAULT_DAYS = 3
DEFAULT_MAX_ITEMS = 100
STATES = ("recorded", "downloading", "ready", "failed", "too_big", "handed", "ingested")


def _atomic_write(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, path)


class FileLedger:
    def __init__(self, home: str | os.PathLike, *, days: int = DEFAULT_DAYS,
                 max_items: int = DEFAULT_MAX_ITEMS):
        self.path = Path(home) / "knowledge" / "danta-files.json"
        self.days = max(1, int(days))
        self.max_items = max(1, int(max_items))
        self._items: list[dict[str, Any]] | None = None

    # -- persistence --------------------------------------------------------

    def _load(self) -> list[dict[str, Any]]:
        if self._items is not None:
            return self._items
        items: list[dict[str, Any]] = []
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(raw, dict) and isinstance(raw.get("items"), list):
                items = [i for i in raw["items"] if isinstance(i, dict)]
        except (OSError, ValueError):
            items = []
        self._items = items
        return items

    def _persist(self) -> None:
        _atomic_write(self.path, {"version": 1, "days": self.days, "items": self._load()})

    def _prune(self) -> None:
        cutoff = time.time() - self.days * 86400
        items = [i for i in self._load() if float(i.get("ts") or 0) >= cutoff]
        per_chat: dict[str, int] = {}
        kept: list[dict[str, Any]] = []
        for item in reversed(items):
            key = str(item.get("platform")) + "\x00" + str(item.get("chat"))
            per_chat[key] = per_chat.get(key, 0) + 1
            if per_chat[key] <= self.max_items:
                kept.append(item)
        self._items = list(reversed(kept))

    # -- writes -------------------------------------------------------------

    def record(self, *, platform: str, chat: str, user: str, name: str,
               size: int = 0, ref: dict[str, Any] | None = None,
               user_name: str = "", chat_name: str = "") -> dict[str, Any]:
        """Insert one file sighting. Same (platform, chat, ref) is idempotent."""
        chat_key = str(chat or "")
        ref = ref or {}
        ref_key = str(ref.get("id") or ref.get("file_id") or "")
        for item in self._load():
            if (str(item.get("platform")) == str(platform)
                    and str(item.get("chat")) == chat_key
                    and ref_key and str((item.get("ref") or {}).get("id") or "") == ref_key):
                return item
        ledger_id = hashlib.sha1(
            f"{platform}\x00{chat_key}\x00{user}\x00{name}\x00{time.time()}".encode()
        ).hexdigest()[:12]
        item = {
            "id": ledger_id,
            "ts": time.time(),
            "platform": str(platform),
            "chat": chat_key,
            "chat_name": str(chat_name),
            "user": str(user),
            "user_name": str(user_name),
            "name": str(name or "文件"),
            "size": int(size or 0),
            "ref": ref,
            "state": "recorded",
            "doc_id": None,
            "note": "",
        }
        self._load().append(item)
        self._prune()
        self._persist()
        return item

    def mark(self, ledger_id: str, *, state: str, doc_id: int | None = None,
             note: str = "") -> dict[str, Any] | None:
        if state not in STATES:
            raise ValueError(f"未知状态：{state}")
        item = self.get(ledger_id)
        if item is None:
            return None
        item["state"] = state
        if doc_id is not None:
            item["doc_id"] = int(doc_id)
        if note:
            item["note"] = str(note)
        self._persist()
        return item

    # -- reads --------------------------------------------------------------

    def get(self, ledger_id: str) -> dict[str, Any] | None:
        for item in self._load():
            if str(item.get("id")) == str(ledger_id):
                return item
        return None

    def recent(self, *, platform: str, chat: str, user: str, limit: int = 10,
               include_done: bool = False) -> list[dict[str, Any]]:
        cutoff = time.time() - self.days * 86400
        done = {"handed", "ingested"}
        rows = [
            i for i in self._load()
            if str(i.get("platform")) == str(platform)
            and str(i.get("chat")) == str(chat)
            and str(i.get("user")) == str(user)
            and float(i.get("ts") or 0) >= cutoff
            and (include_done or str(i.get("state")) not in done)
        ]
        rows.sort(key=lambda i: (float(i.get("ts") or 0), str(i.get("id"))), reverse=True)
        return rows[: max(1, int(limit))]

    def counts(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for item in self._load():
            key = str(item.get("state") or "")
            out[key] = out.get(key, 0) + 1
        return out

    def all(self) -> Iterable[dict[str, Any]]:
        return tuple(self._load())
