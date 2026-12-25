"""Backups, exports, and uploads cleanup for the admin panel (section ④).

Everything here is a plain function over ``DantaEngine``: it knows nothing about HTTP or the
panel. The SQLite copy uses ``Connection.backup`` (the online backup API) instead of copying the
file, because the live database runs in WAL mode and the daemon keeps serving/searching while a
backup runs: a byte copy of ``kb.db`` would miss the ``-wal`` pages or capture a torn snapshot.
``backup()`` reads the database through the writing connection and produces a consistent copy.

Return values are plain JSON types; ``Path`` objects are stringified before they leave.
"""

from __future__ import annotations

import csv
import io
import json
import shutil
import sqlite3
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Iterable

from . import scope

MAX_JOBS = 8
BACKUP_PAGES = 2048
EXPORT_LIMIT = 100000

#: csv columns, in the order the contract fixes them (panel/doc may rely on it)
EXPORT_COLUMNS = (
    "id", "title", "collection", "language", "pages", "chars", "chunks",
    "source_type", "quality", "added_at", "trash",
)

_JOBS_LOCK = threading.RLock()
_JOBS: dict[str, dict[str, Any]] = {}


class BackupError(Exception):
    """Bad request from the panel; the HTTP layer maps ``code`` to a status."""

    def __init__(self, message: str, *, code: str = "bad_request"):
        super().__init__(message)
        self.code = code


# ------------------------------------------------------------------ small helpers


def _home(engine) -> Path:
    return Path(str(engine.home))


def _backup_root(engine) -> Path:
    return _home(engine) / "backups"


def _db_dir(engine) -> Path:
    path = _backup_root(engine) / "db"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _uploads_dir(engine) -> Path:
    return _home(engine) / "knowledge" / "uploads"


def _trash_root(engine) -> Path:
    return _backup_root(engine) / "uploads-trash"


def _db_file(engine) -> Path:
    # status() is the public way to learn the live db path; it also creates the file on a fresh
    # home, which is exactly what the size/space checks need to see.
    return Path(str(engine.status()["db"]))


def _source_bytes(engine) -> int:
    """Bytes the copy has to hold: the database plus its WAL (backup folds WAL pages in)."""
    total = 0
    db = _db_file(engine)
    for path in (db, Path(str(db) + "-wal")):
        try:
            total += int(path.stat().st_size)
        except OSError:
            pass
    return total


def _free_bytes(engine) -> int:
    try:
        return int(shutil.disk_usage(str(_home(engine))).free)
    except OSError:
        return 0


def _stamp() -> str:
    return time.strftime("%Y%m%d-%H%M%S")


def _has_table(conn, name: str) -> bool:
    row = conn.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
                       (str(name),)).fetchone()
    return row is not None


def _unique(base: Path) -> Path:
    """``base`` if free, else ``base-2``, ``base-3``… (never overwrite an existing backup)."""
    if not base.exists():
        return base
    for number in range(2, 1000):
        candidate = base.with_name(f"{base.stem}-{number}{base.suffix}")
        if not candidate.exists():
            return candidate
    raise BackupError("同名备份太多，稍后再试", code="conflict")


def _safe_label(raw: Any) -> str:
    """Label goes into a file name: keep letters/digits/dash/underscore only."""
    text = "".join(ch for ch in str(raw or "") if ch.isalnum() or ch in "-_")
    return text[:40]


def _label_of(name: str) -> str:
    """Recover the label from ``kb-YYYYmmdd-HHMMSS[-label].db``."""
    parts = Path(name).stem.split("-")
    return "-".join(parts[3:]) if len(parts) > 3 else ""


def _file_stem(title: Any, doc_id: int) -> str:
    clean = "".join(ch for ch in str(title or "") if ch not in '\\/:*?"<>|\r\n\t').strip(". ")
    return clean[:80] or f"doc-{int(doc_id)}"


def _library(engine):
    # danta_plugin_kb is loaded by path; touching engine.kb registers it first.
    engine.kb  # noqa: B018
    from danta_plugin_kb import library  # noqa: PLC0415

    return library


def _store(engine):
    engine.kb  # noqa: B018
    from danta_plugin_kb import store  # noqa: PLC0415

    return store


def _active_upload_names() -> set[str]:
    """Basenames of files a queued/running upload job is still using.

    ``admin.uploads_state()`` is the public view but it drops ``job["path"]``, so the file name
    cannot be recovered from it; read the job table behind it (same lock the upload queue uses).
    Without this, cleanup would move a file that a worker thread is about to ingest.
    """
    from . import admin  # noqa: PLC0415  (admin is the module that owns the upload queue)

    jobs = getattr(admin, "_JOBS", None)
    lock = getattr(admin, "_JOBS_LOCK", None)
    if not isinstance(jobs, dict) or lock is None:
        return set()
    with lock:
        entries = list(jobs.values())
    names: set[str] = set()
    for job in entries:
        if str(job.get("state") or "") not in ("queued", "running"):
            continue
        raw = str(job.get("path") or "")
        if raw:
            names.add(Path(raw).name)
        elif job.get("id") and job.get("name"):
            # Fallback for a job whose temp path was not recorded: open_upload() names the file
            # "<job-id>-<name>", which is enough to match it on disk.
            names.add(f"{job['id']}-{job['name']}")
    return names


# ------------------------------------------------------------------ backups


def _job_view(job: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": job["id"],
        "state": job["state"],
        "percent": int(job.get("percent") or 0),
        "done_pages": int(job.get("done_pages") or 0),
        "total_pages": int(job.get("total_pages") or 0),
        "name": job.get("name") or "",
        "error": job.get("error") or "",
        "started_at": float(job.get("started_at") or 0),
        "finished_at": float(job.get("finished_at") or 0),
    }


def backups(engine) -> dict[str, Any]:
    """Existing database backups, newest first, plus the free space the page needs to warn on."""
    directory = _db_dir(engine)
    rows: list[dict[str, Any]] = []
    for path in directory.glob("*.db"):
        try:
            stat = path.stat()
        except OSError:
            continue
        rows.append({
            "name": path.name,
            "size": int(stat.st_size),
            "ts": float(stat.st_mtime),
            "label": _label_of(path.name),
        })
    rows.sort(key=lambda item: (item["ts"], item["name"]), reverse=True)
    return {
        "dir": str(directory),
        "free_bytes": _free_bytes(engine),
        "source_bytes": _source_bytes(engine),
        "rows": rows,
    }


def create(engine, label: str = "") -> dict[str, Any]:
    """Start one background backup; only one may run at a time.

    The space check happens here, on the calling thread, so a full disk is a 4xx-style error
    instead of a job that fails a second later: the copy needs roughly the source size again.
    """
    tag = _safe_label(label)
    directory = _db_dir(engine)
    source_bytes = _source_bytes(engine)
    free_bytes = _free_bytes(engine)
    if free_bytes <= source_bytes * 1.05:
        raise BackupError(
            f"磁盘余量不足：备份约需 {int(source_bytes * 1.05 / 1048576)} MB，"
            f"剩余 {free_bytes // 1048576} MB",
            code="no_space",
        )
    name = f"kb-{_stamp()}" + (f"-{tag}" if tag else "") + ".db"
    target = _unique(directory / name)
    job: dict[str, Any] = {
        "id": uuid.uuid4().hex[:12],
        "state": "running",
        "percent": 0,
        "done_pages": 0,
        "total_pages": 0,
        "name": target.name,
        "error": "",
        "started_at": time.time(),
        "finished_at": 0.0,
        "label": tag,
        "path": str(target),
    }
    with _JOBS_LOCK:
        if any(item["state"] == "running" for item in _JOBS.values()):
            raise BackupError("已有备份任务在进行，等它结束再试", code="conflict")
        _JOBS[job["id"]] = job
        while len(_JOBS) > MAX_JOBS:
            finished = [item for item in _JOBS.values()
                        if item["id"] != job["id"] and item["state"] != "running"]
            if not finished:
                break
            oldest = min(finished, key=lambda item: item.get("started_at") or 0)
            _JOBS.pop(oldest["id"], None)
    threading.Thread(target=_run_backup, args=(engine, job),
                     name=f"backup-{job['id']}", daemon=True).start()
    return {"ok": True, "job": _job_view(job)}


def _run_backup(engine, job: dict[str, Any]) -> None:
    """Worker: online backup on its own thread, progress written into the shared job dict."""
    target = Path(job["path"])
    dest: sqlite3.Connection | None = None
    try:
        source = engine.conn
        try:
            job["total_pages"] = int(source.execute("PRAGMA page_count").fetchone()[0])
        except Exception:
            job["total_pages"] = 0
        dest = sqlite3.connect(str(target), timeout=30.0)

        def progress(status: int, remaining: int, total: int) -> None:
            total = int(total or 0)
            done = max(0, total - int(remaining or 0))
            job["total_pages"] = total
            job["done_pages"] = done
            job["percent"] = int(done * 100 / total) if total else 0
            return None

        source.backup(dest, pages=BACKUP_PAGES, progress=progress)
        job["done_pages"] = int(job["total_pages"])
        job["percent"] = 100
        job["state"] = "done"
    except Exception as exc:  # a failed backup must not kill the worker thread
        job["state"] = "failed"
        job["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        if dest is not None:
            try:
                dest.close()
            except Exception:
                pass
        if job["state"] == "failed":
            try:
                target.unlink(missing_ok=True)  # never leave a half-written .db behind
            except OSError:
                pass
        job["finished_at"] = time.time()


def jobs(engine) -> dict[str, Any]:
    """Backup jobs, newest first. Finished jobs stay until MAX_JOBS pushes them out."""
    with _JOBS_LOCK:
        ordered = sorted(_JOBS.values(),
                         key=lambda item: (item.get("started_at") or 0, item["id"]),
                         reverse=True)
        return {"jobs": [_job_view(item) for item in ordered]}


def remove(engine, name: str) -> dict[str, Any]:
    """Delete one backup. Only a plain ``*.db`` directly under ``backups/db`` is addressable."""
    raw = str(name or "")
    simple = Path(raw)
    if not raw or simple.name != raw or raw in (".", "..") or simple.suffix.lower() != ".db":
        raise BackupError("只能删除 backups/db 下的一级 .db 备份", code="forbidden")
    with _JOBS_LOCK:
        running = {item["name"] for item in _JOBS.values() if item["state"] == "running"}
    if raw in running:
        raise BackupError("这个备份正在写入，等它结束再删", code="conflict")
    directory = _db_dir(engine)
    target = directory / raw
    if not target.is_file():
        raise BackupError(f"没有这个备份：{raw}", code="not_found")
    target.unlink()
    return {"ok": True, "name": raw}


# ------------------------------------------------------------------ exports


def _row_export(row: dict[str, Any]) -> dict[str, Any]:
    quality = row.get("quality")
    if not isinstance(quality, list):
        quality = [] if quality in (None, "") else [quality]
    return {
        "id": int(row.get("id") or 0),
        "title": str(row.get("title") or ""),
        "collection": str(row.get("collection") or ""),
        "language": str(row.get("language") or ""),
        "pages": int(row.get("pages") or 0),
        "chars": int(row.get("chars") or 0),
        "chunks": int(row.get("chunks") or 0),
        "source_type": str(row.get("source_type") or ""),
        "quality": [str(item) for item in quality],
        "added_at": str(row.get("added_at") or ""),
        "trash": bool(row.get("trash")),
    }


def export_library(engine, *, q: str = "", collections: Iterable[str] = (), trash: bool = False,
                   fmt: str = "csv") -> dict[str, Any]:
    """Whole (filtered) library as one downloadable text body.

    The panel streams ``text`` straight into the response, so this returns ``str`` and not bytes;
    the CSV carries a UTF-8 BOM because Excel otherwise opens Chinese titles as mojibake.
    """
    library = _library(engine)
    conn = engine.conn
    wanted = scope.effective(list(collections))
    if trash:
        # The trash tables live outside store.init_schema and are created on first use
        # (library.ensure_schema). On a library where nothing was ever deleted they do not exist,
        # and list_library(trash=True) would raise "no such table: doc_trash"; an absent table is
        # exactly an empty trash, so answer with zero rows instead of a 500.
        blocked = scope.restricted() and not wanted
        result = {"rows": [], "total": 0} if (blocked or not _has_table(conn, "doc_trash")) else \
            library.list_library(conn, collections=list(wanted or ()), trash=True, limit=EXPORT_LIMIT)
    elif scope.restricted() and not wanted:
        result = {"rows": [], "total": 0}
    else:
        result = library.list_library(
            conn,
            query=str(q or ""),
            collections=[str(item) for item in (wanted or ()) if str(item).strip()],
            trash=False,
            limit=EXPORT_LIMIT,
        )
    stamp = _stamp()
    if fmt == "json":
        payload = {
            "rows": [_row_export(dict(row)) for row in result["rows"]],
            "total": int(result["total"]),
        }
        return {
            "filename": f"library-{stamp}.json",
            "content_type": "application/json; charset=utf-8",
            "text": json.dumps(payload, ensure_ascii=False),
        }
    if fmt != "csv":
        raise BackupError(f"fmt 只能是 csv / json，收到「{fmt}」")
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=EXPORT_COLUMNS)
    writer.writeheader()
    for row in result["rows"]:
        view = _row_export(dict(row))
        writer.writerow({
            **view,
            "quality": ";".join(view["quality"]),
            "trash": 1 if view["trash"] else 0,
        })
    return {
        "filename": f"library-{stamp}.csv",
        "content_type": "text/csv; charset=utf-8",
        "text": "\ufeff" + buffer.getvalue(),
    }


def export_doc(engine, doc_id: int, fmt: str = "md") -> dict[str, Any]:
    """One document, rebuilt from its chunks so the export matches what search returns."""
    if fmt not in ("md", "txt"):
        raise BackupError(f"fmt 只能是 md / txt，收到「{fmt}」")
    store = _store(engine)
    conn = engine.conn
    doc = store.doc_row(conn, int(doc_id))
    if doc is None:
        raise BackupError(f"没有这本书：{doc_id}", code="not_found")
    if not scope.allows(str(doc["collection"] or "")):
        raise BackupError(f"没有这本书：{doc_id}", code="not_found")
    chunks = conn.execute(
        "SELECT ordinal, page, text FROM chunks WHERE doc_id = ? ORDER BY ordinal",
        (int(doc_id),),
    ).fetchall()
    title = str(doc["title"] or "")
    stem = _file_stem(title, int(doc_id))
    stamp = _stamp()
    if fmt == "txt":
        body = "\n\n".join(str(chunk["text"] or "") for chunk in chunks)
        return {
            "filename": f"{stem}-{stamp}.txt",
            "content_type": "text/plain; charset=utf-8",
            "text": body,
        }
    lines = [
        f"# {title}",
        "",
        f"- 集合：{str(doc['collection'] or '')} / 页数：{int(doc['pages'] or 0)}"
        f" / 字符：{int(doc['chars'] or 0)}",
        "",
    ]
    for chunk in chunks:
        page = chunk["page"]
        heading = f"## 第 {int(chunk['ordinal'])} 块"
        if page is not None:
            heading += f"（第 {int(page)} 页）"
        lines.extend([heading, "", str(chunk["text"] or ""), ""])
    return {
        "filename": f"{stem}-{stamp}.md",
        "content_type": "text/markdown; charset=utf-8",
        "text": "\n".join(lines).rstrip() + "\n",
    }


# ------------------------------------------------------------------ uploads cleanup


def uploads_scan(engine, *, older_than_minutes: int = 60) -> dict[str, Any]:
    """Files sitting in ``knowledge/uploads`` and whether cleanup may move them.

    ``active`` means "do not touch": either an upload job (queued/running) has the file open, or
    its mtime is newer than the threshold. Both checks are needed — a job that just started has an
    old-looking temp file only after a slow client upload, and a file the job already finished
    with is stale as soon as it exceeds the threshold.
    """
    minutes = max(0, int(older_than_minutes))
    directory = _uploads_dir(engine)
    now = time.time()
    cutoff = now - minutes * 60
    active_names = _active_upload_names()
    rows: list[dict[str, Any]] = []
    entries: list[Path] = []
    try:
        entries = [path for path in directory.iterdir() if path.is_file()]
    except OSError:
        entries = []
    for path in entries:
        try:
            stat = path.stat()
        except OSError:
            continue
        is_active = path.name in active_names or stat.st_mtime > cutoff
        rows.append({
            "name": path.name,
            "size": int(stat.st_size),
            "mtime": float(stat.st_mtime),
            "age_minutes": round((now - stat.st_mtime) / 60.0, 1),
            "active": bool(is_active),
        })
    rows.sort(key=lambda item: (-item["mtime"], item["name"]))
    return {
        "dir": str(directory),
        "older_than_minutes": minutes,
        "rows": rows,
        "total": {
            "files": len(rows),
            "bytes": sum(item["size"] for item in rows),
            "active_files": sum(1 for item in rows if item["active"]),
            "stale_files": sum(1 for item in rows if not item["active"]),
            "stale_bytes": sum(item["size"] for item in rows if not item["active"]),
        },
    }


def clean_uploads(engine, *, older_than_minutes: int = 60, dry_run: bool = True) -> dict[str, Any]:
    """Move stale upload files into ``backups/uploads-trash/<ts>/`` (never delete them here).

    ``dry_run=True`` lists the candidates but writes nothing; ``moved``/``bytes`` are 0 then and
    ``files`` is the would-move list. Files are moved, not copied: the trash directory is the way
    back if an operator realises the threshold was too aggressive.
    """
    scan = uploads_scan(engine, older_than_minutes=older_than_minutes)
    stale = [row for row in scan["rows"] if not row["active"]]
    target = _unique(_trash_root(engine) / _stamp())
    files = [{"name": row["name"], "size": row["size"]} for row in stale]
    moved = 0
    moved_bytes = 0
    if not dry_run:
        target.mkdir(parents=True, exist_ok=True)
        source = _uploads_dir(engine)
        for row in stale:
            origin = source / row["name"]
            if not origin.is_file():  # a worker may have picked it up after the scan
                continue
            shutil.move(str(origin), str(target / row["name"]))
            moved += 1
            moved_bytes += int(row["size"])
    return {
        "ok": True,
        "dry_run": bool(dry_run),
        "moved": moved,
        "bytes": moved_bytes,
        "target": str(target),
        "files": files,
    }


def delete_uploads_trash(engine, name: str) -> dict[str, Any]:
    """Remove one timestamped trash directory created by :func:`clean_uploads`."""
    raw = str(name or "")
    simple = Path(raw)
    if not raw or simple.name != raw or raw in (".", ".."):
        raise BackupError("只能删除 backups/uploads-trash 下的一级目录", code="forbidden")
    target = _trash_root(engine) / raw
    if not target.is_dir():
        raise BackupError(f"没有这个暂存目录：{raw}", code="not_found")
    shutil.rmtree(target)
    return {"ok": True, "name": raw}
