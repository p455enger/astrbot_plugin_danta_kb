"""Daemon-side admin operations for the web panel.

The panel is a thin client: every decision about what a "delete", "move" or "rename" means lives
in ``plugins/kb/library.py``, which the CLI and the QQ tool use as well. This module only joins
those calls with the engine's write lock, the config round-trip, and the upload job queue.

Why the lock: sqlite allows many readers but one writer, and the daemon serves searches on other
threads while a panel write is in progress. The plugin's library functions open their own
transactions; ``DantaEngine._write_lock`` keeps two admin actions from interleaving.
"""

from __future__ import annotations

import json
import os
import threading
import time
import uuid
from dataclasses import replace
from pathlib import Path
from typing import Any, Iterable

from . import ocr_remote, scope

MAX_UPLOAD_BYTES = 2 * 1024 ** 3
UPLOAD_SUBDIR = ("knowledge", "uploads")
UPLOAD_EXT = (".pdf", ".epub", ".fb2", ".fb2.zip", ".txt", ".md", ".docx", ".html", ".htm")


class AdminError(Exception):
    """Bad request from the panel; the HTTP layer maps it to 400."""

    def __init__(self, message: str, *, code: str = "bad_request"):
        super().__init__(message)
        self.code = code


class JobCancelled(Exception):
    """Raised inside an ingest thread once the panel asked that upload to stop."""


def _plugin(engine):
    # Load the engine first: danta_plugin_kb is imported by path, not installed, so a plain
    # "import danta_plugin_kb" only works after DantaEngine.kb has registered it.
    engine.kb  # noqa: B018
    from danta_plugin_kb import library, store

    return library, store


def _kb_plugin(engine):
    """The kb plugin module, after the engine loaded it (it is imported by path)."""
    engine.kb  # noqa: B018
    import danta_plugin_kb as kb_plugin  # noqa: PLC0415

    return kb_plugin


def _ids(values: Any) -> list[int]:
    return [int(i) for i in values if str(i).strip()]


# ------------------------------------------------------------------ reads


def _in_clause(names: list[str]) -> str:
    return ",".join("?" * len(names))


def _scoped_pending(conn, names: list[str] | None) -> int:
    if names is None:
        return int(conn.execute("SELECT COUNT(*) FROM chunks WHERE embedded = 0").fetchone()[0])
    if not names:
        return 0
    return int(conn.execute(
        "SELECT COUNT(*) FROM chunks c JOIN docs d ON d.id = c.doc_id "
        f"WHERE c.embedded = 0 AND d.collection IN ({_in_clause(names)})", names).fetchone()[0])


def _scoped_trash(conn, library, names: list[str] | None) -> dict[str, Any]:
    if names is None:
        return library.trash_summary(conn)
    library.ensure_schema(conn)
    if not names:
        return {"docs": 0, "chunks": 0, "chars": 0, "vec_bytes": 0, "vec_rows": 0}
    row = conn.execute(
        "SELECT COUNT(*) AS docs, COALESCE(SUM(chunk_count), 0) AS chunks, "
        "COALESCE(SUM(chars), 0) AS chars, COALESCE(SUM(vec_bytes), 0) AS vec_bytes, "
        "COALESCE(SUM(vec_rows), 0) AS vec_rows FROM doc_trash "
        f"WHERE collection IN ({_in_clause(names)})", names).fetchone()
    return {"docs": int(row["docs"]), "chunks": int(row["chunks"]), "chars": int(row["chars"]),
            "vec_bytes": int(row["vec_bytes"]), "vec_rows": int(row["vec_rows"])}


def overview(engine) -> dict[str, Any]:
    library, store = _plugin(engine)
    conn = engine.conn
    visible = scope.visible()
    names = None if visible is None else sorted(visible)
    trash = _scoped_trash(conn, library, names)
    return {
        "status": engine.status(),
        "trash": trash,
        "jobs": [job for job in uploads_state(engine) if scope.allows(job.get("collection"))],
        "pending": _scoped_pending(conn, names),
        "trash_pending": int(trash.get("docs") or 0),
    }


def library_rows(engine, *, query: str = "", collections: Iterable[str] = (),
                 kind: str = "", language: str = "", sort: str = "added",
                 trash: bool = False, limit: int = 500, offset: int = 0) -> dict[str, Any]:
    library, _ = _plugin(engine)
    wanted = scope.effective(list(collections))
    if scope.restricted() and not wanted:
        # An account with no visible collection still gets a well-formed empty page.
        return {"rows": [], "total": 0, "offset": 0, "truncated": False,
                "totals": {"docs": 0, "chars": 0, "chunks": 0, "pending": 0, "bytes": 0},
                "languages": []}
    result = library.list_library(
        engine.conn,
        query=str(query or ""),
        collections=[c for c in (wanted or ()) if c],
        kind=str(kind or ""),
        languages=[language] if language else (),
        sort=str(sort or "added"),
        trash=bool(trash),
        limit=max(1, min(int(limit or 500), 2000)),
        offset=max(0, int(offset or 0)),
    )
    return result


def collections(engine) -> list[dict[str, Any]]:
    library, _ = _plugin(engine)
    rows = library.collection_overview(engine.conn, engine.config)
    return [row for row in rows if scope.allows(row.get("name"))]


def categories(engine) -> list[str]:
    _, store = _plugin(engine)
    seen: set[str] = set()
    for values in store.collection_categories(engine.conn).values():
        seen.update(str(v) for v in values)
    return sorted(seen)


# ------------------------------------------------------------------ writes


def _require_visible_docs(engine, ids: list[int], *, trash: bool) -> None:
    """Reject a write that touches a document outside this request's visible collections."""
    visible = scope.visible()
    if visible is None:
        return
    table, column = ("doc_trash", "doc_id") if trash else ("docs", "id")
    rows = engine.conn.execute(
        f"SELECT {column} AS id, collection FROM {table} "
        f"WHERE {column} IN ({_in_clause([str(i) for i in ids])})",
        ids).fetchall()
    found = {int(row["id"]): str(row["collection"] or "") for row in rows}
    for doc_id in ids:
        if doc_id in found and found[doc_id] not in visible:
            # Same wording as an unknown id: a hidden collection must not leak its existence.
            raise AdminError(f"没有这本书：{doc_id}", code="not_found")


def library_action(engine, payload: dict[str, Any]) -> dict[str, Any]:
    library, _ = _plugin(engine)
    action = str(payload.get("action") or "").strip()
    ids = _ids(payload.get("ids") or [])
    if not ids:
        raise AdminError("没有选中任何书")
    _require_visible_docs(engine, ids, trash=action in ("restore", "purge"))
    if action == "move":
        target = str(payload.get("collection") or "")
        if target and not scope.allows_write(target):
            raise AdminError("目标集合不在你的可见范围内", code="forbidden")
    with engine._write_lock:
        if action == "trash":
            result = library.trash_docs(engine.conn, ids, who="面板")
        elif action == "restore":
            result = library.restore_docs(engine.conn, ids)
        elif action == "purge":
            result = library.purge_docs(engine.conn, ids)
        elif action == "rename":
            result = library.rename_docs(engine.conn, ids, str(payload.get("title") or ""))
        elif action == "move":
            result = library.set_collection(engine.conn, ids, str(payload.get("collection") or ""))
        elif action == "language":
            result = library.set_language(engine.conn, ids, str(payload.get("language") or ""))
        else:
            raise AdminError(f"未知操作「{action}」")
    library.invalidate()
    return result


def collection_create(engine, payload: dict[str, Any]) -> dict[str, Any]:
    library, _ = _plugin(engine)
    name = str(payload.get("name") or "")
    with engine._write_lock:
        result = library.create_collection(
            engine.conn,
            name,
            description=str(payload.get("description") or ""),
            access=str(payload.get("access") or "allowlist"),
            categories=payload.get("categories") or (),
            cite_policy=str(payload.get("policy") or ""),
        )
    library.invalidate()
    account = scope.account()
    if account:
        # A whitelisted account can create a collection; it must also be able to see it.
        from . import auth as auth_mod  # noqa: PLC0415

        try:
            auth_mod.grant_collection(engine, account, name)
        except Exception:  # granting is a convenience, never a reason to fail the create
            pass
    return result


def collection_update(engine, payload: dict[str, Any]) -> dict[str, Any]:
    library, _ = _plugin(engine)
    current = str(payload.get("name") or "")
    if current and not scope.allows(current):
        raise AdminError(f"没有这个集合：{current}", code="not_found")
    with engine._write_lock:
        result = library.update_collection(
            engine.conn,
            str(payload.get("name") or ""),
            new_name=str(payload.get("new_name") or ""),
            description=payload.get("description"),
            access=str(payload.get("access") or ""),
            categories=payload.get("categories"),
            policy=str(payload.get("policy") or ""),
        )
    library.invalidate()
    return result


# ------------------------------------------------------------------ uploads


_JOBS_LOCK = threading.RLock()
_JOBS: dict[str, dict[str, Any]] = {}
_MAX_JOBS = 50
_JOB_STORE = ("knowledge", "upload-jobs.json")
_JOB_KEEP_SECONDS = 6 * 3600


def _job_view(job: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": job["id"],
        "name": job["name"],
        "collection": job["collection"],
        "state": job["state"],
        "message": job.get("message") or "",
        "created_at": job.get("created_at") or 0,
        "finished_at": job.get("finished_at") or 0,
        "result": job.get("result") or None,
        "error": job.get("error") or "",
        "uploader": job.get("uploader") or "",
        "peer": job.get("peer") or "",
        "ocr_lang": job.get("ocr_lang") or "",
        "ocr_lang_detected": job.get("ocr_lang_detected") or "",
        "ocr_lang_detect": job.get("ocr_lang_detect") or None,
        "ocr_remote": bool(job.get("ocr_remote")),
        "can_cancel": job.get("state") in ("queued", "running"),
    }


def uploads_state(engine=None) -> list[dict[str, Any]]:
    """Upload jobs; collections outside the current scope are dropped (see scope.py)."""
    with _JOBS_LOCK:
        jobs = sorted(_JOBS.values(), key=lambda j: j.get("created_at") or 0, reverse=True)
        views = [_job_view(job) for job in jobs[:_MAX_JOBS]]
    return [job for job in views if scope.allows(job.get("collection"))]


def _upload_dir(engine) -> Path:
    path = Path(engine.home).joinpath(*UPLOAD_SUBDIR)
    path.mkdir(parents=True, exist_ok=True)
    return path


def _job_store_path(engine) -> Path:
    return Path(engine.home).joinpath(*_JOB_STORE)


def _save_jobs(engine) -> None:
    """Write the recovery journal; the panel does not read it, it only survives restarts."""
    with _JOBS_LOCK:
        jobs = sorted(_JOBS.values(), key=lambda j: j.get("created_at") or 0)
    cutoff = time.time() - _JOB_KEEP_SECONDS
    payload = {
        "version": 1,
        "jobs": [job for job in jobs if (job.get("created_at") or 0) >= cutoff],
    }
    path = _job_store_path(engine)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, default=str), encoding="utf-8")
        os.replace(tmp, path)
    except OSError:
        pass


def _stored_jobs(engine) -> list[dict[str, Any]]:
    path = _job_store_path(engine)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    jobs = payload.get("jobs")
    return [job for job in jobs if isinstance(job, dict) and job.get("id")] if isinstance(jobs, list) else []


def _doc_sources(engine) -> set[str]:
    """Absolute source paths already in the library, normalised for comparison."""
    try:
        rows = engine.conn.execute("SELECT source FROM docs WHERE source <> ''").fetchall()
    except Exception:  # a fresh home has no docs table until the first ingest
        return set()
    return {_norm_path(row[0]) for row in rows}


def _norm_path(value: Any) -> str:
    try:
        return os.path.normcase(str(Path(str(value)).resolve()))
    except (OSError, ValueError):
        return os.path.normcase(str(value))


def resume_uploads(engine) -> dict[str, int]:
    """Restart uploads that were still queued or running when the daemon last stopped.

    The upload queue lives in memory: before this, a restart silently dropped the job while the
    file stayed in ``knowledge/uploads``. Now the queue is journalled and, at startup, anything
    unfinished is queued again — together with leftover files the journal does not know about
    (the daemon may have died before writing the entry).
    """
    resumed = 0
    adopted = 0
    keep: dict[str, dict[str, Any]] = {}
    for stored in _stored_jobs(engine):
        if str(stored.get("state") or "") not in ("queued", "running"):
            continue
        path = Path(str(stored.get("path") or ""))
        if not path.is_file():
            continue
        stored["state"] = "queued"
        stored["message"] = "重启前没跑完，已重新排队"
        stored["cancel"] = False
        stored["finished_at"] = 0
        stored.pop("ocr_lang_detected", None)
        stored.pop("ocr_lang_detect", None)
        keep[str(stored["id"])] = stored
        resumed += 1

    known = {_norm_path(job.get("path")) for job in keep.values()}
    sources = _doc_sources(engine)
    for file in sorted(_upload_dir(engine).glob("*"), key=lambda item: item.stat().st_mtime):
        if not file.is_file() or _norm_path(file) in known or _norm_path(file) in sources:
            continue
        job_id, _, rest = file.name.partition("-")
        name = rest or file.name
        keep[job_id] = {
            "id": job_id,
            "name": name,
            "collection": "",
            "on_duplicate": "skip",
            "state": "queued",
            "message": "重启前残留的上传，已重新排队",
            "created_at": file.stat().st_mtime,
            "path": str(file),
            "uploader": "",
            "peer": "",
            "quota_used": 0,
            "ocr_lang": "",
            "ocr_remote": False,
            "cancel": False,
        }
        adopted += 1

    if not keep:
        return {"resumed": 0, "adopted": 0}
    with _JOBS_LOCK:
        _JOBS.update(keep)
    for job in keep.values():
        target = str(job.get("collection") or "").strip()
        if not target:
            job["collection"] = str(engine.config.get("uploads_collection") or "待整理")
        thread = threading.Thread(target=_run_job, args=(engine, job), name=f"upload-{job['id']}",
                                  daemon=True)
        thread.start()
    _save_jobs(engine)
    return {"resumed": resumed, "adopted": adopted}


_OCR_LANG_CHARS = frozenset("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_+-")


def _normalise_ocr_lang(value: Any) -> str:
    """Tesseract ``-l`` value: one language or a ``+``-joined set such as ``deu+rus``."""
    lang = str(value or "").strip()
    if not lang:
        return ""
    if (len(lang) > 64 or lang.strip("+") == ""
            or any(ch not in _OCR_LANG_CHARS for ch in lang)):
        raise AdminError("OCR 语言写法不对：用 rus 或 deu+rus 这样的组合")
    return lang


def ocr_languages(engine) -> dict[str, Any]:
    """Languages installed next to the configured tesseract, for the upload form."""
    options = engine.ocr_options()
    from danta_plugin_kb import ocr as ocr_mod  # noqa: PLC0415 - engine.ocr_options loads the plugin

    error = ""
    try:
        # The plugin decides what counts as a language: osd/equ are traineddata files that cannot
        # read a page, and the panel must not offer them (nor auto-fallback to osd).
        langs = ocr_mod.installed_languages(Path(str(options.tesseract)))
    except OSError as exc:  # a missing/invalid install should still render the form
        langs, error = [], str(exc)
    if not langs:
        error = error or f"没有找到语言包：{Path(str(options.tesseract)).parent / 'tessdata'}"
    return {"langs": langs, "default": str(options.lang or ""), "backend": options.backend,
            "error": error, "auto": "auto"}


def live_job_ids() -> set[str]:
    with _JOBS_LOCK:
        return set(_JOBS)


def ocr_remote_status(engine) -> dict[str, Any]:
    """OCR languages plus the remote-worker queue, for the upload page."""
    payload: dict[str, Any] = ocr_languages(engine)
    payload.update(ocr_remote.list_tasks(engine))
    return payload


def _safe_name(raw: str, suffix: str) -> str:
    name = Path(str(raw or "upload")).name.strip() or "upload"
    name = "".join(ch for ch in name if ch not in '\\/:*?"<>|').strip(". ") or "upload"
    if len(name) > 120:
        stem, dot, ext = name.rpartition(".")
        name = (stem[:110] + "." + ext) if dot else name[:120]
    if suffix and not name.lower().endswith(suffix.lower()):
        name += suffix
    return name


def _run_job(engine, job: dict[str, Any]) -> None:
    ingest_mod = None

    def stopped() -> bool:
        return bool(job.get("cancel"))

    def checkpoint() -> None:
        if stopped():
            raise JobCancelled("任务已取消")

    def progress(message: str) -> None:
        # OCR and embedding call this between pages/batches; a cancel request therefore lands
        # within one page instead of after the whole book.
        if stopped():
            raise JobCancelled("任务已取消")
        job["message"] = str(message)[:300]
        job["updated_at"] = time.time()

    try:
        if stopped():
            raise JobCancelled("任务已取消")
        engine.kb  # registers danta_plugin_kb before the submodule import
        from danta_plugin_kb import ingest as ingest_mod  # noqa: PLC0415

        job["state"] = "running"
        job["message"] = "准备中"
        with engine._write_lock:
            embedder = engine.kb_embedder()
            options, lang_info = engine.ocr_options_for(Path(job["path"]),
                                                        job.get("ocr_lang") or "")
            job["ocr_lang_resolved"] = str(options.lang or "")
            if lang_info:
                detected = str(lang_info.get("lang") or "")
                job["ocr_lang_detected"] = detected
                job["ocr_lang_detect"] = {
                    "script": lang_info.get("script") or "",
                    "method": lang_info.get("method") or "",
                    "scores": lang_info.get("scores") or {},
                    "reason": lang_info.get("reason") or "",
                }
                if detected:
                    detail = f"（{lang_info['script']}）" if lang_info.get("script") else ""
                    progress(f"自动识别语言：{detected}{detail}")
                elif lang_info.get("reason"):
                    progress(f"自动识别语言失败：{lang_info['reason']}")
            if job.get("ocr_remote"):
                options = replace(
                    options,
                    delegate=ocr_remote.delegate_for(engine, job, progress=progress,
                                                     cancelled=stopped),
                )
            result = ingest_mod.ingest_file(
                engine.conn,
                embedder,
                job["path"],
                collection=job["collection"],
                fallback_title=Path(job["name"]).stem,
                on_duplicate=job["on_duplicate"],
                ocr_options=options,
                progress=progress,
                checkpoint=checkpoint,
            )
        if stopped():
            # The book made it in just before the cancel arrived; report what actually happened
            # rather than pretending it was stopped mid-way.
            job["state"] = "cancelled"
            job["message"] = "取消时已经入库，书在库里"
        else:
            job["state"] = "done"
        job["result"] = {
            "doc_id": int(result.doc_id),
            "title": result.title,
            "pages": int(result.pages),
            "chunks": int(result.chunks),
            "embedded": int(result.embedded),
            "skipped": bool(result.skipped),
            "reason": result.reason,
            "summary": result.summary(),
        }
        if result.skipped and not stopped():
            job["state"] = "skipped"
            job["message"] = (f"库里已有同一本书（doc #{int(result.doc_id)}），这次跳过"
                              if int(result.doc_id or 0) else "库里已有同一本书，这次跳过")
    except (JobCancelled, ocr_remote.Cancelled):
        job["state"] = "cancelled"
        job["message"] = "已取消"
        job["error"] = ""
    except Exception as exc:  # a failed upload must not kill the worker thread
        job["state"] = "failed"
        job["error"] = f"{type(exc).__name__}: {exc}"
        job["message"] = job["error"][:300]
    finally:
        job["finished_at"] = time.time()
        try:
            Path(job["path"]).unlink(missing_ok=True)
        except OSError:
            pass
        if job.get("uploader"):
            _audit_job(engine, job)
        _save_jobs(engine)


def cancel_upload(engine, job_id: str) -> dict[str, Any]:
    """Ask one upload to stop and drop its queued remote-OCR task.

    The ingest thread only checks between pages/batches, so the answer is "requested", not
    "already stopped": the row flips to ``cancelled`` immediately when it was still queued, and
    the thread turns the same state in as soon as it reaches the next checkpoint.
    """
    target = str(job_id or "").strip()
    if not target:
        raise AdminError("缺少任务 id")
    with _JOBS_LOCK:
        job = _JOBS.get(target)
        if job is None:
            raise AdminError("没有这个任务", code="not_found")
        if job.get("state") in ("done", "failed", "skipped", "cancelled"):
            raise AdminError("任务已经结束，不能再取消", code="conflict")
        job["cancel"] = True
        job["message"] = "已请求取消"
        if job.get("state") == "queued":
            job["state"] = "cancelled"
            job["finished_at"] = time.time()
        view = _job_view(job)
    ocr_remote.cancel(engine, target)
    _save_jobs(engine)
    return {"job": view}


def _audit_job(engine, job: dict[str, Any]) -> None:
    """Append one upload line to ``logs/kb-upload.jsonl`` (the same file the panel reads)."""
    try:
        kb_plugin = _kb_plugin(engine)
        result = job.get("result") or {}
        skipped = bool(result.get("skipped"))
        state = str(job.get("state") or "")
        outcome = "skipped" if skipped else ("ingested" if state == "done" else state or "error")
        entry = {
            "event": "upload",
            "outcome": outcome,
            "uploader": job.get("uploader") or "",
            "peer": job.get("peer") or "",
            "name": job.get("name") or "",
            "doc_id": result.get("doc_id") or 0,
            "collection": job.get("collection") or "",
            "chunks": result.get("chunks") or 0,
            "reason": result.get("reason") or job.get("error") or "",
            "seconds": round(max(0.0, float(job.get("finished_at") or 0)
                                 - float(job.get("created_at") or 0)), 2),
        }
        kb_plugin._audit_upload(entry)  # noqa: SLF001
    except Exception:  # auditing must not fail a finished upload
        pass


def open_upload(engine, filename: str) -> tuple[str, Path]:
    """Reserve a temp path for one upload; the HTTP layer streams the body into it."""
    job_id = uuid.uuid4().hex[:12]
    name = _safe_name(filename, "")
    return job_id, _upload_dir(engine) / f"{job_id}-{name}"


def enqueue_upload(engine, *, job_id: str, path: Path, name: str, collection: str = "",
                   on_duplicate: str = "skip", uploader: str = "", peer: str = "",
                   ocr_lang: str = "", ocr_remote: bool = False) -> dict[str, Any]:
    """Start ingesting an already-saved file in a daemon thread.

    A non-empty ``uploader`` means the job counts against that person's daily quota (charged now,
    like the QQ path: a failed ingest does not hand the quota back either) and lands in the
    upload audit log when it finishes.
    """
    target = str(collection or "").strip()
    if not target:
        target = str(engine.config.get("uploads_collection") or "待整理")
    if not scope.allows_write(target):
        raise AdminError("目标集合不在你的可见范围内", code="forbidden")
    if on_duplicate not in ("skip", "replace", "keep"):
        raise AdminError(f"on_duplicate 只能是 skip/replace/keep，收到「{on_duplicate}」")
    lang = _normalise_ocr_lang(ocr_lang)
    if not path.is_file() or path.stat().st_size == 0:
        raise AdminError("文件是空的")
    who = str(uploader or "").strip().lower()
    quota_used = 0
    if who:
        kb_plugin = _kb_plugin(engine)
        with kb_plugin._UPLOAD_LOCK:  # noqa: SLF001
            state = kb_plugin._load_upload_state()
            quota_used = kb_plugin._charge_upload(state, who)
            kb_plugin._save_upload_state(state)
    job = {
        "id": job_id,
        "name": name,
        "collection": target,
        "on_duplicate": on_duplicate,
        "state": "queued",
        "message": "排队中",
        "created_at": time.time(),
        "path": str(path),
        "uploader": who,
        "peer": str(peer or ""),
        "quota_used": quota_used,
        "ocr_lang": lang,
        "ocr_remote": bool(ocr_remote),
        "cancel": False,
    }
    with _JOBS_LOCK:
        _JOBS[job["id"]] = job
        while len(_JOBS) > _MAX_JOBS:
            oldest = min(_JOBS.values(), key=lambda j: j.get("created_at") or 0)
            if oldest["id"] == job["id"]:
                break
            _JOBS.pop(oldest["id"], None)
    thread = threading.Thread(target=_run_job, args=(engine, job), name=f"upload-{job['id']}",
                              daemon=True)
    thread.start()
    _save_jobs(engine)
    return {"job": _job_view(job)}


def _ensure_config_file() -> Path:
    """Make sure ``<home>/config.yaml`` exists before the comment-preserving writer runs.

    A brand-new home has no config yet; ``read_raw_config`` would raise FileNotFoundError and
    the panel would look broken. Seeding the same skeleton the deployment has is enough —
    the plugin loader merges defaults, so only sections we write need to be present.
    """
    from danta_plugin_kb import config as kb_config  # noqa: PLC0415

    path = Path(kb_config.config_path())
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("plugins:\n  kb: {}\n", encoding="utf-8")
    return path


# ------------------------------------------------------------------ uploaders & quota


def admit_upload(engine, *, uploader: str, peer: str = "", size: int = 0) -> dict[str, Any]:
    """Gate for a QQ upload: identity → allowlist → size → today's quota.

    The daemon is the only place all three facts live together: the QQ extension knows *who* is
    sending the file, the config knows who may, and ``knowledge/uploads.json`` knows how many
    they sent today. Doing the check here (instead of in the extension) keeps the rule in one
    place for both the panel and QQ.

    Returns the normalized identity plus today's usage; raises ``AdminError`` with a code the
    caller maps to an HTTP status (``forbidden`` / ``too_large`` / ``quota``).
    """
    kb_plugin = _kb_plugin(engine)
    who = str(uploader or "").strip().lower()
    if not who or not kb_plugin.GROUP_OPENID_RE.match(who):
        raise AdminError("缺少上传者身份（需要 32 位 openid）", code="forbidden")
    allowed = kb_plugin._uploader_ids(engine.config)
    if who not in allowed:
        raise AdminError("你不在上传名单里，找管理员把你加进 plugins.kb.uploaders", code="forbidden")
    limit_mb = float(engine.config.get("max_upload_mb") or 300)
    if size > limit_mb * 1024 * 1024:
        raise AdminError(f"文件 {size / 1048576:.1f} MB，超过上限 {limit_mb:.0f} MB", code="too_large")
    quota = max(0, int(engine.config.get("upload_daily_quota") or 0))
    with kb_plugin._UPLOAD_LOCK:  # noqa: SLF001  (same lock the plugin uses for this file)
        state = kb_plugin._load_upload_state()
        used = kb_plugin._quota_used(state, who)
    if quota and used >= quota:
        raise AdminError(f"今天已经传了 {used} 本，到上限 {quota} 本/天", code="quota")
    return {"uploader": who, "peer": str(peer or ""), "quota": quota, "used": used}


def uploaders(engine) -> dict[str, Any]:
    """Who may upload, today's usage, open decisions, recent audit rows.

    The plugin already answers this for ``/kb status``; the panel wants the same facts as data,
    so this is a straight pass-through of ``upload_status``.
    """
    import danta_plugin_kb as kb_plugin  # noqa: PLC0415  (registered by DantaEngine.load_kb)

    return kb_plugin.upload_status(engine.config)


def members(engine) -> dict[str, Any]:
    """People the bot has already seen: nickname, roster/admin state, last seen.

    Names are display-only and come from ``platforms/qqbot/member-names.json`` (written by chat
    adapters through ``/api/agent/identify``); permissions remain in ``plugins.kb.uploaders`` and
    stay openids. The panel uses this to offer a picker instead of asking the operator to paste
    32 hex characters, and to show who the roster entries actually are.
    """
    import danta_plugin_kb as kb_plugin  # noqa: PLC0415

    from . import members as members_mod  # noqa: PLC0415

    status = kb_plugin.upload_status(engine.config)
    roster = {
        str(row.get("id") or "").lower(): row
        for row in (status.get("roster") or [])
        if row.get("id")
    }
    admins = {str(item).lower() for item in (kb_plugin._admin_ids(engine.config) or [])}
    merged: dict[str, dict[str, Any]] = {}
    for row in members_mod.rows(engine.home):
        merged[row["id"]] = {
            "id": row["id"],
            "name": row["name"],
            "short": row["id"][:8],
            "ts": row["ts"],
            "chats": list(row.get("chats") or []),
            "admin": row["id"] in admins,
            "in_roster": row["id"] in roster,
        }
    for openid, row in roster.items():
        item = merged.setdefault(openid, {
            "id": openid, "name": "", "short": openid[:8], "ts": 0.0, "chats": [],
            "admin": openid in admins, "in_roster": True,
        })
        item["in_roster"] = True
        item["admin"] = openid in admins
        if not item["name"]:
            item["name"] = str(row.get("name") or "")
    for openid in admins:
        item = merged.setdefault(openid, {
            "id": openid, "name": "", "short": openid[:8], "ts": 0.0, "chats": [],
            "admin": True, "in_roster": False,
        })
        item["admin"] = True
    rows = sorted(merged.values(), key=lambda row: (-float(row.get("ts") or 0), row["id"]))
    return {
        "path": str(members_mod.names_path(engine.home)),
        "total": len(rows),
        "rows": rows,
    }


def set_uploaders(engine, payload: dict[str, Any]) -> dict[str, Any]:
    """add / remove entries on ``plugins.kb.uploaders``; stored values are always openids.

    A nickname is accepted because that is what an operator knows, but it is resolved through the
    member index first: a name shared by two people, or a name nobody has used yet, is refused
    instead of guessed — a wrong guess here hands someone upload rights.
    """
    import danta_plugin_kb as kb_plugin  # noqa: PLC0415

    from . import members as members_mod  # noqa: PLC0415

    action = str(payload.get("action") or "").strip()
    entries = [str(x).strip() for x in (payload.get("entries") or []) if str(x).strip()]
    if not entries:
        raise AdminError("没有给出要改的条目")
    _ensure_config_file()
    with engine._write_lock:
        if action == "add":
            resolved: list[str] = []
            problems: list[str] = []
            for token in entries:
                try:
                    openid = members_mod.resolve(engine.home, token)
                except members_mod.MembersError as exc:
                    problems.append(str(exc))
                    continue
                if openid not in resolved:
                    resolved.append(openid)
            if problems:
                raise AdminError("；".join(problems))
            kb_plugin._write_uploaders(add=resolved)
        elif action == "remove":
            kb_plugin._write_uploaders(remove=set(entries))
        else:
            raise AdminError("action 只能是 add / remove")
    engine.reload_config()
    return kb_plugin.upload_status(engine.config)


def set_quota(engine, payload: dict[str, Any]) -> dict[str, Any]:
    """Set ``plugins.kb.upload_daily_quota`` (0 = unlimited) with a comment-preserving write."""
    from danta_plugin_kb.config import read_raw_config, save_config  # noqa: PLC0415

    raw = payload.get("quota")
    try:
        quota = int(raw)
    except (TypeError, ValueError):
        raise AdminError(f"配额要写整数，收到「{raw}」") from None
    if quota < 0 or quota > 100000:
        raise AdminError("配额范围是 0–100000（0 = 不限）")
    _ensure_config_file()
    with engine._write_lock:
        config = read_raw_config()
        plugins = config.get("plugins")
        if not isinstance(plugins, dict):
            plugins = {}
            config["plugins"] = plugins
        section = plugins.get("kb")
        if not isinstance(section, dict):
            section = {}
            plugins["kb"] = section
        section["upload_daily_quota"] = quota
        save_config(config)
    engine.reload_config()
    result = uploaders(engine)
    result["saved"] = quota
    return result


# ------------------------------------------------------------------ audit


AUDIT_FILENAME = "kb-upload.jsonl"


def audit_rows(engine, *, limit: int = 200, event: str = "") -> dict[str, Any]:
    """Tail of ``logs/kb-upload.jsonl``, newest first.

    The file is append-only and small (one line per upload decision), so reading the last 512 KB
    is enough for a panel page and avoids loading years of history.
    """
    limit = max(1, min(int(limit or 200), 2000))
    path = Path(str(engine.home)) / "logs" / AUDIT_FILENAME
    block = ""
    try:
        size = path.stat().st_size
        with path.open("rb") as handle:
            handle.seek(max(0, size - 512 * 1024))
            block = handle.read().decode("utf-8", errors="replace")
    except OSError:
        block = ""
    rows: list[dict[str, Any]] = []
    for line in block.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(row, dict):
            rows.append(row)
    rows.reverse()
    if event:
        rows = [row for row in rows if str(row.get("event") or "") == event]
    return {"path": str(path), "total": len(rows), "rows": rows[:limit]}


# ------------------------------------------------------------------ maintenance


def _dir_stats(path: Path) -> dict[str, int]:
    files = 0
    total = 0
    try:
        for item in path.iterdir():
            if item.is_file():
                files += 1
                total += item.stat().st_size
    except OSError:
        pass
    return {"files": files, "bytes": total}


def maintenance_status(engine) -> dict[str, Any]:
    """Sizes and counters behind the maintenance tab. Reads only; nothing is rebuilt here."""
    library, _ = _plugin(engine)
    status = engine.status()
    conn = engine.conn
    db = Path(str(status.get("db") or ""))
    db_size = db.stat().st_size if db.is_file() else 0
    wal = Path(str(db) + "-wal")
    pragma = {}
    for name in ("page_count", "freelist_count", "page_size", "journal_mode"):
        try:
            pragma[name] = conn.execute(f"PRAGMA {name}").fetchone()[0]
        except Exception:  # pragma: no cover - a broken handle must not break the page
            pragma[name] = None
    uploads = _dir_stats(Path(str(engine.home)) / "knowledge" / "uploads")
    logs = _dir_stats(Path(str(engine.home)) / "logs")
    trash = library.trash_summary(conn)
    return {
        "home": str(engine.home),
        "db": {
            "path": str(db),
            "size": int(db_size),
            "wal_size": int(wal.stat().st_size) if wal.is_file() else 0,
            **{f"pragma_{k}": v for k, v in pragma.items()},
        },
        "docs": int(status.get("docs") or 0),
        "chunks": int(status.get("chunks") or 0),
        "embedded_pending": int(conn.execute(
            "SELECT COUNT(*) FROM chunks WHERE embedded = 0").fetchone()[0]),
        "trash": trash,
        "uploads": uploads,
        "logs": logs,
    }


def backfill_fingerprints(engine) -> dict[str, Any]:
    """Fill in body fingerprints for documents ingested before the dedup gate existed.

    Runs on demand from the maintenance tab: every document without ``meta.fp`` is re-read from
    its chunks, fingerprinted, and written back. Documents whose text is too short or too
    repetitive stay without a fingerprint — the dedup gate skips them by design.
    """
    from danta_plugin_kb import fingerprint as fp_mod  # noqa: PLC0415
    from danta_plugin_kb import store as store_mod  # noqa: PLC0415

    filled = 0
    skipped = 0
    with engine._write_lock:
        conn = engine.conn
        rows = conn.execute(
            "SELECT id, chars FROM docs WHERE meta IS NULL OR meta NOT LIKE '%\"fp\"%'").fetchall()
        for row in rows:
            parts = [r["text"] for r in conn.execute(
                "SELECT text FROM chunks WHERE doc_id = ? ORDER BY ordinal",
                (int(row["id"]),)).fetchall()]
            if not parts:
                skipped += 1
                continue
            fp = fp_mod.fingerprint_of("\n".join(parts), chars=int(row["chars"] or 0))
            if not fp:
                skipped += 1
                continue
            store_mod.set_doc_fp(conn, int(row["id"]), fp)
            filled += 1
    return {"filled": filled, "skipped": skipped}


def maintenance_action(engine, payload: dict[str, Any]) -> dict[str, Any]:
    """Run one maintenance action under the write lock and return a fresh status snapshot.

    VACUUM rewrites the whole 6 GB file and ``quick_check`` walks every page, so this is a
    click-and-wait operation, never something the daemon does on its own.
    """
    from danta_plugin_kb import store  # noqa: PLC0415

    action = str(payload.get("action") or "").strip()
    started = time.time()
    if action == "vacuum":
        with engine._write_lock:
            store.vacuum(engine.conn)
        result: Any = "VACUUM 完成"
        ok = True
    elif action == "integrity":
        with engine._write_lock:
            rows = [str(row[0]) for row in engine.conn.execute("PRAGMA quick_check").fetchall()]
        ok = rows == ["ok"]
        result = rows
    elif action == "rebuild-fts":
        with engine._write_lock:
            engine.conn.execute("INSERT INTO chunks_fts(chunks_fts) VALUES('rebuild')")
            engine.conn.commit()
        result = "检索索引已重建"
        ok = True
    elif action == "fingerprint":
        result = backfill_fingerprints(engine)
        ok = True
    else:
        raise AdminError("维护动作只有 vacuum / integrity / rebuild-fts / fingerprint")
    return {
        "ok": ok,
        "action": action,
        "result": result,
        "elapsed_s": round(time.time() - started, 2),
        "status": maintenance_status(engine),
    }
