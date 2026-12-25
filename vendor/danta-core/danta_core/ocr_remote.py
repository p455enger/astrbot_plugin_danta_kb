"""Remote OCR workers: this daemon queues the scan, another machine runs tesseract.

A scanned book costs minutes of CPU and needs a tesseract install with the right language
pack. Editors who already have that can hand the OCR to their own machines instead of the
daemon host: :func:`delegate_for` runs inside ``plugins/kb/ingest._apply_ocr``, parks the scan
as a task and returns once a worker uploaded the markdown. The worker side stays small
(``python -m danta_core --ocr-worker``): claim, download, OCR, upload.

Task state lives in ``<home>/knowledge/ocr-tasks.json``; queued tasks whose upload job did not
survive a daemon restart are cancelled on start (see :func:`prune`). Scan copies live beside it (``ocr-queue/``) and results in ``ocr-results/``.
"""

from __future__ import annotations

import json
import os
import shutil
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable

from . import scope as scope_mod

DEFAULT_WAIT_SECONDS = 600
DEFAULT_LEASE_SECONDS = 900
MAX_TASKS = 200
STATE_VERSION = 1

_LOCK = threading.RLock()
_WAITERS: dict[str, threading.Event] = {}


class TaskError(Exception):
    """A remote-OCR task problem the HTTP layer turns into a 4xx/5xx."""

    def __init__(self, message: str, *, code: str = "bad_request"):
        super().__init__(message)
        self.code = code


class Cancelled(Exception):
    """The upload was cancelled while this task was waiting; the ingest thread stops there."""


# -- storage ---------------------------------------------------------------


def _knowledge(engine) -> Path:
    return Path(engine.home) / "knowledge"


def _task_file(engine) -> Path:
    return _knowledge(engine) / "ocr-tasks.json"


def _queue_dir(engine) -> Path:
    path = _knowledge(engine) / "ocr-queue"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _result_dir(engine) -> Path:
    path = _knowledge(engine) / "ocr-results"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _empty() -> dict[str, Any]:
    return {"version": STATE_VERSION, "tasks": {}}


def _load(engine) -> dict[str, Any]:
    path = _task_file(engine)
    try:
        with path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, ValueError):
        return _empty()
    if not isinstance(data, dict) or not isinstance(data.get("tasks"), dict):
        return _empty()
    data["version"] = STATE_VERSION
    return data


def _save(engine, state: dict[str, Any]) -> None:
    path = _task_file(engine)
    path.parent.mkdir(parents=True, exist_ok=True)
    tasks = sorted(state.get("tasks", {}).values(), key=lambda t: t.get("created_at") or 0)
    # Keep the newest finished work; queued/claimed tasks are never dropped.
    if len(tasks) > MAX_TASKS:
        finished = [t for t in tasks if t.get("state") in ("done", "failed", "cancelled")]
        keep = tasks[-MAX_TASKS:]
        drop = {t["id"] for t in finished[: max(0, len(tasks) - MAX_TASKS)] if t not in keep}
        state["tasks"] = {t["id"]: t for t in tasks if t["id"] not in drop}
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        json.dump(state, handle, ensure_ascii=False, indent=1)
    os.replace(tmp, path)


def _lease_seconds(engine) -> int:
    try:
        return max(60, int(engine.config.get("ocr_remote_lease_seconds") or DEFAULT_LEASE_SECONDS))
    except (TypeError, ValueError):
        return DEFAULT_LEASE_SECONDS


def wait_seconds(engine) -> int:
    """How long an upload waits for a worker before the daemon OCRs the scan itself."""
    try:
        return max(0, int(engine.config.get("ocr_remote_wait_seconds") or DEFAULT_WAIT_SECONDS))
    except (TypeError, ValueError):
        return DEFAULT_WAIT_SECONDS


def fallback_enabled(engine) -> bool:
    return bool(engine.config.get("ocr_remote_fallback", True))


def _expire(state: dict[str, Any], *, lease: int, now: float) -> bool:
    """Re-queue tasks whose worker stopped answering; give up after three tries."""
    changed = False
    for task in state["tasks"].values():
        if task.get("state") != "claimed":
            continue
        if float(task.get("leased_until") or 0) > now:
            continue
        task["state"] = "queued"
        task["worker"] = ""
        task["claimed_at"] = 0
        task["leased_until"] = 0
        if int(task.get("attempts") or 0) >= 3:
            task["state"] = "failed"
            task["error"] = task.get("error") or "worker 连续三次没有回传结果"
        changed = True
    return changed


def _notify(job_id: str) -> None:
    event = _WAITERS.get(job_id)
    if event is not None:
        event.set()


# -- task views ------------------------------------------------------------


def view(task: dict[str, Any], *, full: bool = False) -> dict[str, Any]:
    out = {
        "id": task.get("id") or "",
        "name": task.get("name") or "",
        "collection": task.get("collection") or "",
        "title": task.get("title") or "",
        "lang": task.get("lang") or "",
        "dpi": int(task.get("dpi") or 0),
        "state": task.get("state") or "queued",
        "worker": task.get("worker") or "",
        "created_at": task.get("created_at") or 0,
        "leased_until": task.get("leased_until") or 0,
        "attempts": int(task.get("attempts") or 0),
        "error": task.get("error") or "",
        "job_id": task.get("job_id") or "",
    }
    if full:
        out["bytes"] = int(task.get("bytes") or 0)
        out["result"] = task.get("result") or ""
    return out


def list_tasks(engine) -> dict[str, Any]:
    with _LOCK:
        state = _load(engine)
        changed = _expire(state, lease=_lease_seconds(engine), now=time.time())
        if changed:
            _save(engine, state)
        tasks = sorted(state["tasks"].values(), key=lambda t: t.get("created_at") or 0,
                       reverse=True)
    rows = [view(task) for task in tasks]
    if scope_mod.restricted():
        rows = [row for row in rows if scope_mod.allows(row.get("collection"))]
    active = sum(1 for row in rows if row["state"] in ("queued", "claimed"))
    workers = {row["worker"] for row in rows if row["state"] == "claimed" and row["worker"]}
    return {"tasks": rows, "active": active, "workers": sorted(workers),
            "wait_seconds": wait_seconds(engine), "fallback": fallback_enabled(engine)}


def create(engine, *, job_id: str, name: str, source: Path, collection: str, title: str,
           lang: str, dpi: int, uploader: str = "", peer: str = "") -> dict[str, Any]:
    """Copy the scan into the queue and advertise it. Returns the public task view."""
    source = Path(source)
    task_id = uuid.uuid4().hex[:12]
    suffix = source.suffix.lower() or ".pdf"
    queued = _queue_dir(engine) / f"{task_id}{suffix}"
    shutil.copy2(source, queued)
    task = {
        "id": task_id,
        "job_id": job_id,
        "name": name,
        "collection": collection,
        "title": title,
        "lang": lang,
        "dpi": dpi,
        "uploader": uploader,
        "peer": peer,
        "created_at": time.time(),
        "state": "queued",
        "worker": "",
        "claimed_at": 0,
        "leased_until": 0,
        "attempts": 0,
        "error": "",
        "source": str(queued),
        "bytes": queued.stat().st_size,
        "result": "",
    }
    with _LOCK:
        state = _load(engine)
        _expire(state, lease=_lease_seconds(engine), now=time.time())
        state["tasks"][task_id] = task
        _save(engine, state)
    return view(task, full=True)


def claim(engine, *, worker: str) -> dict[str, Any] | None:
    """Take the oldest queued scan the caller may see; ``None`` when the queue is empty."""
    worker = str(worker or "").strip() or "worker"
    now = time.time()
    with _LOCK:
        state = _load(engine)
        _expire(state, lease=_lease_seconds(engine), now=now)
        candidates = sorted(
            (t for t in state["tasks"].values() if t.get("state") == "queued"),
            key=lambda t: t.get("created_at") or 0,
        )
        for task in candidates:
            if not scope_mod.allows(task.get("collection")):
                continue
            task["state"] = "claimed"
            task["worker"] = worker
            task["claimed_at"] = now
            task["leased_until"] = now + _lease_seconds(engine)
            task["attempts"] = int(task.get("attempts") or 0) + 1
            task["error"] = ""
            _save(engine, state)
            return view(task, full=True)
        if _expire(state, lease=_lease_seconds(engine), now=now):
            _save(engine, state)
    return None


def _owned(engine, task_id: str, *, worker: str) -> dict[str, Any]:
    with _LOCK:
        state = _load(engine)
        task = state["tasks"].get(task_id)
        if task is None:
            raise TaskError("没有这个 OCR 任务", code="not_found")
        current = str(task.get("worker") or "")
        if worker and worker != current:
            raise TaskError("这个任务不是你的", code="forbidden")
        if not scope_mod.allows(task.get("collection")):
            raise TaskError("这个任务不在你的可见范围内", code="forbidden")
        return task


def source(engine, task_id: str, *, worker: str = "") -> tuple[Path, str]:
    task = _owned(engine, task_id, worker=worker)
    path = Path(str(task.get("source") or ""))
    if not path.is_file():
        raise TaskError("任务文件不见了", code="not_found")
    return path, str(task.get("name") or path.name)


def complete(engine, task_id: str, data: bytes, *, worker: str = "") -> dict[str, Any]:
    if not data:
        raise TaskError("返回的 markdown 是空的")
    if len(data) > 200 * 1024 * 1024:
        raise TaskError("返回的 markdown 太大", code="too_large")
    with _LOCK:
        state = _load(engine)
        task = state["tasks"].get(task_id)
        if task is None:
            raise TaskError("没有这个 OCR 任务", code="not_found")
        if task.get("state") == "cancelled":
            raise TaskError("这个任务已经取消", code="conflict")
        if task.get("state") != "claimed":
            raise TaskError("这个任务还没有被认领", code="conflict")
        current = str(task.get("worker") or "")
        if worker and current and current != str(worker):
            raise TaskError("这个任务不是你的", code="forbidden")
        result = _result_dir(engine) / f"{task_id}.md"
        result.write_bytes(data)
        task["state"] = "done"
        task["result"] = str(result)
        task["finished_at"] = time.time()
        task["error"] = ""
        _save(engine, state)
    _notify(str(task.get("job_id") or ""))
    return view(task, full=True)


def fail(engine, task_id: str, error: str, *, worker: str = "") -> dict[str, Any]:
    with _LOCK:
        state = _load(engine)
        task = state["tasks"].get(task_id)
        if task is None:
            raise TaskError("没有这个 OCR 任务", code="not_found")
        if task.get("state") in ("done", "cancelled"):
            raise TaskError("这个任务已经结束", code="conflict")
        current = str(task.get("worker") or "")
        if worker and current and current != str(worker):
            raise TaskError("这个任务不是你的", code="forbidden")
        task["state"] = "failed"
        task["error"] = str(error or "worker 报告失败")[:500]
        task["finished_at"] = time.time()
        _save(engine, state)
    _notify(str(task.get("job_id") or ""))
    return view(task, full=True)


def release(engine, task_id: str, *, worker: str = "") -> dict[str, Any]:
    with _LOCK:
        state = _load(engine)
        task = state["tasks"].get(task_id)
        if task is None:
            raise TaskError("没有这个 OCR 任务", code="not_found")
        current = str(task.get("worker") or "")
        if worker and current and current != str(worker):
            raise TaskError("这个任务不是你的", code="forbidden")
        if task.get("state") != "claimed":
            raise TaskError("只有认领中的任务能退回队列", code="conflict")
        task["state"] = "queued"
        task["worker"] = ""
        task["claimed_at"] = 0
        task["leased_until"] = 0
        _save(engine, state)
    return view(task)


def cancel(engine, job_id: str, *, reason: str = "上传端已改用本机 OCR") -> None:
    """Make sure a late worker cannot revive a task of this upload; wake its waiter."""
    with _LOCK:
        state = _load(engine)
        changed = False
        for task in state["tasks"].values():
            if task.get("job_id") == job_id and task.get("state") in ("queued", "claimed"):
                task["state"] = "cancelled"
                task["error"] = reason
                changed = True
        if changed:
            _save(engine, state)
    _notify(job_id)


def cancel_task(engine, task_id: str) -> dict[str, Any]:
    """Cancel one queued/claimed task from the panel; a worker result is then refused."""
    with _LOCK:
        state = _load(engine)
        task = state["tasks"].get(task_id)
        if task is None:
            raise TaskError("没有这个 OCR 任务", code="not_found")
        if task.get("state") in ("done", "failed", "cancelled"):
            raise TaskError("任务已经结束，不能再取消", code="conflict")
        task["state"] = "cancelled"
        task["error"] = "手动取消"
        task["finished_at"] = time.time()
        _save(engine, state)
        job_id = str(task.get("job_id") or "")
        view_ = view(task, full=True)
    _notify(job_id)
    return view_


def prune(engine, job_ids: set[str]) -> int:
    """Cancel tasks whose upload job is gone (the daemon restarted under them)."""
    with _LOCK:
        state = _load(engine)
        dropped = 0
        for task in state["tasks"].values():
            if task.get("state") in ("queued", "claimed") and str(task.get("job_id") or "") not in job_ids:
                task["state"] = "cancelled"
                task["error"] = "daemon 重启后这次上传已结束"
                dropped += 1
        if dropped:
            _save(engine, state)
        return dropped


# -- the ingest side -------------------------------------------------------


def delegate_for(engine, job: dict[str, Any], *,
                 progress: Callable[[str], None] | None = None,
                 cancelled: Callable[[], bool] | None = None) -> Callable[[Path, str], Path]:
    """Return the ``OcrOptions.delegate`` that parks this upload for a remote worker."""
    job_id = str(job.get("id") or "")

    def asked_to_stop() -> bool:
        return bool(cancelled and cancelled())

    def delegate(pdf: Path, why: str) -> Path:
        if asked_to_stop():
            raise Cancelled("任务已取消")
        event = threading.Event()
        with _LOCK:
            _WAITERS[job_id] = event
        try:
            task = create(
                engine,
                job_id=job_id,
                name=str(job.get("name") or Path(pdf).name),
                source=Path(pdf),
                collection=str(job.get("collection") or ""),
                title=Path(str(job.get("name") or Path(pdf).name)).stem,
                lang=str(job.get("ocr_lang_resolved") or job.get("ocr_lang") or ""),
                dpi=int(engine.ocr_options(str(job.get("ocr_lang_resolved")
                                               or job.get("ocr_lang") or "")).dpi),
                uploader=str(job.get("uploader") or ""),
                peer=str(job.get("peer") or ""),
            )
            if progress:
                progress(f"已提交远程 OCR 任务 {task['id']}（{why}），等待 worker")
            limit = wait_seconds(engine)
            # Poll instead of one long wait: a cancel request must land within seconds, not
            # after the whole wait timeout. limit == 0 means "never wait" (local fallback now).
            deadline = time.time() + limit
            while limit and time.time() < deadline:
                if event.wait(min(2.0, max(0.0, deadline - time.time()))):
                    break
                if asked_to_stop():
                    break
            if asked_to_stop():
                raise Cancelled("任务已取消")
            if event.is_set():
                with _LOCK:
                    fresh = _load(engine)["tasks"].get(task["id"]) or {}
                if fresh.get("state") == "done":
                    result = Path(str(fresh.get("result") or ""))
                    if result.is_file():
                        if progress:
                            progress(f"远程 OCR 完成（{fresh.get('worker') or 'worker'}）")
                        return result
                if fresh.get("state") == "cancelled":
                    raise Cancelled(str(fresh.get("error") or "任务已取消"))
                raise RuntimeError(str(fresh.get("error") or "远程 OCR 没有返回结果"))
        finally:
            with _LOCK:
                _WAITERS.pop(job_id, None)
        if asked_to_stop():
            raise Cancelled("任务已取消")
        cancel(engine, job_id)
        if not fallback_enabled(engine):
            raise TimeoutError(f"等了 {limit} 秒也没有 worker 认领，本机兜底已关闭")
        if progress:
            progress("没有 worker 认领，改在本机 OCR")
        return _local_ocr(engine, Path(pdf), str(job.get("ocr_lang_resolved")
                                                or job.get("ocr_lang") or ""))

    return delegate


def _local_ocr(engine, pdf: Path, lang: str) -> Path:
    """Same conversion as a local ingest, used only when no worker took the task."""
    options = engine.ocr_options(lang)
    from danta_plugin_kb import ocr as ocr_mod  # noqa: PLC0415 - engine.kb loaded by the caller

    return ocr_mod.convert(pdf, out_dir=options.out_dir, tesseract=options.tesseract,
                           lang=options.lang, dpi=options.dpi, backend=options.backend)
