"""Collection-level routing for a flat, all-collections search.

The library is small enough for a brute-force dot product today, but the cost is
linear in everything: every query reads every vector, so the 26 s cold start and
the 1.5 s warm latency are properties of the whole file, not of the question.
Routing narrows the *dense* channels to the collections that can plausibly
answer, which is what makes an index worth building later.

The index is deliberately tiny and cheat-proof:

* one centroid per collection (mean of its live chunk vectors, unit length),
  stored as base64 float32 in ``knowledge/router.json`` — 24 collections cost
  ~96 KB;
* query vector · centroid ranks collections, with a chunk budget so a huge
  collection cannot be selected without the small ones that fit next to it;
* the keyword channels (BM25 / literal / title) keep running over the *full*
  scope, so a routing miss degrades recall instead of deleting it, and
  ``route.fallback`` records why.

Nothing here decides permissions: the caller passes the names it is already
allowed to search, and routing only picks a subset of them.
"""

from __future__ import annotations

import base64
import json
import logging
import os
import time
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

logger = logging.getLogger(__name__)

INDEX_FILENAME = "router.json"
VERSION = 1
DEFAULT_TOP = 4
DEFAULT_CHUNK_BUDGET = 400_000
MIN_TOP = 2


def index_path(db_path: str | Path) -> Path:
    """``router.json`` sits next to ``kb.db`` (both under ``knowledge/``)."""
    return Path(db_path).resolve().parent / INDEX_FILENAME


def build(conn, db_path: str | Path, dim: int, *, precision: str = "fp16",
          collections: Iterable[str] | None = None) -> dict:
    """Compute one centroid per collection and write the index.

    Reads the packed vectors once per collection through ``store.vectors_for``
    (the same reader the dense channel uses), so the numbers describe exactly
    what a search would score against.
    """
    from . import store

    if dim <= 0:
        raise ValueError("dim 必须是正数")
    names = list(collections) if collections is not None else [
        str(row["name"]) for row in store.list_collections(conn) if int(row["docs"] or 0)
    ]
    rows: dict[str, dict] = {}
    started = time.time()
    for name in names:
        ids, matrix, used = store.vectors_for(conn, [name], int(dim), precision=precision)
        if not len(ids) or matrix is None or not getattr(matrix, "size", 0):
            continue
        vector = np.asarray(matrix, dtype=np.float32).mean(axis=0)
        norm = float(np.linalg.norm(vector)) or 1.0
        vector = vector / norm
        rows[name] = {
            "chunks": int(len(ids)),
            "precision": used,
            "centroid": base64.b64encode(vector.astype("<f4").tobytes()).decode("ascii"),
        }
        logger.info("router: %s 质心完成（%d 块，%.1fs）", name, len(ids), time.time() - started)
    payload = {
        "version": VERSION,
        "dim": int(dim),
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "collections": rows,
    }
    target = index_path(db_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, target)
    logger.info("router: 索引写入 %s（%d 个集合，%.1fs）", target, len(rows), time.time() - started)
    payload["path"] = str(target)
    payload["collections"] = {name: {"chunks": row["chunks"], "precision": row["precision"]}
                              for name, row in rows.items()}
    return payload


_CACHE: dict[str, tuple[float, dict, np.ndarray, list[str]]] = {}


def load(db_path: str | Path, dim: int) -> tuple[dict, np.ndarray, list[str]] | None:
    """(index, centroid matrix, names) or None when there is no usable index.

    Cached by file mtime: the daemon rebuilds in the background, and a search
    must pick the new file up without a restart."""
    path = index_path(db_path)
    try:
        stamp = path.stat().st_mtime
    except OSError:
        return None
    cache_key = str(path)
    cached = _CACHE.get(cache_key)
    if cached and cached[0] == stamp and cached[1].get("dim") == int(dim):
        return cached[1], cached[2], cached[3]
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        logger.info("router: 索引读不了（%s）", exc)
        return None
    if int(payload.get("version") or 0) != VERSION or int(payload.get("dim") or 0) != int(dim):
        logger.info("router: 索引版本或维度不符，忽略（%s vs %s 维）", payload.get("version"), dim)
        return None
    rows = payload.get("collections") or {}
    names = [name for name, row in rows.items() if row.get("centroid")]
    if not names:
        return None
    matrix = np.empty((len(names), int(dim)), dtype=np.float32)
    for position, name in enumerate(names):
        raw = base64.b64decode(rows[name]["centroid"])
        vector = np.frombuffer(raw, dtype="<f4")
        if len(vector) != int(dim):
            logger.info("router: %s 的质心维度不符，忽略整个索引", name)
            return None
        matrix[position] = vector
    _CACHE[cache_key] = (stamp, payload, matrix, names)
    return payload, matrix, names


def route(index: dict, matrix: np.ndarray, names: Sequence[str], query_vector,
          allowed: Iterable[str], *, top: int = DEFAULT_TOP,
          chunk_budget: int = DEFAULT_CHUNK_BUDGET) -> tuple[list[str], dict]:
    """Pick collections for the dense channels.

    ``names`` is the index's collection order (matching ``matrix`` rows);
    ``allowed`` is the caller's searchable set. Returns (picked, info) where
    ``info`` is what the debug page and the eval need: scores, the dropped
    collections, and the reason when routing declines to narrow.
    """
    allowed_set = {str(name) for name in allowed}
    order = [position for position, name in enumerate(names) if name in allowed_set]
    info: dict = {"mode": "all", "reason": "", "budget": int(chunk_budget)}
    if len(order) <= MIN_TOP:
        info["reason"] = "可路由集合太少"
        return list(allowed_set), info
    vector = np.asarray(query_vector, dtype=np.float32)
    norm = float(np.linalg.norm(vector))
    if not norm:
        info["reason"] = "查询向量为空"
        return list(allowed_set), info
    vector = vector / norm
    rows = matrix[order]
    scores = rows @ vector
    ranked = sorted(zip(order, scores.tolist()), key=lambda pair: pair[1], reverse=True)
    rows_meta = index.get("collections") or {}
    picked: list[str] = []
    used_chunks = 0
    for position, score in ranked:
        name = names[position]
        chunks = int((rows_meta.get(name) or {}).get("chunks") or 0)
        if len(picked) >= max(1, int(top)):
            break
        if picked and used_chunks + chunks > int(chunk_budget):
            continue
        picked.append(name)
        used_chunks += chunks
    if not picked:
        info["reason"] = "预算内没有集合"
        return list(allowed_set), info
    if len(picked) == len(allowed_set):
        info["reason"] = "路由没有缩小范围"
        return list(allowed_set), info
    dropped = [names[position] for position, _score in ranked if names[position] not in picked]
    info.update({
        "mode": "routed",
        "collections": picked,
        "dropped": dropped,
        "chunks": used_chunks,
        "top_scores": [{"collection": names[p], "score": round(s, 4)} for p, s in ranked[:6]],
    })
    return picked, info


def summary(db_path: str | Path, dim: int) -> dict:
    """Small status blob for the panel/CLI: no vectors, just what exists."""
    path = index_path(db_path)
    loaded = load(db_path, dim)
    if loaded is None:
        return {"path": str(path), "exists": path.exists(), "usable": False}
    payload = loaded[0]
    rows = payload.get("collections") or {}
    return {
        "path": str(path),
        "exists": True,
        "usable": True,
        "dim": int(payload.get("dim") or 0),
        "built_at": str(payload.get("built_at") or ""),
        "collections": len(rows),
        "chunks": sum(int(row.get("chunks") or 0) for row in rows.values()),
    }
