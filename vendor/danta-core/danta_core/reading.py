"""Reading and search-debugging for the web panel.

Three read-only views over the store, plus the one endpoint that has to explain a ranking:
``search_debug`` runs the *same* ``retrieve.search`` the chat tools run, and returns the channel
counts, notes and per-hit text along with the hits. A panel that re-implemented the ranking would
answer a different question than the bot does, so the ranking is never duplicated here.

All parameters come from ``engine.config`` (the flattened ``plugins.kb`` block); the three
temporary switches (``rerank`` / ``like_mode`` / ``doc_aggregate``) change this call only and must
never be written back — the config page is the only writer.
"""

from __future__ import annotations

import json
import math
import time
from typing import Any

from . import scope

PREVIEW_CHARS = 240       # same window as doc_chunks, so the two views agree
MAX_SPAN = 4              # engine.read clamps span itself; kept here for chunk_text's contract
MAX_CHUNK_PAGE = 500      # a panel page, not an export: cap what one request can ask for


class ReadingError(Exception):
    """Bad request from the panel; the HTTP layer maps ``code`` to a status."""

    def __init__(self, message: str, *, code: str = "bad_request"):
        super().__init__(message)
        self.code = code


# ---------------------------------------------------------------------- helpers


def _store(engine):
    """The plugin's store module. ``engine.kb`` must be touched first (see ADMIN.md)."""
    engine.kb  # imports danta_plugin_kb under the name the engine registered
    from danta_plugin_kb import store

    return store


def _as_int(value, *, name: str = "doc_id") -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        raise ReadingError(f"{name} 必须是整数：{value!r}", code="bad_request") from None


def _parse_meta(raw: Any) -> dict:
    try:
        parsed = json.loads(str(raw or "{}"))
    except (TypeError, ValueError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _clamp(value: Any, low: int, high: int, default: int) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError):
        number = default
    return max(low, min(number, high))


def _all_collections(store, conn) -> list[str]:
    """Every collection a query may search: admin scope, so no visibility filtering.

    Collections without documents are skipped because they cannot produce a hit; if the rows are
    empty (an imported file has chunks but no collection row) the names are derived from chunks.
    """
    rows = [dict(row) for row in store.list_collections(conn)]
    names = [str(row["name"]) for row in rows
             if int(row.get("docs") or 0) or int(row.get("chars") or 0)]
    if names:
        return names
    found = [str(row["name"]) for row in rows]
    if found:
        return found
    return [str(row["collection"]) for row in conn.execute(
        "SELECT DISTINCT collection FROM chunks ORDER BY collection").fetchall()]


# ---------------------------------------------------------------------- documents


def doc_detail(engine, doc_id: int) -> dict:
    """One document's row plus its chunk count; ``not_found`` for an unknown id."""
    engine.kb  # registers the plugin before engine.conn opens the store
    doc_id = _as_int(doc_id)
    conn = engine.conn
    row = conn.execute(
        "SELECT d.*, (SELECT COUNT(*) FROM chunks c WHERE c.doc_id = d.id) AS chunks "
        "FROM docs d WHERE d.id = ?", (doc_id,)).fetchone()
    if row is None:
        raise ReadingError(f"没有这本书：{doc_id}", code="not_found")
    if not scope.allows(str(row["collection"] or "")):
        raise ReadingError(f"没有这本书：{doc_id}", code="not_found")
    meta = _parse_meta(row["meta"])
    title = str(row["title"] or "")
    chunks = int(row["chunks"] or 0)
    language, _source = _language(engine, conn, doc_id, title=title, chunks=chunks,
                                  meta=str(row["meta"] or ""))
    quality = meta.get("quality")
    return {
        "id": doc_id,
        "title": title,
        "collection": str(row["collection"] or ""),
        "source": str(row["source"] or ""),
        "source_type": str(row["source_type"] or ""),
        "pages": int(row["pages"] or 0),
        "chars": int(row["chars"] or 0),
        "chunks": chunks,
        "added_at": str(row["added_at"] or ""),
        "language": language,
        "trash": False,
        "quality": [str(x) for x in quality] if isinstance(quality, list) else [],
        "meta": meta,
    }


def _language(engine, conn, doc_id: int, *, title: str, chunks: int, meta: str) -> tuple[str, str]:
    """(语言, 依据) from the library module — the same guess the library table shows.

    The guess is derived (title marker > text sample), never persisted; a detail page that
    invented its own language would disagree with the table for the same book.
    """
    engine.kb
    from danta_plugin_kb import library

    return library.language_of(conn, doc_id, title=title, chunks=chunks, meta=meta)


def _require_visible(conn, doc_id: int) -> None:
    """An out-of-scope document answers exactly like a missing one."""
    visible = scope.visible()
    if visible is None:
        return
    row = conn.execute("SELECT collection FROM docs WHERE id = ?", (doc_id,)).fetchone()
    if row is not None and str(row["collection"] or "") not in visible:
        raise ReadingError(f"没有这本书：{doc_id}", code="not_found")


def doc_chunks(engine, doc_id: int, *, offset: int = 0, limit: int = 20) -> dict:
    """One page of a document's chunks (preview only; full text comes from ``chunk_text``)."""
    engine.kb  # registers the plugin before engine.conn opens the store
    doc_id = _as_int(doc_id)
    offset = _clamp(offset, 0, 10 ** 9, 0)
    limit = _clamp(limit, 1, MAX_CHUNK_PAGE, 20)
    conn = engine.conn
    _require_visible(conn, doc_id)
    total = int(conn.execute(
        "SELECT COUNT(*) FROM chunks WHERE doc_id = ?", (doc_id,)).fetchone()[0])
    rows = conn.execute(
        "SELECT ordinal, page, label, length(text) AS chars, substr(text, 1, ?) AS preview "
        "FROM chunks WHERE doc_id = ? ORDER BY ordinal LIMIT ? OFFSET ?",
        (PREVIEW_CHARS, doc_id, limit, offset)).fetchall()
    # 未知 doc 返回空页而不是 not_found：面板永远从 doc_detail 跳过来，这里只回答"没有块"。
    return {
        "doc_id": doc_id,
        "total": total,
        "offset": offset,
        "limit": limit,
        "rows": [{
            "ordinal": int(row["ordinal"]),
            "page": row["page"],
            "label": str(row["label"] or ""),
            "chars": int(row["chars"] or 0),
            "preview": str(row["preview"] or ""),
        } for row in rows],
    }


def chunk_text(engine, doc_id: int, ordinal: int, span: int = 0) -> dict:
    """One chunk with ``span`` neighbours on each side, plus the chunk's own character count."""
    doc_id = _as_int(doc_id)
    ordinal = _as_int(ordinal, name="ordinal")
    span = _clamp(span, 0, MAX_SPAN, 0)
    _require_visible(engine.conn, doc_id)
    try:
        view = engine.read(doc_id, ordinal, span=span)
    except ValueError as exc:
        raise ReadingError(str(exc), code="not_found") from exc
    text = ""
    for item in view.get("chunks") or []:
        if int(item["ordinal"]) == ordinal:
            text = str(item.get("text") or "")
            break
    else:
        raise ReadingError(f"没有这个块：doc {doc_id} ordinal {ordinal}", code="not_found")
    view["chars"] = len(text)
    return view


# ---------------------------------------------------------------------- search debug


def search_debug(engine, query: str, *, k: int = 6, collections: list[str] | None = None,
                 rerank: bool | None = None, like_mode: str = "auto",
                 doc_aggregate: bool | None = None, with_text: bool = True) -> dict:
    """Run one real hybrid search and return everything needed to explain its order.

    ``rerank`` / ``doc_aggregate`` follow the config when ``None``. ``rerank`` can only turn
    reranking *off* for this call: ``build_reranker(config)`` returns ``None`` while
    ``rerank_enabled`` is false, and building a reranker from a modified config would let a
    debug request spend money on an endpoint the operator has not enabled. The return therefore
    reports both what happened (``params.rerank``) and what the config says
    (``params.rerank_enabled_config``).
    """
    query = str(query or "").strip()
    if not query:
        raise ReadingError("query 不能为空", code="bad_request")
    store = _store(engine)
    engine.kb
    from danta_plugin_kb import retrieve

    config = engine.config
    conn = engine.conn
    k = _clamp(k, 1, 12, 6)

    requested = [str(name).strip() for name in (collections or []) if str(name).strip()]
    requested = list(dict.fromkeys(requested))
    names = requested or _all_collections(store, conn)

    # reranker: config when None, off when False, config when True (see docstring).
    rerank_effective = bool(config.get("rerank_enabled")) if rerank is None else bool(rerank)
    reranker = None
    if rerank_effective:
        from danta_plugin_kb import rerank as rerank_mod

        reranker = rerank_mod.build_reranker(config, home=engine.home)

    mode = str(like_mode or "auto").strip().lower()
    if mode not in ("auto", "always", "never"):
        mode = "auto"

    if doc_aggregate is None:
        configured = config.get("doc_aggregate")
        aggregate_arg = None if configured is None else bool(configured)
        aggregate_effective = bool(retrieve.DOC_AGGREGATE if configured is None
                                   else configured)
    else:
        aggregate_arg = bool(doc_aggregate)
        aggregate_effective = bool(doc_aggregate)

    # The dense channel only makes sense at the dimension the stored vectors were written with;
    # mixing in the embedder's current width would compare vectors of different lengths.
    _model, dim = store.embedding_signature(conn)
    if dim <= 0:
        try:
            dim = int(engine.embedder.dim())
        except Exception:
            dim = 0

    visible = scope.visible()
    if visible is not None:
        names = [name for name in names if name in visible]
        if not names:
            return {
                "query": query,
                "elapsed_ms": 0,
                "params": {
                    "k": k,
                    "collections": [],
                    "rerank": False,
                    "like_mode": mode,
                    "doc_aggregate": aggregate_effective,
                    "rerank_enabled_config": bool(config.get("rerank_enabled")),
                },
                "channels": {"bm25": 0, "dense": 0, "like": 0, "title": 0},
                "notes": ["没有可见的集合：这次检索没有可搜的范围"],
                "exact_quote": False,
                "degraded": False,
                "title_docs": [],
                "route": {},
                "hits": [],
            }

    variants: list[str] = []
    if config.get("synonym_rewrite", True):
        from danta_plugin_kb import synonyms

        variants = synonyms.rewrite(query, limit=int(config.get("synonym_rewrite_limit") or 3))

    started = time.perf_counter()
    try:
        result = retrieve.search(
            conn, query, collections=names, embedder=engine.embedder, top_k=k, dim=dim,
            db_path=str(engine.kb._db_path(config)),
            precision=str(config.get("vector_precision") or "fp32"),
            reranker=reranker,
            rerank_candidates=int(config.get("rerank_candidates") or 0),
            rerank_skip_exact_quote=bool(config.get("rerank_skip_exact_quote", True)),
            rerank_doc_level=bool(config.get("rerank_doc_level", False)),
            like_mode=mode, doc_aggregate=aggregate_arg, variants=variants,
            route=bool(config.get("route_enabled", True)),
            route_top=int(config.get("route_top") or 0),
            route_chunk_budget=int(config.get("route_chunk_budget") or 0),
            ann=bool(config.get("ann_enabled", True)),
            ann_candidates=int(config.get("ann_candidates") or 0),
        )
    except ReadingError:
        raise
    except Exception as exc:
        raise ReadingError(f"检索失败：{exc}", code="search_failed") from exc
    elapsed_ms = int(math.ceil((time.perf_counter() - started) * 1000))

    notes = list(result.notes)
    if rerank_effective and reranker is None:
        notes.append("rerank: 配置里 rerank_enabled=false，本次没有可用的重排器")

    title_docs = [{
        "doc_id": int(item["doc_id"]),
        "title": str(item.get("title") or ""),
        "collection": str(item.get("collection") or ""),
        "reason": str(item.get("reason") or ""),
        "matched": str(item.get("matched") or ""),
    } for item in result.title_docs]

    hits = []
    for rank, hit in enumerate(result.hits, start=1):
        text = str(hit.text or "")
        entry = {
            "rank": rank,
            "doc_id": int(hit.doc_id),
            "title": str(hit.title or ""),
            "collection": str(hit.collection or ""),
            "page": hit.page,
            "ordinal": int(hit.ordinal),
            "chunk_id": int(hit.chunk_id),
            "score": round(float(hit.score), 6),
            "preview": text[:PREVIEW_CHARS],
            "chars": len(text),
        }
        if with_text:
            entry["context"] = text
        hits.append(entry)

    return {
        "query": query,
        "elapsed_ms": elapsed_ms,
        "params": {
            "k": k,
            "collections": names,
            "rerank": reranker is not None,
            "like_mode": mode,
            "doc_aggregate": aggregate_effective,
            "rerank_enabled_config": bool(config.get("rerank_enabled")),
        },
        # 四个通道名固定给出：没跑到的通道记 0，面板不必为缺键写分支。
        "channels": {"bm25": 0, "dense": 0, "like": 0, "title": 0,
                     **{str(name): int(count) for name, count in result.channels.items()}},
        "notes": notes,
        "exact_quote": bool(result.exact_quote),
        "degraded": bool(result.degraded),
        "title_docs": title_docs,
        "route": dict(result.route or {}),
        "hits": hits,
    }
