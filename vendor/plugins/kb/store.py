"""SQLite storage for the knowledge base.

One file holds everything: documents, chunks, the BM25 index (FTS5) and the vectors
(float32 blobs). No server, no vector database — the corpus is small enough that a
brute-force cosine scan over a per-query in-memory matrix is faster than maintaining
an ANN index, and it keeps backup/restore to copying one file.

Conventions that matter downstream:

* Chunks are the unit of both indexing and citation. Every chunk carries the document
  it came from plus a human locator (``label``), because a retrieval hit is useless as
  evidence without "which book, which page".
* Vectors are stored **L2-normalised**, so cosine similarity is a plain dot product.
* ``collection`` is the unit of access control and of scoping a search.

Two independent restrictions exist on a query, and neither can stand in for the other:

* **Which collections** — ``collections_visible_to`` from the caller's access level. A collection
  is ``admin`` (operator only), ``allowlist`` (anyone the bot answers) or ``groups`` (only callers
  whose *category* is listed for it, see ``collection_groups``). A caller the operator admitted to a
  private chat **by name** also gets the ``groups`` collections (``private_allowlist``): the group
  categories exist to keep rooms apart, and a private chat is not one of those rooms. ``admin``
  collections stay operator-only for everyone else, which is what keeps the chat notes private.
* **Which documents inside them** — ``doc_scopes``, a collection -> source requirement. This is how
  per-chat notes stay inside their own chat: the notes collection is one collection, and the group
  openid lives in ``docs.source``, so collection-level access alone cannot separate two groups.
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Sequence

SCHEMA_VERSION = 5

# How many bytes of vectors go into one slab row. 256 KB is the measured middle ground: the same
# 924 MB of vectors takes 926 MB of pages packed this way (versus 1850 MB one row per vector,
# because a 4096-byte blob does not fit the ~4061 bytes a page holds inline and so pays an
# overflow page), reads sequentially in 1.05 s, and converts to float16 in one pass.
SLAB_BYTES = 256 * 1024

# How much of the store file SQLite maps into the process instead of read()ing it. Zero was the
# default and it cost the retrieval cache real time: reading all 924 MB of vectors at 225k chunks
# took 1447 ms without mapping and 539 ms with a 4 GB mapping (same measurement, alternating, hot
# page cache — mmap turns 3,616 blob reads into memcpy from shared pages). Override with
# ``DANTA_KB_MMAP_MB`` when the machine is short on address space or memory.
MMAP_BYTES = int(os.environ.get("DANTA_KB_MMAP_MB", "4096")) * 1024 * 1024

# How long a write may wait for another process to release SQLite's write lock. Longer than
# the connection timeout because the competing writer may be a bulk re-ingest, which holds
# the lock through thousands of inserts.
LOCK_WAIT_SECONDS = 180.0

ACCESS_ALLOWLIST = "allowlist"
ACCESS_ADMIN = "admin"
ACCESS_GROUPS = "groups"
VALID_ACCESS = (ACCESS_ALLOWLIST, ACCESS_ADMIN, ACCESS_GROUPS)

# 引用规则：不是「谁能查」（那是 access），而是「查到之后能怎么用」。取值与文本的对应关系在
# ``policy.py`` 里；这里只存值，因为集合是唯一能挂它的地方，而集合是这张表的行。
CITE_NONE = "none"
CITE_QUOTE_ONLY = "quote_only"      # 经典原著：只引介原文
CITE_ATTEST = "attest"              # 原始档案：只作「某人如此说」的记录
VALID_CITE_POLICIES = (CITE_NONE, CITE_QUOTE_ONLY, CITE_ATTEST)

DEFAULT_COLLECTION = "书籍"


@dataclass(frozen=True)
class Chunk:
    """A slice of a document, ready to be stored (``vec`` filled in later)."""

    ordinal: int
    text: str
    page: int | None = None
    label: str = ""


@dataclass(frozen=True)
class Hit:
    chunk_id: int
    doc_id: int
    collection: str
    ordinal: int
    page: int | None
    label: str
    text: str
    score: float
    title: str
    source_type: str


def connect(path: str | Path) -> sqlite3.Connection:
    """Open (creating if needed) the store. WAL + foreign keys, like the memory store.

    ``check_same_thread=False`` is required because the plugin keeps one connection per process and
    the chat tools run on the agent's worker threads, not the thread that opened it: with the sqlite3
    default the second thread raises "SQLite objects created in a thread can only be used in that same
    thread" (observed live: three failed searches in a row after one success). Cross-thread use is
    safe here because CPython is built with ``sqlite3.threadsafety == 3`` (serialized).
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=30.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute(f"PRAGMA mmap_size={MMAP_BYTES}")
    return conn


def init_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS schema_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);

        CREATE TABLE IF NOT EXISTS collections (
            name TEXT PRIMARY KEY,
            access TEXT NOT NULL DEFAULT 'allowlist',
            description TEXT NOT NULL DEFAULT '',
            -- 引用规则：none / quote_only（经典原著）/ attest（原始档案）。见 policy.py。
            cite_policy TEXT NOT NULL DEFAULT 'none',
            created_at TEXT NOT NULL DEFAULT ''
        );

        -- Access level 'groups': which categories may query the collection. Empty rows plus
        -- access='groups' means nobody but the operator, which is the safe side to fail on.
        CREATE TABLE IF NOT EXISTS collection_groups (
            collection TEXT NOT NULL,
            category TEXT NOT NULL,
            PRIMARY KEY (collection, category)
        );

        CREATE TABLE IF NOT EXISTS docs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            collection TEXT NOT NULL,
            title TEXT NOT NULL,
            source TEXT NOT NULL DEFAULT '',
            source_type TEXT NOT NULL DEFAULT '',
            sha256 TEXT NOT NULL DEFAULT '',
            bytes INTEGER NOT NULL DEFAULT 0,
            pages INTEGER NOT NULL DEFAULT 0,
            chars INTEGER NOT NULL DEFAULT 0,
            meta TEXT NOT NULL DEFAULT '{}',
            added_at TEXT NOT NULL DEFAULT '',
            updated_at TEXT NOT NULL DEFAULT '',
            UNIQUE (collection, sha256)
        );
        CREATE INDEX IF NOT EXISTS idx_docs_collection ON docs(collection);

        CREATE TABLE IF NOT EXISTS chunks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            doc_id INTEGER NOT NULL REFERENCES docs(id) ON DELETE CASCADE,
            collection TEXT NOT NULL,
            ordinal INTEGER NOT NULL,
            page INTEGER,
            label TEXT NOT NULL DEFAULT '',
            text TEXT NOT NULL,
            chars INTEGER NOT NULL,
            -- Vectors live in ``chunk_vectors``, not here. A 4 KB blob in the same row as the
            -- text made one substring pass read the whole table (measured on the live library:
            -- 965 ms with vectors inline, 234 ms with the same 225k texts alone). The dense
            -- channel reads that table sequentially; the substring channel never touches it.
            embedded INTEGER NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL DEFAULT ''
        );
        CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(doc_id);
        CREATE INDEX IF NOT EXISTS idx_chunks_collection ON chunks(collection);
        CREATE INDEX IF NOT EXISTS idx_chunks_embedded ON chunks(embedded);
        -- 待嵌入数在 list_docs 里是每本文档一条相关子查询
        -- （`SELECT COUNT(*) FROM chunks WHERE doc_id=? AND embedded=0`）。真库实测（41.5 万块 /
        -- 799 本）：只有上面两条单列索引时这一步 37.4s，把面板快照拖到 40s、8787 假死；有了
        -- 这条覆盖 (doc_id, embedded) 的复合索引，同一步 0.02s（2026-10-09）。
        CREATE INDEX IF NOT EXISTS idx_chunks_doc_embedded ON chunks(doc_id, embedded);
        -- 面板快照每 30 秒重算一遍 counts / collection_overview，检索缓存签名还要一遍
        -- collection_stats。改前三个聚合都在整表上走：counts 是 SCAN chunks，另两个走
        -- idx_chunks_collection 但仍逐行回表取 chars/embedded。真库实测（62.7 万块）：
        -- counts 753ms、collection_overview 839ms、collection_stats 892ms。这条覆盖
        -- (collection, embedded, chars) 的复合索引让三者全部改成 COVERING INDEX 扫描：
        -- 57 / 71 / 105ms（2026-10-25，中位数见 notes/ops.md Fix 162）。索引 15.5MB
        -- （3962 页，约占库 0.25%）。写入代价：插入一块多约 204B WAL（+23%）；网关嵌入
        -- 回写把 embedded 从 0 翻 1 时每块多约 5-7KB WAL，只在入库窗口发生。
        CREATE INDEX IF NOT EXISTS idx_chunks_collection_embedded_chars
            ON chunks(collection, embedded, chars);

        -- Legacy layout (pre-slab files): one row per embedded chunk. Read only by
        -- ``kb.py migrate-vectors``; nothing else touches it.
        CREATE TABLE IF NOT EXISTS chunk_vectors (
            chunk_id INTEGER PRIMARY KEY REFERENCES chunks(id) ON DELETE CASCADE,
            vec BLOB,
            vec16 BLOB
        );

        -- Vectors are packed, many per row: ~256 KB per slab (64 vectors at dim=1024).
        -- One vector per row wastes half of every 4 KB page — a 4096-byte blob does not fit the
        -- ~4061 bytes a page holds inline, so it takes an overflow page too: the same 924 MB
        -- measured 1850 MB of pages and read 2.9x slower. ``ids`` is the ascending uint32 list
        -- of the chunk ids packed in the slab, so a slab never has to be contiguous or complete.
        CREATE TABLE IF NOT EXISTS vec_slabs (
            slab_id INTEGER PRIMARY KEY AUTOINCREMENT,
            collection TEXT NOT NULL,
            first_id INTEGER NOT NULL,
            last_id INTEGER NOT NULL,
            n INTEGER NOT NULL,
            row_bytes INTEGER NOT NULL,
            ids BLOB NOT NULL,
            vec BLOB NOT NULL,
            -- 0 until this slab's float16 copy exists. A partial index makes "does any slab in
            -- scope lack its copy" an index lookup instead of a scan over 900 MB of blobs.
            fp16_done INTEGER NOT NULL DEFAULT 0
        );
        CREATE INDEX IF NOT EXISTS idx_vec_slabs_collection ON vec_slabs(collection, first_id);
        -- The partial index on fp16_done is built in _migrate instead: an old file's vec_slabs
        -- table has no such column yet, and executescript here runs before the column is added.

        -- Float16 copies, one row per float32 slab, keyed by that slab's id: the two are written
        -- and dropped together (ON DELETE CASCADE), so "has a copy" can never disagree with
        -- "the copy describes this slab". Rewriting a slab deletes its old copy by slab_id.
        CREATE TABLE IF NOT EXISTS vec16_slabs (
            slab_id INTEGER PRIMARY KEY REFERENCES vec_slabs(slab_id) ON DELETE CASCADE,
            vec BLOB NOT NULL
        );

        -- trigram tokenizer: Chinese has no spaces, and unicode61 would index a whole
        -- clause as one token, making every Chinese query miss. Trigram matches any
        -- >=3-character substring; shorter queries fall back to a LIKE scan.
        CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
            text, content='chunks', content_rowid='id', tokenize='trigram'
        );

        CREATE TRIGGER IF NOT EXISTS chunks_ai AFTER INSERT ON chunks BEGIN
            INSERT INTO chunks_fts(rowid, text) VALUES (new.id, new.text);
        END;
        CREATE TRIGGER IF NOT EXISTS chunks_ad AFTER DELETE ON chunks BEGIN
            INSERT INTO chunks_fts(chunks_fts, rowid, text) VALUES ('delete', old.id, old.text);
        END;
        CREATE TRIGGER IF NOT EXISTS chunks_au AFTER UPDATE OF text ON chunks BEGIN
            INSERT INTO chunks_fts(chunks_fts, rowid, text) VALUES ('delete', old.id, old.text);
            INSERT INTO chunks_fts(rowid, text) VALUES (new.id, new.text);
        END;

        -- 按词的分词索引：trigram 是子串索引，让它给十二个俄文词打分等于扫十二遍全库短语
        -- （实测 1.4-2 s）。unicode61 按空白/标点切词，查到词就是一次词表查找（几十毫秒）。
        -- 中文没有空格，unicode61 会把一整句当一个词，所以中文查询继续走 chunks_fts。
        CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts_words USING fts5(
            text, content='chunks', content_rowid='id', tokenize='unicode61'
        );
        CREATE TRIGGER IF NOT EXISTS chunks_ai_words AFTER INSERT ON chunks BEGIN
            INSERT INTO chunks_fts_words(rowid, text) VALUES (new.id, new.text);
        END;
        CREATE TRIGGER IF NOT EXISTS chunks_ad_words AFTER DELETE ON chunks BEGIN
            INSERT INTO chunks_fts_words(chunks_fts_words, rowid, text)
            VALUES ('delete', old.id, old.text);
        END;
        CREATE TRIGGER IF NOT EXISTS chunks_au_words AFTER UPDATE OF text ON chunks BEGIN
            INSERT INTO chunks_fts_words(chunks_fts_words, rowid, text)
            VALUES ('delete', old.id, old.text);
            INSERT INTO chunks_fts_words(rowid, text) VALUES (new.id, new.text);
        END;
        """
    )
    _migrate(conn)
    meta_set(conn, "schema_version", str(SCHEMA_VERSION), only_if_missing=True)
    conn.commit()


def _migrate(conn: sqlite3.Connection) -> None:
    """Bring an existing file up to the current schema. ``CREATE TABLE IF NOT EXISTS`` does
    nothing for a table that already exists, so new columns have to be added here.

    Vectors moved out of ``chunks`` into their own packed table (see ``vectors_layout``). A file
    written before that change still carries ``vec``/``vec16`` on the chunk row; the move itself
    is a separate command (``kb.py migrate-vectors``) because it rewrites every row of a
    multi-gigabyte file and must not happen behind the back of a running bot.
    """
    columns = {str(row["name"]) for row in conn.execute("PRAGMA table_info(chunks)")}
    if "vec" in columns and "vec16" not in columns:
        # Old-layout file: the migration copies both widths, so the column has to exist first.
        # New files never take this branch — they have neither column on the chunk row.
        conn.execute("ALTER TABLE chunks ADD COLUMN vec16 BLOB")
    if not _table_exists(conn, "chunk_vectors"):
        conn.execute(
            "CREATE TABLE chunk_vectors (chunk_id INTEGER PRIMARY KEY REFERENCES"
            " chunks(id) ON DELETE CASCADE, vec BLOB, vec16 BLOB)")
    if not _table_exists(conn, "vec_slabs"):
        conn.execute(
            "CREATE TABLE vec_slabs (slab_id INTEGER PRIMARY KEY AUTOINCREMENT,"
            " collection TEXT NOT NULL, first_id INTEGER NOT NULL, last_id INTEGER NOT NULL,"
            " n INTEGER NOT NULL, row_bytes INTEGER NOT NULL, ids BLOB NOT NULL,"
            " vec BLOB NOT NULL, fp16_done INTEGER NOT NULL DEFAULT 0)")
        conn.execute("CREATE INDEX idx_vec_slabs_collection ON vec_slabs(collection, first_id)")
        conn.execute("CREATE INDEX idx_vec_slabs_pending ON vec_slabs(collection)"
                     " WHERE fp16_done = 0")
    if not _table_exists(conn, "vec16_slabs"):
        conn.execute("CREATE TABLE vec16_slabs (slab_id INTEGER PRIMARY KEY REFERENCES"
                     " vec_slabs(slab_id) ON DELETE CASCADE, vec BLOB NOT NULL)")
    # 引用规则是后加的列：老文件里没有它，直接 SELECT 会报错（面板、检索、核查都读它）。
    if "cite_policy" not in {str(r["name"]) for r in conn.execute("PRAGMA table_info(collections)")}:
        conn.execute("ALTER TABLE collections ADD COLUMN cite_policy TEXT NOT NULL DEFAULT 'none'")
    if "fp16_done" not in {str(r["name"]) for r in conn.execute("PRAGMA table_info(vec_slabs)")}:
        conn.execute("ALTER TABLE vec_slabs ADD COLUMN fp16_done INTEGER NOT NULL DEFAULT 0")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_vec_slabs_pending ON vec_slabs(collection)"
                     " WHERE fp16_done = 0")
    if _table_exists(conn, "vec16_slabs") and {
            str(r["name"]) for r in conn.execute("PRAGMA table_info(vec16_slabs)")} != {
                "slab_id", "vec"}:
        # An early version packed the float16 copies as free-standing slabs; they are derived
        # data, so the cheapest correct move is to drop them and re-quantize afterwards.
        conn.execute("DROP TABLE vec16_slabs")
        conn.execute("CREATE TABLE vec16_slabs (slab_id INTEGER PRIMARY KEY REFERENCES"
                     " vec_slabs(slab_id) ON DELETE CASCADE, vec BLOB NOT NULL)")
        conn.execute("UPDATE vec_slabs SET fp16_done = 0")
    conn.commit()
    # The stored version used to be written once at creation and never updated, which made it a
    # record of when the file was made rather than what shape it is in. Nothing reads it yet;
    # keep it truthful anyway, since the next diagnostic that does read it should not be lied to.
    if meta_get(conn, "schema_version", "") != str(SCHEMA_VERSION):
        meta_set(conn, "schema_version", str(SCHEMA_VERSION))


def _table_exists(conn: sqlite3.Connection, name: str) -> bool:
    return conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", (name,)).fetchone() is not None


def vectors_layout(conn: sqlite3.Connection) -> str:
    """Where the vectors are: ``"slabs"`` (current, packed), ``"side"`` or ``"inline"`` (older
    files, both need ``kb.py migrate-vectors``) or ``"missing"``. Callers that read or write
    vectors must check this rather than assume: a plugin loaded against a file in an older layout
    would otherwise answer dense queries from an empty table — silently, and plausibly. The middle
    state (one row per chunk still left in ``chunk_vectors``) also counts as unfinished, even when
    slabs already exist: those two can overlap while the migration runs.
    """
    columns = {str(row["name"]) for row in conn.execute("PRAGMA table_info(chunks)")}
    if "vec" in columns:
        return "inline"
    if not _table_exists(conn, "vec_slabs"):
        return "missing"
    if _table_exists(conn, "chunk_vectors") and conn.execute(
            "SELECT 1 FROM chunk_vectors LIMIT 1").fetchone() is not None:
        return "side"
    return "slabs"


def require_vector_layout(conn: sqlite3.Connection) -> None:
    """Raise unless the file uses the packed slab layout. Called once per connection so the
    failure is loud and actionable (the message names the command) instead of a query returning
    no hits."""
    layout = vectors_layout(conn)
    if layout != "slabs":
        raise RuntimeError(
            f"kb 库的向量布局是 {layout}，需要先跑 kb.py migrate-vectors"
            "（迁移期间停网关；详见 notes/ops.md）")


# --------------------------------------------------------------------------- meta


def meta_get(conn: sqlite3.Connection, key: str, default: str = "") -> str:
    row = conn.execute("SELECT value FROM schema_meta WHERE key = ?", (key,)).fetchone()
    return str(row["value"]) if row else default


def bump_delete_counter(conn: sqlite3.Connection, collections: Iterable[str]) -> None:
    """Count deletions per collection. The retrieval matrix is keyed on (count, max id,
    embedded, deletions): a rebuild is needed whenever rows disappear, because chunk ids of a
    re-ingested document are new ones and the old matrix rows no longer describe the file.

    Plain execute, not ``meta_set``: the callers are inside their own transaction and a commit
    here would end it early."""
    for name in collections:
        conn.execute(
            "INSERT INTO schema_meta(key, value) VALUES (?, '1') "
            "ON CONFLICT(key) DO UPDATE SET value = CAST(value AS INTEGER) + 1",
            (f"chunks_dels:{name}",),
        )


def delete_counters(conn: sqlite3.Connection) -> dict[str, int]:
    out: dict[str, int] = {}
    for row in conn.execute("SELECT key, value FROM schema_meta WHERE key LIKE 'chunks_dels:%'"):
        name = str(row["key"])[len("chunks_dels:"):]
        try:
            out[name] = int(row["value"])
        except (TypeError, ValueError):
            out[name] = 0
    return out


def bump_vector_generation(conn: sqlite3.Connection, collections: Iterable[str]) -> None:
    """Count vector *rewrites* per collection: the one kind of change the row counts cannot show.

    Dropping every vector of a collection and embedding it again (a model change, ``kb.py
    reembed``) leaves the row count, the id set and the delete counter exactly where they were —
    only the numbers inside the vectors differ. A cached matrix would then answer from vectors of
    the previous model and look perfectly fresh. Bumping a counter whenever vectors are rewritten
    in place gives the cache something to notice; the deletion counter cannot, since nothing was
    deleted.
    """
    for name in collections:
        conn.execute(
            "INSERT INTO schema_meta(key, value) VALUES (?, '1') "
            "ON CONFLICT(key) DO UPDATE SET value = CAST(value AS INTEGER) + 1",
            (f"vec_gen:{name}",),
        )


def vector_generations(conn: sqlite3.Connection) -> dict[str, int]:
    out: dict[str, int] = {}
    for row in conn.execute("SELECT key, value FROM schema_meta WHERE key LIKE 'vec_gen:%'"):
        name = str(row["key"])[len("vec_gen:"):]
        try:
            out[name] = int(row["value"])
        except (TypeError, ValueError):
            out[name] = 0
    return out


def collection_stats(conn: sqlite3.Connection, collections: Iterable[str]) -> dict[str, tuple[int, int, int, int, int, int]]:
    """``{collection: (rows, max chunk id, embedded, deletions, fp16 pending slabs, vector
    generation)}`` — the cheap signature the retrieval cache compares against instead of the
    file's mtime. Deliberately cruder than the real thing it protects: it must cost milliseconds,
    since it runs on every query. The cache reads the difference to decide *how much* work it has
    to do — a grown row count is an append, a bumped deletion counter is an id-level diff, a
    bumped generation is a rewrite of numbers inside existing rows — so each number has to move
    on exactly the kinds of writes it is asked about, and on no others.
    The pending count is there because a slab waiting for its float16 copy changes which width the
    next query actually reads; the partial index answers it without touching the vectors.
    """
    names = list(collections)
    if not names:
        return {}
    placeholders = ",".join("?" * len(names))
    rows = conn.execute(
        "SELECT c.collection AS name, COUNT(*) AS n, COALESCE(MAX(c.id), 0) AS mx, "
        "COALESCE(SUM(c.embedded), 0) AS emb "
        f"FROM chunks c WHERE c.collection IN ({placeholders}) GROUP BY c.collection",
        names,
    ).fetchall()
    pending = conn.execute(
        "SELECT collection AS name, COUNT(*) AS waiting FROM vec_slabs "
        f"WHERE collection IN ({placeholders}) AND fp16_done = 0 GROUP BY collection",
        names,
    ).fetchall()
    waiting = {str(r["name"]): int(r["waiting"]) for r in pending}
    found = {str(r["name"]): r for r in rows}
    dels = delete_counters(conn)
    gens = vector_generations(conn)
    out: dict[str, tuple[int, int, int, int, int, int]] = {}
    for name in names:
        row = found.get(name)
        out[name] = (
            int(row["n"]) if row else 0,
            int(row["mx"]) if row else 0,
            int(row["emb"]) if row else 0,
            int(dels.get(name, 0)),
            int(waiting.get(name, 0)),
            int(gens.get(name, 0)),
        )
    return out


def slab_sizes(conn: sqlite3.Connection, *, collections: Iterable[str] | None = None) -> dict:
    """``{collection: {...}}`` for the packed vectors: bytes, rows, and how much of that has a
    float16 copy. One pass over the slab table, so this is a report figure rather than a query one.
    """
    names = list(collections) if collections is not None else None
    where, args = "", []
    if names is not None:
        if not names:
            return {}
        where = " WHERE collection IN (%s)" % ",".join("?" * len(names))
        args = names
    out: dict[str, dict] = {}
    for row in conn.execute(
            "SELECT collection AS name, COUNT(*) AS slabs, COALESCE(SUM(n), 0) AS rows,"
            " COALESCE(SUM(length(vec)), 0) AS bytes,"
            " COALESCE(SUM(CASE WHEN fp16_done = 1 THEN n ELSE 0 END), 0) AS q16_rows,"
            " COALESCE(SUM(CASE WHEN fp16_done = 1 THEN length(vec) / 2 ELSE 0 END), 0) AS q16_bytes"
            f" FROM vec_slabs{where} GROUP BY collection", args):
        out[str(row["name"])] = {
            "vec_slabs": int(row["slabs"]),
            "vec_rows": int(row["rows"]),
            "vec_bytes": int(row["bytes"]),
            "vec16_rows": int(row["q16_rows"]),
            "vec16_bytes": int(row["q16_bytes"]),
        }
    return out


def meta_set(conn: sqlite3.Connection, key: str, value: str, *, only_if_missing: bool = False) -> None:
    if only_if_missing and meta_get(conn, key, "") != "":
        return
    conn.execute(
        "INSERT INTO schema_meta(key, value) VALUES (?, ?) "
        "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
        (key, str(value)),
    )
    conn.commit()


def embedding_signature(conn: sqlite3.Connection) -> tuple[str, int]:
    """(model, dim) the stored vectors were produced with. Empty model means 'nothing yet'."""
    return meta_get(conn, "embed_model"), int(meta_get(conn, "embed_dim", "0") or 0)


def set_embedding_signature(conn: sqlite3.Connection, model: str, dim: int) -> None:
    meta_set(conn, "embed_model", model)
    meta_set(conn, "embed_dim", str(dim))


# --------------------------------------------------------------------- collections


def ensure_collection(conn: sqlite3.Connection, name: str, *, access: str = ACCESS_ALLOWLIST,
                      description: str = "") -> None:
    name = str(name or "").strip() or DEFAULT_COLLECTION
    if access not in VALID_ACCESS:
        access = ACCESS_ALLOWLIST
    conn.execute(
        "INSERT INTO collections(name, access, description, created_at) VALUES (?, ?, ?, ?) "
        "ON CONFLICT(name) DO NOTHING",
        (name, access, description, _now()),
    )
    conn.commit()


def collection_access(conn: sqlite3.Connection) -> dict[str, str]:
    """collection -> 'allowlist' | 'admin' | 'groups'. Unknown collections are treated as
    allowlist, matching ensure_collection's default, so a missing row can never hide data by
    accident; marking a collection admin/groups is what narrows."""
    return {str(r["name"]): str(r["access"]) for r in conn.execute("SELECT name, access FROM collections")}


def collection_categories(conn: sqlite3.Connection) -> dict[str, list[str]]:
    """collection -> categories allowed to query it. Only meaningful for access='groups'."""
    out: dict[str, list[str]] = {}
    for row in conn.execute("SELECT collection, category FROM collection_groups ORDER BY category"):
        out.setdefault(str(row["collection"]), []).append(str(row["category"]))
    return out


def validate_collection_access(access: str, categories: Iterable[str] | None = None) -> list[str]:
    """Check one 可见性/类别 pair without writing anything; returns the cleaned category list.

    ``update_collection`` writes the description (and a rename) before it reaches 可见性, so the pair
    has to be rejected before the first write: a save that ends in 400 used to leave the description
    changed while telling the page 「失败」 — half the form applied and the 类别-required rule hidden
    behind an unrelated-looking success/failure pair. An empty ``access`` means "don't touch".
    """
    if access and access not in VALID_ACCESS:
        raise ValueError(f"access must be one of {VALID_ACCESS}, got {access!r}")
    cats = [str(c).strip() for c in (categories or []) if str(c).strip()]
    if access == ACCESS_GROUPS and not cats:
        raise ValueError("access='groups' 需要至少一个类别，例如 经典原著")
    return cats


def set_collection_access(conn: sqlite3.Connection, name: str, access: str,
                          categories: Iterable[str] | None = None) -> bool:
    """Set one collection's access level, replacing its category list. ``access='groups'`` requires
    at least one category: an empty list would be indistinguishable from 'admin' while looking
    like a working group rule, and the caller means one or the other.

    Waits out a transient lock like ``write_locked`` does. The panel's 可见性/类别 save goes through
    here while ingest and embed jobs hold the write lock in batches, and the bare ``with conn:``
    below used to give up after the connection timeout (30 s) where every neighbouring writer waits
    ``LOCK_WAIT_SECONDS``: the click surfaced as a 500 and the collection silently kept its old
    access, so 集合加到群里 looked like it worked and did nothing."""
    if access not in VALID_ACCESS:
        raise ValueError(f"access must be one of {VALID_ACCESS}, got {access!r}")
    cats = validate_collection_access(access, categories)

    def action() -> None:
        ensure_collection(conn, name)
        with conn:
            conn.execute("UPDATE collections SET access = ? WHERE name = ?", (access, name))
            conn.execute("DELETE FROM collection_groups WHERE collection = ?", (name,))
            if access == ACCESS_GROUPS:
                conn.executemany(
                    "INSERT OR IGNORE INTO collection_groups(collection, category) VALUES (?, ?)",
                    [(name, c) for c in cats],
                )

    _retry_locked(action)
    return True


def collection_descriptions(conn: sqlite3.Connection) -> dict[str, str]:
    """collection -> 一句说明；空说明不进字典（调用方按命中/清点结果就近注入）。"""
    rows = conn.execute(
        "SELECT name, description FROM collections WHERE description <> ''").fetchall()
    return {str(row["name"]): str(row["description"]) for row in rows}


def collection_policies(conn: sqlite3.Connection) -> dict[str, str]:
    """collection -> 引用规则。缺行的集合当 none：一条没有规则的集合就是「随便用」，与
    ``collection_access`` 缺行当 allowlist 同一个取法（默认不额外限制，限制要显式写下来）。"""
    return {str(r["name"]): str(r["cite_policy"] or CITE_NONE)
            for r in conn.execute("SELECT name, cite_policy FROM collections")}


def write_locked(conn: sqlite3.Connection, sql: str, args: tuple = ()) -> None:
    """Run one write, waiting out a transient lock (see ``_retry_locked``).

    The panel's buttons (rename, set language, set collection, set 引用规则) are clicked while
    ingest and embed jobs are running, and those jobs hold the write lock in batches: the
    connection's own timeout is not always enough, so the click used to surface as a 500 while
    nothing had been written. Waiting is the right answer — the lock is a queue, not a failure.
    """
    def action() -> None:
        with conn:
            conn.execute(sql, args)

    _retry_locked(action)


def set_collection_policy(conn: sqlite3.Connection, name: str, value: str) -> bool:
    """给集合设引用规则。取值必须在 VALID_CITE_POLICIES 里：写错一个值就等于悄悄取消了限制，
    而取消限制应该是显式选择 ``none``，不是拼错。"""
    policy = str(value or "").strip().lower()
    if policy not in VALID_CITE_POLICIES:
        raise ValueError(f"cite_policy must be one of {VALID_CITE_POLICIES}, got {value!r}")
    ensure_collection(conn, name)
    write_locked(conn, "UPDATE collections SET cite_policy = ? WHERE name = ?", (policy, name))
    return True


def list_collections(conn: sqlite3.Connection) -> list[dict]:
    rows = conn.execute(
        """
        SELECT c.name AS name, c.access AS access, c.description AS description,
               c.cite_policy AS cite_policy,
               COUNT(d.id) AS docs,
               COALESCE(SUM(d.chars), 0) AS chars
        FROM collections c LEFT JOIN docs d ON d.collection = c.name
        GROUP BY c.name ORDER BY docs DESC, c.name
        """
    ).fetchall()
    return [dict(r) for r in rows]


def collections_visible_to(conn: sqlite3.Connection, *, admin: bool,
                           categories: Iterable[str] = (),
                           private_allowlist: bool = False) -> list[str]:
    """Names a query may search. Fail-closed: unknown collections are allowlist, so this
    only *narrows* for non-admins when a collection was explicitly marked admin-only or groups.

    ``categories`` are the caller's own categories (a QQ group is looked up in the platform
    config); an unlisted caller passes none and therefore sees only allowlist collections.

    ``private_allowlist`` marks a caller the operator admitted to the bot's private chat by name
    (see ``plugins/kb``: the DM allowlist). ``groups`` scoping separates *rooms* — it was put on a
    collection because of where its material is discussed, not because of who may read it — and a
    private chat is not one of those rooms, so such a caller gets the group-scoped books too. It
    never gets an ``admin`` collection: the chat notes stay operator-only, which is the whole point
    of that level (and is what "书库除聊天记录以外的书" asks for)."""
    wanted = {str(c).strip().lower() for c in categories if str(c).strip()}
    grouped = collection_categories(conn)
    allowed = []
    known = {str(r["name"]) for r in conn.execute("SELECT name FROM collections")}
    for name, access in collection_access(conn).items():
        if admin or access == ACCESS_ALLOWLIST:
            allowed.append(name)
        elif access == ACCESS_GROUPS and (private_allowlist
                                          or wanted & {c.lower() for c in grouped.get(name, [])}):
            allowed.append(name)
    # chunks can exist for a collection row that was never created (imported db) — be explicit
    for row in conn.execute("SELECT DISTINCT collection FROM chunks"):
        name = str(row["collection"])
        if name not in known and (admin or True):
            allowed.append(name)
    return sorted(set(allowed))


# -------------------------------------------------------------------------- docs


def find_doc_by_hash(conn: sqlite3.Connection, collection: str, sha256: str) -> sqlite3.Row | None:
    return conn.execute(
        "SELECT * FROM docs WHERE collection = ? AND sha256 = ?", (collection, sha256)
    ).fetchone()


# Same book, different file: the exact-hash lookup above only catches a byte-identical resend, so
# a rescan or a different format lands beside the copy already in the library. The body
# fingerprint (``fingerprint.py``, 64-bit SimHash) answers "is this the same *text*" instead.
#
# The thresholds come from measuring the live library (2026-10-11, scratch\fp-probe3/4):
# a Chinese book against an unrelated one sits 17-35 bits apart, while the same book with 10%
# of its lines dropped and 2% of its characters corrupted sits 4, and with a fake 2000-line
# table of contents bolted on, 6. So <=8 means "this is the same book", <=15 means "show it to
# the operator and ask".
#
# The gate that matters: a document whose text repeats itself is fingerprintable but not
# *comparable* — the German dictionaries in the live library (#6 哲学历史辞典, #7 康德哲学辞典)
# extract to space-less strings with a per-page copyright line repeated tens of thousands of
# times; their whole bodies hold ~600 distinct bigrams (a Chinese book holds 18k+), so two
# different dictionaries sit 5-6 bits apart, inside the same band as a noisy copy of one book.
# ``fingerprint.usable`` refuses those, and the count below is what the probes showed separates
# the two populations (600 vs 18k) with room on both sides.
# The decision is the MinHash sketch's Jaccard (``fingerprint.sketch_of``), not the simhash:
# measured on the live library (scratch/fp-probe10.out.txt), a copy of one book that lost 10% of
# its lines and gained 2% typos scores 0.667-0.868, while the two most similar *different*
# books in the library (#850 斯大林全集 vs #851 马克思恩格斯全集, both Chinese Marxist-Leninist
# compilations full of shared boilerplate) reach 0.288. The old 64-bit SimHash + hamming bands
# could not separate those populations at all (same book 10-26 bits, different books from 9), so
# they survive only as a fallback for records written by v4, which carry no sketch.
DUP_JACCARD = 0.55
MAYBE_JACCARD = 0.35
DUP_MAX_DISTANCE = 8          # legacy: v4 records only
MAYBE_MAX_DISTANCE = 15       # legacy: v4 records only
# Kept equal to ``fingerprint.MIN_DISTINCT_SHINGLES`` on purpose (a test asserts the two match);
# duplicated as a literal so this module stays importable without the rest of the package.
MIN_DISTINCT_SHINGLES = 3000


def set_doc_fp(conn: sqlite3.Connection, doc_id: int, fp: dict) -> None:
    """Merge a fingerprint into ``docs.meta``; other meta keys are left alone."""
    row = conn.execute("SELECT meta FROM docs WHERE id = ?", (doc_id,)).fetchone()
    if row is None:
        return
    try:
        meta = json.loads(row["meta"] or "{}")
    except (ValueError, TypeError):
        meta = {}
    if not isinstance(meta, dict):
        meta = {}
    meta["fp"] = dict(fp or {})
    with conn:
        conn.execute("UPDATE docs SET meta = ? WHERE id = ?",
                     (json.dumps(meta, ensure_ascii=False), int(doc_id)))


def find_similar_docs(conn: sqlite3.Connection, *, simhash: int = 0, sketch: list[int] | None = None,
                      exclude_sha: str = "", collections: Iterable[str] | None = None,
                      max_jaccard: float = MAYBE_JACCARD, max_distance: int = MAYBE_MAX_DISTANCE,
                      limit: int = 5) -> list[dict]:
    """Documents whose body is close enough to this one, closest first.

    Two signals, picked per stored record: a sketch is compared by Jaccard (the real decision),
    a v4 record without one falls back to the simhash hamming distance. Uncomparable
    fingerprints (too repetitive or too short, see ``MIN_DISTINCT_SHINGLES``) are skipped rather
    than guessed at, and so is ``exclude_sha`` — a re-ingest of a file already in the library
    must not report itself as its own duplicate.

    Each hit carries ``jaccard`` (``None`` for a legacy record), ``distance`` (``None`` when the
    sketch was used) and ``similarity`` — the number to show: Jaccard when there is a sketch,
    ``1 - d/64`` otherwise.
    """
    from . import fingerprint            # local: store is also imported by tools that never dedup

    sql = "SELECT id, collection, title, source, sha256, chars, pages, meta FROM docs"
    args: list = []
    if collections is not None:
        names = [str(name) for name in collections]
        if not names:
            return []
        sql += " WHERE collection IN (%s)" % ",".join("?" * len(names))
        args += names
    hits: list[dict] = []
    for row in conn.execute(sql, args):
        if exclude_sha and str(row["sha256"] or "") == exclude_sha:
            continue
        stored = fingerprint.info(row["meta"])
        if not stored:
            continue
        if int(stored.get("sh") or 0) < MIN_DISTINCT_SHINGLES:
            continue
        other_sketch = fingerprint.parse_sketch(row["meta"])
        score: float | None = None
        distance: int | None = None
        jaccard: float | None = None
        if sketch and other_sketch and len(other_sketch) >= fingerprint.MIN_SKETCH:
            jaccard = fingerprint.jaccard(sketch, other_sketch)
            if jaccard < max_jaccard:
                continue
            score = jaccard
        else:
            other = fingerprint.parse(row["meta"])
            if other is None or not simhash:
                continue
            distance = fingerprint.hamming(other, simhash)
            if distance > max_distance:
                continue
            score = fingerprint.similarity(other, simhash)
        hits.append({"id": int(row["id"]), "collection": str(row["collection"]),
                     "title": str(row["title"]), "source": str(row["source"] or ""),
                     "sha256": str(row["sha256"] or ""), "chars": int(row["chars"] or 0),
                     "pages": int(row["pages"] or 0), "distance": distance, "jaccard": jaccard,
                     "similarity": float(score)})
    hits.sort(key=lambda hit: (-hit["similarity"], -hit["chars"]))
    return hits[:limit] if limit and limit > 0 else hits


def find_doc_by_fp(conn: sqlite3.Connection, *, simhash: int = 0, sketch: list[int] | None = None,
                   exclude_sha: str = "", collections: Iterable[str] | None = None) -> dict | None:
    """The closest document if it is close enough to call a duplicate, else ``None``."""
    hits = find_similar_docs(conn, simhash=simhash, sketch=sketch, exclude_sha=exclude_sha,
                             collections=collections, max_jaccard=DUP_JACCARD,
                             max_distance=DUP_MAX_DISTANCE, limit=1)
    return hits[0] if hits else None


def insert_doc(conn: sqlite3.Connection, *, collection: str, title: str, source: str,
               source_type: str, sha256: str, bytes_: int, pages: int, chars: int,
               meta: dict | None = None) -> int:
    now = _now()
    conn.execute(
        """
        INSERT INTO docs(collection, title, source, source_type, sha256, bytes, pages, chars,
                         meta, added_at, updated_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(collection, sha256) DO UPDATE SET
            title = excluded.title, source = excluded.source, pages = excluded.pages,
            chars = excluded.chars, meta = excluded.meta, updated_at = excluded.updated_at
        """,
        (collection, title, source, source_type, sha256, int(bytes_), int(pages), int(chars),
         json.dumps(meta or {}, ensure_ascii=False), now, now),
    )
    # 不读 lastrowid：走 ``DO UPDATE`` 那条路时它拿到的仍是那条**没插进去**的 id（实测：库里只有
    # id 1，第二次 upsert 返回 2）——外键会先拦住，否则就会把新块写到别人的文档下。重嵌入一个
    # 已有文档（有块还没嵌入，或 ``--force``）正好走这条路。
    row = find_doc_by_hash(conn, collection, sha256)
    conn.commit()
    return int(row["id"]) if row else 0


def replace_chunks(conn: sqlite3.Connection, doc_id: int, collection: str, chunks: Sequence[Chunk]) -> int:
    """All chunks of a document are replaced atomically: a re-ingest must not leave a mix
    of two chunkings, which would double every hit in a search."""
    now = _now()
    rows = [(doc_id, collection, c.ordinal, c.page, c.label, c.text, len(c.text), now)
            for c in chunks]

    def replace() -> None:
        # The delete and the insert share one transaction: a re-ingest must never leave a
        # mix of two chunkings in the table for a moment.
        with conn:
            # Vectors are keyed by chunk id and live in slabs, ``ON DELETE CASCADE`` does not
            # reach them. Drop them before the chunk rows disappear: collection ownership is
            # read from those rows. Leaving them behind fills the dense candidate pool with
            # ids that no longer exist and buries the real hits.
            stale = [int(r["id"]) for r in conn.execute(
                "SELECT id FROM chunks WHERE doc_id = ?", (doc_id,)).fetchall()]
            remove_vectors(conn, stale)
            conn.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))
            conn.executemany(
                "INSERT INTO chunks(doc_id, collection, ordinal, page, label, text, chars, embedded,"
                " created_at) VALUES (?, ?, ?, ?, ?, ?, ?, 0, ?)", rows)
            bump_delete_counter(conn, [collection])

    _retry_locked(replace)
    return len(chunks)


def doc_row(conn: sqlite3.Connection, doc_id: int) -> sqlite3.Row | None:
    return conn.execute("SELECT * FROM docs WHERE id = ?", (doc_id,)).fetchone()


def delete_doc(conn: sqlite3.Connection, doc_id: int) -> str:
    row = doc_row(conn, doc_id)
    if row is None:
        return ""
    ids = [int(r["id"]) for r in conn.execute(
        "SELECT id FROM chunks WHERE doc_id = ?", (doc_id,)).fetchall()]
    with conn:
        # Vectors first: their collection comes from the chunk rows, which the cascade is about
        # to delete. One transaction, so a crash cannot leave a chunk without its vector.
        remove_vectors(conn, ids)
        conn.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))
        conn.execute("DELETE FROM docs WHERE id = ?", (doc_id,))
        bump_delete_counter(conn, [str(row["collection"])])
    return str(row["title"])


def list_docs(conn: sqlite3.Connection, *, collections: Iterable[str] | None = None,
              limit: int = 200) -> list[dict]:
    sql = ("SELECT d.*, (SELECT COUNT(*) FROM chunks c WHERE c.doc_id = d.id) AS chunks, "
           "(SELECT COUNT(*) FROM chunks c WHERE c.doc_id = d.id AND c.embedded = 0) AS pending "
           "FROM docs d")
    args: list = []
    if collections is not None:
        names = list(collections)
        if not names:
            return []
        sql += " WHERE d.collection IN (%s)" % ",".join("?" * len(names))
        args += names
    sql += " ORDER BY d.added_at DESC, d.id DESC"
    if int(limit) > 0:          # limit <= 0 means "everything" (a 0-row LIMIT would silently
        sql += " LIMIT ?"       # look like an empty library — that bug cost a re-ingest once)
        args.append(int(limit))
    return [dict(r) for r in conn.execute(sql, args)]


# ------------------------------------------------------------------ moving files


def copy_collection(src: sqlite3.Connection, dst: sqlite3.Connection, collection: str, *,
                    rename: str = "", force: bool = False, batch: int = 200,
                    progress: Callable[[str], None] | None = None) -> dict:
    """Copy one collection's documents and chunks into another store, vectors included.

    This is the way out of "one library for everything": splitting a group's material into its
    own file must not cost a re-embed, because embedding is the expensive half (measured on this
    machine: 1.9 chunks/s, so today's 216k-chunk library is ~31 hours of Ollama time per copy).
    Chunks carry their ``vec`` blob across, so the target answers dense queries immediately.

    ``rename`` files the documents under a different collection name in the target. Documents
    already there (same collection + sha256) are skipped unless ``force``, which replaces them:
    exporting twice must not double every hit. Returns counts for the caller to report.
    """
    target = str(rename or collection)
    out = {"collection": target, "docs": 0, "chunks": 0, "skipped": 0, "vec_bytes": 0}
    docs = src.execute(
        "SELECT id, title, source, source_type, sha256, bytes, pages, chars, meta, added_at,"
        " updated_at FROM docs WHERE collection = ? ORDER BY id", (collection,)).fetchall()
    for doc in docs:
        sha = str(doc["sha256"] or "")
        existing = find_doc_by_hash(dst, target, sha) if sha else None
        if existing is not None:
            if not force:
                out["skipped"] += 1
                continue
            delete_doc(dst, int(existing["id"]))
        # One transaction per document: 书籍 holds single books of ~90MB, and a transaction that
        # big would sit in the WAL for the whole copy.
        with dst:
            cur = dst.execute(
                "INSERT INTO docs(collection, title, source, source_type, sha256, bytes, pages,"
                " chars, meta, added_at, updated_at) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (target, doc["title"], doc["source"], doc["source_type"], sha, doc["bytes"],
                 doc["pages"], doc["chars"], doc["meta"], doc["added_at"], doc["updated_at"]))
            doc_id = int(cur.lastrowid or 0)
            rows = src.execute(
                "SELECT ordinal, page, label, text, chars, embedded, created_at FROM chunks"
                " WHERE doc_id = ? ORDER BY ordinal", (doc["id"],))
            # Source vectors, keyed by ordinal: the target assigns its own chunk ids, and ordinal
            # is the position inside the document — the only thing the two sides share.
            source = src.execute(
                "SELECT id, ordinal FROM chunks WHERE doc_id = ?", (doc["id"],)).fetchall()
            blobs = dict(vector_pairs(src, [int(r["id"]) for r in source]))
            by_ordinal = {int(r["ordinal"]): blobs[int(r["id"])]
                          for r in source if int(r["id"]) in blobs}
            while True:                     # streamed: the whole library never fits in a list
                part = rows.fetchmany(max(1, int(batch)))
                if not part:
                    break
                before = dst.execute("SELECT COALESCE(MAX(id), 0) AS mx FROM chunks").fetchone()[0]
                dst.executemany(
                    "INSERT INTO chunks(doc_id, collection, ordinal, page, label, text, chars,"
                    " embedded, created_at) VALUES (?,?,?,?,?,?,?,?,?)",
                    [(doc_id, target, c["ordinal"], c["page"], c["label"], c["text"], c["chars"],
                      c["embedded"], c["created_at"]) for c in part])
                placed = {int(r["ordinal"]): int(r["id"]) for r in dst.execute(
                    "SELECT id, ordinal FROM chunks WHERE doc_id = ? AND id > ?",
                    (doc_id, before))}
                todo = [(placed[int(c["ordinal"])], by_ordinal[int(c["ordinal"])])
                        for c in part if int(c["ordinal"]) in by_ordinal
                        and int(c["ordinal"]) in placed]
                if todo:
                    store_vectors(dst, todo)
                out["chunks"] += len(part)
                out["vec_bytes"] += sum(len(blob) for _cid, blob in todo)
        out["docs"] += 1
        if progress:
            progress(f"{doc['title']}：{out['chunks']} 块")
    return out


# ------------------------------------------------------------------------ chunks


def pending_chunks(conn: sqlite3.Connection, *, collections: Iterable[str] | None = None,
                   limit: int = 512) -> list[sqlite3.Row]:
    sql = "SELECT id, text FROM chunks WHERE embedded = 0"
    args: list = []
    if collections is not None:
        names = list(collections)
        if not names:
            return []
        sql += " AND collection IN (%s)" % ",".join("?" * len(names))
        args += names
    sql += " ORDER BY id LIMIT ?"
    args.append(int(limit))
    return conn.execute(sql, args).fetchall()


def store_vectors(conn: sqlite3.Connection, pairs: Sequence[tuple[int, bytes]]) -> int:
    """Write float32 vectors and flip each chunk's ``embedded`` flag. Both statements share one
    transaction: a crash between them leaves a vector whose flag is unset (harmless — the row
    gets re-embedded and overwritten), whereas the reverse order would mark chunks embedded
    with nothing to retrieve.

    The rewritten slabs lose their float16 copies (``_pack`` deletes them by slab id), so a
    re-embedded chunk is never answered from its old half-width vector: queries fall back to
    float32 until ``kb.py quantize`` runs again.
    """
    if not pairs:
        return 0
    by_id = {int(cid): bytes(blob) for cid, blob in pairs if blob}
    if not by_id:
        return 0
    widths = {len(blob) for blob in by_id.values()}
    if len(widths) != 1:
        # Mixed widths in one table would make every later read slice the wrong vectors out of a
        # slab. Better to fail here, where the caller is still in the traceback.
        raise ValueError(f"同一批向量的字节数不一致：{sorted(widths)}")
    row_bytes = widths.pop()

    def action() -> None:
        with conn:
            _pack(conn, by_id, row_bytes)
            conn.executemany("UPDATE chunks SET embedded = 1 WHERE id = ?",
                             [(cid,) for cid in by_id])

    _retry_locked(action)
    return len(by_id)


def _slab_capacity(row_bytes: int) -> int:
    """一个 slab 装多少条向量。按字节定容量，所以换模型（不同维度）不用改代码。"""
    return max(1, int(SLAB_BYTES) // max(int(row_bytes), 1))


def _slabs_needed(count: int, capacity: int) -> int:
    return (count + capacity - 1) // capacity


def _pack(conn: sqlite3.Connection, changes: dict[int, bytes | None], row_bytes: int) -> None:
    """把 ``{chunk_id: 向量}``（值为 None 表示删掉这条）落进 slab。

    做法是“重写窗口”：把与变更 id 重叠的 slab（必要时再加紧跟其后的一两块）读出来，接上变更、
    按 id 排序，再写成满块加一个不满的尾块。窗口大小与变更条数成正比，所以追加一条笔记只重写
    一块 slab（256 KB），不是重写整个集合；但变更分散在全区时，窗口就是全区——正确优先。

    被重写的 slab 行会被删掉重建，它的 fp16 副本跟着一起没（外键 cascade），新行 ``fp16_done``
    默认 0：重嵌入过的块绝不会拿旧的一半宽度向量回答检索。
    """
    if not changes:
        return
    ids = sorted(changes)
    by_collection = _collections_of(conn, ids)
    capacity = _slab_capacity(row_bytes)
    for collection, group in by_collection.items():
        meta = conn.execute(
            "SELECT slab_id, first_id, last_id, n FROM vec_slabs WHERE collection = ?"
            " ORDER BY first_id", (collection,)).fetchall()
        lo, hi = min(group), max(group)
        window = [row for row in meta if row["last_id"] >= lo and row["first_id"] <= hi]
        # Reassembling the ids that live in the window leaves no room for the new ones when the
        # window was full, so following slabs are pulled in until the count fits.
        following = [row for row in meta if row["first_id"] > hi]
        merged = _slab_contents(conn, window, row_bytes) if window else {}
        merged.update({cid: changes[cid] for cid in group if changes[cid] is not None})
        for cid in group:
            if changes[cid] is None:
                merged.pop(cid, None)
        needed = max(1, _slabs_needed(len(merged), capacity))
        while len(window) < needed and following:
            window.append(following.pop(0))
            merged.update(_slab_contents(conn, [window[-1]], row_bytes))
            needed = max(1, _slabs_needed(len(merged), capacity))
        if window:
            marks = ",".join("?" * len(window))
            conn.execute(f"DELETE FROM vec_slabs WHERE slab_id IN ({marks})",
                         [int(row["slab_id"]) for row in window])
        _write_slabs(conn, collection, merged, capacity, row_bytes)


def _write_slabs(conn: sqlite3.Connection, collection: str, merged: dict[int, bytes],
                 capacity: int, row_bytes: int) -> None:
    ordered = sorted(merged)
    for start in range(0, len(ordered), capacity):
        part = ordered[start:start + capacity]
        blob = b"".join(merged[cid] for cid in part)
        conn.execute(
            "INSERT INTO vec_slabs(collection, first_id, last_id, n, row_bytes, ids, vec)"
            " VALUES (?,?,?,?,?,?,?)",
            (collection, part[0], part[-1], len(part), row_bytes,
             b"".join(int(cid).to_bytes(4, "little") for cid in part), blob))


def _slab_contents(conn: sqlite3.Connection, slabs: Sequence[sqlite3.Row],
                   row_bytes: int) -> dict[int, bytes]:
    """把若干 slab（只用 ``slab_id``）拆回 ``{chunk_id: 向量}``。"""
    out: dict[int, bytes] = {}
    keys = [int(row["slab_id"]) for row in slabs]
    for start in range(0, len(keys), 400):
        part = keys[start:start + 400]
        marks = ",".join("?" * len(part))
        for row in conn.execute(
                f"SELECT row_bytes, ids, vec FROM vec_slabs WHERE slab_id IN ({marks})", part):
            ids = slab_ids(row["ids"])
            blob = row["vec"] or b""
            width = int(row["row_bytes"] or row_bytes)
            for position, cid in enumerate(ids):
                out[int(cid)] = bytes(blob[position * width:(position + 1) * width])
    return out


def slab_ids(blob) -> list[int]:
    """The chunk ids packed in one slab's ``ids`` blob, ascending."""
    raw = bytes(blob)
    return [int.from_bytes(raw[i:i + 4], "little") for i in range(0, len(raw), 4)]


def _collections_of(conn: sqlite3.Connection, ids: Sequence[int]) -> dict[str, list[int]]:
    """哪些集合拥有这些块。分块查询，避开 SQLite 的参数上限。"""
    out: dict[str, list[int]] = {}
    ids = [int(cid) for cid in ids]
    for start in range(0, len(ids), 400):
        part = ids[start:start + 400]
        marks = ",".join("?" * len(part))
        for row in conn.execute(
                f"SELECT id, collection FROM chunks WHERE id IN ({marks})", part):
            out.setdefault(str(row["collection"]), []).append(int(row["id"]))
    return out


def remove_vectors(conn: sqlite3.Connection, chunk_ids: Sequence[int]) -> int:
    """从 slab 中移除这些块（删文档时调用）。必须在 ``chunks`` 行消失之前调，因为集合归属是
    从 ``chunks`` 读的。副本不用单独删：重写 slab 行时外键会带走它。"""
    ids = [int(cid) for cid in chunk_ids]
    if not ids:
        return 0
    row_bytes = _slab_row_bytes(conn)
    if row_bytes > 0:
        _pack(conn, {cid: None for cid in ids}, row_bytes)
    return len(ids)


def _slab_row_bytes(conn: sqlite3.Connection) -> int:
    """一条向量多少字节（看现成的一行就知道），空表返回 0。"""
    row = conn.execute("SELECT row_bytes FROM vec_slabs WHERE n > 0 LIMIT 1").fetchone()
    return int(row[0]) if row else 0


def _retry_locked(action) -> None:
    """Run a write, waiting out a transient "database is locked".

    Two ingest jobs can run at once (a chat upload while a long backfill is going), and
    ``timeout=30`` on the connection is not always enough to win the write lock. Raising
    here used to abort the whole job: an embed run that had already spent an hour on a
    mostly-CPU model died having written all but one batch, which then had to be restarted
    by hand. Waiting is the correct response to a lock — the resource is not gone, it is queued.
    """
    deadline = time.monotonic() + LOCK_WAIT_SECONDS
    delay = 0.5
    while True:
        try:
            action()
            return
        except sqlite3.OperationalError as exc:
            if "locked" not in str(exc).lower() and "busy" not in str(exc).lower():
                raise
            if time.monotonic() >= deadline:
                raise
            time.sleep(delay)
            delay = min(delay * 2, 5.0)


def reset_vectors(conn: sqlite3.Connection, *, collections: Iterable[str] | None = None) -> int:
    """Drop every vector (used when the embedding model or dimension changes). Both widths go:
    the float16 copy describes the same embedding model, so it is as stale as the float32 one, and
    leaving it would let a half-reset collection pass the "fp16 is complete" check."""
    where, args = "", []
    if collections is not None:
        names = list(collections)
        if not names:
            return 0
        where = " WHERE collection IN (%s)" % ",".join("?" * len(names))
        args = names
    with conn:
        cur = conn.execute(f"UPDATE chunks SET embedded = 0{where}", args)
        conn.execute(f"DELETE FROM vec_slabs{where}", args)
        # Wholesale rewrite: the ids that come back are the same ones with different numbers
        # inside, which no row count can reveal. Named collections only; the all-collections
        # form is a model change, where every collection is rewritten anyway (and the caller
        # clears the cache).
        if collections is not None:
            bump_vector_generation(conn, collections)
    return cur.rowcount


def scan_ids(conn: sqlite3.Connection, collections: Iterable[str], dim: int,
             doc_scopes: dict[str, str] | None = None, *, precision: str = "fp32",
             after_id: int = 0) -> list[int]:
    """Every chunk id in scope, ascending, at the precision that would actually be used. Read from
    the slabs' id blobs — a few hundred KB instead of the vectors themselves — which is what makes
    it cheap enough to run on every query. That query is what proves a cached matrix is still a
    prefix of the current one, and only then may it be appended to instead of rebuilt."""
    names = list(collections)
    if not names:
        return []
    used = resolve_precision(conn, names, precision, doc_scopes=doc_scopes, after_id=after_id)
    marks = ",".join("?" * len(names))
    # 故意不写 ORDER BY first_id：排出 slab 顺序要把每行（含 244 KB 的向量）塞进临时 b-tree 再
    # 取回，实测 881 MB 从 1.0 s 变成 6.2 s。id 顺序由下面这次排序保证。
    rows = conn.execute(
        f"SELECT ids FROM vec_slabs WHERE collection IN ({marks}) AND last_id >= ?",
        [*names, int(after_id)]).fetchall()
    ids: list[int] = []
    for row in rows:
        ids.extend(slab_ids(row["ids"]))
    if after_id:
        ids = sorted(cid for cid in ids if cid > int(after_id))
    allowed = _doc_scope_ids(conn, names, doc_scopes, after_id)
    if allowed is not None:
        ids = [cid for cid in ids if cid in allowed]
    if len(ids) > 1 and any(ids[i] > ids[i + 1] for i in range(len(ids) - 1)):
        ids.sort()
    return ids


def _doc_scope_ids(conn: sqlite3.Connection, collections: Sequence[str],
                   doc_scopes: dict[str, str] | None, after_id: int) -> set[int] | None:
    """Id set a ``doc_scopes`` restriction allows, or None when there is no restriction (the common
    case, where no extra query runs at all)."""
    if not doc_scopes:
        return None
    extra, extra_args = doc_scope_sql("c", doc_scopes)
    marks = ",".join("?" * len(collections))
    rows = conn.execute(
        f"SELECT c.id AS id FROM chunks c WHERE c.collection IN ({marks}){extra} AND c.id > ?",
        [*collections, *extra_args, int(after_id)]).fetchall()
    return {int(row["id"]) for row in rows}


def resolve_precision(conn: sqlite3.Connection, collections: Sequence[str], precision: str,
                      doc_scopes: dict[str, str] | None = None, after_id: int = 0) -> str:
    """The width actually used: fp16 only when no slab in scope is waiting for its copy. A
    half-quantized library falls back to float32 rather than answering from a mixture, and the
    fallback shows up in the result notes instead of silently shrinking the recall.

    The check reads only ``fp16_done`` through a partial index on the pending rows, so it costs
    one index probe per collection rather than a look at the vectors.
    """
    if str(precision) != "fp16":
        return "fp32"
    marks = ",".join("?" * len(collections))
    pending = conn.execute(
        f"SELECT 1 FROM vec_slabs WHERE collection IN ({marks}) AND last_id >= ?"
        " AND fp16_done = 0 LIMIT 1", [*collections, int(after_id)]).fetchone()
    return "fp32" if pending else "fp16"


def vector_pairs(conn: sqlite3.Connection, chunk_ids: Sequence[int], *,
                 precision: str = "fp32") -> list[tuple[int, bytes]]:
    """Per-chunk blobs for these ids, in the order asked for. Reads whole slabs and slices into
    them: used by export, by the migration tool to verify, and by anything that needs a handful
    of vectors rather than one scan. At fp16 the vector bytes come from the twin table, at half
    the slab's ``row_bytes``."""
    wanted = [int(cid) for cid in chunk_ids]
    if not wanted:
        return []
    half = str(precision) == "fp16"
    sql = ("SELECT s.row_bytes / 2 AS row_bytes, s.ids, t.vec AS vec FROM vec_slabs s"
           " JOIN vec16_slabs t ON t.slab_id = s.slab_id") if half else \
          "SELECT s.row_bytes AS row_bytes, s.ids, s.vec AS vec FROM vec_slabs s"
    found: dict[int, bytes] = {}
    keys = set(wanted)
    rows = conn.execute(
        sql + " WHERE s.last_id >= ? AND s.first_id <= ?",
        (min(wanted), max(wanted))).fetchall()
    for row in rows:
        width = int(row["row_bytes"] or 0)
        if width <= 0:
            continue
        blob = bytes(row["vec"])
        for position, cid in enumerate(slab_ids(row["ids"])):
            if cid in keys:
                found[int(cid)] = blob[position * width:(position + 1) * width]
    return [(cid, found[cid]) for cid in wanted if cid in found]


def chunk_ids(conn: sqlite3.Connection, collections: Iterable[str], dim: int,
              doc_scopes: dict[str, str] | None = None, *, precision: str = "fp32",
              after_id: int = 0) -> list[int]:
    """Ids of exactly the rows ``vectors_for`` returns at that precision."""
    return scan_ids(conn, collections, dim, doc_scopes, precision=precision, after_id=after_id)




def doc_scope_sql(alias: str = "c", scopes: dict[str, str] | None = None) -> tuple[str, list]:
    """SQL condition (leading AND) + args limiting rows of ``alias`` to documents whose ``source``
    equals the required value, for the named collections. Collections absent from ``scopes`` are
    unrestricted; a collection present in it keeps only its own documents. Comparison is
    case-insensitive so a stored openid that was never normalised still matches."""
    if not scopes:
        return "", []
    parts: list[str] = []
    args: list = []
    for name, source in scopes.items():
        parts.append(
            f"({alias}.collection <> ? OR EXISTS (SELECT 1 FROM docs d WHERE d.id = {alias}.doc_id"
            f" AND lower(d.source) = ?))"
        )
        args += [str(name), str(source).strip().lower()]
    return " AND " + " AND ".join(parts), args


def vectors_for(conn: sqlite3.Connection, collections: Iterable[str], dim: int,
                doc_scopes: dict[str, str] | None = None, *, precision: str = "fp32",
                after_id: int = 0) -> tuple[list[int], "object", str]:
    """(ids, matrix, precision actually used) for one in-memory scan.

    The second element is a numpy array, not bytes: it used to be turned into bytes here and
    turned back into an array by the caller, which copied the whole matrix twice (measured 201 ms
    and a second 924 MB allocation at 225k chunks). Assembly needs numpy (a 900 MB buffer cannot
    be built by concatenating 225k Python slices in reasonable time), so it is imported here
    rather than at module level: storing and reading vectors is still plain bytes, and the
    storage layer keeps working without numpy installed.

    ``precision='fp16'`` is honoured only when every slab in scope has a float16 twin; a
    half-quantized library falls back to float32 for the whole scope rather than mixing 2- and
    4-byte rows in one matrix, and the fallback is visible in the result notes.

    ``after_id`` returns only the tail, which is how the retrieval cache appends rows to an
    existing matrix instead of rebuilding it after every new chat note."""
    import numpy as np

    names = list(collections)
    if not names:
        return [], np.empty((0, int(dim)), dtype="<f4"), "fp32"
    used = resolve_precision(conn, names, precision, doc_scopes=doc_scopes, after_id=after_id)
    ids = scan_ids(conn, names, dim, doc_scopes, precision=used, after_id=after_id)
    dtype = np.dtype("<f2" if used == "fp16" else "<f4")
    if not ids:
        return [], np.empty((0, int(dim)), dtype=dtype), used
    marks = ",".join("?" * len(names))
    # At fp16 the vector bytes come from the twin table; the ids and the slab layout always come
    # from the float32 row, which is the only table that decides what is in a slab.
    if used == "fp16":
        select = ("SELECT s.row_bytes / 2 AS row_bytes, s.ids AS ids, t.vec AS vec"
                  " FROM vec_slabs s JOIN vec16_slabs t ON t.slab_id = s.slab_id")
    else:
        select = "SELECT s.row_bytes AS row_bytes, s.ids AS ids, s.vec AS vec FROM vec_slabs s"
    matrix = np.empty((len(ids), int(dim)), dtype=dtype)
    filled = np.zeros(len(ids), dtype=bool)
    id_array = np.asarray(ids, dtype=np.int64)
    # 一行一行取、取到就放，不 fetchall：把 981 MB 的 blob 先全部拿进 Python 对象再逐块搬到矩阵，
    # 实测比边取边放多花 360 ms（239k 块时 907 ms vs 548 ms），因为同一笔内存要活两遍。
    cursor = conn.execute(
        select + f" WHERE s.collection IN ({marks}) AND s.last_id >= ?",
        [*names, int(after_id)])
    for row in cursor:
        slab_ids = np.frombuffer(row["ids"], dtype="<u4").astype(np.int64)
        width = int(row["row_bytes"] or 0)
        blob = row["vec"]
        if not len(slab_ids) or width <= 0 or len(blob) != len(slab_ids) * width:
            continue
        vectors = np.frombuffer(blob, dtype=dtype).reshape(len(slab_ids), int(dim))
        position = np.searchsorted(id_array, slab_ids)
        inside = position < len(id_array)
        inside[inside] &= id_array[position[inside]] == slab_ids[inside]
        slots = position[inside]
        matrix[slots] = vectors[inside]
        filled[slots] = True
    if not filled.all():
        # A chunk marked embedded whose vector is missing (interrupted write): leave it out
        # rather than return a row of zeros that would score against every query.
        keep = np.nonzero(filled)[0]
        matrix = matrix[keep]
        ids = [ids[int(index)] for index in keep]
    return ids, matrix, used


def vectors_for_ids(conn: sqlite3.Connection, chunk_ids: Sequence[int], dim: int, *,
                    precision: str = "fp32", collections: Iterable[str] = ()) -> tuple[list[int], "object"]:
    """(ids found, matrix) for exactly these chunk ids — the scatter companion of ``vectors_for``.

    Used when a cached matrix has to grow by rows that are not at the end of the library (a
    re-ingested document gets fresh ids while everything else stays put) or when vectors were
    rewritten in place. Only the slabs covering the wanted ids are read, and each is sliced where
    it overlaps the wish list: a few hundred KB instead of the 900 MB a full reload costs.

    The width comes from ``resolve_precision`` over ``collections`` — the same answer a full read
    of that scope would use, since mixing widths inside one matrix is exactly what that function
    exists to prevent. A slab without its float16 twin while ``fp16`` was asked for is skipped
    rather than misread: the twin table is only ever dropped by rewriting the slab, and the
    caller's signature check notices that through the delete counter.

    Order is the caller's, and ids without a stored vector are left out (an interrupted write
    leaves the flag unset, and the same reasoning as in ``vectors_for`` applies: a row of zeros
    would score against every query).
    """
    import numpy as np

    wanted = [int(cid) for cid in chunk_ids]
    if not wanted:
        return [], np.empty((0, int(dim)), dtype="<f4")
    used = resolve_precision(conn, list(collections), precision)
    dtype = np.dtype("<f2" if used == "fp16" else "<f4")
    keys = np.asarray(sorted(wanted), dtype=np.int64)
    matrix = np.empty((len(wanted), int(dim)), dtype=dtype)
    filled = np.zeros(len(wanted), dtype=bool)
    seat_of = {cid: index for index, cid in enumerate(wanted)}
    cursor = conn.execute(
        "SELECT s.row_bytes AS row_bytes, s.ids AS ids, s.vec AS vec, t.vec AS vec16"
        " FROM vec_slabs s LEFT JOIN vec16_slabs t ON t.slab_id = s.slab_id"
        " WHERE s.last_id >= ? AND s.first_id <= ?", (int(keys[0]), int(keys[-1])))
    for row in cursor:
        slab_ids = np.frombuffer(row["ids"], dtype="<u4").astype(np.int64)
        if not len(slab_ids):
            continue
        hits = np.searchsorted(slab_ids, keys)
        inside = hits < len(slab_ids)
        inside[inside] &= slab_ids[hits[inside]] == keys[inside]
        if not inside.any():
            continue
        row_bytes = int(row["row_bytes"] or 0)
        half = row["vec16"] if used == "fp16" else None
        blob = half if half is not None else row["vec"]
        width = row_bytes // 2 if half is not None else row_bytes
        if width <= 0 or len(blob) != len(slab_ids) * width:
            continue
        vectors = np.frombuffer(blob, dtype=dtype).reshape(len(slab_ids), int(dim))
        for key, position in zip(keys[inside].tolist(), hits[inside].tolist()):
            index = seat_of.get(int(key))
            if index is not None:
                matrix[index] = vectors[int(position)]
                filled[index] = True
    keep = np.nonzero(filled)[0]
    return [wanted[int(index)] for index in keep], matrix[keep]


def quantize_slab(conn: sqlite3.Connection, slab_id: int, half_blob: bytes) -> int:
    """Attach one float16 copy to the slab it belongs to, keyed by that slab's id, and clear the
    pending flag. One row per float32 slab: the copy has no side of its own (same ids, order and
    count), and rewriting the slab drops the copy by cascade, so the two can never drift apart.
    """
    if not half_blob:
        return 0
    with conn:
        conn.execute("DELETE FROM vec16_slabs WHERE slab_id = ?", (int(slab_id),))
        conn.execute("INSERT INTO vec16_slabs(slab_id, vec) VALUES (?, ?)",
                     (int(slab_id), bytes(half_blob)))
        conn.execute("UPDATE vec_slabs SET fp16_done = 1 WHERE slab_id = ?", (int(slab_id),))
    return 1


def fp16_pending(conn: sqlite3.Connection, limit: int = 8) -> list[sqlite3.Row]:
    """Slabs still waiting for their float16 copy, whole slabs at a time: quantizing per slab
    (one 128 KB write) beats per chunk (4 KB rewrites of the same slab), and it makes the copy
    atomic per slab, which is exactly what ``fp16_done`` promises."""
    return conn.execute(
        "SELECT slab_id, collection, row_bytes, n, ids, vec FROM vec_slabs WHERE fp16_done = 0"
        " ORDER BY slab_id LIMIT ?", (max(int(limit), 1),)).fetchall()


def _half_blob(blob: bytes) -> bytes:
    """整块 float32 向量转成 float16 副本。numpy 只在这个局部导入，存储层其余部分不依赖它。"""
    import numpy as np

    return np.frombuffer(blob, dtype="<f4").astype("<f2").tobytes()


def quantize_pending(conn: sqlite3.Connection, *, batch: int = 32,
                     max_slabs: int = 512) -> dict[str, int]:
    """给还在等副本的 slab 补上 float16 副本，一次最多 ``max_slabs`` 块。

    每条写入路径都会作废副本（原因写在 ``_pack`` 里），而一个范围里只要有一块 slab 没副本，
    整个范围就按 fp32 读回来：2.58 GB 而不是 1.29 GB，超出矩阵缓存预算后每次切范围都要整读
    重建。这个循环是那条作废路径的修补：入库或删文档之后副本会自己长回来，不用等人跑一遍
    ``kb.py quantize``。``max_slabs`` 封顶一次调用能占的写锁，否则一次 86k 块的大入库会让
    后台任务独占写锁一整个小时。
    """
    done = rows = 0
    while done < max_slabs:
        waiting = fp16_pending(conn, min(int(batch), int(max_slabs) - done))
        if not waiting:
            break
        for slab in waiting:
            slab_id = int(slab["slab_id"])
            half = _half_blob(slab["vec"])
            _retry_locked(lambda sid=slab_id, h=half: quantize_slab(conn, sid, h))
            done += 1
            rows += int(slab["n"] or 0)
    return {"slabs": done, "rows": rows}


def chunks_by_id(conn: sqlite3.Connection, ids: Sequence[int]) -> dict[int, sqlite3.Row]:
    if not ids:
        return {}
    out: dict[int, sqlite3.Row] = {}
    for start in range(0, len(ids), 400):
        batch = list(ids[start:start + 400])
        placeholders = ",".join("?" * len(batch))
        for row in conn.execute(
            f"""SELECT c.*, d.title AS title, d.source_type AS source_type, d.source AS source
                FROM chunks c JOIN docs d ON d.id = c.doc_id WHERE c.id IN ({placeholders})""",
            batch,
        ):
            out[int(row["id"])] = row
    return out


def neighbours(conn: sqlite3.Connection, doc_id: int, ordinal: int, span: int = 1) -> list[sqlite3.Row]:
    return conn.execute(
        """SELECT c.*, d.title AS title, d.source_type AS source_type, d.source AS source
           FROM chunks c JOIN docs d ON d.id = c.doc_id
           WHERE c.doc_id = ? AND c.ordinal BETWEEN ? AND ? ORDER BY c.ordinal""",
        (int(doc_id), int(ordinal) - int(span), int(ordinal) + int(span)),
    ).fetchall()


def fts_search(conn: sqlite3.Connection, match: str, collections: Iterable[str], limit: int,
               doc_scopes: dict[str, str] | None = None) -> list[tuple[int, float]]:
    """BM25 order (best first). ``match`` must already be a valid FTS5 expression."""
    names = list(collections)
    if not names or not match.strip():
        return []
    placeholders = ",".join("?" * len(names))
    extra, extra_args = doc_scope_sql("c", doc_scopes)
    sql = (
        f"SELECT c.id AS id, bm25(chunks_fts) AS rank FROM chunks_fts "
        f"JOIN chunks c ON c.id = chunks_fts.rowid "
        f"WHERE chunks_fts MATCH ? AND c.collection IN ({placeholders}){extra} "
        f"ORDER BY rank LIMIT ?"
    )
    try:
        rows = conn.execute(sql, [match, *names, *extra_args, int(limit)]).fetchall()
    except sqlite3.OperationalError:
        return []
    return [(int(r["id"]), float(r["rank"])) for r in rows]


def phrase_search(conn: sqlite3.Connection, phrase: str, collections: Iterable[str],
                  limit: int, doc_scopes: dict[str, str] | None = None) -> list[int]:
    """Exact-substring lookup served by the trigram index, best first.

    Answers the same question the LIKE channel scans for: does this text appear verbatim. A
    quoted phrase of three or more characters is the case where the index can help, which is
    exactly the case where a full text scan costs seconds; shorter needles must still go
    through ``like_search``. ``[]`` means no literal match, not a failure.
    """
    names = list(collections)
    text = str(phrase or "").strip()
    if not names or len(text) < 3:
        return []
    escaped = text.replace('"', '""')
    placeholders = ",".join("?" * len(names))
    extra, extra_args = doc_scope_sql("c", doc_scopes)
    # ORDER BY position, like the LIKE scan this replaces: "appears earliest" is the ordering
    # the exact-quote bonus and page locator were tuned against. Only the MATCH rows are read, so
    # instr() runs on the handful of candidates, not the corpus.
    sql = (
        f"SELECT c.id AS id, instr(c.text, ?) AS pos FROM chunks_fts "
        f"JOIN chunks c ON c.id = chunks_fts.rowid "
        f"WHERE chunks_fts MATCH ? AND c.collection IN ({placeholders}){extra} "
        f"ORDER BY pos, c.id LIMIT ?"
    )
    try:
        rows = conn.execute(sql, [text, f'"{escaped}"', *names, *extra_args, int(limit)]).fetchall()
    except sqlite3.OperationalError:
        return []
    return [int(r["id"]) for r in rows]


def fts_words_ready(conn: sqlite3.Connection) -> bool:
    """Whether ``chunks_fts_words`` has been built (it is filled by an explicit command, not
    by the schema migration: rebuilding 94 万块 takes about a minute and must not happen behind
    a running daemon's back). Callers fall back to the trigram index when False."""
    return meta_get(conn, "fts_words_ready", "") == "1"


def rebuild_fts_words(conn: sqlite3.Connection, *, progress=None) -> dict:
    """(Re)build the word index from ``chunks``. Idempotent; sets the ready flag last."""
    started = time.perf_counter()
    if progress:
        progress("重建按词索引 chunks_fts_words ...")
    conn.execute("INSERT INTO chunks_fts_words(chunks_fts_words) VALUES ('rebuild')")
    total = int(conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])
    meta_set(conn, "fts_words_ready", "1")
    conn.commit()
    if progress:
        progress(f"完成：{total} 块，{time.perf_counter() - started:.1f} s")
    return {"chunks": total, "elapsed_seconds": round(time.perf_counter() - started, 1)}


def fts_words_search(conn: sqlite3.Connection, match: str, collections: Iterable[str], limit: int,
                     doc_scopes: dict[str, str] | None = None) -> list[tuple[int, float]]:
    """BM25 order over the word index. ``match`` must be a valid FTS5 expression."""
    names = list(collections)
    if not names or not match.strip():
        return []
    placeholders = ",".join("?" * len(names))
    extra, extra_args = doc_scope_sql("c", doc_scopes)
    sql = (
        f"SELECT c.id AS id, bm25(chunks_fts_words) AS rank FROM chunks_fts_words "
        f"JOIN chunks c ON c.id = chunks_fts_words.rowid "
        f"WHERE chunks_fts_words MATCH ? AND c.collection IN ({placeholders}){extra} "
        f"ORDER BY rank LIMIT ?"
    )
    try:
        rows = conn.execute(sql, [match, *names, *extra_args, int(limit)]).fetchall()
    except sqlite3.OperationalError:
        return []
    return [(int(r["id"]), float(r["rank"])) for r in rows]


def phrase_search_words(conn: sqlite3.Connection, phrase: str, collections: Iterable[str],
                        limit: int, doc_scopes: dict[str, str] | None = None) -> list[int]:
    """Exact-substring lookup served by the word index plus a final ``instr`` check.

    The word index can only prove that every term appears (with its own tokenizer's idea of
    where words end), so candidates are re-checked against the raw text: the answer keeps the
    "appears verbatim" meaning of ``phrase_search``, and the expensive part is a term lookup
    instead of a trigram scan over the whole corpus.
    """
    names = list(collections)
    text = str(phrase or "").strip()
    if not names or len(text) < 3:
        return []
    terms = [term for term in tokenise_words(text) if len(term) >= 2]
    if not terms:
        return []
    match = " AND ".join(f'"{term.replace(chr(34), chr(34) * 2)}"' for term in terms)
    placeholders = ",".join("?" * len(names))
    extra, extra_args = doc_scope_sql("c", doc_scopes)
    sql = (
        f"SELECT c.id AS id, instr(c.text, ?) AS pos FROM chunks_fts_words "
        f"JOIN chunks c ON c.id = chunks_fts_words.rowid "
        f"WHERE chunks_fts_words MATCH ? AND c.collection IN ({placeholders}){extra} "
        f"ORDER BY pos, c.id LIMIT ?"
    )
    try:
        rows = conn.execute(sql, [text, match, *names, *extra_args, int(limit)]).fetchall()
    except sqlite3.OperationalError:
        return []
    return [int(r["id"]) for r in rows if int(r["pos"] or 0) > 0]


def tokenise_words(text: str) -> list[str]:
    """Terms for the word index: runs of letters/digits, case-folded. CJK runs stay whole, which
    is exactly why CJK queries do not use this index."""
    out: list[str] = []
    for raw in re.findall(r"[^\W_]+", str(text or ""), flags=re.UNICODE):
        term = raw.strip()
        if term:
            out.append(term)
    return out


def like_search(conn: sqlite3.Connection, needle: str, collections: Iterable[str],
                limit: int, doc_scopes: dict[str, str] | None = None) -> list[tuple[int, int]]:
    """Substring scan, ordered by how early the needle appears. Used for queries shorter
    than the trigram floor (2-character Chinese words are everywhere) and for exact-quote
    lookup, where a literal match is stronger evidence than any ranking."""
    names = list(collections)
    needle = str(needle or "").strip()
    if not names or not needle:
        return []
    placeholders = ",".join("?" * len(names))
    escaped = needle.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    extra, extra_args = doc_scope_sql("c", doc_scopes)
    rows = conn.execute(
        f"""SELECT c.id AS id, instr(c.text, ?) AS pos FROM chunks c
            WHERE c.collection IN ({placeholders}) AND c.text LIKE ? ESCAPE '\\'{extra}
            ORDER BY pos, c.id LIMIT ?""",
        [needle, *names, f"%{escaped}%", *extra_args, int(limit)],
    ).fetchall()
    return [(int(r["id"]), int(r["pos"])) for r in rows]


def counts(conn: sqlite3.Connection, *, collections: Iterable[str] | None = None) -> dict:
    names = list(collections) if collections is not None else None
    where, args = "", []
    if names is not None:
        if not names:
            return {"docs": 0, "chunks": 0, "pending": 0, "chars": 0}
        where = " WHERE collection IN (%s)" % ",".join("?" * len(names))
        args = names
    row = conn.execute(
        f"""SELECT COUNT(*) AS chunks, COALESCE(SUM(chars), 0) AS chars,
                   COALESCE(SUM(embedded = 0), 0) AS pending FROM chunks{where}""", args
    ).fetchone()
    docs = conn.execute(f"SELECT COUNT(*) AS n FROM docs{where}", args).fetchone()
    return {"docs": int(docs["n"]), "chunks": int(row["chunks"]), "chars": int(row["chars"]),
            "pending": int(row["pending"])}


def library_sizes(conn: sqlite3.Connection, *, collections: Iterable[str] | None = None) -> dict:
    """What the three scaling rates act on, per collection and in total: ``text_bytes`` is what one
    substring pass reads, ``vec_bytes`` is what the resident matrix costs, ``q16_rows`` says how
    much of that could be halved. Two scans (text column, slab tables), so it belongs in a report,
    not on a query path. Since vectors moved into their own packed table, ``text_bytes`` no longer
    describes the pages a substring pass reads — ``chunks`` is the number to watch for that."""
    names = list(collections) if collections is not None else None
    empty = {"per_collection": {}, "text_bytes": 0, "vec_bytes": 0, "vec16_bytes": 0,
             "chunks": 0, "embedded": 0, "q16_rows": 0, "vec_slabs": 0, "vec16_slabs": 0}
    if names is not None and not names:
        return empty
    where, args = "", []
    if names is not None:
        where = " WHERE c.collection IN (%s)" % ",".join("?" * len(names))
        args = names
    rows = conn.execute(
        f"""SELECT c.collection AS name, COUNT(*) AS chunks,
                   COALESCE(SUM(length(CAST(c.text AS BLOB))), 0) AS text_bytes,
                   COALESCE(SUM(c.embedded), 0) AS embedded
              FROM chunks c{where} GROUP BY c.collection ORDER BY 3 DESC""", args
    ).fetchall()
    slabs = slab_sizes(conn, collections=names)
    per: dict[str, dict] = {}
    total = dict(empty)
    for row in rows:
        name = str(row["name"])
        packed = slabs.get(name, {})
        entry = {
            "chunks": int(row["chunks"]),
            "text_bytes": int(row["text_bytes"]),
            "embedded": int(row["embedded"]),
            "vec_bytes": int(packed.get("vec_bytes", 0)),
            "vec16_bytes": int(packed.get("vec16_bytes", 0)),
            "q16_rows": int(packed.get("vec16_rows", 0)),
            "vec_slabs": int(packed.get("vec_slabs", 0)),
            "vec16_slabs": int(packed.get("vec16_slabs", 0)),
        }
        per[name] = entry
        for key in total:
            if key != "per_collection":
                total[key] += entry[key]
    total["per_collection"] = per
    return total


def vacuum(conn: sqlite3.Connection) -> None:
    conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    conn.execute("VACUUM")


def new_id() -> str:
    return uuid.uuid4().hex[:12]


def _now() -> str:
    from datetime import datetime
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")
