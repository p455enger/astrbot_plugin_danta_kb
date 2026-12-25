"""Hybrid retrieval: BM25 (FTS5 trigram) + substring + dense vectors, fused with RRF.

Why three channels rather than one:

* A **verbatim quote** ("this sentence, which book is it from?") is best found by substring
  match — no ranking function beats a literal hit, and it is the canonical 求证 question.
* A **concept question** ("what does this dictionary say about *Gewohnheit*?") needs the
  dense channel, because the word in the book may differ from the word in the question.
* A **2-character Chinese term** ("德性") falls below the trigram floor, so the FTS index
  cannot see it at all; the LIKE channel exists for exactly that case.

Fusion is Reciprocal Rank Fusion, which needs no score calibration between channels. The
exact-quote bonus sits on top because it is evidence, not similarity.

A fourth channel answers a different question: **is this book in the library at all?** It
matches the question against ``docs.title`` (see ``title_matches``), because the three content
channels cannot see a title — a Chinese title over a Russian body has no term in common with it,
and the citation hits from other books used to win, which made the model answer "not in the
library" about a book that was.
"""

from __future__ import annotations

import logging
import os
import re
import sqlite3
import threading
from collections import OrderedDict
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

from . import store
from .store import Chunk, Hit

logger = logging.getLogger(__name__)

RRF_K = 60

_CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")


def has_cjk(text: str) -> bool:
    """Whether the text contains Han characters. Chinese has no word boundaries, so the word
    index (unicode61) would treat a whole clause as one term; CJK queries keep the trigram path."""
    return bool(_CJK_RE.search(str(text or "")))

CANDIDATES = 60
EXACT_BONUS = 0.60
ALL_TOKENS_BONUS = 0.12
LIKE_WEIGHT = 0.45
DENSE_WEIGHT = 1.0
BM25_WEIGHT = 1.0
# 同义词变体（中文术语译成俄文再检索一遍）在 RRF 里的权重：它是补充证据，不是主查询，
# 权重高了会让译名压过用户原话。实测 0.6 时变体能救回跨语失败，又不挤掉原查询的命中。
VARIANT_WEIGHT = 0.6
# 书名命中加成（见 title_matches）。它压过 EXACT_BONUS：书名对上问句是确定性证据，
# 而逐字命中说明的只是「这段文字里出现了这些字」。
TITLE_BONUS = 0.65
# 文档级聚合实验开关（见 notes/search_eval）：同一本书的多条命中先合成一个文档分
# （最强块 + 次强块的 0.25），再按文档序交错展开。分块级排序会让一本书用三条中等分块
# 挤掉另一本书的一条高分块，而「哪本书」比「哪一段」更接近用户问的东西。
DOC_AGGREGATE = False

# 每次检索里同一本书最多占几条命中（0 = 不限制）。库按正文切块，一本反复出现查询词的大部头
# 能占满全部候选：k=6 的「尼采」六条全出自《尼采手册》，模型据此认为库里只有这一本。配额在
# 读正文之前生效，所以 k 条命中覆盖 k 本书；同一本书的相邻段落用 kb_read 取。
DOC_QUOTA = 1
# 配额打开时每路候选加深到 top_k*16（上限这个数）。k=12 要凑 12 本书，而 60 条稠密候选里
# 可能只有 7 本（尼采实测），加深到 200 条才有 13 本可选。
DOC_QUOTA_CANDIDATES = 400
# 字面通道合并后每本书先留几条。2 字词的原始命中遍布全库（尼采：1950 条 / 105 本），但
# ORDER BY instr(text, …) 让最早入库那本书的 60 条排在最前，其余书一条都进不了候选。
LIKE_PER_DOC = 3
# 书目命中后逐书取段的规模：书名匹配到这么多本以上才启用（单本书的书名查询由书名通道负责，
# 不需要再读一遍正文）。每条查询多读 8 本书的 fp16 向量（实测约 16 MB / 0.1–0.3 s），换来
# 「正文覆盖的是书目里那几本书」而不是并列词典手册页。
BOOK_PASS_MIN_DOCS = 3
BOOK_PASS_DOCS = 8

# At most this many matrices are kept alive. Each query scope (collection set x note scope)
# needs its own, and a scope that is evicted only costs a rebuild — but an unbounded cache would
# let a handful of groups hold several hundred megabytes each. 4 was too small for the live
# library: 全库 + 四个单集合 = 5 个条目，也就是常用的范围组合本身就会互相淘汰。数量上限现在
# 只用来挡离群范围（例如每个群一个 note scope）；真正的内存上限是下面的字节预算。
MATRIX_CACHE_MAX = 8

# 常驻内存的字节预算。实测：fp16 全库 1.29 GB、fp32 同一范围 2.58 GB；机器总内存 15.3 GB，网关
# 自己 1.1 GB、Windows 已用 73%，可用只剩 4 GB。旧值 3 GB 是 fp32 时代按「能放下两个整库」定的，
# 线上 300 s 的检索事故就是这块被换页重读；之后 1.4 GB 的语义是「最大的一个群范围 + 一个次常用
# 范围」，代价是每切一次范围就整读重建（实测 15-38 s，顶穿 AstrBot 插件的 30 s 超时，被报成
# 「连不上 daemon」）。默认 3 GB 的前提是 fp16 副本已补齐（每范围 1.29 GB）：两个范围同时常驻，
# 切范围不再重建。超预算淘汰最老条目，那次查询重读一次——有冷矩阵降级时退化成一轮关键词。
# 可用 kb 配置 `matrix_cache_bytes` 覆盖（检索面板「向量矩阵缓存字节预算」）。
MATRIX_CACHE_BYTES = 3_000_000_000

# 冷矩阵降级后，后台建矩阵前先让出这么久：本轮的 LIKE 通道是 6 个 worker 的 I/O 活，后台一上来
# 就读 1.36 GB 会抢页缓存和带宽，先让答案渲染出来再读。
COLD_WARM_DELAY = 2.0

# Substring scans run one per (pattern, collection) and WAL allows concurrent readers, so this
# is the one channel whose cost can be divided by the core count. Measured 1.9-3.7 s serial on
# the live library, of which ~1.5 s is this channel.
LIKE_WORKERS = 6
# 长到这个长度以上的查询按「贴进来的整句」处理：只扫整句，不再为每个 2 字片段各扫一遍全库。
QUOTE_SCAN_CHARS = 20

# float16 rows are converted to float32 in slabs of this many rows: peak extra memory is one
# slab, not a second copy of the whole matrix.
DENSE_SLAB = 65536

# Cyrillic is its own alternative: without it a Russian query produced no tokens at all, which
# silently killed the BM25 channel (an empty match string) and left only the dense ranking.
# The trigram index folds Cyrillic case and `_fts_match` quotes every term, so the index side
# needs nothing; only this split has to see the script.
_TOKEN_RE = re.compile(r"[\u4e00-\u9fff]+|[\u0400-\u04ff]+|[0-9A-Za-zÄÖÜäöüß]+")
_FTS_SAFE = re.compile(r'["*^:()\-]')


@dataclass
class SearchResult:
    hits: list[Hit] = field(default_factory=list)
    channels: dict[str, int] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    exact_quote: bool = False
    # 书名命中（见 title_matches）：每项 {doc_id, title, collection, pages, chars, reason,
    # matched}，reason ∈ full/segment/part/weak 的强命中才进这里；渲染层据此正面写出
    # 「书库里有一本书」，让模型不会在书名对上的时候仍然答「库里没有」。
    title_docs: list[dict] = field(default_factory=list)
    # 书目清单（见 catalog_matches）：问「有哪些关于 X 的书」时，相关书名只存在 docs 表，
    # 正文通道永远凑不齐。渲染层据此正面写出「库里有 N 本书」，不参与 chunk 排序。
    catalog: list[dict] = field(default_factory=list)
    catalog_total: int = 0
    catalog_terms: list[str] = field(default_factory=list)
    # 集合路由的决策记录（见 router.py）：mode=routed 时 dense 只在这些集合里打分，
    # 关键词通道仍然跑全量。调试页和评测脚本靠它回答「为什么没搜到另一个集合」。
    route: dict = field(default_factory=dict)
    # 各阶段耗时（毫秒）。面板调试页与评测脚本用它定位「慢在嵌入、矩阵、BM25 还是 LIKE」。
    timings: dict = field(default_factory=dict)

    @property
    def degraded(self) -> bool:
        return any(n.startswith("dense:") for n in self.notes)


def _empty_ids() -> "object":
    import numpy as np

    return np.zeros(0, dtype=np.int64)


def _matrix_for(conn, names, dim, doc_scopes, precision):
    """(ids, matrix, precision used, per-collection id/row maps) — the full read, used when a
    matrix is built and when it is compacted.

    The per-collection maps are what make later writes cheap: a deletion marks the affected rows
    dead by looking the ids up here, without touching the vectors of anything else.
    """
    import numpy as np

    ids, matrix, used = store.vectors_for(conn, names, dim, doc_scopes, precision=precision)
    id_array = np.asarray(ids, dtype=np.int64)
    coll_ids: dict[str, object] = {}
    coll_rows: dict[str, object] = {}
    for name in names:
        found = np.asarray(store.scan_ids(conn, [name], dim, doc_scopes, precision=used),
                           dtype=np.int64)
        coll_ids[name] = found
        if len(found) and len(id_array):
            position = np.searchsorted(id_array, found)
            inside = position < len(id_array)
            inside[inside] &= id_array[position[inside]] == found[inside]
            # A chunk marked embedded whose vector is missing (interrupted write) has no row, and
            # pretending otherwise would point the map at a neighbour's vector.
            coll_ids[name] = found[inside]
            coll_rows[name] = position[inside]
        else:
            coll_ids[name] = found
            coll_rows[name] = np.zeros(0, dtype=np.int64)
    return ids, matrix, used, coll_ids, coll_rows


@dataclass
class _Entry:
    """A matrix that survives writes.

    ``ids[row]`` is the chunk id of that row, and a row whose chunk was deleted stays in place
    with ``alive[row] = False``: dropping it would mean shifting every row after it, i.e. copying
    the matrix, for a delete that costs one boolean. ``matrix`` has spare rows at the end for the
    next documents. ``coll_ids``/``coll_rows`` remember which ids this matrix holds for each
    collection and where, which is what turns "the collection changed" into a handful of id
    comparisons instead of 900 MB of reading.

    ``stats`` is the per-collection signature this entry was last reconciled against; the
    signature tuple is the fast path that skips the reconciliation entirely.
    """

    signature: tuple
    precision: str
    ids: list[int]
    matrix: object
    alive: object
    coll_ids: dict
    coll_rows: dict
    stats: dict

    @property
    def n(self) -> int:
        return len(self.ids)

    @property
    def dead(self) -> int:
        return int(self.n - int(self.alive.sum()))

    def view(self):
        """The three values the search needs: ids in row order, the rows, and which rows are live."""
        return self.ids, self.matrix[:self.n], self.alive
_NO_STATS = (0, 0, 0, 0, 0, 0)
# 4096 rows = 16 MB at 1024 float32. Small enough that the wasted space at the end of a
# collection costs nothing (four collections waste at most 64 MB) and that compacting a block
# after deletions is a copy nobody notices; large enough that 900k chunks are ~220 blocks and the
# per-block dot products have no measurable overhead.
DENSE_BLOCK = 4096
# A block is only worth compacting once enough of it is garbage to pay for the copy; at 16 MB a
# block that means a thousand rows, and the tests lower both numbers so the path runs at all.
DENSE_COMPACT_FLOOR = 1024


class _Block:
    """One collection's rows, in fixed-size pieces.

    A block is the unit that gets allocated, filled and thrown away. Appending a note writes a row
    into the tail block and starts a new one when it is full, so no append ever copies a matrix,
    and a deletion only ever makes a 16 MB block worth compacting. ``positions`` in the entry's map
    is ``block_index * DENSE_BLOCK + offset``, which keeps "where does this chunk live" a plain
    integer.
    """

    __slots__ = ("ids", "matrix", "alive", "n")

    def __init__(self, matrix, ids, alive, n: int):
        self.matrix = matrix          # (DENSE_BLOCK, dim); rows past ``n`` are uninitialized
        self.ids = ids                # int64, len == DENSE_BLOCK
        self.alive = alive            # bool, len == DENSE_BLOCK
        self.n = int(n)               # how many rows are in use

    @property
    def dead(self) -> int:
        return int(self.n - int(self.alive[:self.n].sum()))


def _blank_block(shape_or_matrix, count: int) -> _Block:
    """An empty block shaped like another one (or from a (rows, dim) array)."""
    import numpy as np

    source = getattr(shape_or_matrix, "matrix", shape_or_matrix)
    return _Block(np.empty((DENSE_BLOCK, source.shape[1]), dtype=source.dtype),
                  np.zeros(DENSE_BLOCK, dtype=np.int64), np.zeros(DENSE_BLOCK, dtype=bool), count)


@dataclass
class _Entry:
    """The in-memory matrices for one query scope, kept current by doing the *difference*.

    Owned per collection (a note written into 读书群 must not touch the 900 MB of 书籍) and inside
    a collection in fixed-size blocks (a new document must not copy anything). What the search
    needs is the concatenation of the blocks, which is what a single big matrix would have been:
    dot products of different rows are independent numbers, so ranking them together gives exactly
    the order one big matrix would have given.

    ``live_ids``/``positions`` are the maps that make writes cheap — for each collection, the
    ascending chunk ids this matrix holds and where each one lives — and ``stats`` is the
    signature they were last reconciled against.
    """

    signature: tuple
    precision: str
    stats: dict[str, tuple]
    blocks: dict[str, list]
    live_ids: dict[str, object]
    positions: dict[str, object]
    _flat: list | None = None

    @property
    def rows(self) -> int:
        return sum(block.n for blocks in self.blocks.values() for block in blocks)

    @property
    def nbytes(self) -> int:
        """常驻字节的估算：块的 matrix.nbytes 之和。满块是整读数组上的视图，所以这就约等于那份
        数组；尾块是自己分配的 padding 缓冲。只给缓存做内存上限，不做精确记账。"""
        return sum(int(block.matrix.nbytes)
                   for blocks in self.blocks.values() for block in blocks)

    @property
    def live(self) -> int:
        return sum(int(block.alive[:block.n].sum())
                   for blocks in self.blocks.values() for block in blocks)

    def flat_ids(self):
        """Every row's chunk id in row order, as an array, built once per change: 2 MB at 900k
        chunks against 30 MB for the list of ints this used to be, and the search only ever
        converts the few dozen ids it actually returns."""
        import numpy as np

        if self._flat is None:
            pieces = [block.ids[:block.n] for blocks in self.blocks.values() for block in blocks]
            self._flat = (np.concatenate(pieces) if pieces else np.zeros(0, dtype=np.int64))
        return self._flat

    def dirtied(self) -> None:
        self._flat = None


class _MatrixCache:
    """The in-memory matrices for a query scope, kept current by doing the difference instead of
    the whole read.

    One scope per (db, collection set, dimension, precision, note scope). The signature is per
    collection (``store.collection_stats``), so the cache can see what happened and pay for that
    alone:

    * nothing changed → return the blocks as they are;
    * rows were added → read their vectors (``store.vectors_for_ids``, a few hundred KB of slabs)
      and drop them into the tail block;
    * a document was deleted or re-ingested → read the collection's *ids* (a few hundred KB of id
      blobs), mark the rows that disappeared dead, append the ones that are new;
    * the vectors were rewritten in place (a model change) → re-read that collection's rows, which
      no row count can reveal (``store.bump_vector_generation``).

    Deleted rows are ignored rather than removed (``alive``) and a block is compacted once a
    quarter of it is garbage: copying 16 MB is worth it after a thousand deletions, not after one.
    This is what makes the cost of a write independent of the size of the library — which is the
    point, since a full rebuild at 900k chunks is 4 s and the query after a write has to stay
    under three.

    ``last_advice`` records what the last lookup did ('hit' | 'append' | 'update' | 'rebuild' |
    'miss' | 'defer'); ``kb.py doctor`` reports it so the cache's behaviour is observable instead
    of inferred. 'defer' is the interaction path refusing to block on a full read: the scope was
    dropped and the caller was told to answer from the keyword channels alone.
    """

    def __init__(self) -> None:
        self._entries: dict[tuple, _Entry] = {}
        self._order: list[tuple] = []
        # 字节预算的配置覆盖值（kb 配置 `matrix_cache_bytes`，每次检索时经 set_budget 写入）。
        # None = 没配置过，按模块常量走；测试与旧调用直接改常量也照样生效。
        self._budget: int | None = None
        # 只护住上面两个容器。绝不在 _build/_reconcile 期间持锁：后台预热线程一旦持锁建矩阵，
        # 前台查询又被堵回阻塞行为，defer_rebuild 的降级就白做了。
        self._guard = threading.Lock()
        self.last_advice = "miss"
        self.last_detail = ""

    @property
    def budget(self) -> int:
        """当前字节预算：配置覆盖过就用配置，否则用 ``MATRIX_CACHE_BYTES``。"""
        return MATRIX_CACHE_BYTES if self._budget is None else self._budget

    def set_budget(self, value: int | float | None) -> None:
        """记下配置里的字节预算。None 与 <= 0 都表示「没配」：预算为 0 会让 ``_touch`` 每次
        淘汰最老条目，看起来像缓存被关掉而不是配置写错，而缓存被关掉正是这次要修的问题。"""
        if value is None:
            self._budget = None
            return
        budget = int(value)
        self._budget = budget if budget > 0 else None

    def get(self, conn: sqlite3.Connection, db_path: str, collections: Sequence[str], dim: int,
            doc_scopes: dict[str, str] | None = None, precision: str = "fp32", *,
            defer_rebuild: bool = False) -> "_Entry | None":
        names = sorted(collections)
        scopes = tuple(sorted((doc_scopes or {}).items()))
        key = (os.path.abspath(db_path), tuple(names), int(dim), str(precision), scopes)
        stats = store.collection_stats(conn, names)
        signature = tuple((name, *stats.get(name, _NO_STATS)) for name in names)
        with self._guard:
            entry = self._entries.get(key)
            if entry is not None and entry.signature == signature:
                self._touch(key)
                self.last_advice = "hit"
                self.last_detail = f"{entry.rows} 块，签名未变"
                return entry

        # The width is decided for the whole scope: a matrix assembled from mixed widths would
        # compare float16 rows against float32 ones. A change of answer here (a finished quantize)
        # makes the cached blocks describe the wrong dtype, so they are read again.
        used = store.resolve_precision(conn, names, precision, doc_scopes=doc_scopes)
        if entry is not None and entry.precision == used:
            if self._reconcile(conn, entry, stats, names, dim, doc_scopes, used):
                with self._guard:
                    self._entries[key] = entry
                    self._touch(key)
                return entry
        elif entry is not None:
            self.last_detail = f"精度切到 {used}，重读全量"
        else:
            self.last_detail = "首次载入"

        # 需要整读重建（首次载入 / 精度变更 / id 失配）：交互式检索到这里不再往下走。让用户等
        # 1.36 GB 的读就是这次要修的生产问题（实测 10.6-14.1 s，换页时 300 s，越过 QQ 被动
        # 回复窗口）。旧条目必须先撤掉：_reconcile 可能已经改过它的一部分（id 失配那条路），
        # 留着会让下一次查询拿到半新半旧的矩阵。
        if defer_rebuild:
            with self._guard:
                self._entries.pop(key, None)
                if key in self._order:
                    self._order.remove(key)
            self.last_advice = "defer"
            return None

        entry = self._build(conn, names, dim, doc_scopes, precision, stats, signature)
        with self._guard:
            self._entries[key] = entry
            self._touch(key)
        self.last_advice = "rebuild"
        return entry

    @staticmethod
    def _build(conn, names, dim, doc_scopes, precision, stats, signature) -> _Entry:
        """Read each collection on its own: one contiguous run of rows per collection lets the
        full blocks be views into what was read instead of another copy of it."""
        import numpy as np

        blocks: dict[str, list] = {}
        live_ids: dict[str, object] = {}
        positions: dict[str, object] = {}
        used = "fp32"
        for name in names:
            ids, matrix, used = store.vectors_for(conn, [name], dim, doc_scopes,
                                                  precision=precision)
            held = np.asarray(ids, dtype=np.int64)
            placed: list = []
            places: list = []
            for start in range(0, len(ids), DENSE_BLOCK):
                stop = min(start + DENSE_BLOCK, len(ids))
                count = stop - start
                if count == DENSE_BLOCK:
                    # A view, not a copy: this is the array that was read, cut into pieces.
                    block = _Block(matrix[start:stop], np.zeros(DENSE_BLOCK, dtype=np.int64),
                                   np.zeros(DENSE_BLOCK, dtype=bool), count)
                else:
                    # The tail needs a padded buffer to be able to grow into later.
                    block = _blank_block(matrix, count)
                    block.matrix[:count] = matrix[start:stop]
                block.ids[:count] = held[start:stop]
                block.alive[:count] = True
                placed.append(block)
                places.append((len(placed) - 1) * DENSE_BLOCK + np.arange(count, dtype=np.int64))
            blocks[name] = placed
            live_ids[name] = held
            positions[name] = (np.concatenate(places) if places else np.zeros(0, dtype=np.int64))
        return _Entry(signature, used, dict(stats), blocks, live_ids, positions)

    def _reconcile(self, conn, entry: _Entry, stats: dict, names: Sequence[str], dim: int,
                   doc_scopes: dict[str, str] | None, used: str) -> bool:
        """Bring ``entry`` up to date with ``stats``. Returns False when it cannot be done by
        difference (the caller then reads everything again)."""
        import numpy as np

        actions: dict[str, str] = {}
        for name in names:
            now, was = stats.get(name, _NO_STATS), entry.stats.get(name, _NO_STATS)
            if now == was:
                continue
            if now[3] != was[3] or now[5] != was[5]:
                # A deletion (or a re-ingest, which deletes first) invalidates the id set; a
                # rewritten generation invalidates the numbers inside rows that stay put.
                actions[name] = "diff"
            elif now[1] > was[1] and now[0] >= was[0] and now[2] >= was[2]:
                actions[name] = "tail"
            elif now[2] > was[2] or now[0] < was[0]:
                actions[name] = "diff"
            else:
                # Rows were added whose vectors are not written yet: nothing to read now, and the
                # embedding pass shows up as a 'tail' or 'diff' later.
                actions[name] = "stats"
        if not actions:
            return True

        added = removed = rewritten = 0
        for name, action in actions.items():
            now, was = stats.get(name, _NO_STATS), entry.stats.get(name, _NO_STATS)
            if action == "stats":
                entry.stats[name] = now
                continue
            rewrite = now[5] != was[5]
            if action == "tail":
                wanted = np.asarray(store.scan_ids(conn, [name], dim, doc_scopes, precision=used,
                                                   after_id=was[1]), dtype=np.int64)
                if doc_scopes is None and len(wanted) != now[2] - was[2]:
                    # Vectors appeared for older chunks too (an embed pass that filled gaps), so
                    # this is not an append at the end: compare the whole id sets instead.
                    action = "diff"
                else:
                    gone = np.zeros(0, dtype=np.int64)
            if action == "diff":
                present = np.asarray(store.scan_ids(conn, [name], dim, doc_scopes, precision=used),
                                     dtype=np.int64)
                held = entry.live_ids.get(name, np.zeros(0, dtype=np.int64))
                gone = np.setdiff1d(held, present, assume_unique=True)
                wanted = present if rewrite else np.setdiff1d(present, held, assume_unique=True)

            if len(gone):
                self._kill(entry, name, entry.positions[name][np.searchsorted(
                    entry.live_ids[name], gone)])
                removed += len(gone)
                keep = np.ones(len(entry.live_ids[name]), dtype=bool)
                keep[np.searchsorted(entry.live_ids[name], gone)] = False
                entry.live_ids[name] = entry.live_ids[name][keep]
                entry.positions[name] = entry.positions[name][keep]

            if len(wanted):
                got_ids, vectors = store.vectors_for_ids(conn, wanted.tolist(), dim,
                                                         precision=used, collections=[name])
                if not rewrite and len(got_ids) != len(wanted):
                    # An id in the slabs without a vector means the id list and the vectors
                    # disagree; reading everything again is the only honest answer.
                    self.last_detail = f"{name} 的 id 与向量对不上，重读全量"
                    return False
                at = {cid: index for index, cid in enumerate(got_ids)}
                seats = ({int(cid): seat for seat, cid in enumerate(entry.live_ids[name].tolist())}
                         if rewrite else {})
                settled = [cid for cid in got_ids if cid in seats]
                if settled:
                    # Rows that are already here keep their place and get new numbers; the rest
                    # are appended. One read covers both.
                    self._write_rows(entry, name,
                                     entry.positions[name][[seats[cid] for cid in settled]],
                                     vectors[[at[cid] for cid in settled]])
                    rewritten += len(settled)
                fresh = [cid for cid in got_ids if cid not in seats]
                if fresh:
                    self._append_rows(entry, name, fresh, vectors[[at[cid] for cid in fresh]])
                    added += len(fresh)
            entry.stats[name] = now

        entry.dirtied()
        entry.signature = tuple((name, *stats.get(name, _NO_STATS)) for name in names)
        compacted = self._compact(entry)
        self.last_detail = (f"新增 {added} 块，删除 {removed} 块"
                            + (f"，重写 {rewritten} 块" if rewritten else "")
                            + (f" → 紧凑到 {entry.rows} 块" if compacted else f" → {entry.rows} 块"))
        self.last_advice = "append" if added and not removed and not rewritten else "update"
        return True

    @staticmethod
    def _kill(entry: _Entry, name: str, places) -> None:
        """Mark the rows in ``places`` (``block * DENSE_BLOCK + offset``) as gone: one boolean per
        row, where removing them would mean shifting every row after them."""
        blocks = entry.blocks.get(name) or []
        for place in places.tolist():
            index, offset = divmod(int(place), DENSE_BLOCK)
            if index < len(blocks):
                blocks[index].alive[offset] = False

    @staticmethod
    def _write_rows(entry: _Entry, name: str, places, vectors) -> None:
        """Replace numbers in rows that stay where they are (a changed embedding model)."""
        import numpy as np

        blocks = entry.blocks[name]
        for place, vector in zip(places.tolist(), vectors):
            index, offset = divmod(int(place), DENSE_BLOCK)
            blocks[index].matrix[offset] = vector

    @staticmethod
    def _append_rows(entry: _Entry, name: str, ids: Sequence[int], vectors) -> None:
        """Write vectors read from the slabs into the tail block, starting another when full."""
        import numpy as np

        blocks = entry.blocks.setdefault(name, [])
        places = np.empty(len(ids), dtype=np.int64)
        written = 0
        while written < len(ids):
            if not blocks or blocks[-1].n >= DENSE_BLOCK:
                blocks.append(_blank_block(vectors, 0))
            block = blocks[-1]
            room = min(DENSE_BLOCK - block.n, len(ids) - written)
            at = block.n
            block.matrix[at:at + room] = vectors[written:written + room]
            block.ids[at:at + room] = ids[written:written + room]
            block.alive[at:at + room] = True
            block.n += room
            places[written:written + room] = ((len(blocks) - 1) * DENSE_BLOCK
                                             + np.arange(at, at + room, dtype=np.int64))
            written += room
        entry.live_ids[name] = np.concatenate(
            [entry.live_ids.get(name, np.zeros(0, dtype=np.int64)),
             np.asarray(ids, dtype=np.int64)])
        entry.positions[name] = np.concatenate(
            [entry.positions.get(name, np.zeros(0, dtype=np.int64)), places])

    @staticmethod
    def _compact(entry: _Entry) -> bool:
        """Drop the dead rows of any block that is mostly garbage, then rebuild that collection's
        id map from the blocks themselves — the map is then derived from ground truth instead of
        from bookkeeping that has to be kept in step."""
        import numpy as np

        moved = False
        for name in list(entry.blocks):
            blocks = entry.blocks[name]
            fresh_blocks: list = []
            for index, block in enumerate(blocks):
                if block.dead <= max(DENSE_COMPACT_FLOOR, block.n // 4):
                    fresh_blocks.append(block)
                    continue
                keep = np.nonzero(block.alive[:block.n])[0]
                moved = True
                fresh = _blank_block(block, len(keep))
                if len(keep):
                    fresh.matrix[:len(keep)] = block.matrix[keep]
                    fresh.ids[:len(keep)] = block.ids[keep]
                    fresh.alive[:len(keep)] = True
                fresh_blocks.append(fresh)
            entry.blocks[name] = [block for block in fresh_blocks if block.n]
            if moved:
                ids: list[int] = []
                places: list[int] = []
                for index, block in enumerate(entry.blocks[name]):
                    live = np.nonzero(block.alive[:block.n])[0]
                    ids.extend(int(cid) for cid in block.ids[live])
                    places.extend(index * DENSE_BLOCK + int(offset) for offset in live)
                order = np.argsort(np.asarray(ids, dtype=np.int64))
                entry.live_ids[name] = np.asarray(ids, dtype=np.int64)[order]
                entry.positions[name] = np.asarray(places, dtype=np.int64)[order]
        return moved

    def _touch(self, key: tuple) -> None:
        """调用方持 ``_guard``。先按数量挡离群范围，再按字节预算挡内存。"""
        if key in self._order:
            self._order.remove(key)
        self._order.append(key)
        while len(self._order) > MATRIX_CACHE_MAX:
            stale = self._order.pop(0)
            self._entries.pop(stale, None)
        # 数量上限管不住内存：全库条目 1.36 GB。15.3 GB 的机器上多个整库条目就是换页来源。
        # `len(self._order) > 1` 保证刚 _touch 的条目（永远在末尾）不会被它自己挤掉。
        while (len(self._order) > 1
               and sum(e.nbytes for e in self._entries.values()) > self.budget):
            stale = self._order.pop(0)
            self._entries.pop(stale, None)

    def invalidate(self, db_path: str | Path | None = None) -> None:
        with self._guard:
            if db_path is None:
                self._entries.clear()
                self._order.clear()
                return
            target = os.path.abspath(str(db_path))
            for key in [k for k in self._entries if k[0] == target]:
                self._entries.pop(key, None)
                if key in self._order:
                    self._order.remove(key)


_MATRIX = _MatrixCache()


_WARMING: set[tuple] = set()
_WARMING_LOCK = threading.Lock()
# 正在进行的预热线程，按同一个 key 记下来：交互式检索在冷矩阵上可以等它读完，而不是先答一轮
# 只有关键词的结果。读完即移除；读失败也移除（调用方随即按冷矩阵降级处理）。
_WARM_THREADS: dict[tuple, "threading.Thread"] = {}


def _warm_key(db_path: str | Path, collections: Sequence[str], dim: int, precision: str,
              doc_scopes: dict[str, str] | None = None) -> tuple:
    return (os.path.abspath(str(db_path)), tuple(sorted(collections)), int(dim), str(precision),
            tuple(sorted((doc_scopes or {}).items())))


def _thread_for_warm(key: tuple) -> "threading.Thread | None":
    with _WARMING_LOCK:
        thread = _WARM_THREADS.get(key)
    return thread


def wait_for_warm(db_path: str | Path, collections: Sequence[str], dim: int, *,
                  precision: str = "fp32", doc_scopes: dict[str, str] | None = None,
                  timeout: float = 0.0) -> bool:
    """Wait up to ``timeout`` seconds for an in-flight warm-up of exactly this scope.

    Returns True if a warm-up thread existed and finished within the deadline (the matrix is then
    in cache and the caller can retry with the dense channel), False if there was nothing to wait
    for or it is still running. Called by interactive searches so the first query after a gateway
    restart pays a few seconds of latency instead of answering from keyword channels alone — for a
    Chinese question against Russian text that degraded answer is not just incomplete, it is wrong.
    """
    if timeout <= 0:
        return False
    key = _warm_key(db_path, collections, dim, precision, doc_scopes)
    thread = _thread_for_warm(key)
    if thread is None or thread is threading.current_thread():
        return False
    thread.join(timeout)
    return not thread.is_alive()


def warm_up(db_path: str | Path, collections: Sequence[str], dim: int, *,
            precision: str = "fp32", delay: float = 3.0,
            doc_scopes: dict[str, str] | None = None) -> "threading.Thread | None":
    """Read the matrix into memory in the background, so the first query does not pay for it.

    The read costs 1.0 s with the pages in cache and up to 8 s from disk at 274k chunks, and it
    happens once per process — a gateway that has been up for a day never pays it, one that just
    restarted pays it on whatever query arrives first, which is exactly the moment a user is
    waiting. Nothing else needs the matrix before then, so it can be done ahead of time.

    The scope can be the whole library (every collection with rows, no note scope) or a restricted
    set of collections (with a note scope when the caller has one) — the cache keys per scope, so
    warming one scope does not pay for another. ``delay`` keeps the process's own start-up
    (loading plugins, opening the database) ahead of the read. Failures are logged and dropped: a
    warm-up that cannot run must not stop the plugin from loading.

    A cold scope under ticket traffic gets asked for by several queries in a row, so a scope
    already being warmed is skipped instead of starting a second reader of the same 1.36 GB.
    """

    if not collections:
        return None
    key = _warm_key(db_path, collections, dim, precision, doc_scopes)
    with _WARMING_LOCK:
        if key in _WARMING:
            return None
        _WARMING.add(key)

    def run() -> None:
        time.sleep(max(float(delay), 0.0))
        conn = None
        try:
            conn = store.connect(Path(db_path))
            started = time.perf_counter()
            entry = _MATRIX.get(conn, str(db_path), list(collections), int(dim),
                                doc_scopes=doc_scopes, precision=precision)
            logger.info("kb: 矩阵预热完成 %.2f s（%s 块，%s，%s）", time.perf_counter() - started,
                        entry.rows, entry.precision, _MATRIX.last_detail)
        except Exception as exc:  # a warm-up is an optimisation; it must never be a failure
            logger.debug("kb: 矩阵预热放弃（%s）", exc)
        finally:
            with _WARMING_LOCK:
                _WARMING.discard(key)
                _WARM_THREADS.pop(key, None)
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass

    thread = threading.Thread(target=run, name="kb-warm-up", daemon=True)
    with _WARMING_LOCK:
        _WARM_THREADS[key] = thread
    thread.start()
    return thread


_DENSE_WORKERS = max(1, min(4, os.cpu_count() or 2))


def _ranked_dense(entry: _Entry, query_vectors, take: int) -> list:
    """The ``take`` most similar live chunk ids for each query vector, block by block.

    Each collection carries its own matrices, but the similarity of two rows is independent of
    each other, so concatenating the per-block score vectors and taking the top of the
    concatenation is the same ranking a single matrix holding every row would have produced —
    which is what makes the per-collection split invisible to the result.

    Every query vector is scored in one pass: a float16 matrix is converted once per chunk
    block instead of once per (block, query), which is what a per-query loop paid when the
    caller also sent translation variants. A single 1-D vector still returns a flat id list, so
    older callers (``bin/legacy-hermes/kb_report.py``) keep working.
    """
    import numpy as np

    array = np.asarray(query_vectors, dtype="<f4")
    single = array.ndim == 1
    if single:
        array = array[None, :]
    blocks = [block for blocks in entry.blocks.values() for block in blocks]
    parts = _score_blocks(blocks, array)
    if not parts:
        return []
    for block, piece in zip(blocks, parts):
        if block.dead:
            # Rows whose chunk was deleted keep their place (moving them would copy the whole
            # block on every delete) and never win a query.
            piece[~block.alive[:piece.shape[0]]] = -np.inf
    scores = parts[0] if len(parts) == 1 else np.concatenate(parts, axis=0)
    ids = entry.flat_ids()
    ranked: list[list[int]] = []
    for column in range(scores.shape[1]):
        values = scores[:, column]
        count = min(int(take), int(np.isfinite(values).sum()))
        if count <= 0:
            ranked.append([])
            continue
        top = np.argpartition(-values, count - 1)[:count]
        top = top[np.argsort(-values[top])]
        ranked.append([int(ids[index]) for index in top])
    return ranked[0] if single else ranked


def _score_blocks(blocks: list, queries):
    """Score every block once against all query vectors, spreading the blocks over threads.

    The per-block work is the only part of a search proportional to the whole library, and
    numpy releases the GIL inside ``astype`` and ``matmul``, so a few threads turn what used to
    be a single-threaded conversion into a parallel one. Each worker holds one slab copy at a
    time, so peak memory stays one block per thread rather than a second full-size matrix.
    """
    if not blocks:
        return []
    parts: list = [None] * len(blocks)
    workers = min(_DENSE_WORKERS, len(blocks))
    if workers <= 1:
        for index, block in enumerate(blocks):
            parts[index] = _dense_scores(block.matrix[:block.n], queries)
        return parts
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = {pool.submit(_dense_scores, block.matrix[:block.n], queries): index
                   for index, block in enumerate(blocks)}
        for future, index in pending.items():
            parts[index] = future.result()
    return parts


def _dense_scores(matrix, queries):
    """Similarity of every row against every query: ``(rows, queries)`` in float32.

    numpy has no BLAS path for float16, so a float16 matrix is converted a slab at a time and
    multiplied in float32 (measured 620 ms vs 1285 ms for numpy's own fp16 loop on 225k x 1024,
    with peak memory of one slab instead of a second full-size copy). Converting once and
    multiplying by the whole query stack is why variants no longer pay for that conversion
    separately.
    """
    import numpy as np

    array = np.asarray(queries, dtype="<f4")
    if array.ndim == 1:
        array = array[None, :]
    stacked = np.ascontiguousarray(array.T)  # (dim, queries)
    if matrix.dtype != np.float16:
        return matrix @ stacked
    scores = np.empty((matrix.shape[0], stacked.shape[1]), dtype="<f4")
    for start in range(0, matrix.shape[0], DENSE_SLAB):
        block = matrix[start:start + DENSE_SLAB].astype(np.float32)
        scores[start:start + len(block)] = block @ stacked
    return scores


def invalidate_cache(db_path: str | Path | None = None) -> None:
    _MATRIX.invalidate(db_path)


_TLS = threading.local()


def _readonly_conn(db_path: str) -> sqlite3.Connection:
    """One read-only connection per worker thread, cached per path.

    The substring channel is the only one whose cost is proportional to the corpus text, and it
    splits cleanly by collection — WAL mode allows any number of concurrent readers, so the
    scans can overlap instead of queueing behind one connection. Read-only is enforced in the
    URI, not by convention: these connections must never write, and a mistake should fail here
    rather than hold the single write lock.
    """
    conns = getattr(_TLS, "conns", None)
    if conns is None:
        conns = _TLS.conns = {}
    conn = conns.get(db_path)
    if conn is None:
        from urllib.parse import quote

        uri = "file:%s?mode=ro" % quote(Path(db_path).as_posix(), safe="/:")
        conn = sqlite3.connect(uri, uri=True, timeout=30.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conns[db_path] = conn
    return conn


def _like_task(db_path: str, pattern: str, collection: str, limit: int,
               doc_scopes: dict[str, str] | None) -> list[tuple[int, int]]:
    return store.like_search(_readonly_conn(db_path), pattern, [collection], limit,
                             doc_scopes=doc_scopes)


# 长引文的 BM25 要扫的词越多越慢：FTS5 把十几个 OR 词在倒排表上做并集再打分，21 个词的
# 英语引文实测 1.0–1.4 s（词索引已经比 trigram 快三倍的前提下）。引文里真正有区分度的是那
# 几个长词，停用词和两字母词只是把并集撑大，所以长查询只保留最长的 8 个实词。
_BM25_STOP = frozenset(
    "the and of to in is are was were a an for on by with that this it as at be or from not but "
    "which who so if then than these those their his her its they we you i he she had have has do "
    "does did can could should would will may might must about into over after before between "
    "under during without within also such only other more most some any all no yes when where why "
    "how what while because been being there here one two".split())
_BM25_MAX_TERMS = 8


def _bm25_tokens(query: str, tokens: Sequence[str]) -> list[str]:
    """The terms the BM25 channel actually scans for: long queries keep their eight longest words.

    Chinese has no spaces, so its ``tokens`` are multi-character runs that the trigram index needs
    whole; they are returned untouched. Latin/Cyrillic queries lose stopwords, one- and two-letter
    words, and everything past the eighth-longest word — the same rank was measured on the golden
    set while the scan went from 1.4 s to a few hundred milliseconds.
    """
    if has_cjk(query):
        return list(tokens)
    kept = [token for token in tokens
            if not (token.isascii() and (token.lower() in _BM25_STOP or len(token) <= 2))]
    if not kept:
        return list(tokens)
    limit = int(os.environ.get("DANTA_BM25_MAX_TERMS", _BM25_MAX_TERMS) or 0)
    if limit and len(kept) > limit:
        kept = sorted(kept, key=len, reverse=True)[:limit]
    return kept


# 查询嵌入是每轮检索里唯一一次网络往返（200–400 ms，思源 bge-m3）。同一条问句在面板里
# 反复试、多会话共用同一批主题时会重复付这笔钱，所以按原文缓存最后几百条向量：2 MB 换掉
# 大部分交互延迟。只缓存成功的向量，空结果不缓存。
_EMBED_CACHE: "OrderedDict[str, list[float]]" = OrderedDict()
_EMBED_CACHE_MAX = 512
_EMBED_LOCK = threading.Lock()


def _embed(embedder, texts: Sequence[str]) -> list[list[float]]:
    """Embed ``texts`` through the cache; the order of the result matches the input."""
    if embedder is None or not texts:
        return []
    missing: list[str] = []
    with _EMBED_LOCK:
        for text in texts:
            if text not in _EMBED_CACHE:
                missing.append(text)
    fresh: dict[str, list[float]] = {}
    if missing:
        vectors = embedder.embed(list(dict.fromkeys(missing)))
        for text, vector in zip(dict.fromkeys(missing), vectors):
            if vector:
                fresh[text] = vector
        with _EMBED_LOCK:
            for text, vector in fresh.items():
                _EMBED_CACHE[text] = vector
                _EMBED_CACHE.move_to_end(text)
            while len(_EMBED_CACHE) > _EMBED_CACHE_MAX:
                _EMBED_CACHE.popitem(last=False)
    with _EMBED_LOCK:
        return [list(_EMBED_CACHE.get(text) or []) for text in texts]


def like_patterns(query: str, tokens: Sequence[str]) -> list[tuple[str, int]]:
    """What the substring channel has to scan for, as ``(pattern, weight)``.

    Two kinds of pattern, and only two, because a scan reads the whole text of a collection:

    * **the whole query** (weight 3, worth one scan whenever it is long enough to be a quote) —
      it is the channel that can say "this sentence is in the corpus verbatim", and that claim
      has to be exact, so it cannot be delegated to the trigram index (which folds case and
      splits on punctuation).
    * **tokens the trigram index cannot serve** — FTS5's trigram tokenizer needs three characters,
      so a 2-character Chinese word (“德性”) has no index entry at all. Everything longer is
      already covered by the BM25 channel as a substring match (`_fts_match` puts every such token
      in quotes), which is why it does not get a scan here.

    German/English queries therefore cost one scan (the quote) instead of four, Chinese queries
    cost one per 2-gram plus the quote, and nothing loses its own channel except the redundant
    one: the same tokens were matched twice, once by scan and once by index.

    A long query (``QUOTE_SCAN_CHARS`` and up) is read as a pasted quote, not as a bag of terms:
    its 2-grams are sentence fragments, and scanning for each of them costs one full collection
    read apiece — measured 10 s for a 22-character Chinese question against 8 collections, where
    the whole-query scan alone answers the only question that matters (is this sentence verbatim
    in the corpus). Short questions keep the 2-gram scans, which is what they exist for.
    """
    patterns: list[tuple[str, int]] = []
    if len(query) >= 4:
        patterns.append((query, 3))
    if len(query) >= QUOTE_SCAN_CHARS:
        return patterns
    patterns.extend((token, 1) for token in tokens
                    if len(_FTS_SAFE.sub(" ", token).strip()) < 3)
    return patterns


def _has_verbatim(conn: sqlite3.Connection, chunk_ids: Sequence[int], needle: str) -> list[int]:
    """Which of ``chunk_ids`` contain ``needle`` verbatim; one query, no corpus scan.

    The full-corpus LIKE for a long excerpt is the single most expensive constant in the search
    path (1.3 s and up, one read of every collection per pattern). A verbatim hit is almost always
    already in the BM25/dense candidates for that excerpt — this checks those candidates on their
    own text, which costs about a millisecond for sixty rows.
    """
    ids = [int(cid) for cid in chunk_ids][:CANDIDATES]
    if not ids or not needle:
        return []
    marks = ",".join("?" * len(ids))
    rows = conn.execute(
        f"SELECT id, text FROM chunks WHERE id IN ({marks})", ids).fetchall()
    return [int(cid) for cid, body in rows if needle in (body or "")]


def like_channel(conn: sqlite3.Connection, db_path: str, query: str, tokens: Sequence[str],
                 collections: Sequence[str], doc_scopes: dict[str, str] | None,
                 limit: int = CANDIDATES, *, titled: bool = False,
                 candidates: Sequence[int] = (), weak_words: bool = False
                 ) -> tuple[dict[int, int], bool]:
    """The substring channel: ``{chunk_id: weight}`` plus whether the whole query matched
    literally.

    One scan per (pattern, collection) instead of one per pattern, and they run in parallel.
    Merging them back is exact rather than approximate: for a given pattern the serial version
    took the ``limit`` earliest matches across all collections ordered by position, and those are
    always a subset of the per-collection earliest matches, so sorting the union by (position,
    id) reproduces the order. The cut is per document (``_rotate_by_doc``, ``LIKE_PER_DOC``):
    position alone lets the first-ingested book take every slot, and document order follows how
    often the book mentions the term, so an index page cannot outrank a book about it. The
    weights are the serial ones: 3 for the whole query (it is evidence, not similarity) and 1 per
    token. Which patterns exist is ``like_patterns``.
    """
    names = list(collections)
    patterns = like_patterns(query, tokens)
    if not names or not patterns:
        return {}, False

    # The whole query is an exact-substring test either way; the trigram index answers it without
    # reading the corpus text, and a hit means the 2-gram scans have nothing left to add. Only a
    # phrase the index cannot serve (shorter than three characters) or one that does not match
    # falls through to the scans below.
    whole = next((pattern for pattern, weight in patterns if weight > 1 and pattern == query), "")
    long_query = bool(whole) and len(query) >= QUOTE_SCAN_CHARS
    if whole and len(_FTS_SAFE.sub(" ", whole).strip()) >= 3:
        # 长引文先看已经融合的候选块：引文真在库里时，它所在的块几乎必然已被 BM25/稠密
        # 通道选进来，逐字比对一步收工。中文长引文以前要付 1.1 s 的 trigram 全库短语扫描，
        # 就是因为这条捷径只对拉丁/西里尔查询生效（见 scratch/retrieval-eval 的 q103）。
        if long_query and os.environ.get("DANTA_LIKE_CANDIDATES", "1") != "0":
            hits = _has_verbatim(conn, candidates, whole)
            if hits:
                return {cid: 3 for cid in hits[:limit]}, True
        # One FTS query over all collections, not one per collection: the trigram phrase scan is
        # the expensive part and the per-collection loop paid it 15 times (measured 5–8 s for a
        # long excerpt). The union of per-collection top-`limit` matches always contains the
        # global top-`limit` by (position, id), so this is the same answer.
        if store.fts_words_ready(conn) and not has_cjk(whole):
            # Word index + instr() re-check: the term lookup finds the candidates, the raw text
            # keeps the "appears verbatim" meaning. A Cyrillic excerpt costs tens of ms instead
            # of a 1 s trigram phrase scan over the whole corpus.
            ids = store.phrase_search_words(conn, whole, names, limit, doc_scopes=doc_scopes)
        else:
            ids = store.phrase_search(conn, whole, names, limit, doc_scopes=doc_scopes)
        if ids:
            return {cid: 3 for cid in ids[:limit]}, True

    # 书名已经对上：这本书的段落已经被 _fuse_titles 钉到最前，再扫 2 字片段只是把同样的
    # 段落找一遍。书名查询正是全库 LIKE 最慢的场景（实测 5–9 s），而这些查询的 top-1 在
    # 没有这条扫描时也不会变（见 scratch/retrieval-eval 的 ann-full* 复评）。
    if titled:
        return {}, False

    # 长引文的全库 LIKE 是 1.3 s 量级的常数项：引文真的逐字在库里时，它所在的块几乎必然已经
    # 出现在 BM25/稠密候选里，所以先只在这些候选的正文上比对一次；都不中就放弃这条通道，不
    # 再去读整个语料。短查询（人名、术语）仍然走下面的全库扫描——那正是它存在的原因。
    # 整句短语（word 索引或 trigram）都没命中：全库 LIKE 也难命中，只有词表里根本没有
    # 这段文本的乱码件例外。中文长引文以前还会在这里再扫一次整句 LIKE，白花 1 s。
    if long_query and not weak_words:
        return {}, False

    tasks = [(pattern, name) for pattern, _ in patterns for name in names]
    found: dict[tuple[str, str], list[tuple[int, int]]] = {}
    if not db_path or len(tasks) == 1:
        for pattern, name in tasks:
            found[(pattern, name)] = store.like_search(conn, pattern, [name], limit,
                                                       doc_scopes=doc_scopes)
    else:
        with ThreadPoolExecutor(max_workers=min(LIKE_WORKERS, len(tasks))) as pool:
            pending = {pool.submit(_like_task, db_path, pattern, name, limit, doc_scopes):
                       (pattern, name) for pattern, name in tasks}
            for future, key in pending.items():
                try:
                    found[key] = future.result()
                except Exception:
                    # Losing a channel to a worker failure would silently change the answer, so
                    # that one scan is retried on the caller's connection instead.
                    pattern, name = key
                    found[key] = store.like_search(conn, pattern, [name], limit,
                                                   doc_scopes=doc_scopes)

    hits: dict[int, int] = {}
    exact = False
    for pattern, weight in patterns:
        merged: list[tuple[int, int]] = []
        for name in names:
            merged.extend((pos, cid) for cid, pos in found.get((pattern, name), ()))
        merged.sort()
        merged = _rotate_by_doc(conn, merged, limit, LIKE_PER_DOC)
        # 'The whole query appears verbatim' is evidence only when it actually matched: a long
        # query that found nothing is not an exact quote, it is a miss.
        if weight > 1 and pattern == query:
            exact = bool(merged)
        for _pos, cid in merged:
            hits[cid] = hits.get(cid, 0) + weight
    # 插入顺序就是通道内的名次（整句命中在前，其余按 _rotate_by_doc 的书序），search() 依赖
    # 这个顺序给 RRF 名次——再按 chunk id 排一次会把「哪本书更贴题」的信息抹掉。
    return hits, exact



def _bm25(conn: sqlite3.Connection, tokens: Sequence[str], collections: Sequence[str], limit: int, *,
          doc_scopes: dict[str, str] | None = None, query: str = "") -> list[tuple[int, float]]:
    """BM25 over the index that fits the query.

    Latin/Cyrillic goes to the word index (unicode61): twelve quoted words cost 1.4-2 s of trigram
    phrase scans but only a few ms of term lookups. CJK has no spaces, so it keeps the trigram
    index - except when a mixed query carries three or more Latin words: those go to the word
    index on their own, and trigram is only consulted when that finds nothing. A mixed
    Chinese/German excerpt used to spend 857 ms trigram-scanning German words that the word
    index answers in tens of ms.
    """
    terms = list(tokens)
    if not store.fts_words_ready(conn):
        match = _fts_match(terms)
        return store.fts_search(conn, match, collections, limit,
                                doc_scopes=doc_scopes) if match else []
    if has_cjk(query):
        latin = [term for term in terms
                 if term.isascii() and len(term) > 2 and term.lower() not in _BM25_STOP]
        if len(latin) < 3:
            match = _fts_match(terms)
            return store.fts_search(conn, match, collections, limit,
                                    doc_scopes=doc_scopes) if match else []
        words = sorted(latin, key=len, reverse=True)[:_BM25_MAX_TERMS]
    else:
        words = terms
    match = _fts_match(words)
    rows = store.fts_words_search(conn, match, collections, limit,
                                  doc_scopes=doc_scopes) if match else []
    if rows or not has_cjk(query):
        return rows
    match = _fts_match(terms)
    return store.fts_search(conn, match, collections, limit, doc_scopes=doc_scopes) if match else []

def tokenise(query: str) -> list[str]:
    """Query terms for the LIKE/BM25 channels. Chinese has no spaces, so a run of Han
    characters is one term; a long run also contributes its 2-grams, because a 6-character
    phrase often appears in a book split across a line break."""
    tokens: list[str] = []
    for raw in _TOKEN_RE.findall(query or ""):
        if len(raw) >= 2:
            tokens.append(raw)
        if len(raw) >= 5 and re.fullmatch(r"[\u4e00-\u9fff]+", raw):
            tokens.extend(raw[i:i + 2] for i in range(0, len(raw) - 1, 2))
    seen: set[str] = set()
    out: list[str] = []
    for token in tokens:
        key = token.lower()
        if key not in seen:
            seen.add(key)
            out.append(token)
    return out


def _fts_match(tokens: Sequence[str]) -> str:
    parts = []
    for token in tokens:
        cleaned = _FTS_SAFE.sub(" ", token).strip()
        if len(cleaned) < 3:
            continue
        parts.append(f'"{cleaned}"')
    return " OR ".join(parts)


# The literal scan is the only channel whose cost is proportional to the corpus text (about 4 s
# on the live library, 605 Russian books plus notes). In auto mode it runs only when it can change
# the answer; ``like_mode: always`` restores the unconditional scan, ``never`` is what
# ``skip_like`` has always meant.
_QUOTE_MARKS = "「」『』“”\"‘’《》〈〉"


def _needs_like_scan(query: str, tokens: Sequence[str], bm25_terms: Sequence[str],
                     candidates: int, top_k: int) -> bool:
    """Whether the substring channel can change this answer (``like_mode: auto``).

    Wanted when the question *is* the literal (quote marks, or a pasted sentence of 20+ chars),
    when no token reached the trigram index at all (a 2-character Chinese term has no index
    entry), or when the indexed channels produced fewer candidates than one page. A short concept
    question answered by BM25 and dense does not pay for a full scan.
    """
    if any(ch in query for ch in _QUOTE_MARKS):
        return True
    if not bm25_terms:
        return True
    if len(query) >= 20:
        return True
    return candidates < max(int(top_k), 1) * 2


# --------------------------------------------------------------------- 书名通道
#
# 库按正文切块建索引，书名只存在 ``docs.title``——``chunks_fts`` 里没有它。于是「书库里有没有
# 《莫洛托夫访谈录》」这种问题，书名是中文、正文是俄文：BM25 和字面扫描零重叠，dense 又常被
# 引用它的中文脚注压过，三路都够不着，模型只好答「没进库」。书名命中是确定性证据，单独成一路。
#
# 分级决定措辞：问句整个出现在书名里、或书名的主标题片段（按 —— : · 等切分后 ≥4 字）出现在
# 问句里，就能说「书库里有一本书」；只有 4 字以上公共片段（「赫鲁晓夫」对《赫鲁晓夫的泥潭》）
# 只写进说明——那种命中若也顶到前面，会把正常的内容问题挤掉。
TITLE_MIN_SEGMENT = 4
TITLE_STRONG_DOCS = 2
# 书名命中时抬这本书的几段：一段常常不够引用，太多又会把别的书挤出 top_k。
TITLE_MAX_ROWS = 2
# 取哪几段：优先「一页正文」大小。epub 前面几块常是目录/Annotation 碎行（每行一个标题），
# 所以按「至少 TITLE_MIN_BODY 字、理想长度 TITLE_PREFERRED_CHARS」挑，再按页序排。
TITLE_MIN_BODY = 400
TITLE_PREFERRED_CHARS = 1200
TITLE_SEGMENT_RE = re.compile(r"[—–\-:：·・,，;；/|]+")
_TITLE_SQUASH_RE = re.compile(r"[^0-9A-Za-z\u0400-\u04ff\u4e00-\u9fff]+")


def _squash_title(text: str) -> str:
    """书名比较用：去掉空白与标点（《》——·），只留字母、数字与汉字。"""
    return _TITLE_SQUASH_RE.sub("", text or "").lower()


def _segment_ok(segment: str) -> bool:
    """主标题片段至少要有两个汉字。否则 "1938" 这种年份片段会命中任何同年的论文，
    把真正的内容命中用书名加成挤下去（2026-10-22 实测：30 条评测里 15 次误命中）。
    纯数字片段只保留 6 位以上（"19471950" 这类年段），且必须整段出现在问句里。"""
    cjk = sum(1 for ch in segment if "一" <= ch <= "鿿")
    return cjk >= 3


def _title_segments(title: str) -> list[str]:
    """书名的主标题片段：``莫洛托夫访谈录——同莫洛托夫的140次谈话`` -> 两段。"""
    return [part for part in (_squash_title(chunk) for chunk in TITLE_SEGMENT_RE.split(title or ""))
            if len(part) >= TITLE_MIN_SEGMENT and _segment_ok(part)]


def _common_cjk_span(query: str, title: str) -> int:
    """问句与书名最长的中文公共连续片段（中文没有空格，只能滑窗找）。"""
    best = 0
    for run in re.findall(r"[\u4e00-\u9fff]+", query or ""):
        for start in range(0, max(0, len(run) - TITLE_MIN_SEGMENT + 1)):
            pos = title.find(run[start:start + TITLE_MIN_SEGMENT])
            if pos < 0:
                continue
            length = TITLE_MIN_SEGMENT
            while (pos + length < len(title) and start + length < len(run)
                   and title[pos + length] == run[start + length]):
                length += 1
            best = max(best, length)
    return best


def _title_reason(query: str, title: str) -> str:
    """``full`` / ``segment`` / ``part`` / ``weak`` / ``''``。前三种表示「书库里有一本书」。"""
    q = _squash_title(query)
    t = _squash_title(title)
    if not q or not t:
        return ""
    if len(q) >= 5 and q in t:
        return "full"
    # 主标题片段出现在问句里：「引用莫洛托夫访谈录的内容，论述……」问的就是这本书。
    for segment in _title_segments(title):
        if segment in q:
            return "segment"
    if len(t) >= TITLE_MIN_SEGMENT and t in q:
        return "full"
    if len(q) >= TITLE_MIN_SEGMENT and q in t:
        return "part"
    if _common_cjk_span(query, title) >= TITLE_MIN_SEGMENT:
        return "weak"
    words = [word.lower() for word in re.findall(r"[\u0400-\u04ffA-Za-z0-9]{3,}", query or "")]
    overlap = [word for word in words if word in t]
    if len(overlap) >= 2 and sum(len(word) for word in overlap) >= 6:
        return "weak"
    return ""


def title_matches(conn: sqlite3.Connection, query: str, collections: Iterable[str], *,
                  doc_scopes: dict[str, str] | None = None,
                  limit: int = TITLE_STRONG_DOCS) -> list[dict]:
    """书名与问句匹配的文档，强命中在前。``doc_scopes`` 与内容检索同一套限制。

    一次 SELECT 全 `docs` 表（线上 2 千行）后在 Python 里比，比逐书 LIKE 少一趟往返，也
    不受「书名里有 —— 与空格」影响。弱命中只在没有强命中时给一条，供说明用。
    """
    names = list(collections)
    if not names or not (query or "").strip():
        return []
    sql = ("SELECT id, collection, title, pages, chars FROM docs WHERE collection IN (%s)"
           % ",".join("?" * len(names)))
    args: list = list(names)
    if doc_scopes:
        parts = ["(collection <> ? OR lower(source) = ?)" for _ in doc_scopes]
        for name, source in doc_scopes.items():
            args += [name, str(source).lower()]
        if parts:
            sql += " AND (" + " AND ".join(parts) + ")"
    strong: list[dict] = []
    weak: list[dict] = []
    for row in conn.execute(sql, args):
        reason = _title_reason(query, str(row["title"] or ""))
        if not reason:
            continue
        item = {"doc_id": int(row["id"]), "title": str(row["title"] or ""),
                "collection": str(row["collection"] or ""), "pages": int(row["pages"] or 0),
                "chars": int(row["chars"] or 0), "reason": reason,
                "matched": (query or "").strip()[:40]}
        (strong if reason != "weak" else weak).append(item)
    # 书名短的更像「被问到的书名」：问句里的书名片段 6 字对上 24 字全名时，主标题优先。
    strong.sort(key=lambda item: (len(_squash_title(item["title"])), item["doc_id"]))
    weak.sort(key=lambda item: (-_common_cjk_span(query, item["title"]), item["doc_id"]))
    return strong[:limit] + (weak[:1] if not strong else [])


def _title_pick_rows(conn: sqlite3.Connection, doc_id: int) -> list[sqlite3.Row]:
    """书名命中的书上取给模型看的段落（最多 ``TITLE_MAX_ROWS`` 段，按页序）。

    不能只抬「这本书已经进了融合结果的块」：书名问句往往同时把这本书的几十块都带进来
    （dense 对译名有模糊匹配），全部抬上去等于把 top_k 让给一本书。也不能只取第一块：
    epub 前几块是目录和 Annotation 碎行，每行一个标题。所以挑一页正文大小的块。
    """
    select = ("SELECT c.*, d.title AS title, d.source_type AS source_type, d.source AS source "
              "FROM chunks c JOIN docs d ON d.id = c.doc_id ")
    rows = conn.execute(
        select + "WHERE c.doc_id = ? AND c.chars >= ? "
        "ORDER BY CASE WHEN c.chars > ? THEN ? ELSE c.chars END DESC, c.ordinal ASC LIMIT ?",
        (int(doc_id), TITLE_MIN_BODY, TITLE_PREFERRED_CHARS, TITLE_PREFERRED_CHARS,
         TITLE_MAX_ROWS * 3)).fetchall()
    if not rows:
        rows = conn.execute(
            select + "WHERE c.doc_id = ? ORDER BY c.chars DESC, c.ordinal ASC LIMIT ?",
            (int(doc_id), TITLE_MAX_ROWS)).fetchall()
    return sorted(rows[:TITLE_MAX_ROWS], key=lambda row: int(row["ordinal"]))


def _fuse_titles(conn: sqlite3.Connection, items: Sequence[dict],
                 scores: dict[int, float]) -> set[int]:
    """把书名命中的书的段落顶到最前（加成见 TITLE_BONUS），返回这些块 id 供重排后钉住。"""
    pinned: set[int] = set()
    base = max(scores.values(), default=0.0)
    for rank, item in enumerate(items):
        if item.get("reason") == "weak":
            continue
        bonus = TITLE_BONUS + (0.01 if item.get("reason") == "segment" else 0.0)
        for row in _title_pick_rows(conn, int(item["doc_id"])):
            chunk_id = int(row["id"])
            scores[chunk_id] = base + bonus - rank * 0.001
            pinned.add(chunk_id)
    return pinned


# --------------------------------------------------------------------- 书目通道
#
# 「有哪些关于尼采的书」的答案在 ``docs.title`` 里，不在任何一段正文里：库按正文切块建索引，
# 书名只存在 docs 表。2 字主题词（「尼采」）进不了 trigram FTS（见 ``_fts_match`` 的 3 字下限），
# 于是检索永远只能返回正文里提这个词最多的那一两本书。这一路沿用面板搜索的语义
# （``library._matches``：标题子串匹配），把书名对上的文档作为一条独立结论交给渲染层，
# 不参与 chunk 排序——18 本书的段落会把 top_k 全占掉。
CATALOG_MAX_DOCS = 200
CATALOG_MAX_TERM = 8
# 切词用的分隔符：标点/空白、疑问与口语套话、以及「A与B」这类并列连接词。「与和及或的」只在
# 两个汉字之间才算分隔（避免把「和平」拆成「和」）。
_CATALOG_SPLIT_RE = re.compile(
    r"[\s，,。、；;：:？?！!「」『』“”\"'《》〈〉()（）]+"
    r"|有哪些|哪些|什么|关于|的书|相关|介绍|一下|推荐|请问|是什么|能不能"
    r"|(?<=[\u4e00-\u9fff])(?:与|和|及|或|的)(?=[\u4e00-\u9fff])")
# 段尾这些字大多是问句的谓语/助词，不是书名的一部分（「查拉图斯特拉说」→「查拉图斯特拉」）。
_CATALOG_TRIM = set("说的是讲谈写吗呢吧啊呀了的")
# 列书问句：答案就是书名清单，逐书取段要排到融合排序前面（见 _merge_book_hits 的 books_first）。
_CATALOG_INTENT_RE = re.compile(r"有哪些|哪些|哪几本|什么书|书目|都有哪些")


def _catalog_terms(query: str) -> list[str]:
    """书目匹配用的词：问句切段后 2–8 字的纯中文段（去重保序）。

    段尾的口语/动词成分（「查拉图斯特拉说的是什么」里的「说」）会把主题词拼成一个书名里
    不存在的片段，所以逐字剥掉，直到剩下能独立成词的长度（2 字）为主。
    """
    terms: list[str] = []
    for raw in _CATALOG_SPLIT_RE.split(query or ""):
        term = _squash_title(raw)
        while len(term) > 2 and term[-1] in _CATALOG_TRIM:
            term = term[:-1]
        if 2 <= len(term) <= CATALOG_MAX_TERM and re.fullmatch(r"[\u4e00-\u9fff]+", term):
            terms.append(term)
    return list(dict.fromkeys(terms))


def catalog_matches(conn: sqlite3.Connection, query: str, collections: Iterable[str], *,
                    doc_scopes: dict[str, str] | None = None,
                    ) -> tuple[list[dict], int, list[str]]:
    """书名含问句主题词的文档，``(本页清单, 命中总数, 实际用到的词)``。

    和 ``title_matches`` 一样一次 SELECT 全 ``docs`` 表（线上 2 千行），区别是门槛低到 2 个
    汉字：这一路只写给渲染层当「库里有这些书」的清单，不参与排序，所以宁可多列，也不能像
    书名通道那样要求 4 字——那正是「尼采」查不到 18 本书的原因。清单超过 ``CATALOG_MAX_DOCS``
    时只报总数。

    多个词时只用问句里的第一个当主题词：「关于尼采的研究」还会切出「研究」，而「研究」能
    命中《相关性研究史》《天文学大成研究》，并集把 18 本撑到 53 本，通知就变成误导。
    """
    names = list(collections)
    terms = _catalog_terms(query)
    if not names or not terms:
        return [], 0, []
    keep = terms[:1]
    sql = ("SELECT id, collection, title FROM docs WHERE collection IN (%s)"
           % ",".join("?" * len(names)))
    args: list = list(names)
    if doc_scopes:
        parts = ["(collection <> ? OR lower(source) = ?)" for _ in doc_scopes]
        for name, source in doc_scopes.items():
            args += [name, str(source).lower()]
        sql += " AND (" + " AND ".join(parts) + ")"
    matched: list[dict] = []
    for row in conn.execute(sql, args):
        squashed = _squash_title(str(row["title"] or ""))
        hit = [term for term in keep if term in squashed]
        if not hit:
            continue
        matched.append({
            "doc_id": int(row["id"]), "title": str(row["title"] or ""),
            "collection": str(row["collection"] or ""),
            "matched": max(hit, key=len), "rank": max(len(term) for term in hit),
        })
    # 同长度时短书名优先，标题短的那本通常就是主题本身。
    matched.sort(key=lambda item: (-item["rank"], len(_squash_title(item["title"])), item["doc_id"]))
    return matched[:CATALOG_MAX_DOCS], len(matched), keep


def _chunk_docs(conn: sqlite3.Connection, chunk_ids: Iterable[int]) -> dict[int, int]:
    """块 -> 文档 id（配额与字面通道轮转用；只读两列，不取正文）。"""
    ids = [int(cid) for cid in chunk_ids]
    out: dict[int, int] = {}
    for start in range(0, len(ids), 500):
        part = ids[start:start + 500]
        rows = conn.execute(
            "SELECT id, doc_id FROM chunks WHERE id IN (%s)" % ",".join("?" * len(part)),
            part).fetchall()
        for row in rows:
            out[int(row["id"])] = int(row["doc_id"])
    return out


def _limit_per_doc(conn: sqlite3.Connection, ordered_ids: Sequence[int], limit: int,
                   quota: int, *, pinned: set[int] = frozenset()) -> list[int]:
    """按融合顺序取 ``limit`` 个块，每本书最多 ``quota`` 条（``pinned`` 里的书名命中块不限）。

    在 ``chunks_by_id`` 之前做，所以后面读正文、去重、重排都只处理真正会返回的书；同一本书
    的第二块让位给下一本书的第一块——k 条命中覆盖 k 本书，正是「库里有几本」要的答案。
    """
    docs = _chunk_docs(conn, ordered_ids)
    kept: list[int] = []
    count: dict[int, int] = {}
    for cid in ordered_ids:
        doc_id = docs.get(int(cid))
        if doc_id is None:
            continue
        if cid in pinned:
            if cid not in kept:
                kept.append(cid)
            continue
        if count.get(doc_id, 0) >= quota:
            continue
        count[doc_id] = count.get(doc_id, 0) + 1
        kept.append(cid)
        if len(kept) >= limit:
            break
    return kept


def _rotate_by_doc(conn: sqlite3.Connection, rows: Sequence[tuple[int, int]], limit: int,
                   per_doc: int) -> list[tuple[int, int]]:
    """把字面命中按书分组、按书限流后再取前 ``limit`` 条。

    ``ORDER BY instr(text, …), id`` 让最早入库那本书的 60 条命中排在最前，其余书一条都进不了
    候选（尼采实测：全库 1950 条命中 / 105 本，通道只给出 1 本）。按书限流后候选来自不同的书。

    书与书之间的顺序按「这本书里命中几次」降序、再按首次出现位置、再按 doc_id：只看位置时，
    一本词典的人名索引里第一次出现的位置（pos=1）和一本尼采专著正文里的位置一样靠前，排序退化
    成 chunk id，最老入库的书反而排第一（实测「尼采」的第一条是《第一哲学沉思集》的人名索引）。
    同一本书内部仍按出现位置排序，「引文在书里靠前」的含义不变。
    """
    if not rows:
        return []
    docs = _chunk_docs(conn, [cid for _pos, cid in rows])
    groups: dict[int, list[tuple[int, int]]] = {}
    for pos, cid in rows:
        doc_id = docs.get(cid)
        if doc_id is None:
            continue
        groups.setdefault(doc_id, []).append((pos, cid))
    for group in groups.values():
        group.sort()
    order = sorted(groups, key=lambda doc_id: (-len(groups[doc_id]), groups[doc_id][0][0], doc_id))
    picked: list[tuple[int, int]] = []
    for doc_id in order:
        picked.extend(groups[doc_id][:per_doc])
        if len(picked) >= limit:
            break
    return picked[:limit]


def _doc_vectors(conn: sqlite3.Connection, ids: Sequence[int], dim: int, precision: str):
    """这些块的 ``(chunk ids, 向量矩阵)``，向量从打包的 slab 行里切出来。

    ``chunks.vec16`` 是向量迁移前的遗留列（本库 93 万行全为 NULL），向量按每行约 64 条打包在
    ``vec_slabs`` 与 ``vec16_slabs`` 里；``store.vector_pairs`` 是按块 id 取向量的唯一入口。
    """
    import numpy as np

    pairs = store.vector_pairs(conn, ids, precision=precision)
    width = int(dim) * (2 if precision == "fp16" else 4)
    kept = [(cid, blob) for cid, blob in pairs if blob and len(blob) == width]
    if not kept:
        return None
    raw = np.frombuffer(b"".join(blob for _cid, blob in kept),
                        dtype="<f2" if precision == "fp16" else "<f4")
    if raw.size != len(kept) * int(dim):
        return None
    return [int(cid) for cid, _blob in kept], raw.reshape(len(kept), int(dim)).astype("float32")


_BACK_MARKERS = ("Literaturverzeichnis", "参考文献", "引用文献", "人名索引", "译名对照", "主题索引",
                 "缩写表", "索引", "参考书目")
_BACK_YEAR_RE = re.compile(r"(?:1[6-9]|20)\d{2}")
_BACK_CITE_RE = re.compile(r"(?:19|20)\d{2}[.,]")
_BACK_PAGE_LINE_RE = re.compile(r"(?m)^\s*\d{1,4}\s*$")
_BACK_PAGE_RE = re.compile(r"(?:S\.\s*\d+|pp?\.\s*\d+|\d{1,4}\s*页)")
_BACK_DASH_RE = re.compile(r"\s[–—-]\s")
_BACK_AUTHOR_RE = re.compile(r"\b[A-ZÄÖÜ][a-zäöüß]{2,},\s+(?:[A-ZÄÖÜ]\.\s*)?[A-ZÄÖÜ][a-zäöüß]{2,}")
_BACK_NAME_NUM_RE = re.compile(r"\b[A-ZÄÖÜ][\wäöüß'’\-]{2,},\s*[A-ZÄÖÜ][\wäöüß'’\-]*\s+\d{1,4}\b")
_BACK_DIGIT_RE = re.compile(r"\b\d{1,4}\b")


def _is_backmatter(text: str) -> bool:
    """这一段是不是书末的后置页（参考文献、人名索引、词典条目页）？

    这些页会把主题词重复几十次，所以在向量空间里很贴近任何与主题相关的问句——书内取段如果只看
    余弦，尼采 k=8 的八条里有五条是参考文献或人名索引。判定只认结构证据，不认「像不像正文」：
    标记词、年份/页码密度、作者-年份的条目串、人名后跟页码的索引行。实测把这些页换成同书的正文段，
    余弦平均只差 0.013（最大 0.035），所以换掉它们几乎不损失相关性。
    """
    if not text:
        return False
    if any(marker in text for marker in _BACK_MARKERS):
        return True
    years = len(_BACK_YEAR_RE.findall(text))
    cites = len(_BACK_CITE_RE.findall(text))
    pages = len(_BACK_PAGE_RE.findall(text))
    page_lines = len(_BACK_PAGE_LINE_RE.findall(text))
    angles = text.count("《")
    dashes = len(_BACK_DASH_RE.findall(text))
    digits = len(_BACK_DIGIT_RE.findall(text))
    if years >= 6 and (pages >= 3 or angles >= 4):
        return True
    if cites >= 4:
        return True
    if text.count("载于") >= 3:
        return True
    if page_lines >= 4 and dashes >= 3:
        return True
    if dashes >= 10 and angles <= 1 and len(text) < 1500:
        return True
    if len(_BACK_NAME_NUM_RE.findall(text)) >= 3:
        return True
    if len(_BACK_AUTHOR_RE.findall(text)) >= 2 and years >= 4:
        return True
    if years >= 4 and digits >= 10 and len(text) < 600:
        return True
    return False


def _drop_backmatter(conn: sqlite3.Connection, hits: Sequence[Hit]) -> list[Hit]:
    """去掉后置页命中，返回剩下的；全被去掉时返回空列表，调用方保留原状。

    只给逐书取段用：普通检索里这些页往往正是引用密集的正文段落，全局降权会误伤（实测 golden
    recall@5 0.981→0.952）。主题问句不一样——问「尼采」时排第一的是《尼采手册》的图片来源页，
    它挤掉的是同一本书真正的正文。
    """
    if len(hits) <= 1:
        return list(hits)
    doc_ids = sorted({hit.doc_id for hit in hits})
    marks = ",".join("?" * len(doc_ids))
    last = dict(conn.execute(
        f"SELECT doc_id, MAX(ordinal) FROM chunks WHERE doc_id IN ({marks}) GROUP BY doc_id",
        doc_ids).fetchall())
    kept: list[Hit] = []
    for hit in hits:
        if _is_backmatter(hit.text):
            continue
        tail = int(last.get(hit.doc_id) or 0)
        if tail >= 20 and hit.ordinal >= 0.9 * tail:
            continue
        kept.append(hit)
    return kept


def _book_pass(conn: sqlite3.Connection, vector: Sequence[float], items: Sequence[dict], *,
               dim: int, precision: str = "fp16",
               limit_docs: int = BOOK_PASS_DOCS) -> list[Hit]:
    """从书目命中的每本书里取一段最贴近问句的正文。

    融合排序回答的是「哪一段」，一部给每个提到的人都建了索引页的工具书会赢下这场比赛；书目
    告诉我们问句是在说哪几本书，于是这里直接读这些书的向量（slab 行切出，见 ``_doc_vectors``），
    每本留一条。调用方把它接在最强融合命中之后：一条最相关的段落，加上其余每本书各一段，而不是
    同一本书的八条论证。

    每本挑的是「余弦最高且不是后置页」的那段（``_is_backmatter``，外加书末 10% 的兜底）：参考文献
    和索引页在向量空间里总是最贴近主题问句，但它们回答不了问题；同书的正文段落余弦只低一点点。
    索引页的版式千变万化（德文的人名索引只有名字和页码），纯文本判据漏得多，而它们都在全书最后
    一成里——所以尾声段也跳过，找不到干净段落时再退回。
    """
    if not items or int(dim) <= 0:
        return []
    doc_ids = [int(item["doc_id"]) for item in items][:limit_docs]
    if not doc_ids:
        return []
    import numpy as np

    query = np.asarray(vector, dtype="float32")
    query_norm = float(np.linalg.norm(query))
    if not np.isfinite(query_norm) or query_norm <= 0:
        return []
    query = query / np.float32(query_norm)

    marks = ",".join("?" * len(doc_ids))
    rows = conn.execute(
        f"SELECT id, doc_id, ordinal FROM chunks WHERE doc_id IN ({marks})", doc_ids).fetchall()
    by_doc: dict[int, list[int]] = {}
    ordinal_of: dict[int, int] = {}
    last_ordinal: dict[int, int] = {}
    for cid, doc_id, ordinal in rows:
        cid, doc_id, ordinal = int(cid), int(doc_id), int(ordinal)
        by_doc.setdefault(doc_id, []).append(cid)
        ordinal_of[cid] = ordinal
        last_ordinal[doc_id] = max(last_ordinal.get(doc_id, 0), ordinal)

    scored: dict[int, tuple[list[int], list[float]]] = {}
    for doc_id, ids in by_doc.items():
        packed = _doc_vectors(conn, ids, int(dim), precision)
        if packed is None and precision != "fp32":
            packed = _doc_vectors(conn, ids, int(dim), "fp32")
        if packed is None:
            continue
        chunk_ids, matrix = packed
        norms = np.linalg.norm(matrix, axis=1)
        norms[norms == 0] = 1.0
        scores = (matrix @ query) / norms
        scored[doc_id] = ([int(cid) for cid in chunk_ids], [float(score) for score in scores])
    if not scored:
        return []

    best: dict[int, tuple[float, int]] = {}

    def _pick(doc_id: int, order: list[int], ids: list[int], *,
              skip_tail: bool) -> int:
        """按分数从高到低找第一条可用段落，正文按 32 条一批取，别把整本书的正文都读进来。"""
        tail_start = 0.9 * last_ordinal.get(doc_id, 0)
        has_tail = last_ordinal.get(doc_id, 0) >= 20
        for start in range(0, len(order), 32):
            batch = order[start:start + 32]
            rows = store.chunks_by_id(conn, [ids[index] for index in batch])
            for index in batch:
                row = rows.get(ids[index])
                text = str(row["text"] or "") if row is not None else ""
                if _is_backmatter(text):
                    continue
                if skip_tail and has_tail and ordinal_of.get(ids[index], 0) >= tail_start:
                    continue
                return index
        return -1

    for doc_id, (ids, scores) in scored.items():
        order = sorted(range(len(ids)), key=lambda index: -scores[index])
        chosen = _pick(doc_id, order, ids, skip_tail=True)
        if chosen < 0:
            chosen = _pick(doc_id, order, ids, skip_tail=False)
        if chosen < 0:
            chosen = order[0]
        best[doc_id] = (scores[chosen], ids[chosen])
    chunk_rows = store.chunks_by_id(conn, [cid for _score, cid in best.values()])
    hits: list[Hit] = []
    for doc_id, (cosine, cid) in best.items():
        row = chunk_rows.get(cid)
        if row is None:
            continue
        hits.append(Hit(
            chunk_id=cid, doc_id=doc_id, collection=str(row["collection"]),
            ordinal=int(row["ordinal"]), page=row["page"], label=str(row["label"] or ""),
            text=str(row["text"]), score=cosine, title=str(row["title"]),
            source_type=str(row["source_type"] or ""),
        ))
    hits.sort(key=lambda hit: -hit.score)
    return hits


def _merge_book_hits(hits: list[Hit], book_hits: list[Hit], top_k: int,
                     pinned: frozenset[int] | set[int] = frozenset(),
                     books_first: bool = False) -> list[Hit]:
    """书名钉住的段与最强融合命中保留在前，然后书目里的书各出一条，最后用剩余命中补满。

    每本书一条（``doc_quota`` 语义）、不重复文档：这一路为的是覆盖面。没有它时 k=8 的八个位置
    被融合排序恰好喜欢的八本书占掉——手册的索引页、甚至与主题无关的工具书——而书目录入的那几
    本书一段正文都进不来。书名命中的段是确定性证据（问句就是书名），所以先于逐书取段保留，
    哪怕它来自同一本书。

    ``books_first`` 给「有哪些关于 X 的书」这类列书问句：问句的目的是书名清单，先把书目里的
    书各取一段摆出来，融合排序的第一条（常是无关的工具书词条）退到后面。
    """
    merged: list[Hit] = []
    taken_docs: set[int] = set()
    taken_ids: set[int] = set()

    def take(hit: Hit) -> None:
        merged.append(hit)
        taken_docs.add(hit.doc_id)
        taken_ids.add(hit.chunk_id)

    def add_book_hits() -> None:
        for hit in book_hits:
            if len(merged) >= top_k:
                return
            if hit.doc_id in taken_docs or hit.chunk_id in taken_ids:
                continue
            take(hit)

    def add_fused_hits() -> None:
        for hit in hits:
            if len(merged) >= top_k:
                return
            if hit.doc_id in taken_docs or hit.chunk_id in taken_ids:
                continue
            take(hit)

    if hits and not books_first:
        take(hits[0])
    for hit in hits:
        if len(merged) >= top_k:
            break
        if hit.chunk_id in pinned and hit.chunk_id not in taken_ids:
            take(hit)
    add_book_hits()
    add_fused_hits()
    return merged


def search(conn: sqlite3.Connection, query: str, *, collections: Iterable[str], embedder=None,
           top_k: int = 6, dim: int = 0, db_path: str = "",
           doc_scopes: dict[str, str] | None = None,
           precision: str = "fp32", defer_rebuild: bool = False,
           skip_like: bool = False, reranker=None, rerank_candidates: int = 0,
           rerank_skip_exact_quote: bool = True, rerank_doc_level: bool = False,
           like_mode: str = "auto", variants: Sequence[str] = (),
           cold_wait_seconds: float = 0.0, doc_aggregate: bool | None = None,
           doc_quota: int | None = None, book_pass: bool = False,
           matrix_cache_bytes: int | None = None,
           route: bool = False, route_top: int = 0, route_chunk_budget: int = 0,
           ann: bool = False, ann_candidates: int = 0) -> SearchResult:
    """``doc_scopes`` maps a collection to a required ``docs.source`` value (see
    ``store.doc_scope_sql``). It is the only per-chat restriction: two groups share the notes
    collection, so filtering by collection alone would show one group the other's notes.

    ``defer_rebuild`` is for interactive callers only: a scope whose matrix needs a full read is
    answered from the keyword channels this round, the scope is dropped, and the caller is
    expected to warm it in the background. ``cold_wait_seconds`` softens that for the first query
    after a process start: if a warm-up for this exact scope is already in flight, the caller waits
    up to that many seconds and then retries with the dense channel. The CLI and doctor keep the
    default (False) and block for the complete result.

    ``skip_like`` drops the literal-substring channel. It is the slow one — a full LIKE scan per
    (pattern, collection), measured 4.1 s of a 5.9 s search on the reading group — so a caller that
    runs several searches in a row for one answer (kb_factcheck runs one per claim) turns it off
    rather than paying 4 s per claim. Dense and BM25 still run; ``exact_quote`` stays False because
    that flag is exactly what the skipped channel would have set.

    ``reranker`` (anything with ``rerank(query, texts) -> list[float]``) reorders the fused
    candidates before truncation. It widens the candidate pool because its value is picking a
    better top-k out of a larger shortlist, not reshuffling only k items. An exact quote stays
    pinned: a literal hit is evidence, not similarity, so a cross-encoder must not demote it
    (``rerank_skip_exact_quote``); a reranker failure is a note, never an error.

    ``matrix_cache_bytes`` overrides the resident-matrix budget for this call (kb config
    ``matrix_cache_bytes``); None keeps whatever the cache already has.

    ``route`` turns on collection routing (``router.py``): when an index exists, the query vector
    is compared with the per-collection centroids and only the best few collections (within
    ``route_chunk_budget`` chunks) are scored densely. BM25, the literal channel and title matching
    keep the full scope, so a routing miss costs recall at the margin rather than deleting the
    answer. ``route_top`` / ``route_chunk_budget`` override the config defaults; 0 keeps them.

    ``doc_quota`` caps how many hits one document may take (kb config ``doc_quota``; None keeps
    ``DOC_QUOTA``, 0 disables the cap). Without it a book that repeats the query word fills the
    whole answer: ``top_k=6`` for "尼采" returned six chunks of 《尼采手册》. The cap is applied to
    the fused order before the rows are read, so k hits cover k books; neighbouring paragraphs of
    the same book stay reachable through kb_read. It also deepens each channel up to
    ``DOC_QUOTA_CANDIDATES``, because 60 fused candidates may contain only a handful of books.

    ``book_pass`` fills the answer with the books the catalog channel matched instead of whichever
    books the fused ranking happened to like: when at least ``BOOK_PASS_MIN_DOCS`` books match the
    query in their title, the best chunk of every such book (by cosine, vectors read from the packed
    slab rows through ``store.vector_pairs``) follows the strongest fused hit — or leads the answer
    when the question asks for a list of books (有哪些关于 X 的书) — one chunk per book and no
    repeated document. Segments pinned by the title channel stay in front of it. It is off by
    default because it costs one vector read per matched book (8 books ≈ 16 MB, 0.1–0.3 s) and
    trades the tail of the fused order for breadth; it is skipped for exact quotes."""
    query = (query or "").strip()
    names = list(collections)
    _MATRIX.set_budget(matrix_cache_bytes)
    result = SearchResult()
    if not query or not names:
        return result
    mode = str(like_mode or "auto").strip().lower()
    if mode not in ("auto", "always", "never"):
        mode = "auto"
    if skip_like:
        mode = "never"
    quota = DOC_QUOTA if doc_quota is None else max(0, int(doc_quota))
    # 配额要求每本书一条，60 条候选里凑不出 k 本书，所以按 k 加深每一路；上限挡住大 k 的读放大。
    depth = (CANDIDATES if quota <= 0
             else max(CANDIDATES, min(DOC_QUOTA_CANDIDATES, top_k * 16)))
    extra = [str(v).strip() for v in (variants or ())
             if str(v or "").strip() and str(v).strip() != query][:4]

    tokens = tokenise(query)
    ranked: dict[str, list[int]] = {}
    seen: dict[str, set[int]] = {}
    scores: dict[int, float] = {}
    started_at = time.perf_counter()
    timings: dict[str, float] = {}

    def mark(key: str, since: float) -> float:
        """Record one phase in milliseconds and return the new start point."""
        now = time.perf_counter()
        timings[key] = round((now - since) * 1000, 1)
        return now

    # ---- routing: narrow the *dense* scope before touching the matrix. The keyword channels
    # below keep `names` (the full scope), so a miss costs recall rather than the answer.
    dense_names = names
    route_info: dict = {}
    route_vector = None
    query_vectors: list = []
    if route and embedder is not None and dim > 0 and len(names) > 1 and db_path:
        from . import router as router_mod

        loaded = router_mod.load(db_path, dim)
        if loaded is None:
            route_info = {"mode": "all", "reason": "没有路由索引"}
        else:
            index, centroids, index_names = loaded
            try:
                route_vector = _embed(embedder, [query])[0]
            except Exception as exc:
                route_vector = None
                result.notes.append(f"route: 查询嵌入不可用，本轮不路由（{exc}）")
            if route_vector is not None:
                picked, info = router_mod.route(
                    index, centroids, index_names, route_vector, names,
                    top=int(route_top or router_mod.DEFAULT_TOP),
                    chunk_budget=int(route_chunk_budget or router_mod.DEFAULT_CHUNK_BUDGET))
                if info.get("mode") == "routed":
                    dense_names = picked
                route_info = info
    result.route = route_info
    phase = mark("route", started_at)

    def fuse(channel: str, ids: Iterable[int], weight: float) -> None:
        if not ids:
            return
        bucket = ranked.setdefault(channel, [])
        known = seen.setdefault(channel, set())
        for rank, cid in enumerate(ids, start=1):
            scores[cid] = scores.get(cid, 0.0) + weight / (RRF_K + rank)
            if cid not in known:
                known.add(cid)
                bucket.append(cid)

    # ---- channel 1: BM25 (the question and every translated variant). Latin/Cyrillic queries
    # go to the word index: twelve quoted words on the trigram index cost 1.4–2 s of phrase
    # scans, the same twelve on unicode61 are term lookups. CJK keeps trigram (there are no
    # spaces to split on), and a library without the word index falls back automatically.
    bm25_tokens = _bm25_tokens(query, tokens)
    word_rows = 0
    if bm25_tokens:
        rows = _bm25(conn, bm25_tokens, names, depth, doc_scopes=doc_scopes, query=query)
        word_rows = len(rows)
        fuse("bm25", [cid for cid, _ in rows], BM25_WEIGHT)
    for variant in extra:
        variant_tokens = _bm25_tokens(variant, tokenise(variant))
        if not variant_tokens:
            continue
        rows = _bm25(conn, variant_tokens, names, depth, doc_scopes=doc_scopes, query=variant)
        fuse("bm25", [cid for cid, _ in rows], BM25_WEIGHT * VARIANT_WEIGHT)
    phase = mark("bm25", phase)

    # ---- channel 2: dense (one embedding call for the question and its variants)
    # ---- ANN sidecar first: it covers every chunk in the library (120 MB of sign bits for
    # 940k chunks), so the dense channel no longer has to assemble or read the 1.9 GB fp16
    # matrix. ``dense_names`` still applies: within a routed scope only those rows are scored.
    ann_ok = False
    if embedder is not None and dim > 0 and ann and db_path and not doc_scopes:
        from . import ann as ann_mod

        ann_index = ann_mod.load(db_path, dim)
        if ann_index is not None:
            queries = [query] + extra
            try:
                if route_vector is None:
                    vectors = _embed(embedder, queries)
                else:
                    vectors = [route_vector] + (_embed(embedder, extra) if extra else [])
            except Exception as exc:
                result.notes.append(f"dense: 嵌入不可用，本轮只用关键词检索（{exc}）")
                vectors = []
            if vectors and len(vectors) == len(queries):
                query_vectors = vectors
                for position, vector in enumerate(vectors):
                    if not vector or len(vector) != dim:
                        continue
                    try:
                        rows = ann_mod.search_rows(
                            ann_index, vector, allowed=dense_names,
                            k=int(ann_candidates or ann_mod.DEFAULT_CANDIDATES))
                        dense_ids = [cid for cid, _score in ann_mod.rescore_rows(
                            ann_index, rows, vector)][:depth]
                    except Exception as exc:
                        result.notes.append(f"dense: ANN 索引查询失败，本轮退回矩阵（{exc}）")
                        break
                    weight = DENSE_WEIGHT if position == 0 else DENSE_WEIGHT * VARIANT_WEIGHT
                    if dense_ids:
                        fuse("dense", dense_ids, weight)
                        ann_ok = True

    if embedder is not None and dim > 0 and not ann_ok:
        # The cache lookup comes first: on a cold scope there is no dense channel this round, so
        # the query vector (a first bge-m3 call can itself take seconds) is not worth computing.
        entry = _MATRIX.get(conn, db_path, dense_names, dim, doc_scopes=doc_scopes,
                            precision=precision, defer_rebuild=defer_rebuild)
        if entry is None and cold_wait_seconds > 0:
            # Start the read if nothing is running for this scope (a DM scope, or any group not
            # listed in warm_groups, has no prewarm thread), then wait for it. Starting it here
            # rather than only waiting matters: otherwise the first query of an unwarmed scope
            # still degrades even though the user is waiting anyway.
            warm_up(db_path, dense_names, dim, precision=precision, doc_scopes=doc_scopes, delay=0.0)
            if wait_for_warm(db_path, dense_names, dim, precision=precision, doc_scopes=doc_scopes,
                             timeout=cold_wait_seconds):
                entry = _MATRIX.get(conn, db_path, dense_names, dim, doc_scopes=doc_scopes,
                                    precision=precision, defer_rebuild=defer_rebuild)
        if entry is None:
            # note 以 dense: 开头：SearchResult.degraded 靠这个前缀把「结果不完整」标出来。
            result.notes.append(
                f"dense: 稠密矩阵正在后台构建（{_MATRIX.last_detail}），"
                "本轮只用关键词通道（bm25 + like），结果可能不完整；"
                "建好后下一次检索自动恢复稠密通道。没有命中时不要据此断定资料里没有")
            logger.info("kb: 冷矩阵降级为关键词通道（%s；%s）", "、".join(dense_names),
                        _MATRIX.last_detail)
            warm_up(db_path, dense_names, dim, precision=precision, delay=COLD_WARM_DELAY,
                    doc_scopes=doc_scopes)
        else:
            queries = [query] + extra
            try:
                if route_vector is None:
                    vectors = _embed(embedder, queries)
                else:
                    # The routing step already embedded the question; only the variants are new.
                    vectors = ([route_vector] + _embed(embedder, extra)) if extra else [route_vector]
            except Exception as exc:
                result.notes.append(f"dense: 嵌入不可用，本轮只用关键词检索（{exc}）")
                vectors = []
            if vectors and len(vectors) == len(queries):
                query_vectors = vectors
                if precision == "fp16" and entry.precision != "fp16":
                    result.notes.append("dense: fp16 副本未补齐，本轮矩阵用 fp32")
                # One scoring pass for the question and every variant: the matrix is
                # converted once and the blocks run in parallel (numpy releases the GIL).
                positions = [(index, vector) for index, vector in enumerate(vectors)
                             if vector and len(vector) == dim]
                if len(positions) < len(vectors):
                    got = next((len(v) for v in vectors if v), 0)
                    result.notes.append(
                        f"dense: 嵌入维度与库不一致（库 {dim} 维，嵌入返回 {got} 维），"
                        "本轮只用关键词检索；换模型后先重嵌入")
                if positions:
                    try:
                        ranked_dense = _ranked_dense(
                            entry, [vector for _index, vector in positions], depth)
                    except (TypeError, ValueError) as exc:
                        ranked_dense = []
                        result.notes.append(f"dense: 稠密打分跳过（{exc}）")
                    for (index, _vector), dense_ids in zip(positions, ranked_dense):
                        weight = DENSE_WEIGHT if index == 0 else DENSE_WEIGHT * VARIANT_WEIGHT
                        if dense_ids:
                            fuse("dense", dense_ids, weight)
    phase = mark("dense", phase)

    # ---- channel 4: 书名（见 title_matches 的注释）。放在「没有候选就返回」之前：书名命中
    # 本身就是候选，冷矩阵（只有关键词通道）时它照样成立。也放在字面通道之前：书名一对上，
    # 字面通道的 2 字片段扫描就是纯浪费——书名查询正是全库 LIKE 最慢的场景（实测 5–9 s）。
    title_items = title_matches(conn, query, names, doc_scopes=doc_scopes)
    title_chunk_ids: set[int] = set()
    if title_items:
        result.title_docs = [item for item in title_items if item["reason"] != "weak"]
        title_chunk_ids = _fuse_titles(conn, title_items, scores)
        if title_chunk_ids:
            result.channels["title"] = len(title_chunk_ids)
        if result.title_docs:
            logger.info("kb: 书名命中 %s", "；".join(
                f"《{item['title']}》({item['reason']})" for item in result.title_docs))
        for item in title_items:
            if item["reason"] == "weak":
                result.notes.append(
                    f"title: 书名与问句有公共片段的还有《{item['title']}》，不确定是不是这本")
    phase = mark("title", phase)

    # ---- 书目：书名只存在 docs 表，正文通道永远凑不齐「库里有哪几本」。这一路只写结论，
    # 不参与 chunk 排序；放在「没有候选就返回」之前，冷矩阵时它照样成立。
    catalog_items, catalog_total, catalog_terms = catalog_matches(
        conn, query, names, doc_scopes=doc_scopes)
    result.catalog = catalog_items
    result.catalog_total = catalog_total
    result.catalog_terms = catalog_terms
    phase = mark("catalog", phase)

    # ---- channel 3: literal substring hits (exact quote + short CJK terms), on demand
    like_hits: dict[int, int] = {}
    exact_quote = False
    if mode != "never" and (mode == "always"
                            or _needs_like_scan(query, tokens, bm25_tokens, len(scores), top_k)):
        like_hits, exact_quote = like_channel(conn, db_path, query, tokens, names, doc_scopes,
                                              limit=depth,
                                              titled=bool(title_chunk_ids),
                                              candidates=tuple(scores),
                                              weak_words=word_rows <= 2)
    elif mode == "auto":
        logger.info("kb: 按需跳过字面子串扫描（查询 %d 字，%d 个候选）", len(query), len(scores))
    result.exact_quote = exact_quote
    if like_hits:
        # 稳定排序：同权重内保留 like_channel 给的书序（命中次数多的书在前），再按 RRF 名次融合。
        ordered = [cid for cid, _ in sorted(like_hits.items(), key=lambda kv: -kv[1])]
        for rank, cid in enumerate(ordered[:depth], start=1):
            scores[cid] = scores.get(cid, 0.0) + LIKE_WEIGHT / (RRF_K + rank)
        fuse("like", ordered[:depth], 0.0)
        for cid, hits in like_hits.items():
            if cid in scores and hits >= max(2, len(tokens)):
                scores[cid] = scores.get(cid, 0.0) + ALL_TOKENS_BONUS
    phase = mark("like", phase)

    result.channels = {name: len(ids) for name, ids in ranked.items()}
    if title_chunk_ids:
        # channels 由 ranked 重建，书名是单独融合的一路，重建后补回计数。
        result.channels["title"] = len(title_chunk_ids)

    # ---- exact-quote bonus: the whole query as a literal string is evidence, not similarity
    if result.exact_quote:
        for cid, hits in like_hits.items():
            if hits >= 3:
                scores[cid] = scores.get(cid, 0.0) + EXACT_BONUS

    if not scores:
        timings["total"] = round((time.perf_counter() - started_at) * 1000, 1)
        result.timings = timings
        return result

    pool = max(top_k * 3, 24)
    if reranker is not None:
        pool = max(pool, int(rerank_candidates or 0), top_k * 5)
    ordered_ids = sorted(scores, key=lambda cid: (-scores[cid], cid))
    if quota > 0 and len(ordered_ids) > 1:
        # 每本书最多 quota 条：k 条命中覆盖 k 本书。书名钉住的块不受配额限制（最多 2 段）。
        ordered_ids = _limit_per_doc(conn, ordered_ids, pool, quota, pinned=title_chunk_ids)
    rows = store.chunks_by_id(conn, ordered_ids[:pool])
    hits: list[Hit] = []
    for cid in ordered_ids:
        row = rows.get(cid)
        if row is None:
            continue
        hits.append(Hit(
            chunk_id=cid, doc_id=int(row["doc_id"]), collection=str(row["collection"]),
            ordinal=int(row["ordinal"]), page=row["page"], label=str(row["label"] or ""),
            text=str(row["text"]), score=float(scores[cid]), title=str(row["title"]),
            source_type=str(row["source_type"] or ""),
        ))
    hits = _dedupe(hits)
    if reranker is not None and len(hits) > 1:
        hits = _rerank(hits, query, reranker, result,
                       skip_exact_quote=bool(rerank_skip_exact_quote),
                       doc_level=bool(rerank_doc_level))
    # 书名命中的书必须留在最前：重排是按「这段文字是否回答问句」打分的，书名对上的那本书
    # 正文是外文，重排会把它压回去——确定性证据不该被相似度排序覆盖。
    if title_chunk_ids:
        hits = ([hit for hit in hits if hit.chunk_id in title_chunk_ids]
                + [hit for hit in hits if hit.chunk_id not in title_chunk_ids])
    # ---- 逐书取段：书目命中说明问句在说哪几本书，用这句话给每本书挑一段最贴近的正文。
    # 放在书名重排之后：书名钉住的段落是确定性证据，不该被这里挤掉；放在聚合之前：聚合只看
    # 分数，而这批块的分数是余弦，与 RRF 分数不同量纲。
    if (book_pass and result.catalog and len(result.catalog) >= BOOK_PASS_MIN_DOCS
            and not result.exact_quote and embedder is not None and dim > 0):
        book_vector = next((vec for vec in query_vectors if vec and len(vec) == dim), None)
        if book_vector is None:
            try:
                book_vector = _embed(embedder, [query])[0]
            except Exception as exc:
                book_vector = None
                result.notes.append(f"book: 查询嵌入不可用，本轮不逐书取段（{exc}）")
        if book_vector is not None:
            try:
                book_hits = _book_pass(conn, book_vector, result.catalog, dim=dim,
                                       precision=precision)
            except Exception as exc:
                book_hits = []
                result.notes.append(f"book: 逐书取段失败，本轮保留普通命中（{exc}）")
            if book_hits:
                cleaned = _drop_backmatter(conn, hits)
                if cleaned:
                    hits = cleaned
                hits = _merge_book_hits(hits, book_hits, top_k, pinned=title_chunk_ids,
                                        books_first=bool(_CATALOG_INTENT_RE.search(query)))
                result.notes.append(
                    f"book: 书名命中的 {len(book_hits)} 本书各取 1 段正文（按问句相似度）")
        phase = mark("book", phase)
    if (DOC_AGGREGATE if doc_aggregate is None else doc_aggregate) and len(hits) > 1:
        hits = _aggregate_docs(hits, title_chunk_ids)
    timings["total"] = round((time.perf_counter() - started_at) * 1000, 1)
    return SearchResult(hits=hits[:top_k], channels=result.channels, notes=result.notes,
                        exact_quote=result.exact_quote, title_docs=result.title_docs,
                        catalog=result.catalog, catalog_total=result.catalog_total,
                        catalog_terms=result.catalog_terms,
                        route=result.route, timings=timings)


def _aggregate_docs(hits: list[Hit], title_chunk_ids: set[int]) -> list[Hit]:
    """按文档聚合后再展开：每本书先出最强块，同一本书的第二块排在所有书的第一块之后。"""
    by_doc: dict[int, list[Hit]] = {}
    for hit in hits:
        by_doc.setdefault(hit.doc_id, []).append(hit)
    doc_score: dict[int, float] = {}
    for doc_id, group in by_doc.items():
        ranked = sorted((hit.score for hit in group), reverse=True)
        doc_score[doc_id] = ranked[0] + (0.25 * ranked[1] if len(ranked) > 1 else 0.0)
    order = sorted(by_doc, key=lambda doc_id: (-doc_score[doc_id], min(h.chunk_id for h in by_doc[doc_id])))
    pinned = [doc_id for doc_id in order
              if any(hit.chunk_id in title_chunk_ids for hit in by_doc[doc_id])]
    order = pinned + [doc_id for doc_id in order if doc_id not in pinned]
    for group in by_doc.values():
        group.sort(key=lambda hit: (-hit.score, hit.chunk_id))
    out: list[Hit] = []
    depth = max(len(group) for group in by_doc.values())
    for level in range(depth):
        for doc_id in order:
            group = by_doc[doc_id]
            if level < len(group):
                out.append(group[level])
    return out


def _rerank(hits: list[Hit], query: str, reranker, result: SearchResult, *,
            skip_exact_quote: bool = True, doc_level: bool = False) -> list[Hit]:
    """Reorder ``hits`` by the reranker, degrading to the fused order on any failure."""
    if skip_exact_quote and result.exact_quote:
        result.notes.append("rerank: 本轮有逐字引文命中，跳过重排（逐字证据优先）")
        return hits
    try:
        scores = reranker.rerank(query, [hit.text for hit in hits])
    except Exception as exc:
        result.notes.append(
            f"rerank: 不可用，保留融合顺序（{type(exc).__name__}: {exc}）"[:200])
        return hits
    if not scores or len(scores) != len(hits):
        result.notes.append(
            f"rerank: 返回 {len(scores or [])} 条分数，与 {len(hits)} 条候选不匹配，保留融合顺序")
        return hits
    if doc_level:
        # A cross-encoder scores a chunk against the question; the question usually wants a
        # passage, but the page locator and the document ranking both work per document. Taking
        # the best chunk as the document's score lifts a book whose *best* passage is relevant
        # while keeping the fused order inside it, so the cited page does not wander to whichever
        # paragraph happens to look most similar.
        best: dict[int, float] = {}
        for hit, score in zip(hits, scores):
            if hit.doc_id not in best or score > best[hit.doc_id]:
                best[hit.doc_id] = score
        order = sorted(range(len(hits)), key=lambda i: (-best[hits[i].doc_id], i))
        result.notes.append(
            f"rerank: {getattr(reranker, 'model', '') or 'rerank'} 按文档重排 "
            f"{len(best)} 篇 / {len(hits)} 条")
    else:
        result.notes.append(
            f"rerank: {getattr(reranker, 'model', '') or 'rerank'} 重排 {len(hits)} 条")
        order = sorted(range(len(hits)), key=lambda i: (-scores[i], i))
    return [hits[i] for i in order]


def _dedupe(hits: list[Hit]) -> list[Hit]:
    """Chunks overlap by design (a tail of the previous chunk is repeated), and a short
    passage can also produce two near-identical chunks. Keep the strongest of each group so
    the answer does not quote the same paragraph twice."""
    kept: list[Hit] = []
    for hit in hits:
        duplicate = False
        for other in kept:
            if other.doc_id != hit.doc_id:
                continue
            if abs(other.ordinal - hit.ordinal) > 1:
                continue
            shorter, longer = sorted((other.text, hit.text), key=len)
            if not shorter:
                continue
            tail = longer[-int(len(shorter) * 0.9):]
            head = longer[:int(len(shorter) * 0.9)]
            if shorter[-80:] and (shorter[-80:] in head or shorter[-80:] in tail):
                duplicate = True
                break
        if not duplicate:
            kept.append(hit)
    return kept
