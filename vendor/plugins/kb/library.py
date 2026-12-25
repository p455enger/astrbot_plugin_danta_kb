"""书库管理：面板（kb-web）与命令行（kb.py）共用的按书操作。

删除为什么是「拷进回收站」，而不是给 docs 加一列 deleted_at：

检索的搜索空间是 chunks（FTS5 与 LIKE 都扫它）加 vec_slabs（稠密通道按集合分片），两者都
不看 docs 上的标记。软删除要求每一条读路径都记得过滤——store 的 scan_ids / chunk_ids /
fts_search / like_search / counts、worksheet 的 kb_bridge、admin-web 的只读报表——漏掉任何
一处，结果都是「我删了，机器人还在引」。把行真的搬出搜索空间则一行读路径都不用改：删掉就是
查不到，这正是操作者按下删除时以为会发生的事。

代价落在恢复上，所以回收站存原文与向量：删除那一刻把向量从 slab 里读出来一起存档，恢复时按
原 id 把 docs/chunks 插回、向量重新打包（store.store_vectors），不重新嵌入。带不回来的是
「换过嵌入模型」——存档里的向量属于旧模型或别的维度，恢复时只带回正文并把块标成待嵌入，
交给面板的「继续处理」补。

删除、恢复、改集合都会动块集合，所以每次都 bump 对应集合的删除计数：网关那边缓存着一张
按集合签名的矩阵（retrieve._MATRIX），它是靠这个计数发现「id 集合变了」的。不 bump，
机器人会在下一次查询里继续从旧矩阵回答一本已经删掉的书。

集合改名要动的表不止 collections：docs / chunks / vec_slabs / collection_groups 各自都写着
集合名，而 vec_slabs 的 collection 决定稠密通道按谁分片——漏一张表，向量就会在旧集合名下被
扫出来，命中一个已经搬走的块。
"""

from __future__ import annotations

import json
import re
import sqlite3
from typing import Iterable, Sequence

from . import store

# 群笔记的 source_type（plugins/qqbot-group 写群聊天记录时用的标签）。面板用它把「书」和
# 「机器人在群里记的片段」分开：两种东西在同一个集合里，操作起来却是两件事。
CHAT_NOTE_TYPE = "chat-note"

# 书库表格里的排序方式。键是面板传上来的名字，值是 (SQL 片段, 方向)。
SORTS: dict[str, str] = {
    "added": "added_at DESC, id DESC",
    "added_asc": "added_at ASC, id ASC",
    "title": "title COLLATE NOCASE ASC, id ASC",
    "chars": "chars DESC, id DESC",
    "pages": "pages DESC, id DESC",
    "chunks": "chunks DESC, id DESC",
    "collection": "collection COLLATE NOCASE ASC, added_at DESC, id DESC",
}

# The console labels the same orderings "size"/"segments"; accept both names so a sort
# request never silently falls back to "按时间" while the dropdown still says otherwise.
SORT_ALIASES = {"size": "chars", "segments": "chunks", "date": "added", "time": "added"}

_SCHEMA = """
CREATE TABLE IF NOT EXISTS doc_trash (
    doc_id      INTEGER PRIMARY KEY,
    collection  TEXT NOT NULL,
    title       TEXT NOT NULL,
    source      TEXT NOT NULL DEFAULT '',
    source_type TEXT NOT NULL DEFAULT '',
    sha256      TEXT NOT NULL DEFAULT '',
    bytes       INTEGER NOT NULL DEFAULT 0,
    pages       INTEGER NOT NULL DEFAULT 0,
    chars       INTEGER NOT NULL DEFAULT 0,
    meta        TEXT NOT NULL DEFAULT '{}',
    added_at    TEXT NOT NULL DEFAULT '',
    updated_at  TEXT NOT NULL DEFAULT '',
    deleted_at  TEXT NOT NULL DEFAULT '',
    deleted_by  TEXT NOT NULL DEFAULT '',
    chunk_count INTEGER NOT NULL DEFAULT 0,
    vec_rows    INTEGER NOT NULL DEFAULT 0,
    vec_bytes   INTEGER NOT NULL DEFAULT 0,
    embed_model TEXT NOT NULL DEFAULT '',
    embed_dim   INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS doc_trash_chunks (
    doc_id     INTEGER NOT NULL,
    chunk_id   INTEGER NOT NULL,
    ordinal    INTEGER NOT NULL,
    page       INTEGER,
    label      TEXT NOT NULL DEFAULT '',
    text       TEXT NOT NULL,
    chars      INTEGER NOT NULL,
    created_at TEXT NOT NULL DEFAULT '',
    vec        BLOB,
    PRIMARY KEY (doc_id, ordinal)
);

CREATE INDEX IF NOT EXISTS idx_doc_trash_chunks ON doc_trash_chunks(doc_id, chunk_id);
"""


def ensure_schema(conn: sqlite3.Connection) -> None:
    """Create the trash tables if they are missing.

    Called by every entry point that touches the trash rather than from ``store.init_schema``:
    the gateway holds one long-lived connection opened before this module existed, and a writer
    must not depend on that process reconnecting to find its table.
    """
    conn.executescript(_SCHEMA)
    conn.commit()


# ------------------------------------------------------------------ 语言

# 标题里的显式标注（【英文】、English、Deutsch…）。只认括号里的整段标注和整个标题就是
# 一个语言名的情况：把语言名当子串在长标题里搜会把《牛津英语词典》读成英语书那类错误当
# 成规则——正文抽样与手动改都比它可靠。
_LANG_MARKERS: dict[str, str] = {
    "english": "英语", "englisch": "英语", "英": "英语", "英文": "英语", "英语": "英语",
    "german": "德语", "deutsch": "德语", "德语": "德语", "德文": "德语",
    "russian": "俄语", "русский": "俄语", "俄语": "俄语", "俄文": "俄语",
    "french": "法语", "français": "法语", "francais": "法语", "法语": "法语", "法文": "法语",
    "italian": "意大利语", "italiano": "意大利语", "意大利语": "意大利语",
    "spanish": "西班牙语", "español": "西班牙语", "espanol": "西班牙语", "西班牙语": "西班牙语",
    "portuguese": "葡萄牙语", "português": "葡萄牙语", "葡萄牙语": "葡萄牙语",
    "dutch": "荷兰语", "nederlands": "荷兰语", "荷兰语": "荷兰语",
    "latin": "拉丁语", "拉丁语": "拉丁语", "拉丁文": "拉丁语",
    "japanese": "日语", "日本語": "日语", "日语": "日语", "日文": "日语",
    "chinese": "中文", "中文": "中文", "汉语": "中文", "汉文": "中文",
    "greek": "希腊语", "古希腊语": "古希腊语", "希腊语": "希腊语",
    "arabic": "阿拉伯语", "阿拉伯语": "阿拉伯语",
    "hebrew": "希伯来语", "希伯来语": "希伯来语",
    "turkish": "土耳其语", "土耳其语": "土耳其语",
}
_MARKER_RE = re.compile(r"[【\[（(]([^】\]）)]{1,16})[】\]）)]")
_DECORATION_RE = re.compile(r"[\s·、,，/\\|]+")
_VERSION_RE = re.compile(r"(原版|原著|原文|原书|译本|版本|版|本)$")

# 文字系统普查用到的区段；键是内部名，值是 (起, 止)（含端点）。
_SCRIPT_RANGES: tuple[tuple[str, int, int], ...] = (
    ("han", 0x3400, 0x4DBF), ("han", 0x4E00, 0x9FFF), ("han", 0xF900, 0xFAFF),
    ("kana", 0x3040, 0x30FF), ("hangul", 0xAC00, 0xD7AF), ("hangul", 0x1100, 0x11FF),
    ("cyrillic", 0x0400, 0x04FF), ("greek", 0x0370, 0x03FF),
    ("hebrew", 0x0590, 0x05FF), ("arabic", 0x0600, 0x06FF),
    ("thai", 0x0E00, 0x0E7F), ("devanagari", 0x0900, 0x097F),
    ("latin", 0x0041, 0x005A), ("latin", 0x0061, 0x007A), ("latin", 0x00C0, 0x024F),
)
_SCRIPT_LANGUAGE = {"kana": "日语", "hangul": "韩语", "greek": "希腊语", "hebrew": "希伯来语",
                    "arabic": "阿拉伯语", "thai": "泰语", "devanagari": "印地语"}

# 拉丁字母的语言靠虚词投票：文字系统认不出英语和德语的区别，而 der/die/das 与 the/of/and
# 在一段正文里的出现频率差着量级，几个词就够分开。
_LATIN_STOPWORDS: dict[str, tuple[str, ...]] = {
    "英语": ("the", "of", "and", "to", "in", "is", "that", "for", "with", "as", "was",
             "which", "this", "by", "not", "are", "it", "on", "be", "from"),
    "德语": ("der", "die", "das", "und", "des", "von", "nicht", "ist", "mit", "sich", "dem",
             "ein", "eine", "auch", "als", "den", "werden", "wird", "auf", "sind"),
    "法语": ("le", "la", "les", "des", "et", "est", "dans", "que", "qui", "pour", "une",
             "du", "pas", "sur", "plus", "sont", "au", "ce", "il", "nous"),
    "西班牙语": ("el", "la", "los", "las", "de", "que", "y", "en", "un", "una", "por", "con",
                 "no", "su", "para", "es", "del", "se", "como", "más"),
    "意大利语": ("il", "la", "di", "che", "e", "un", "una", "per", "con", "non", "del",
                 "della", "sono", "come", "anche", "nel", "si", "le", "dei", "alla"),
    "葡萄牙语": ("de", "que", "não", "em", "um", "uma", "para", "com", "os", "as", "do", "da",
                 "se", "por", "mais", "como", "dos", "das", "ao", "sua"),
    "荷兰语": ("de", "het", "een", "van", "en", "dat", "is", "niet", "op", "voor", "met",
               "zijn", "aan", "ook", "maar", "als", "die", "wordt", "door", "om"),
    "拉丁语": ("et", "in", "est", "ut", "cum", "non", "sed", "qui", "quae", "quod", "ad",
               "hoc", "esse", "atque", "aut", "enim", "sunt", "autem", "quoque", "apud"),
}
_WORD_RE = re.compile(r"[A-Za-z\u00C0-\u024F]+")
_CYRILLIC_WORDS = ("и", "в", "не", "на", "что", "с", "по", "это", "он", "как")
_UKRAINIAN_LETTERS = "іїєґ"


def lang_from_title(title: str) -> str:
    """标题里写明的语言，没有就空串。"""
    text = str(title or "").strip()
    if not text:
        return ""
    candidates = _MARKER_RE.findall(text)
    candidates.append(text)
    for raw in candidates:
        key = _VERSION_RE.sub("", _DECORATION_RE.sub("", str(raw)).lower())
        if key in _LANG_MARKERS:
            return _LANG_MARKERS[key]
    return ""


def _script_counts(text: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for char in str(text or ""):
        point = ord(char)
        for name, low, high in _SCRIPT_RANGES:
            if low <= point <= high:
                counts[name] = counts.get(name, 0) + 1
                break
    return counts


def _latin_language(text: str) -> str:
    words = _WORD_RE.findall(str(text or "").lower())
    if len(words) < 40:
        return ""
    total = len(words)
    scores = {lang: sum(word in table for word in words) / total
              for lang, table in _LATIN_STOPWORDS.items()}
    ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    best, best_score = ranked[0]
    second_score = ranked[1][1] if len(ranked) > 1 else 0.0
    if best_score < 0.06 or best_score < second_score * 1.3:
        return ""
    return best


def detect_language(text: str) -> str:
    """一段正文的语言；认不出返回空串（面板显示「未识别」，可手动改）。

    只做两件能站住的事：文字系统普查（中文/俄语/希腊语…一眼可分），拉丁字母再按虚词投票
    （英/德/法/西/意/葡/荷/拉丁）。混排文本按占比判，认不出宁可不判——猜错的语言会让人
    以为库里有德语书，而实际上只有一段德语引文。

    两条门槛不一样，因为两种证据的密度不一样：文字系统十个字就够定性（库里 266 条群笔记
    大量是一二十个汉字，按 Latin 的直觉定 40 会把它们全判成「未识别」），而虚词投票要有足够
    的词频统计，少于 40 个词不投（见 _latin_language）——所以一段 10 个字母的拉丁文本仍然
    只会得到「未识别」，那是对的。
    """
    body = str(text or "")
    counts = _script_counts(body)
    letters = sum(counts.values())
    if letters < 10:
        return ""
    for script, language in _SCRIPT_LANGUAGE.items():
        if counts.get(script, 0) / letters >= 0.30:
            return language
    cyrillic = counts.get("cyrillic", 0)
    if cyrillic / letters >= 0.30:
        lower = body.lower()
        if any(letter in lower for letter in _UKRAINIAN_LETTERS):
            return "乌克兰语"
        return "俄语"
    han = counts.get("han", 0)
    if han / letters >= 0.20:
        return "中文"
    if counts.get("latin", 0) / letters >= 0.50:
        return _latin_language(body)
    return ""


def _sample_texts(conn: sqlite3.Connection, doc_id: int, *, trash: bool = False,
                  length: int = 900) -> list[str]:
    """正文抽样：文档前中后五处各取一块，用于认语言。

    按主键区间取，不按 ordinal 排序后 LIMIT OFFSET：后者要把整本文档的块过一遍（一本 900 页
    的书 3000 多行），而 id 与插入顺序一致，`id >= 目标 ORDER BY id LIMIT 1` 是一次主键定位。
    """
    table, key = ("doc_trash_chunks", "chunk_id") if trash else ("chunks", "id")
    span = conn.execute(
        f"SELECT MIN({key}) AS lo, MAX({key}) AS hi, COUNT(*) AS n FROM {table} WHERE doc_id = ?",
        (int(doc_id),)).fetchone()
    if not span or not span["n"]:
        return []
    lo, hi = int(span["lo"]), int(span["hi"])
    out: list[str] = []
    for fraction in (0.15, 0.3, 0.5, 0.7, 0.85):
        target = lo + int((hi - lo) * fraction)
        row = conn.execute(
            f"SELECT text FROM {table} WHERE doc_id = ? AND {key} >= ? ORDER BY {key} LIMIT 1",
            (int(doc_id), target)).fetchone()
        if row and row["text"]:
            out.append(str(row["text"])[:length])
    seen: set[str] = set()
    unique: list[str] = []
    for text in out:
        marker = text[:64]
        if marker in seen:
            continue
        seen.add(marker)
        unique.append(text)
    return unique


# 认出来的语言按 (doc_id, 回收站?) 记住，块数或书名变了就重算。列一次 400 本书要读 1200 块
# 正文，面板每 2 秒推一帧的自动刷新不能每次都重新读盘。
_LANG_MEMO: dict[tuple[int, bool], tuple[int, str, str, str]] = {}


def language_of(conn: sqlite3.Connection, doc_id: int, *, title: str = "", chunks: int = 0,
                meta: str = "", trash: bool = False) -> tuple[str, str]:
    """(语言, 依据)。依据是「手动 / 标题 / 正文 / 未识别」，面板照实标出来。

    优先级：手动填的 > 标题里的标注 > 正文抽样。标题标注是操作者自己写的，正文抽样是猜的，
    所以标注压过抽样；两者都会在表格里显示依据，猜错了看得见。

    正文抽样是**把几段拼起来整体判**，不是一段一票：Klassiker Auslegen 的德语卷里常大段引英文
    译文，按段投票会把一本德语书判成英语（实测：叔本华卷 172 三段里两段是英文引文，投票 2:1 投
    出「英语」，而全书 4 万字符的聚合统计是德语）。拼接后的占比统计不会被局部片段带偏。
    """
    manual = ""
    try:
        parsed = json.loads(meta or "{}")
        if isinstance(parsed, dict):
            manual = str(parsed.get("lang") or "").strip()
    except (TypeError, ValueError):
        manual = ""
    if manual:
        return manual, "手动"
    key = (int(doc_id), bool(trash))
    memo = _LANG_MEMO.get(key)
    # 记忆里连书名一起比对：书名是「标题标注」这一路判定的输入，改完名还返回旧结论就会出现
    # 「这本书明明叫《…（中译）》，语言列却写着德语/标题」——实测踩过一次（改名前它叫
    # 【德语】概念史与历史语义学：批判性纲要，改名后面板还在报德语）。
    if memo and memo[0] == int(chunks) and memo[1] == title:
        return memo[2], memo[3]
    tagged = lang_from_title(title)
    if tagged:
        result = (tagged, "标题")
    else:
        samples = _sample_texts(conn, int(doc_id), trash=trash)
        guess = detect_language("\n".join(samples)) if samples else ""
        result = (guess, "正文") if guess else ("", "未识别")
    _LANG_MEMO[key] = (int(chunks), title, result[0], result[1])
    return result


def forget_language(doc_id: int) -> None:
    _LANG_MEMO.pop((int(doc_id), False), None)
    _LANG_MEMO.pop((int(doc_id), True), None)


# ------------------------------------------------------------------ 列表


def _row_view(row: dict, conn: sqlite3.Connection, *, trash: bool,
              policies: dict | None = None) -> dict:
    doc_id = int(row["id"])
    title = str(row["title"] or "")
    chunks = int(row.get("chunks") or 0)
    language, source = language_of(conn, doc_id, title=title, chunks=chunks,
                                   meta=str(row.get("meta") or ""), trash=trash)
    meta: dict = {}
    try:
        parsed = json.loads(row.get("meta") or "{}")
        if isinstance(parsed, dict):
            meta = parsed
    except (TypeError, ValueError):
        meta = {}
    quality = meta.get("quality")
    collection = str(row.get("collection") or "")
    cite_policy = str((policies or {}).get(collection) or store.CITE_NONE)
    return {
        "id": doc_id,
        "collection": collection,
        "cite_policy": cite_policy,
        "title": title,
        "source": str(row.get("source") or ""),
        "source_type": str(row.get("source_type") or ""),
        "pages": int(row.get("pages") or 0),
        "chars": int(row.get("chars") or 0),
        "bytes": int(row.get("bytes") or 0),
        "chunks": chunks,
        "pending": int(row.get("pending") or 0),
        "added_at": str(row.get("added_at") or ""),
        "updated_at": str(row.get("updated_at") or ""),
        "author": str(meta.get("author") or ""),
        "quality": [str(x) for x in quality] if isinstance(quality, list) else [],
        "language": language,
        "lang_source": source,
        "trash": bool(trash),
        "deleted_at": str(row.get("deleted_at") or ""),
        "deleted_by": str(row.get("deleted_by") or ""),
        "vec_rows": int(row.get("vec_rows") or 0),
    }


def _trash_rows(conn: sqlite3.Connection) -> list[dict]:
    ensure_schema(conn)  # a brand-new DB has no doc_trash table yet
    rows = conn.execute(
        """SELECT doc_id AS id, collection, title, source, source_type, sha256, bytes, pages,
                  chars, meta, added_at, updated_at, deleted_at, deleted_by, chunk_count AS chunks,
                  vec_rows, (chunk_count - vec_rows) AS pending
             FROM doc_trash"""
    ).fetchall()
    return [dict(row) for row in rows]


def _matches(row: dict, *, query: str, collections: Sequence[str], kind: str,
             languages: Sequence[str]) -> bool:
    if collections and str(row["collection"]) not in set(collections):
        return False
    if kind:
        source_type = str(row["source_type"] or "")
        if kind == "book" and source_type == CHAT_NOTE_TYPE:
            return False
        if kind == "note" and source_type != CHAT_NOTE_TYPE:
            return False
        if kind not in ("book", "note") and source_type != kind:
            return False
    if languages and str(row["language"] or "") not in set(languages):
        return False
    if query:
        needle = query.strip().lower()
        haystack = f"{row['title']}\n{row['source']}\n{row['collection']}".lower()
        if needle not in haystack:
            return False
    return True


def list_library(conn: sqlite3.Connection, *, query: str = "", collections: Iterable[str] = (),
                 kind: str = "", languages: Iterable[str] = (), sort: str = "added",
                 trash: bool = False, limit: int = 1000, offset: int = 0) -> dict:
    """书库表格的一页数据：筛选、排序、语言，全部在这里算完。

    语言不能在 SQL 里筛（它不落库，是按标题标注与正文抽样现算的），所以筛选与排序都在
    Python 里做；418 行的库这是毫秒级的事，而把语言写回 docs.meta 会把「猜的」固化成
    「记录的」，以后就再也分不清哪本是真填过的。
    """
    rows = _trash_rows(conn) if trash else store.list_docs(conn, limit=0)
    policies = store.collection_policies(conn)
    views = [_row_view(dict(row), conn, trash=trash, policies=policies) for row in rows]
    wanted = [item for item in views
              if _matches(item, query=query, collections=list(collections), kind=kind,
                          languages=list(languages))]
    wanted_sort = str(sort or "").strip()
    order = (SORTS.get(wanted_sort) or SORTS.get(SORT_ALIASES.get(wanted_sort, ""))
             or SORTS["added"])
    key = order.split(",")[0].strip()
    field, _, direction = key.partition(" ")
    reverse = direction.upper().startswith("DESC")
    if field == "collection":
        wanted.sort(key=lambda item: (str(item["collection"]).lower(), str(item["added_at"])),
                    reverse=reverse)
    elif field == "title":
        wanted.sort(key=lambda item: str(item["title"]).lower(), reverse=reverse)
    else:
        wanted.sort(key=lambda item: item.get(field) or 0, reverse=reverse)
    total = len(wanted)
    start = max(0, min(int(offset), total))
    end = total if int(limit) <= 0 else min(total, start + int(limit))
    return {
        "rows": wanted[start:end],
        "total": total,
        "offset": start,
        "truncated": end < total,
        "totals": {
            "docs": total,
            "chars": sum(int(item["chars"]) for item in wanted),
            "chunks": sum(int(item["chunks"]) for item in wanted),
            "pending": sum(int(item["pending"]) for item in wanted),
            "bytes": sum(int(item["bytes"]) for item in wanted),
        },
        # 语言下拉的数据。算在所有行上（而不是筛选后的 wanted 上），这样和 language_summary()
        # 给的数一致：某语言的本数不会随当前筛选跳来跳去。列表已经建好了行视图，顺手数一遍，
        # 调用方就不必再扫一遍全库。
        "languages": _language_counts(views),
    }


def _language_counts(views: Iterable[dict]) -> list[dict]:
    counts: dict[str, int] = {}
    for item in views:
        label = item["language"] or "未识别"
        counts[label] = counts.get(label, 0) + 1
    return [{"name": name, "docs": count}
            for name, count in sorted(counts.items(), key=lambda pair: (-pair[1], pair[0]))]


def language_summary(conn: sqlite3.Connection, *, trash: bool = False) -> list[dict]:
    """{语言: 本数}，给筛选下拉用。

    /api/library 直接取 list_library() 结果里的 languages（同一份数据），不再走这里；
    保留这个函数是给 CLI 与测试一个「只要语言统计」的入口。
    """
    rows = _trash_rows(conn) if trash else store.list_docs(conn, limit=0)
    policies = store.collection_policies(conn)
    return _language_counts(_row_view(dict(row), conn, trash=trash, policies=policies)
                            for row in rows)


# ------------------------------------------------------------------ 回收站


def _chunk_rows(conn: sqlite3.Connection, doc_id: int) -> list[sqlite3.Row]:
    return conn.execute(
        """SELECT id, ordinal, page, label, text, chars, created_at, embedded
             FROM chunks WHERE doc_id = ? ORDER BY ordinal""", (int(doc_id),)).fetchall()


def trash_docs(conn: sqlite3.Connection, doc_ids: Iterable[int], *, who: str = "面板") -> dict:
    """把文档移进回收站：正文与向量一起存档，然后从搜索空间里真的删掉。

    一本一段事务。整批一个事务看着更原子，但回收站的价值在于「删错了能回来」，而 50 本书的
    正文加向量（几十 MB）压在一个事务里，锁住库的时间和 WAL 的膨胀都不划算；逐本做，中途失败
    也只影响那一本，返回里逐条报告。
    """
    ensure_schema(conn)
    now = store._now()
    ok: list[dict] = []
    failed: list[dict] = []
    for raw_id in doc_ids:
        doc_id = int(raw_id)
        row = store.doc_row(conn, doc_id)
        if row is None:
            still = conn.execute("SELECT title FROM doc_trash WHERE doc_id = ?",
                                 (doc_id,)).fetchone()
            failed.append({"id": doc_id, "reason": "已经在回收站" if still else "没有这本书"})
            continue
        chunks = _chunk_rows(conn, doc_id)
        vector_ids = [int(chunk["id"]) for chunk in chunks if int(chunk["embedded"] or 0)]
        try:
            pairs = dict(store.vector_pairs(conn, vector_ids)) if vector_ids else {}
        except Exception as exc:                       # 向量读不出来就别删：删了就恢复不回去
            failed.append({"id": doc_id, "reason": f"读向量失败：{type(exc).__name__}: {exc}"})
            continue
        model, dim = store.embedding_signature(conn)
        vec_bytes = sum(len(blob) for blob in pairs.values())
        collection = str(row["collection"])

        def move() -> None:
            with conn:
                conn.execute(
                    """INSERT OR REPLACE INTO doc_trash(doc_id, collection, title, source,
                           source_type, sha256, bytes, pages, chars, meta, added_at, updated_at,
                           deleted_at, deleted_by, chunk_count, vec_rows, vec_bytes, embed_model,
                           embed_dim)
                       VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                    (doc_id, collection, str(row["title"]), str(row["source"]),
                     str(row["source_type"]), str(row["sha256"]), int(row["bytes"] or 0),
                     int(row["pages"] or 0), int(row["chars"] or 0), str(row["meta"] or "{}"),
                     str(row["added_at"] or ""), str(row["updated_at"] or ""), now, str(who),
                     len(chunks), len(pairs), vec_bytes, str(model or ""), int(dim or 0)))
                conn.execute("DELETE FROM doc_trash_chunks WHERE doc_id = ?", (doc_id,))
                conn.executemany(
                    """INSERT INTO doc_trash_chunks(doc_id, chunk_id, ordinal, page, label, text,
                           chars, created_at, vec)
                       VALUES (?,?,?,?,?,?,?,?,?)""",
                    [(doc_id, int(chunk["id"]), int(chunk["ordinal"]), chunk["page"],
                      str(chunk["label"] or ""), str(chunk["text"]), int(chunk["chars"] or 0),
                      str(chunk["created_at"] or ""), pairs.get(int(chunk["id"])))
                     for chunk in chunks])
                # 向量必须趁 chunks 行还在的时候从 slab 里摘：归属是照 chunks.collection 读的。
                store.remove_vectors(conn, [int(chunk["id"]) for chunk in chunks])
                conn.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))
                conn.execute("DELETE FROM docs WHERE id = ?", (doc_id,))
                store.bump_delete_counter(conn, [collection])

        try:
            store._retry_locked(move)
        except sqlite3.Error as exc:
            failed.append({"id": doc_id, "reason": f"{type(exc).__name__}: {exc}"})
            continue
        forget_language(doc_id)
        ok.append({"id": doc_id, "title": str(row["title"]), "collection": collection,
                   "chunks": len(chunks), "vec_bytes": vec_bytes})
    if ok:
        invalidate()
    return {"ok": ok, "failed": failed}


def _insert_chunks(conn: sqlite3.Connection, rows: Sequence[tuple]) -> None:
    conn.executemany(
        """INSERT INTO chunks(id, doc_id, collection, ordinal, page, label, text, chars, embedded,
               created_at)
           VALUES (?,?,?,?,?,?,?,?,0,?)""", rows)


def restore_docs(conn: sqlite3.Connection, doc_ids: Iterable[int]) -> dict:
    """把书从回收站搬回检索空间：按原 id 插回 docs/chunks，向量重新打包。

    正文一定回来；向量只在「存档时的嵌入模型与维度就是现在这一套」时才回来，否则按待嵌入处理
    （面板的「继续处理」会补）。带着旧模型的向量回来会让这本新书跟整个库的向量空间对不上——
    它会被检索到，但分数没有意义，比查不到更糟。
    """
    ensure_schema(conn)
    ok: list[dict] = []
    failed: list[dict] = []
    model_now, dim_now = store.embedding_signature(conn)
    for raw_id in doc_ids:
        doc_id = int(raw_id)
        row = conn.execute("SELECT * FROM doc_trash WHERE doc_id = ?", (doc_id,)).fetchone()
        if row is None:
            failed.append({"id": doc_id, "reason": "回收站里没有这本书"})
            continue
        collection = str(row["collection"])
        live = store.doc_row(conn, doc_id)
        if live is not None:
            # 恢复中断留下的痕迹：正文已经在库里，回收站那份是残留。
            if str(live["sha256"]) == str(row["sha256"]) and str(live["collection"]) == collection:
                with conn:
                    conn.execute("DELETE FROM doc_trash_chunks WHERE doc_id = ?", (doc_id,))
                    conn.execute("DELETE FROM doc_trash WHERE doc_id = ?", (doc_id,))
                forget_language(doc_id)
                ok.append({"id": doc_id, "title": str(row["title"]), "collection": collection,
                           "chunks": int(row["chunk_count"] or 0), "vec_rows": 0,
                           "note": "库里已经有了，回收站里的残留清掉"})
                continue
            failed.append({"id": doc_id, "reason": f"#{doc_id} 已被别的文档占用，先处理那一本"})
            continue
        clash = conn.execute("SELECT id FROM docs WHERE collection = ? AND sha256 = ?",
                             (collection, str(row["sha256"]))).fetchone()
        if clash is not None and str(row["sha256"]):
            failed.append({"id": doc_id,
                           "reason": f"「{collection}」里已经有同内容的 #{int(clash['id'])}，"
                                     f"先删掉那本再恢复"})
            continue
        chunks = conn.execute(
            """SELECT chunk_id, ordinal, page, label, text, chars, created_at, vec
                 FROM doc_trash_chunks WHERE doc_id = ? ORDER BY ordinal""", (doc_id,)).fetchall()
        stored_dim = int(row["embed_dim"] or 0)
        stored_model = str(row["embed_model"] or "")
        keep_vectors = bool(chunks) and stored_dim > 0 and stored_dim == int(dim_now or 0) and (
            not stored_model or not model_now or stored_model == str(model_now))
        pairs = [{"id": int(chunk["chunk_id"]), "vec": bytes(chunk["vec"])}
                 for chunk in chunks
                 if keep_vectors and chunk["vec"] and len(bytes(chunk["vec"])) == stored_dim * 4]
        now = store._now()

        def back() -> None:
            with conn:
                conn.execute(
                    """INSERT INTO docs(id, collection, title, source, source_type, sha256, bytes,
                           pages, chars, meta, added_at, updated_at)
                       VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
                    (doc_id, collection, str(row["title"]), str(row["source"]),
                     str(row["source_type"]), str(row["sha256"]), int(row["bytes"] or 0),
                     int(row["pages"] or 0), int(row["chars"] or 0), str(row["meta"] or "{}"),
                     str(row["added_at"] or ""), now))
                _insert_chunks(conn, [(int(chunk["chunk_id"]), doc_id, collection,
                                       int(chunk["ordinal"]), chunk["page"],
                                       str(chunk["label"] or ""), str(chunk["text"]),
                                       int(chunk["chars"] or 0), str(chunk["created_at"] or ""))
                                      for chunk in chunks])
                store.bump_delete_counter(conn, [collection])
                conn.execute("DELETE FROM doc_trash_chunks WHERE doc_id = ?", (doc_id,))
                conn.execute("DELETE FROM doc_trash WHERE doc_id = ?", (doc_id,))

        try:
            store._retry_locked(back)
        except sqlite3.Error as exc:
            failed.append({"id": doc_id, "reason": f"{type(exc).__name__}: {exc}"})
            continue
        written = 0
        if pairs:
            try:
                written = store.store_vectors(conn, [(item["id"], item["vec"]) for item in pairs])
            except (sqlite3.Error, ValueError) as exc:
                # 正文已经回来了，向量没回来只是「待嵌入」：如实报告，别让整次恢复看起来失败。
                failed.append({"id": doc_id,
                               "reason": f"正文已恢复，向量打包失败（{type(exc).__name__}: {exc}），"
                                         f"用「继续处理」补嵌入"})
        forget_language(doc_id)
        ok.append({"id": doc_id, "title": str(row["title"]), "collection": collection,
                   "chunks": len(chunks), "vec_rows": written,
                   "pending": len(chunks) - written})
    if ok:
        invalidate()
    return {"ok": ok, "failed": failed}


def purge_docs(conn: sqlite3.Connection, doc_ids: Iterable[int]) -> dict:
    """彻底删除：只删回收站里的存档，正文与向量从此没了。

    文件不会因此变小：SQLite 把空出来的页留在文件里复用（`kb.py vacuum` 才回收磁盘）。
    """
    ensure_schema(conn)
    ok: list[dict] = []
    failed: list[dict] = []
    for raw_id in doc_ids:
        doc_id = int(raw_id)
        row = conn.execute("SELECT title, chunk_count, vec_bytes FROM doc_trash WHERE doc_id = ?",
                           (doc_id,)).fetchone()
        if row is None:
            failed.append({"id": doc_id, "reason": "回收站里没有这本书"})
            continue
        store.write_locked(conn, "DELETE FROM doc_trash_chunks WHERE doc_id = ?", (doc_id,))
        store.write_locked(conn, "DELETE FROM doc_trash WHERE doc_id = ?", (doc_id,))
        forget_language(doc_id)
        ok.append({"id": doc_id, "title": str(row["title"]), "chunks": int(row["chunk_count"] or 0),
                   "vec_bytes": int(row["vec_bytes"] or 0)})
    return {"ok": ok, "failed": failed}


def restore_all(conn: sqlite3.Connection) -> dict:
    ids = [int(row["doc_id"]) for row in conn.execute("SELECT doc_id FROM doc_trash")]
    return restore_docs(conn, ids)


def purge_all(conn: sqlite3.Connection) -> dict:
    ids = [int(row["doc_id"]) for row in conn.execute("SELECT doc_id FROM doc_trash")]
    return purge_docs(conn, ids)


def trash_summary(conn: sqlite3.Connection) -> dict:
    ensure_schema(conn)
    row = conn.execute(
        """SELECT COUNT(*) AS docs, COALESCE(SUM(chunk_count), 0) AS chunks,
                  COALESCE(SUM(chars), 0) AS chars, COALESCE(SUM(vec_bytes), 0) AS vec_bytes,
                  COALESCE(SUM(vec_rows), 0) AS vec_rows
             FROM doc_trash""").fetchone()
    return {"docs": int(row["docs"]), "chunks": int(row["chunks"]), "chars": int(row["chars"]),
            "vec_bytes": int(row["vec_bytes"]), "vec_rows": int(row["vec_rows"])}


# ------------------------------------------------------------------ 改名 / 改集合 / 改语言


def rename_docs(conn: sqlite3.Connection, doc_ids: Iterable[int], title: str, *,
                trash: bool = False) -> dict:
    """改书名。回收站里的也能改（恢复前把标题写对是常见需求）。"""
    name = str(title or "").strip()
    if not name:
        raise ValueError("书名不能是空的")
    table, key = ("doc_trash", "doc_id") if trash else ("docs", "id")
    ok: list[dict] = []
    failed: list[dict] = []
    ensure_schema(conn)
    for raw_id in doc_ids:
        doc_id = int(raw_id)
        row = conn.execute(f"SELECT title FROM {table} WHERE {key} = ?", (doc_id,)).fetchone()
        if row is None:
            failed.append({"id": doc_id, "reason": "没有这本书"})
            continue
        if trash:
            store.write_locked(conn, "UPDATE doc_trash SET title = ? WHERE doc_id = ?",
                               (name, doc_id))
        else:
            store.write_locked(conn, "UPDATE docs SET title = ?, updated_at = ? WHERE id = ?",
                               (name, store._now(), doc_id))
        forget_language(doc_id)      # 书名是「标题标注」判定的输入，改名后旧结论要作废
        ok.append({"id": doc_id, "title": name, "was": str(row["title"])})
    return {"ok": ok, "failed": failed}


def set_language(conn: sqlite3.Connection, doc_ids: Iterable[int], language: str) -> dict:
    """写 docs.meta.lang（空串 = 删掉手动值、回到自动识别）。"""
    label = str(language or "").strip()[:12]
    ok: list[dict] = []
    failed: list[dict] = []
    for raw_id in doc_ids:
        doc_id = int(raw_id)
        row = store.doc_row(conn, doc_id)
        if row is None:
            failed.append({"id": doc_id, "reason": "没有这本书"})
            continue
        try:
            meta = json.loads(row["meta"] or "{}")
            if not isinstance(meta, dict):
                meta = {}
        except (TypeError, ValueError):
            meta = {}
        if label:
            meta["lang"] = label
        else:
            meta.pop("lang", None)
        store.write_locked(conn, "UPDATE docs SET meta = ?, updated_at = ? WHERE id = ?",
                           (json.dumps(meta, ensure_ascii=False), store._now(), doc_id))
        forget_language(doc_id)
        ok.append({"id": doc_id, "language": label})
    return {"ok": ok, "failed": failed}


def set_collection(conn: sqlite3.Connection, doc_ids: Iterable[int], collection: str, *,
                   create: bool = True) -> dict:
    """把书换到另一个集合，向量跟着走。

    向量在 slab 里是按集合分片的（扫哪一片由 `vec_slabs.collection` 决定），所以改集合不能只改
    docs 与 chunks 两行：得把这本书的向量从旧集合的 slab 里摘出来、按新集合重新打包。只改
    chunks.collection 的后果是这本书在两个集合里都查不到（旧片扫出来的是「已经不属于这里」的
    id，新片里没有它），而这看起来像书丢了。

    顺序是：先摘旧向量（趁 chunks 还写着旧集合），再改集合，再打包新向量。中途挂掉留下的是
    「待嵌入」状态（chunks.embedded=0），面板会显示出来，「继续处理」能补——比留下一个查不到的
    幽灵强。
    """
    name = str(collection or "").strip()
    if not name:
        raise ValueError("集合名不能是空的")
    if not create and not conn.execute("SELECT 1 FROM collections WHERE name = ?", (name,)).fetchone():
        raise ValueError(f"没有集合「{name}」")
    if create:
        # 新集合先设 admin：一个还没人决定过归属的集合默认 allowlist，等于把新资料立刻公开给
        # 每个被服务的群（kb.py 的入库路径也是这么定的）。
        store.ensure_collection(conn, name, access=store.ACCESS_ADMIN)
    ok: list[dict] = []
    failed: list[dict] = []
    for raw_id in doc_ids:
        doc_id = int(raw_id)
        row = store.doc_row(conn, doc_id)
        if row is None:
            failed.append({"id": doc_id, "reason": "没有这本书（回收站里的书先恢复再改集合）"})
            continue
        was = str(row["collection"])
        if was == name:
            ok.append({"id": doc_id, "title": str(row["title"]), "collection": name,
                       "chunks": 0, "moved": False})
            continue
        chunk_ids = [int(item["id"]) for item in _chunk_rows(conn, doc_id)]
        vector_ids = [int(item["id"]) for item in conn.execute(
            "SELECT id FROM chunks WHERE doc_id = ? AND embedded = 1", (doc_id,)).fetchall()]
        try:
            pairs = list(store.vector_pairs(conn, vector_ids)) if vector_ids else []
        except Exception as exc:
            failed.append({"id": doc_id, "reason": f"读向量失败：{type(exc).__name__}: {exc}"})
            continue
        now = store._now()

        def move() -> None:
            with conn:
                store.remove_vectors(conn, vector_ids)     # 趁 chunks 还写着旧集合
                conn.execute("UPDATE docs SET collection = ?, updated_at = ? WHERE id = ?",
                             (name, now, doc_id))
                conn.execute("UPDATE chunks SET collection = ?, embedded = 0 WHERE doc_id = ?",
                             (name, doc_id))
                store.bump_delete_counter(conn, [was, name])

        try:
            store._retry_locked(move)
        except sqlite3.Error as exc:
            failed.append({"id": doc_id, "reason": f"{type(exc).__name__}: {exc}"})
            continue
        written = 0
        if pairs:
            try:
                written = store.store_vectors(conn, pairs)
            except (sqlite3.Error, ValueError) as exc:
                failed.append({"id": doc_id,
                               "reason": f"已换到「{name}」，向量没打包成功（{type(exc).__name__}: "
                                         f"{exc}），用「继续处理」补嵌入"})
        forget_language(doc_id)
        ok.append({"id": doc_id, "title": str(row["title"]), "collection": name,
                   "chunks": len(chunk_ids), "moved": True, "vec_rows": written})
    if ok:
        invalidate()
    return {"ok": ok, "failed": failed}


def invalidate() -> None:
    """让本进程的检索矩阵缓存作废（网关那边靠集合签名自己发现变化，见模块开头）。"""
    try:
        from . import retrieve
        retrieve.invalidate_cache()
    except Exception:
        pass


# ------------------------------------------------------------------ 集合


def collection_overview(conn: sqlite3.Connection, config: dict | None = None) -> list[dict]:
    """集合一览：库里的人数、可见性、类别、引用规则，加上配置里跟集合名绑定的两个键。

    引用规则的显示文本取自 ``policy.py``——与工具输出用的是同一份措辞：面板上写着的规则必须
    就是模型看到的那句，各抄一份迟早会不一致。
    """
    from . import policy

    access = store.collection_access(conn)
    categories = store.collection_categories(conn)
    policies = store.collection_policies(conn)
    config = config or {}
    configured = config.get("group_categories")
    configured = configured if isinstance(configured, dict) else {}
    rows = store.list_collections(conn)
    stats = {str(row["name"]): row for row in conn.execute(
        """SELECT collection AS name, COUNT(*) AS chunks, COALESCE(SUM(embedded = 0), 0) AS pending
             FROM chunks GROUP BY collection""")}
    out: list[dict] = []
    for row in rows:
        name = str(row["name"])
        item = dict(row)
        counts = stats.get(name)
        item["access"] = access.get(name, store.ACCESS_ALLOWLIST)
        item["categories"] = categories.get(name, [])
        # groups 可见性靠「哪个群属于这个类别」生效；类别里一个群都没有时这个集合谁都查不到，
        # 面板要把这件事说出来——否则它看起来一切正常，实际是空的（见 /kb status 的同一条提示）。
        item["groups_ok"] = (item["access"] != store.ACCESS_GROUPS
                             or any(configured.get(cat) for cat in item["categories"]))
        item["cite_policy"] = policies.get(name, store.CITE_NONE)
        item["cite_label"] = policy.label(item["cite_policy"])
        item["cite_short"] = policy.short(item["cite_policy"])
        item["chunks"] = int(counts["chunks"]) if counts else 0
        item["pending"] = int(counts["pending"]) if counts else 0
        item["notes_collection"] = name == str(config.get("chat_notes_collection") or "")
        item["uploads_collection"] = name == str(config.get("uploads_collection") or "")
        out.append(item)
    return out


def create_collection(conn: sqlite3.Connection, name: str, *, description: str = "",
                      access: str = store.ACCESS_ADMIN,
                      categories: Iterable[str] = (),
                      cite_policy: str = store.CITE_NONE) -> dict:
    clean = str(name or "").strip()
    if not clean:
        raise ValueError("集合名不能是空的")
    if conn.execute("SELECT 1 FROM collections WHERE name = ?", (clean,)).fetchone():
        raise ValueError(f"已经有集合「{clean}」")
    store.ensure_collection(conn, clean, access=store.ACCESS_ADMIN, description=str(description or ""))
    if access != store.ACCESS_ADMIN or list(categories):
        store.set_collection_access(conn, clean, access, categories)
    if str(cite_policy or "") not in ("", store.CITE_NONE):
        store.set_collection_policy(conn, clean, cite_policy)
    from . import policy

    return {"name": clean, "access": access, "categories": [str(c) for c in categories],
            "cite_policy": store.collection_policies(conn).get(clean, store.CITE_NONE),
            "cite_label": policy.label(store.collection_policies(conn).get(clean, ""))}


def update_collection(conn: sqlite3.Connection, name: str, *, new_name: str = "",
                      description: str | None = None, access: str = "",
                      categories: Iterable[str] | None = None,
                      policy: str = "") -> dict:
    """改名 / 改描述 / 改可见性 / 改引用规则。

    改名是一次跨表写：docs、chunks、vec_slabs、collection_groups 都各自写着集合名，回收站
    存档里的集合名也顺手改掉（否则恢复回来会掉进一个已经不存在的集合）。
    """
    clean = str(name or "").strip()
    if not conn.execute("SELECT 1 FROM collections WHERE name = ?", (clean,)).fetchone():
        raise ValueError(f"没有集合「{clean}」")
    result: dict = {"name": clean, "renamed": "", "config_keys": [], "warnings": []}
    # 可见性/类别先校验、再动手：描述和改名都写在它前面，于是「类别留空 + 可见性=groups」这种错误
    # 以前会先写掉描述再抛 400，页面只看到「失败」，表单其实已经改了一半。
    if access:
        store.validate_collection_access(access, categories)
    target = str(new_name or "").strip()
    if target and target != clean:
        if conn.execute("SELECT 1 FROM collections WHERE name = ?", (target,)).fetchone():
            raise ValueError(f"已经有集合「{target}」")
        ensure_schema(conn)

        def rename() -> None:
            with conn:
                conn.execute("UPDATE collections SET name = ? WHERE name = ?", (target, clean))
                conn.execute("UPDATE docs SET collection = ? WHERE collection = ?", (target, clean))
                conn.execute("UPDATE chunks SET collection = ? WHERE collection = ?",
                             (target, clean))
                conn.execute("UPDATE vec_slabs SET collection = ? WHERE collection = ?",
                             (target, clean))
                conn.execute("UPDATE collection_groups SET collection = ? WHERE collection = ?",
                             (target, clean))
                conn.execute("UPDATE doc_trash SET collection = ? WHERE collection = ?",
                             (target, clean))

        store._retry_locked(rename)
        result["renamed"] = target
        changed, warnings = _retarget_config(clean, target)
        result["config_keys"] = changed
        result["warnings"] += warnings
        clean = target
        invalidate()
    if description is not None:
        store.write_locked(conn, "UPDATE collections SET description = ? WHERE name = ?",
                           (str(description), clean))
    if access:
        if access not in store.VALID_ACCESS:
            raise ValueError(f"access 只能是 {store.VALID_ACCESS}")
        store.set_collection_access(conn, clean, access, categories or [])
        result["access"] = access
        result["categories"] = [str(c) for c in (categories or [])]
    if policy:
        # 空串 = 不动；"none" 是显式的「取消限制」，两者必须区分开，否则界面上一保存就把规则抹了。
        store.set_collection_policy(conn, clean, policy)
        from . import policy as policy_mod

        result["cite_policy"] = str(policy)
        result["cite_label"] = policy_mod.label(policy)
    result["name"] = clean
    return result


def _retarget_config(old: str, new: str) -> tuple[list[str], list[str]]:
    """把 config.yaml 里指向旧集合名的键改成新名。返回 (改掉的键, 警告)。

    只有这两个键是「集合名」而不是「类别名」：chat_notes_collection 决定群笔记进哪个集合，
    uploads_collection 决定群上传的文件进哪个集合。类别（group_categories 的键）跟集合名
    只是碰巧同名，改集合名不该动它——授权是沿着 collection_groups 走库里的行。
    """
    try:
        from .config import read_raw_config, save_config

        config = read_raw_config()
        section = ((config.get("plugins") or {}).get("kb") or {})
        changed: list[str] = []
        for key in ("chat_notes_collection", "uploads_collection"):
            if str(section.get(key) or "") == old:
                section[key] = new
                changed.append(key)
        if changed:
            save_config(config)
        return changed, []
    except Exception as exc:
        return [], [f"库里已改名，但配置没改成：{type(exc).__name__}: {exc}"]
