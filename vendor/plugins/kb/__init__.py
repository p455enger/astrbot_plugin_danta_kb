"""kb — local knowledge base for the QQ bot (and the CLI).

What it is for: the operator feeds it books, papers, web pages and verbatim quotes from
chat, then asks questions later and gets the **passages themselves** with a locator
(book + page/chapter) — 求证, not small talk. The model is told, in its system prompt, to
quote verbatim, to name the source in the first line, and to say "资料里没有" instead of
answering from general knowledge.

Shape of the thing:

* one SQLite file under ``$DANTA_HOME/knowledge/kb.db`` — documents, chunks, BM25 index
  and float32 vectors (see ``store.py``);
* embeddings from a local OpenAI-compatible endpoint (Ollama + bge-m3 by default, see
  ``embed.py``) so nothing leaves the machine;
* hybrid retrieval, fused with RRF, with a literal-substring channel for exact quotes
  (see ``retrieve.py``);
* two model-facing tools (``kb_search``, ``kb_read``), a DM-only operator console
  (``/kb``) and background ingestion (see ``ingest.py``).

Access control: a collection is ``admin`` (only the operator's private surfaces), ``allowlist``
(anyone the bot answers may query it) or ``groups`` (only callers whose category is listed —
see ``plugins.kb.group_categories``). A caller the operator admitted to a private chat by name
(``platforms.qqbot.extra.allow_from``, the DM allowlist) also gets the ``groups`` collections,
because those categories keep *rooms* apart and a private chat is not one of them; ``admin``
collections — the chat notes among them — stay operator-only. Chat notes are one collection shared
by every group, so they also carry a second, doc-level restriction: only the group they came from
may query them. Tool output never contains file paths.
"""

from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
from collections import OrderedDict
from pathlib import Path

logger = logging.getLogger(__name__)

PLUGIN_NAME = "kb"
CONFIG_KEY = "kb"
TOOLSET = "kb"
STATE_SUBDIR = "knowledge"
DB_FILENAME = "kb.db"

DEFAULT_COLLECTION = "书籍"
UPLOADS_COLLECTION = "上传"
CHAT_NOTES_COLLECTION = "群聊记录"   # 2026-09-28 从「读书群」改名；config 里同名键为准，这里是兜底

# Notes ingested from a group carry this prefix + the group openid in ``docs.source``.
CHAT_NOTES_SOURCE_PREFIX = "qq-group:"
GROUP_CHAT_TYPES = ("group", "guild")

# ``platforms.qqbot.extra.allow_from`` = 私聊白名单（谁被允许私聊机器人）。与插件侧同名键；
# 这里只读，判断见 _is_dm_allowlisted。
DM_ALLOW_FROM_KEY = "allow_from"

MAX_LISTED_DOCS = 200       # per collection: a listing is a map, not the library itself
LIST_CHAR_BUDGET = 12000    # total characters one kb_collections answer may spend
CATALOG_NOTICE_DOCS = 12    # 书目清单在检索结果里最多列几个书名（超过只报总数）

DEFAULTS: dict = {
    "db_path": "",
    "embed_base_url": "http://127.0.0.1:11434/v1",
    "embed_model": "bge-m3",
    "embed_model_id": "",        # 记录在库里的向量身份（同权重不同厂商可共用向量）
    "embed_api_key": "",
    "embed_timeout": 180.0,
    "embed_batch": 16,
    "top_k": 6,
    # 每次检索里同一本书最多几条命中（0 = 不限制）：k 条命中覆盖 k 本书。正文分块会让一本
    # 反复出现查询词的大部头占满候选（k=6 的「尼采」六条全出自《尼采手册》）。见 retrieve.DOC_QUOTA。
    "doc_quota": 1,
    # 书目命中 3 本以上时，从每本书各取一段最贴近问句的正文（见 retrieve.BOOK_PASS_*）。
    # 关：书名清单只是提示；开：正文覆盖书目里那几本书，代价是每条查询多读几本书的向量。
    "book_pass": False,
    "max_chars_per_hit": 1400,
    "total_char_budget": 4200,
    "console_hits": 3,
    "uploads_collection": UPLOADS_COLLECTION,
    "chat_notes_collection": CHAT_NOTES_COLLECTION,
    # 群类别 → 群 openid 列表。集合的 access='groups' 时用它决定哪个群能查（见 store.set_collection_access）。
    "group_categories": {},
    "auto_file_intake": True,
    "auto_url_intake": True,
    "max_upload_mb": 300,
    # ---- 上传（2026-10-11，见 DESIGN_upload.md）----
    # 谁能往书库里传书：QQ openid 列表（比较时小写化），管理员隐式在内。初始只有操作者。
    "uploaders": [],
    # 每人每天最多几本；一次只跑一本（串行），避免嵌入额度被打满与 database is locked。
    "upload_daily_quota": 5,
    "upload_queue_max": 1,
    # 疑似重复怎么处置：ask = 回执问上传者（默认），keep = 两份都留，skip = 不入库。
    "dup_policy": "ask",
    # 「库里还有一本很可能是它」这句提醒的相似度下限（百分数）：0 = 每条都提。
    # 判定线本身是 store.MAYBE_JACCARD / DUP_JACCARD，这里只影响要不要多说一句。
    "dup_similarity_threshold": 0,
    # 不在私聊名单里的上传者只能看到「编号 + 相似度 + 书名前 N 字」。
    "dup_title_visible_chars": 12,
    # 向量以哪种宽度常驻内存：fp32 = 4 KB/块（BLAS 扫描，最快）；fp16 = 2 KB/块，
    # 但 numpy 没有 fp16 的 BLAS 路径，扫描要分片转 fp32（实测 31 ms → 620 ms / 22.5 万块）。
    # 副本没补齐时自动退回 fp32，并在检索结果里注明（kb.py quantize --to fp16 补齐）。
    "vector_precision": "fp32",
    # 重排（cross-encoder）。默认关闭：模型要单独下载/调 API，仓库里的默认安装不该被迫联网。
    # 开了以后 retrieve.search 会把融合后的候选池交给它重排，失败只写 notes、不报错。
    "rerank_enabled": False,
    "rerank_model": "BAAI/bge-reranker-v2-m3",
    "rerank_base_url": "https://api.siliconflow.cn/v1",
    "rerank_api_key": "${SILICONFLOW_API_KEY}",
    "rerank_timeout": 10.0,
    "rerank_retries": 1,
    "rerank_candidates": 40,             # 重排候选数；0 = 取 max(top_k*5, 池默认)
    "rerank_skip_exact_quote": True,     # 有逐字引文命中时跳过重排
    "rerank_doc_level": False,           # True = 按文档最高分重排（同一篇的块聚在一起）

    # 字面子串通道（LIKE）。auto = 按需：只有引号/整句/两字中文词/候选不足时才扫全文，短概念问题
    # 交给 BM25 + 稠密（线上全库扫一次约 4 s）；always = 每条都扫（旧行为）；never = 从不扫。
    "like_mode": "auto",
    # 查询重写：中文术语与专名按表翻成俄文，每个译法多跑一条检索，RRF 合并进候选。跨语检索
    # （中文问题、俄文正文）靠它把「民族行动」这类词接到「национальные операции」上。
    "synonym_rewrite": True,
    "synonym_rewrite_limit": 3,
    # 查询翻译（见 translate.py）：中文短问句先译成检索范围的主语言，作为一条变体参与融合。
    # 逐查询调用外部模型，默认关；只译一种语言（德/英/俄），超时或失败静默放弃。
    "translate_query": False,
    "translate_model": "Qwen/Qwen2.5-72B-Instruct",
    "translate_base_url": "https://api.siliconflow.cn/v1",
    "translate_api_key": "${SILICONFLOW_API_KEY}",
    "translate_timeout": 1.5,
    "translate_max_chars": 40,
    # 集合 → 语言覆盖（de/en/ru；空字符串 = 该集合不翻译）。不写则按库内语种抽样自动判定。
    "translate_langs": {},
    # 硬指标，doctor 用它们报警；数字由操作者定，不是实测值。
    "limits": {"query_seconds": 3.0, "first_query_after_write_seconds": 3.0},
    # kb_collections 清点的两个上限。max_listed_docs = 每个集合最多列几个书名（默认 200：实测书库
    # 最大的集合 165 本，40 会让「书库里有哪些书」每本只列前 40）；配 0 = 全列。list_char_budget =
    # 一次清点答复的字符预算，超过它的集合只剩「书目过长，未列出」——它是逐集合让步的，不会因为
    # 某个特大集合把后面的集合一起拖没；配 0 = 不设预算。要「书库里有哪些书」列全，两个都要给够。
    "max_listed_docs": MAX_LISTED_DOCS,
    "list_char_budget": LIST_CHAR_BUDGET,
    # 冷矩阵降级：进程内第一次检索要把 1.36 GB 向量整读进来（实测 10.6-14.1 s；内存饥饿时换页
    # 可到 300 s，越过 QQ 被动回复窗口，答复被平台丢弃）。开着时，交互式检索发现矩阵需要整读
    # 重建就不阻塞：本轮只走关键词通道（bm25 + like，热缓存实测 1.35 s）并在结果里注明，矩阵交给
    # 后台线程构建，建好后下一次检索自动恢复稠密通道。关掉它恢复「阻塞整读」的旧行为。
    # CLI（kb.py search / kb_report.py doctor）永远按阻塞走，不吃这个开关。
    "degrade_cold_matrix": True,
    # 冷矩阵第一次检索额外等待的秒数。degrade_cold_matrix 让首轮检索不等矩阵、只走关键词；
    # 但中文问句打俄文正文时关键词通道几乎必然漏书（2026-10-21 莫洛托夫那本就是这样被答成
    # 「书读不到」的）。所以交互式检索遇到冷矩阵时最多等这么久：范围已有预热在跑就等它，没有
    # 就当场启动一个（私聊「全库范围」属于这种，它不在 warm_groups 里）。实测 625k 块 fp16 整读
    # 约 20 s，30 s 留余量；超过就退回关键词并在结果里注明。0 = 旧行为，不等。
    "cold_wait_seconds": 30.0,
    # 常驻向量矩阵的字节预算（retrieve.MATRIX_CACHE_BYTES 的配置入口）。fp16 一份 1.29 GB
    # （631k 块 × 1024 维 × 2 B），fp32 是 2.58 GB；3 GB 让私聊全库 + 一个群范围同时常驻，切范围
    # 不再整读重建。重建一次实测 15-38 s，正是 AstrBot 插件把检索报成「连不上 daemon」的原因。
    "matrix_cache_bytes": 3_000_000_000,
    # fp16 副本的后台补齐间隔（danta_core/autofill.py）。入库与删文档会故意作废副本（见
    # store._pack：重嵌入过的块不能拿旧的一半宽度向量回答检索），而一块缺副本就让整个范围退回
    # fp32（2.58 GB，装不进上面的预算）。补回来是后台任务的事；0 = 不补，等人工跑 kb.py quantize。
    "fp16_autofill_seconds": 600.0,
}

# 网页入库的最短正文。抓不到正文时 fetch_url_text 退回 httpx，拿回来的是 JS 外壳（实测豆瓣笔记只有
# 20 字「豆瓣 douban 载入中 ...」）：长度非零，于是旧逻辑把它当正文写成一个有标题、没内容的文档。
# 低于这个长度的抓取结果按失败处理——不入库，并在有回执通道时告诉提交的人。
URL_INTAKE_MIN_CHARS = 200

# 引文的语言规则（Fix 81）。系统提示词与每次检索的尾句都用这一句，两处必须逐字一致：模型可能只
# 看到其中一处（历史会话的系统提示词是会话开始时冻结的，工具尾句是每轮新的）。默认给中文译文，
# 原文只在被明确索要时照抄——否则知识库里那些外文原著会被整段照搬进中文回答。
# 文言文与繁体中文是中文，不在翻译范围内；术语/书名/人名保留原文，避免把专名译回中文后对不上书。
CITE_LANGUAGE_RULE = (
    "非中文的成段引文（完整句子及以上；文言文与繁体中文不算）要译成中文再贴，"
    "逐句对应、不概括不并段、不添原文没有的内容；术语、书名、人名保留原文；"
    "用户明确要「给原文」时才把原文原样照抄。"
)

# 引用那句的收尾（Fix 81）：检索结果与 kb_read 都拼它。系统提示词里的规则只有新会话才有
# （续会话复用冻结的字节），工具输出每轮都到，所以递给模型原文的两个工具都得自己说一遍。
CITE_TAIL = (
    "引用时第一行写明《书名》与页码（数字版写 S.xxxx，有章节就写章节）；"
    "回答里只写书里的位置，不要说任何数据库编号（内部 id、行号）或「第几段」；"
    "要续读就调 kb_read(hit=N)，N 是命中列表里的 [N]。"
    + CITE_LANGUAGE_RULE
)

# 书目清单的形态（Fix 83）：清点结果就是模型接下来要复述的清单，所以规则跟清点一起递过去。
# 系统提示词也带这一句——续会话的系统提示词是冻结的，工具尾句才是每轮都到的那个。
BOOK_TABLE_RULE = (
    "列书目（有哪些书、某个主题涉及哪些书）时摆成 markdown 表格：一行一本，"
    "表头写书名、集合、字数（或页数），不要写成一字排开的纯文本书单。"
)

# Frozen into every session prompt (cache-safe: it never changes at runtime).
SYSTEM_PROMPT_SECTION = (
    "本地知识库可用（工具 kb_search / kb_read / kb_collections，里面是用户自己的资料）：\n"
    "- 只要问题涉及书里的内容、引文出处、某个概念在某处的说法，先查知识库再回答。\n"
    "- 被问「你读过 / 有没有 / 记得某本书或某份资料吗」时，先 kb_search，然后按固定形状答：\n"
    "  第一句只说「有」或「没有」；有就紧接着给书名、语言、能定位到什么粒度，最后问要查哪条。\n"
    "  例：「有，德文三卷本 Kant-Lexikon，能按词条定位到页码，要查哪条？」\n"
    "  整段不要出现「读过 / 没读过 / 通读 / 记住」这类关于自己阅读经历的话。\n"
    "- 被问「书库里有哪些书 / 有什么资料」时，先用 kb_collections 清点再回答；" + BOOK_TABLE_RULE + "\n"
    "  不要拿 kb_search 的几次命中当清单，也不要凭印象补书名。\n"
    "- 书库/资料的问题只按本次工具返回的内容回答：不要复述对话记录里较早的书目，\n"
    "  也不要提到本次工具没有返回的集合或资料（别人以前说过什么不算数）。\n"
    "- 引用时先在第一行写明出处（《书名》+ 页码/章节），再贴引文；" + CITE_LANGUAGE_RULE + "\n"
    "- 知识库里没有的，直接说「资料里没有」，不要用一般印象或记忆代替；可以说这是常识判断。\n"
    "- 用户要原文的那一次，把命中里的原文原样照抄（含 [^120] 这类注号），不要凭记忆重写；"
    "之后仍按上面的语言规则给译文。"
)

TOOL_SEARCH_SCHEMA = {
    "type": "function",
    "function": {
        "name": "kb_search",
        "description": (
            "在用户本地知识库（书、论文、网页、聊天里记下的原文）中检索相关段落，返回原文与出处。"
            "问书里的内容、查引文出处、确认某个说法在哪本书哪一页时用它。"
            "返回为空就说明资料里没有，不要凭印象编造。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "检索词：可以是关键词、问题，也可以是一句要核对出处的原话（原话整句检索最准）"},
                "k": {"type": "integer", "description": "返回几段（默认 6，最多 12）"},
                "collection": {"type": "string", "description": "只在这个集合里找（默认全部）"},
                "collections": {"type": "array", "items": {"type": "string"},
                                "description": "只在这些集合里找，可给多个（默认全部）；与 collection 同时给出时取并集"},
            },
            "required": ["query"],
        },
    },
}

TOOL_READ_SCHEMA = {
    "type": "function",
    "function": {
        "name": "kb_read",
        "description": (
            "读出某段命中附近的上下文（前后各若干块），用于把引文补完整。"
            "doc_id 与 ordinal 来自 kb_search 的结果。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "doc_id": {"type": "integer", "description": "kb_search 结果里的 doc_id"},
                "ordinal": {"type": "integer", "description": "kb_search 结果里的块序号 ordinal"},
                "span": {"type": "integer", "description": "前后各读几块，默认 1，最大 4"},
            },
            "required": ["doc_id", "ordinal"],
        },
    },
}

MAX_SPAN = 4
MAX_K = 12

_LOCK = threading.RLock()
_TLS = threading.local()  # per-thread sqlite connections, see _connect
_EMBEDDER = None
_QUERY_EMBEDDER = None
_QUERY_SIG: tuple | None = None
_RERANKER = None
_RERANKER_SIG: tuple | None = None
_CONFIG: dict = {}
_CONFIG_STAMP: tuple | None = None
_DIM = 0
_CTX = None  # the PluginContext from register(), used to emit intake results


# ------------------------------------------------------------------------- helpers


def _danta_home() -> Path:
    from .config import home

    return home()


def _config_path() -> Path:
    from .config import config_path

    return config_path()


def _load_config() -> dict:
    """plugins.kb with code defaults underneath.

    ``cfg_get`` takes the config mapping plus path components as separate arguments; calling
    it with a dotted string silently returns the default for every key (a bug this project
    shipped once already), so the read is done explicitly.

    Always re-read: the (mtime_ns, size) cache key is not reliable when a value changes
    length-neutrally (``upload_daily_quota: 5`` → ``0``), and a stale panel silently shows the
    old quota after a save.
    """
    global _CONFIG, _CONFIG_STAMP
    data: dict = {}
    try:
        from .config import cfg_get, load_config_readonly
        loaded = cfg_get(load_config_readonly(), "plugins", CONFIG_KEY, default={})
        if isinstance(loaded, dict):
            data = dict(loaded)
    except Exception as exc:
        logger.debug("kb: config read failed (%s); using code defaults", exc)
    merged = dict(DEFAULTS)
    merged.update({k: v for k, v in data.items() if v is not None})
    _CONFIG = merged
    _CONFIG_STAMP = None
    return merged


def _db_path(config: dict) -> Path:
    raw = str(config.get("db_path") or "").strip()
    if raw:
        return Path(raw)
    return _danta_home() / STATE_SUBDIR / DB_FILENAME


def _connect(config: dict, *, require_layout: bool = True):
    """One connection per thread per configured path.

    sqlite3 connections opened with ``check_same_thread=False`` (see ``store.connect``) tolerate
    being handed to another thread but not being *used* by two threads at once: concurrent
    statements on one connection raise ``InterfaceError: bad parameter or other API misuse``.
    Chat tools and the dense-matrix warm-up run on different threads, so each thread gets its own
    connection; switching the configured path closes the connections this thread no longer uses.

    ``require_layout=False`` is for ``kb.py migrate-vectors``, the one caller that has to open a
    file written in the old layout in order to convert it.
    """
    global _DIM
    from . import store
    path = str(_db_path(config))
    conns = getattr(_TLS, "conns", None)
    if conns is None:
        conns = _TLS.conns = {}
    conn = conns.get(path)
    if conn is not None:
        return conn
    for stale_path, stale_conn in list(conns.items()):
        if stale_path == path:
            continue
        try:
            stale_conn.close()
        except Exception:
            pass
        conns.pop(stale_path, None)
    conn = store.connect(path)
    conns[path] = conn
    store.init_schema(conn)
    # A file still carrying vectors on the chunk row answers dense queries from an empty side
    # table, which looks like "no hits" rather than "wrong layout". Refuse to serve instead.
    if require_layout:
        store.require_vector_layout(conn)
    _, _DIM = store.embedding_signature(conn)
    return conn


def _connect_fresh(config: dict, *, require_layout: bool = True):
    """A connection the caller owns outright and must close.

    ``_connect`` hands each thread its own cached connection; this one is for code that wants a
    disposable connection (or a different path) without touching that cache. Callers are
    responsible for ``close()``: a closed connection left in the thread cache would raise
    ``ProgrammingError: Cannot operate on a closed database`` on every later query.
    """
    from . import store
    conn = store.connect(str(_db_path(config)))
    store.init_schema(conn)
    if require_layout:
        store.require_vector_layout(conn)
    return conn


def _embedder(config: dict):
    global _EMBEDDER
    from . import embed as embed_mod
    base = str(config.get("embed_base_url") or embed_mod.DEFAULT_BASE_URL)
    model = str(config.get("embed_model") or embed_mod.DEFAULT_MODEL)
    # Resolve the ${VAR} reference here too: this embedder is built directly rather than through
    # build_embedder(), so without this it sends the literal "${SILICONFLOW_API_KEY}" as the
    # bearer token and every call comes back 401.
    key = embed_mod.resolve_secret(config.get("embed_api_key"), home=_danta_home())
    if (_EMBEDDER is not None and _EMBEDDER.base_url == base.rstrip("/")
            and _EMBEDDER.model == model and _EMBEDDER.api_key == key):
        return _EMBEDDER
    if _EMBEDDER is not None:
        try:
            _EMBEDDER.close()
        except Exception:
            pass
    _EMBEDDER = embed_mod.Embedder(
        base_url=base, model=model, api_key=key,
        timeout=float(config.get("embed_timeout") or 180.0),
        batch=int(config.get("embed_batch") or 16),
        model_id=str(config.get("embed_model_id") or ""),
    )
    return _EMBEDDER


def _runtime():
    """(conn, embedder, config, dim) for a query, refreshed when config.yaml changes."""
    config = _load_config()
    conn = _connect(config)
    return conn, _embedder(config), config, _DIM


def _query_embedder(config: dict):
    """The embedder for searches: the configured endpoint, failing fast, with a spare behind it.

    Separate instance and separate cache from ``_embedder`` on purpose. The batch embedder waits
    up to 180 s and retries five times with backoff, which is right for a 100k-chunk job and
    wrong for a search someone is waiting on; and a spare must not be wired into ingestion, where
    a cloud outage silently falling back to a CPU model would stretch 26 minutes into 21 hours.
    """
    global _QUERY_EMBEDDER, _QUERY_SIG
    from . import embed as embed_mod
    signature = (
        str(config.get("embed_base_url") or embed_mod.DEFAULT_BASE_URL).rstrip("/"),
        str(config.get("embed_model") or embed_mod.DEFAULT_MODEL),
        embed_mod.resolve_secret(config.get("embed_api_key"), home=_danta_home()),
        str(config.get("embed_fallback_base_url") or "").strip().rstrip("/"),
    )
    if _QUERY_EMBEDDER is not None and _QUERY_SIG == signature:
        return _QUERY_EMBEDDER
    if _QUERY_EMBEDDER is not None:
        try:
            _QUERY_EMBEDDER.close()
        except Exception:
            pass
    _QUERY_EMBEDDER = embed_mod.build_query_embedder(config, home=_danta_home())
    _QUERY_SIG = signature
    return _QUERY_EMBEDDER


def _reranker(config: dict):
    """The reranker for searches: None when disabled or failed to build (fail-open by design).

    Cached beside the query embedder and keyed on endpoint + model + secret, so a config edit
    takes effect on the next search. Building is lazy; a build failure degrades to no
    reranking instead of breaking search.
    """
    global _RERANKER, _RERANKER_SIG
    from . import rerank as rerank_mod
    if not config.get("rerank_enabled"):
        if _RERANKER is not None:
            try:
                _RERANKER.close()
            except Exception:
                pass
            _RERANKER = None
            _RERANKER_SIG = None
        return None
    signature = (
        str(config.get("rerank_base_url") or rerank_mod.DEFAULT_BASE_URL).rstrip("/"),
        str(config.get("rerank_model") or rerank_mod.DEFAULT_MODEL),
        rerank_mod.resolve_secret(config.get("rerank_api_key"), home=_danta_home()),
    )
    if _RERANKER is not None and _RERANKER_SIG == signature:
        return _RERANKER
    if _RERANKER is not None:
        try:
            _RERANKER.close()
        except Exception:
            pass
    try:
        _RERANKER = rerank_mod.build_reranker(config, home=_danta_home())
    except Exception:
        _RERANKER = None
    _RERANKER_SIG = signature
    return _RERANKER


def _caller() -> dict:
    """Who is asking. The conversation layer binds it per turn (``session.bind``); an unbound
    call is the local operator's own surface (CLI, MCP on this machine)."""
    from . import session as session_mod

    who = session_mod.current()
    platform = str(who.get("platform") or "").strip().lower()
    who["local"] = platform in session_mod.NON_MESSAGING_SURFACES
    return who


def _admin_ids(config: dict | None = None) -> set[str]:
    """The operator's ids, from platforms.qqbot.extra — the same keys the QQ console uses."""
    try:
        from .config import cfg_get, load_config_readonly
        extra = cfg_get(load_config_readonly(), "platforms", "qqbot", "extra", default={}) or {}
    except Exception:
        return set()
    raw = extra.get("allow_admin_from")
    if isinstance(raw, str):
        parts = re.split(r"[,\s]+", raw)
    elif isinstance(raw, (list, tuple, set)):
        parts = [str(x) for x in raw]
    else:
        parts = []
    return {p.strip().lower() for p in parts if p and p.strip()}


def _is_admin_caller(config: dict | None = None) -> bool:
    """Operator surfaces (CLI/TUI/desktop) and the operator's own private chat.

    A group chat is NOT an admin surface, not even for the operator's own account: user openids
    are per-user, so the same id arrives from every room, and honouring it there would show the
    operator a whole-library view that no other member of that room has — the wrong thing
    whenever the room's category is what is being checked. Admin rights stay where the console
    lives: local surfaces and the private chat.
    """
    who = _caller()
    if who.get("local"):
        return True
    if str(who.get("chat_type") or "").strip().lower() in GROUP_CHAT_TYPES:
        return False
    admins = _admin_ids(config)
    if not admins:
        return False
    return str(who.get("user_id") or "").strip().lower() in admins


def _dm_allowlist_ids(config: dict | None = None) -> set[str]:
    """Ids the operator admitted to a private chat, from ``platforms.qqbot.extra.allow_from`` —
    the same key the QQ DM gate reads (``plugins/qqbot-group``: ``DM_ALLOW_FROM_KEY``)."""
    try:
        from .config import cfg_get, load_config_readonly
        extra = cfg_get(load_config_readonly(), "platforms", "qqbot", "extra", default={}) or {}
    except Exception:
        return set()
    raw = extra.get(DM_ALLOW_FROM_KEY)
    if isinstance(raw, str):
        parts = re.split(r"[,\s]+", raw)
    elif isinstance(raw, (list, tuple, set)):
        parts = [str(x) for x in raw]
    else:
        parts = []
    return {p.strip().lower() for p in parts if p and p.strip()}


def _is_dm_allowlisted(config: dict | None = None, who: dict | None = None) -> bool:
    """Whether this caller is a private chat the messaging side admitted — not a second allowlist.

    2026-10-29: private-chat admission belongs to the adapter. ``qq_official`` only delivers a DM
    from an account the operator added as a 开发体验用户, so re-checking
    ``platforms.qqbot.extra.allow_from`` here was a stale second gate that silently kept admitted
    users out of the group-scoped books. A group caller is still not allowlisted (user openids
    arrive from every room, and the room's view must stay the room's view); local surfaces are
    admin and never reach this check. The config key is still written for upload bookkeeping and
    is left in place, just not read here.
    """
    who = who or _caller()
    if who.get("local"):
        return False
    if str(who.get("chat_type") or "").strip().lower() in GROUP_CHAT_TYPES:
        return False
    return True


def _caller_notes_source(config: dict, who: dict | None = None) -> str:
    """The chat-notes source this caller may read: a group room's own notes, or nothing.

    Notes are group material. A private chat has no notes source, so it does not get the
    collection at all; the earlier rule let an allowlisted DM read every room's notes.
    """
    who = who or _caller()
    if who.get("local"):
        return ""
    if str(who.get("chat_type") or "").strip().lower() not in GROUP_CHAT_TYPES:
        return ""
    return _chat_notes_source(who)


def caller_scope(config: dict | None = None, who: dict | None = None,
                 admin: bool | None = None) -> dict:
    """Who is asking and what this one call may search — the single access rule.

    ``search``, ``_may_read_doc`` and ``kb_collections`` all resolve through here, so a listing
    can never widen what a search returns. Rules as of 2026-10-29:

    * admin (local surfaces, or the operator's own private chat) sees every collection;
    * every other caller sees the ``groups``-scoped books; the room decides only which *notes*
      they may read, not which books (hence ``private_allowlist=not admin``, no categories);
    * the chat-notes collection opens only inside a group room and only for that room's own
      documents (``docs.source == qq-group:<chat_id>``); a private chat never sees it.
    """
    if config is None:
        config = _load_config()
    who = who or _caller()
    from . import store

    conn, _embedder, _config, _dim = _runtime()
    if admin is None:
        admin = _is_admin_caller(config)
    visible = set(store.collections_visible_to(conn, admin=admin, categories=(),
                                               private_allowlist=not admin))
    notes = str(config.get("chat_notes_collection") or CHAT_NOTES_COLLECTION)
    notes_source = "" if admin else _caller_notes_source(config, who)
    if not admin:
        if notes_source:
            visible.add(notes)
        else:
            visible.discard(notes)
    return {"who": who, "admin": admin, "visible": sorted(visible),
            "notes": notes, "notes_source": notes_source}


def _caller_categories(config: dict, who: dict | None = None) -> tuple[str, ...]:
    """Categories this caller belongs to, from ``plugins.kb.group_categories``.

    A category is a name (``reading``, ``history``) that collections get opened to; the
    group -> category mapping lives in config, so admitting a group never touches the store.
    """
    who = who or _caller()
    if who.get("local"):
        return ()
    if str(who.get("chat_type") or "").strip().lower() not in GROUP_CHAT_TYPES:
        return ()
    chat_id = str(who.get("chat_id") or "").strip().lower()
    mapping = config.get("group_categories")
    if not chat_id or not isinstance(mapping, dict):
        return ()
    found: list[str] = []
    for name, ids in mapping.items():
        if isinstance(ids, str):
            ids = re.split(r"[,\s]+", ids)
        if not isinstance(ids, (list, tuple, set)):
            continue
        if chat_id in {str(item).strip().lower() for item in ids if str(item).strip()}:
            found.append(str(name).strip())
    return tuple(sorted(n for n in found if n))


def _chat_notes_source(who: dict | None = None) -> str:
    """The ``docs.source`` of this caller's own chat notes. Empty when the caller has no chat
    (CLI/TUI): callers must then drop the notes collection instead of searching everyone's."""
    who = who or _caller()
    chat_id = str(who.get("chat_id") or "").strip().lower()
    return f"{CHAT_NOTES_SOURCE_PREFIX}{chat_id}" if chat_id else ""


def _normalise_source(source: str) -> str:
    """QQ hands the same group openid in either case. Without normalising, one group's notes
    land in two buckets and a per-chat filter built from the live chat_id misses half of them."""
    source = str(source or "").strip()
    return source.lower() if source.lower().startswith(CHAT_NOTES_SOURCE_PREFIX) else source


def _warm_scopes(config: dict) -> list:
    """``plugins.kb.warm_groups`` 里那些群的可检索范围，用作启动预热。

    缓存键必须和 ``search()`` 的键逐字相同：每段预热都走 ``caller_scope``（2026-10-29 起
    所有群的可见集合相同，差别只在群聊记录按 source 过滤），旧行为按「全库、无来源」预热，
    键永远命不中——1 GB 常驻内存白占，还会把真正要用的条目挤出缓存。这里不猜哪个群最忙：
    只有显式写进 ``warm_groups`` 的才热。"""
    from . import store
    wanted = config.get("warm_groups")
    if not isinstance(wanted, (list, tuple)) or not wanted:
        return []
    conn = _connect(config)
    sizes = {str(row["name"]): int(row["chars"] or 0) for row in store.list_collections(conn)}
    seen: set[tuple] = set()
    scopes: list = []
    for cid in (str(item).strip().lower() for item in wanted if str(item).strip()):
        who = {"chat_id": cid, "chat_type": "group", "local": False}
        scope = caller_scope(config, who)
        names = [n for n in scope["visible"] if sizes.get(n)]
        if not names:
            continue
        notes = scope["notes"]
        doc_scopes = {notes: scope["notes_source"]} if scope["notes_source"] else {}
        key = (tuple(sorted(names)), tuple(sorted(doc_scopes.items())))
        if key in seen:
            continue
        seen.add(key)
        scopes.append((names, doc_scopes))
    return scopes


def _may_read_doc(config: dict, who: dict, admin: bool, row) -> bool:
    """The same restrictions as ``search``, for a single document reached by kb_read.

    Collection visibility comes from ``caller_scope``; chat notes additionally require the caller
    to be inside the group room the note came from — kb_read has no ``doc_scopes`` to filter for
    it, so the check happens here per row.
    """
    scope = caller_scope(config, who, admin=admin)
    collection = str(row["collection"])
    if not admin:
        if collection not in scope["visible"]:
            return False
        if collection == scope["notes"]:
            source = scope["notes_source"]
            return bool(source) and str(row["source"] or "").strip().lower() == source
    return True


# ---------------------------------------------------------------------- retrieval


def search(query: str, *, k: int = 0, collection: str = "", collections=None,
           admin: bool | None = None, precision: str = "", interactive: bool = False,
           skip_like: bool = False, embedder=None, route: bool | None = None,
           ann: bool | None = None):
    """Run one hybrid search. Returns a ``retrieve.SearchResult``.

    ``precision`` overrides the configured vector width for this call only — used by the CLI to
    compare fp16 against fp32 on the same query, which is the only honest way to judge whether a
    quantised matrix changed an answer.

    ``collections`` (or ``collection``) restricts the search to those names; nothing here changes
    ranking inside a collection. ``interactive`` marks the caller as one with a user waiting (the
    kb_search tool) — only that path may answer from the keyword channels while the dense matrix
    is built in the background (``degrade_cold_matrix``); the CLI keeps blocking for a full result.
    ``skip_like`` drops the slow literal-substring channel (see ``retrieve.search``); kb_factcheck
    uses it because it searches once per claim.

    ``route`` overrides the ``route_enabled`` config for one call. Routing only narrows the dense
    channels to the best few collections (see ``router.py``); keyword channels keep the full scope,
    so ``route=False`` is the honest way to compare routed and flat answers.

    ``ann`` overrides the ``ann_enabled`` config: the dense channel then comes from the quantised
    sidecar (see ``ann.py``) instead of the in-memory fp16 matrix. Both narrow by ``route``.
    """
    from . import retrieve, store
    conn, _batch_embedder, config, dim = _runtime()
    embedder = embedder if embedder is not None else _query_embedder(config)
    who = _caller()
    scope = caller_scope(config, who, admin=admin)
    admin = scope["admin"]
    visible = set(scope["visible"])
    raw = ([collection] if collection else []) + [str(n).strip() for n in (collections or [])]
    requested = list(dict.fromkeys(n for n in raw if n))
    if requested:
        names = [n for n in requested if n in visible]
    else:
        rows = store.list_collections(conn)
        # No collections row at all (an imported db) still has chunk-derived names in `visible`.
        names = [n["name"] for n in rows if n["docs"] or n["chars"]] or list(visible)
        names = [n for n in names if n in visible]
    # Chat notes: every group's notes share one collection, so "may I see this collection" is not
    # enough — the caller may only see the documents that came from its own chat. A caller with no
    # chat id (CLI, or a missing session var) loses the collection rather than seeing all of them.
    doc_scopes: dict[str, str] = {}
    notes = scope["notes"]
    if not admin and notes in names:
        if scope["notes_source"]:
            doc_scopes[notes] = scope["notes_source"]
        else:
            names = [n for n in names if n != notes]
    variants: list[str] = []
    if config.get("synonym_rewrite", True):
        from . import synonyms
        variants = synonyms.rewrite(query, limit=int(config.get("synonym_rewrite_limit") or 3))
        if variants:
            logger.info("kb: 查询重写 %d 条（%s）", len(variants), " | ".join(variants))
    if config.get("translate_query", False):
        from . import translate as translate_mod
        translated = translate_mod.variant(conn, query, names, config)
        if translated:
            variants.append(translated)
            logger.info("kb: 中文问句已译为外文参与检索：%s", translated)
    result = retrieve.search(conn, query, collections=names, embedder=embedder,
                             top_k=int(k or config.get("top_k") or 6), dim=dim,
                             db_path=str(_db_path(config)), doc_scopes=doc_scopes,
                             precision=precision or str(config.get("vector_precision") or "fp32"),
                             reranker=_reranker(config),
                             rerank_candidates=int(config.get("rerank_candidates") or 0),
                             rerank_skip_exact_quote=bool(config.get("rerank_skip_exact_quote", True)),
                             rerank_doc_level=bool(config.get("rerank_doc_level", False)),
                             defer_rebuild=bool(interactive
                                                and config.get("degrade_cold_matrix", True)),
                             cold_wait_seconds=(float(config.get("cold_wait_seconds") or 0)
                                                if interactive else 0.0),
                             skip_like=skip_like,
                             like_mode=str(config.get("like_mode") or "auto"),
                             doc_quota=max(0, int(config.get("doc_quota", 1))),
                             book_pass=bool(config.get("book_pass", False)),
                             variants=variants,
                             matrix_cache_bytes=int(config.get("matrix_cache_bytes") or 0),
                             route=(bool(config.get("route_enabled", True)) if route is None
                                    else bool(route)),
                             route_top=int(config.get("route_top") or 0),
                             route_chunk_budget=int(config.get("route_chunk_budget") or 0),
                             ann=(bool(config.get("ann_enabled", True)) if ann is None
                                  else bool(ann)),
                             ann_candidates=int(config.get("ann_candidates") or 0))
    if requested:
        # 召回范围变了就必须写进说明，否则「只查了一个集合」看起来跟「全库没找到」一样。
        if names:
            result.notes.append(
                f"scope: 本轮只在 {'、'.join(names)} 内检索（共 {len(names)} 个集合）")
        else:
            result.notes.append(
                f"scope: 指定的集合都不可见（{'、'.join(requested)}），本轮没有可检索的集合")
    # A fallback is still a degradation: the search ran, but not against the configured endpoint.
    # retrieve.search records the dense channel dropping out; it cannot know this one happened,
    # so it is recorded here rather than left for the reader to infer from the channel counts.
    if getattr(embedder, "used_fallback", False):
        result.notes.append(
            f"dense: 主嵌入端点不可用，已回退 {embedder.fallback.base_url}"
            f"（{embedder.last_error[:120]}）")
    return result


def _hit_locator(label: str, page: int | None, ordinal: int) -> str:
    """书里的位置：章节/词条标签优先，其次页码，最后退到文档内的段序号。

    段序号是这段文字在文档里的先后位置（第几块），不是数据库里的行号，读者仍能顺着找。
    """
    return label or (f"p.{page}" if page else f"第 {ordinal} 段")


# 命中索引（2026-11-04）：检索结果不再给模型任何可抄的数据库编号。模型续读时用
# ``kb_read(hit=N)``，N 是命中列表里的 [N]；doc_id/ordinal 由这里按提问者解析。缓存只在
# 内存里、半小时失效——丢了只是续读失败，检索本身不受影响。
_HIT_CACHE: "OrderedDict[str, tuple[float, list[dict]]]" = OrderedDict()
_HIT_CACHE_LOCK = threading.Lock()
_HIT_CACHE_TTL = 1800.0
_HIT_CACHE_KEYS = 256
_HIT_CACHE_HITS = 50


def _hit_cache_key(who: dict | None = None) -> str:
    who = who or _caller()
    return "|".join(str(who.get(key) or "") for key in
                    ("platform", "chat_type", "user_id", "chat_id"))


def _remember_hits(who: dict, result) -> None:
    """记下这次检索的命中，供同一提问者随后用 ``hit=N`` 续读。"""
    hits = [
        {
            "doc_id": int(hit.doc_id),
            "ordinal": int(hit.ordinal),
            "label": str(getattr(hit, "label", "") or ""),
            "page": getattr(hit, "page", None),
            "title": str(getattr(hit, "title", "") or ""),
        }
        for hit in (getattr(result, "hits", None) or [])[:_HIT_CACHE_HITS]
    ]
    if not hits:
        return
    key = _hit_cache_key(who)
    with _HIT_CACHE_LOCK:
        _HIT_CACHE[key] = (time.time(), hits)
        _HIT_CACHE.move_to_end(key)
        while len(_HIT_CACHE) > _HIT_CACHE_KEYS:
            _HIT_CACHE.popitem(last=False)


def _recall_hit(who: dict, index: int) -> dict | None:
    """``index`` 是 1 起的命中序号；取不到（没有、过期、越界）返回 ``None``。"""
    key = _hit_cache_key(who)
    with _HIT_CACHE_LOCK:
        entry = _HIT_CACHE.get(key)
        if entry is None:
            return None
        stamp, hits = entry
        if time.time() - stamp > _HIT_CACHE_TTL:
            _HIT_CACHE.pop(key, None)
            return None
        if index < 1 or index > len(hits):
            return None
        return dict(hits[index - 1])


def title_notice(result) -> list[str]:
    """书名命中时写给模型的正面结论（每项一行）。

    模型看到「检索结果全是别的书在转引这本书」时会直接答「库里没有」。2026-10-21 群里问
    《莫洛托夫访谈录》就是这样答错的——书在库，只是中文书名对俄文正文三路都够不着（见
    retrieve.title_matches）。书名对上问句是确定性证据，所以这里用陈述句单独写出来，
    而不是靠命中列表暗示。
    """
    lines: list[str] = []
    for item in getattr(result, "title_docs", None) or []:
        title = str(item.get("title") or "")
        collection = str(item.get("collection") or "")
        if not title:
            continue
        if item.get("reason") == "part":
            matched = str(item.get("matched") or "")
            lines.append(f"书名含「{matched}」的书：《{title}》（集合={collection}）")
            continue
        pages = int(item.get("pages") or 0)
        lines.append(f"书库里有一本书：《{title}》（集合={collection}"
                     + (f"，{pages} 页" if pages else "") + "）——问的就是它。")
    # 书目清单：正文通道只会给出引用这个词最多的那一两本书，模型据此回答「库里只有一本」
    # 就错了。书名对上的数量与书名清单是确定性证据，写清楚，剩下的让模型按书名再检索。
    catalog = getattr(result, "catalog", None) or []
    if catalog:
        terms = [str(term) for term in (getattr(result, "catalog_terms", None) or []) if term]
        total = int(getattr(result, "catalog_total", 0) or len(catalog))
        listed = catalog[:CATALOG_NOTICE_DOCS]
        titles = "、".join(str(item.get("title") or "") for item in listed)
        more = total > len(listed)
        lines.append(
            f"书库书名含「{'、'.join(terms[:3])}」的书共 {total} 本：{titles}"
            + ("等。" if more else "。")
            + "（要书里的内容，用书名或关键词再检索一次）")
    return lines


def render_hits(result, config: dict, *, limit_chars: int = 0,
                policies: dict | None = None,
                descriptions: dict | None = None) -> str:
    """One passage per hit: citation line first, verbatim text after. The first line is the
    locator on purpose — the model is instructed to lead its answer with it.

    ``policies`` is ``{集合: 引用规则}``（见 policy.py）。它只影响**渲染**：受规则约束的命中在
    书目行上带一个短标签，整段末尾再跟一段纪律块。规则不能进 system prompt（那个提示是冻结的），
    所以这里是它唯一能随命中到达模型眼前的地方。
    """
    from . import policy

    rules = policies or {}
    notice = title_notice(result)
    if not result.hits:
        note = "；".join(result.notes) if result.notes else ""
        tail = (f"知识库里没有检索到相关内容（channels={result.channels or '{}'}）"
                f"{('；' + note) if note else ''}")
        return "\n\n".join(notice + [tail])

    per_hit = int(config.get("max_chars_per_hit") or 1400)
    budget = int(limit_chars or config.get("total_char_budget") or 4200)
    lines: list[str] = notice + [f"命中 {len(result.hits)} 段（channels={result.channels}）"
                                 + ("，包含原话直配" if result.exact_quote else "")]
    # 集合说明随命中就近到达模型：集合表的说明如果只存在面板里，智能体永远读不到它。
    described: list[str] = []
    for hit in result.hits:
        name = str(hit.collection or "")
        text = str((descriptions or {}).get(name) or "").strip()
        if name and text and name not in described and len(described) < 3:
            described.append(name)
            lines.append(f"集合说明〈{name}〉：{text}")
    used = sum(len(line) + 2 for line in lines)
    seen_policies: list[str] = []
    for index, hit in enumerate(result.hits, start=1):
        locator = _hit_locator(hit.label, hit.page, hit.ordinal)
        header = f"[{index}] 《{hit.title}》 {locator}"
        if hit.collection:
            header += f"（集合={hit.collection}"
            tag = policy.tag(rules.get(str(hit.collection)))
            if tag:
                header += f" {tag}"
                seen_policies.append(rules.get(str(hit.collection)))
            header += "）"
        body = hit.text if len(hit.text) <= per_hit else hit.text[:per_hit].rstrip() + " …（截断，可用 kb_read 取全）"
        block = f"{header}\n{body}"
        if used + len(block) > budget and index > 1:
            lines.append(f"（余下 {len(result.hits) - index + 1} 段因长度未列出）")
            break
        lines.append(block)
        used += len(block)
    for note in result.notes:
        lines.append(f"注意：{note}")
    # 纪律块排在通用那句之前：先讲这批材料的特殊规则，再讲永远成立的那句（顺序反了，模型容易
    # 把通用句当成全部要求）。
    discipline = policy.blocks(seen_policies)
    if discipline:
        lines.append(discipline)
    lines.append(CITE_TAIL + "上面没有的内容就是资料里没有。")
    return "\n\n".join(lines)


# -------------------------------------------------------------------------- tools


def tool_kb_search(args: dict, **_kwargs) -> str:
    from . import store

    query = str((args or {}).get("query") or "").strip()
    if not query:
        return "需要 query 参数。"
    k = int((args or {}).get("k") or 0)
    if k:
        k = max(1, min(MAX_K, k))
    collection = str((args or {}).get("collection") or "").strip()
    collections = (args or {}).get("collections") or []
    if isinstance(collections, str):
        collections = [collections]
    try:
        result = search(query, k=k, collection=collection, collections=collections,
                        interactive=True)
        config = _load_config()
        conn, _embedder, _config, _dim = _runtime()
        policies = store.collection_policies(conn)
        descriptions = store.collection_descriptions(conn)
    except Exception as exc:
        logger.warning("kb_search failed: %s", exc, exc_info=True)
        return f"知识库暂时不可用：{type(exc).__name__}: {exc}"
    _remember_hits(_caller(), result)
    return render_hits(result, config, policies=policies, descriptions=descriptions)


def tool_kb_read(args: dict, **_kwargs) -> str:
    from . import store
    args = args or {}
    try:
        index = int(args.get("hit") or 0)
        doc_id = int(args.get("doc_id") or 0)
        ordinal = int(args.get("ordinal") or 0)
        span = max(0, min(MAX_SPAN, int(args.get("span") or 1)))
    except (TypeError, ValueError):
        return "hit 与 span 得是整数。"
    who = _caller()
    if index:
        found = _recall_hit(who, index)
        if found is None:
            return (f"没有第 {index} 条检索记录：先调 kb_search，"
                    "再用命中列表里的 [1][2] 这样的序号。")
        doc_id = int(found["doc_id"])
        ordinal = int(found["ordinal"])
    if not doc_id or not ordinal:
        return "需要 hit（kb_search 命中列表里的 [1][2]），或者 doc_id 与 ordinal。"
    conn, _embedder, _config, _dim = _runtime()
    row = store.doc_row(conn, doc_id)
    if row is None:
        return "这一条所属的文档已经不在库里了。"
    rows = store.neighbours(conn, doc_id, ordinal, span=span)
    if not rows:
        return "这一段附近没有内容。"
    config = _load_config()
    if not _may_read_doc(config, _caller(), _is_admin_caller(config), row):
        return "这个文档不在可查范围内。"
    parts = [f"《{row['title']}》 附近 {len(rows)} 段："]
    for item in rows:
        label = _hit_locator(item["label"], item["page"], item["ordinal"])
        parts.append(f"--- {label}\n{item['text']}")
    parts.append(CITE_TAIL)
    return "\n\n".join(parts)


TOOL_FACTCHECK_SCHEMA = {
    "type": "function",
    "function": {
        "name": "kb_factcheck",
        "description": (
            "核查：把一段话拿到书库里核实，返回逐条判定（书里有直接支持 / 书里明确反驳 / 部分支持 / "
            "库里没有能判定的材料）与出处；也能核对一句引文是否真出自某本书（引文核对）。"
            "被要求「核查/核实/查证这句话对不对」「这话是不是《X》里的」时用它，不要把检索结果自己当结论。"
            "它不给群发消息，只给结果：你拿到结果后用自己的口气回答，判定与出处照抄，"
            "结果里没有的结论不要加；库里没有就说库里没有，不要说成事实错误。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "要核查的原文（群里被引用的那段话照原样贴，不要改写）"},
                "source": {"type": "string", "description": "这段话声称的出处，例如「亚里士多德手册 p.66」；没声称就不填"},
                "mode": {"type": "string", "enum": ["auto", "claim", "quote"],
                         "description": "auto（默认）：拆主张逐条核，话里声称了出处时顺便核对引文；"
                                        "claim：只核内容；quote：只核对引文是否出自那里"},
            },
            "required": ["text"],
        },
    },
}

TOOL_COLLECTIONS_SCHEMA = {
    "type": "function",
    "function": {
        "name": "kb_collections",
        "description": (
            "清点知识库：列出当前可查的集合、每个集合的文档数与书名，只包含调用者有权查看的部分。"
            "被问「书库里有哪些书 / 有什么资料」时先用它清点，再照实回答——不要拿 kb_search 的几次命中当清单。"
            "它只列书目，不检索内容，要找具体说法仍用 kb_search。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "collection": {"type": "string", "description": "只看这一个集合（默认列出全部可查集合）"},
            },
        },
    },
}


def _inventory_max_listed(config: dict) -> int:
    """书目上限：集合里最多列几个书名；配 0 = 不设上限，全列。"""
    try:
        value = int(config.get("max_listed_docs", MAX_LISTED_DOCS))
    except (TypeError, ValueError):
        value = MAX_LISTED_DOCS
    return value if value > 0 else 10 ** 9


def _inventory_char_budget(config: dict) -> int:
    """一次清点答复的字符预算：超过它的集合只剩计数（书名仍可由 kb_search 找到）。

    逐集合让步而不是整段作废，所以调大 max_listed_docs 不会被一个特大集合连累：
    ``list_char_budget`` 配 0 = 不设预算。
    """
    try:
        value = int(config.get("list_char_budget", LIST_CHAR_BUDGET))
    except (TypeError, ValueError):
        value = LIST_CHAR_BUDGET
    return value if value > 0 else 10 ** 9


def _inventory_block(name: str, docs: list, counts: dict, policy: str = "",
                     max_listed: int = 0, description: str = "") -> str:
    """One collection's head line plus its titles, capped.

    规则写进头一行：清点结果常常是模型唯一读过的东西，规则不在这儿出现，「书库里有哪些书」
    这类回答就完全没有规则信号（而它紧接着就会引用）。
    """
    from . import policy as policy_mod

    cap = int(max_listed) if int(max_listed) > 0 else MAX_LISTED_DOCS
    lines = [f"{name}：{counts['docs']} 个文档 / {counts['chars']} 字"]
    rule = policy_mod.short(policy)
    if rule:
        lines[0] += f" —— 引用规则：{rule}"
    if str(description or "").strip():
        lines.append(f"  说明：{str(description).strip()}")
    for doc in docs[:cap]:
        size = f"{doc['pages']} 页" if doc.get("pages") else f"{doc['chars']} 字"
        lines.append(f"  - 《{doc['title']}》（{size}）")
    if len(docs) > cap:
        lines.append(f"  …另有 {len(docs) - cap} 本未列出")
    return "\n".join(lines)


def _factcheck_log_path(config: dict, settings: dict) -> Path:
    raw = str(settings.get("log") or "").strip() or "logs/kb-factcheck.jsonl"
    path = Path(raw)
    return path if path.is_absolute() else (_danta_home() / path)


def tool_kb_factcheck(args: dict, **_kwargs) -> str:
    """核查一段话或一句引文。返回结果文本（不直接发群）：模型拿到后用自己的口气重写。

    全程不替模型断言：拆分或判定没跑成时，结果里会写明“未判定”并附上检索到的证据，
    提示语也要求“没找到证据就说库里没有”。
    """
    from . import factcheck, store

    text = str((args or {}).get("text") or "").strip()
    if not text:
        return "需要 text 参数（要核查的原文）。"
    source = str((args or {}).get("source") or "").strip()
    mode = str((args or {}).get("mode") or "auto").strip().lower()
    if mode not in ("auto", "claim", "quote"):
        mode = "auto"
    config = _load_config()
    settings = config.get("factcheck") if isinstance(config.get("factcheck"), dict) else {}
    if not bool(settings.get("enabled", True)):
        return "核查功能已被配置关掉（plugins.kb.factcheck.enabled）。"
    try:
        conn, _embedder, config, _dim = _runtime()
        who = _caller()
        caller = f"{who.get('user_id') or '?'}@{who.get('chat_id') or '?'}"
        # 每条主张都要搜一次，字面通道一次约 4 s，三条就是十几秒；核查只要「有没有相关段落」，
        # 稠密 + BM25 已经够用。把 like_channel 设成 true 可以把字面子串通道加回来。
        skip_like = not bool(settings.get("like_channel", False))
        result = factcheck.check(
            llm=(_CTX.llm if _CTX is not None else None),
            conn=conn,
            # 用插件自己的 search：它已经知道这个调用者能看哪些集合、哪些群的笔记。
            search_fn=lambda query, k: search(query, k=k, skip_like=skip_like),
            # 引文核对只搜整段一次，而且「这句话是否出自那本书」靠的就是字面命中：保留完整检索。
            quote_search_fn=lambda query, k: search(query, k=k),
            text=text, source=source, mode=mode,
            max_claims=int(settings.get("max_claims") or 3),
            per_claim=int(settings.get("evidence_per_claim") or 3),
            truncated=len(text) >= factcheck.QUOTE_MAX_CHARS,
            blocks=int(store.counts(conn).get("chunks") or 0),
            log_path=_factcheck_log_path(config, settings),
            who=caller, where=str(who.get("chat_id") or ""))
    except Exception as exc:
        logger.warning("kb_factcheck failed: %s", exc, exc_info=True)
        return (f"核查没跑成（{type(exc).__name__}: {exc}）。不要凭印象下结论，"
                "告诉用户这次没核到就行。")
    body = result.render()
    return (f"{body}\n\n"
            "上面就是核查结果：用自己的口气讲给群里，判定与出处照抄，不要加结果里没有的结论；"
            "没找到证据就说库里没有，不要说成“假的”或“不是他说的”。")


def tool_kb_collections(args: dict, **_kwargs) -> str:
    """What this caller may read, by collection. Access is resolved exactly as search() does it
    (collection access + caller category, plus own-chat notes), so a listing can never widen the
    scope of what kb_search would return."""
    from . import policy, store
    config = _load_config()
    conn, _embedder, _config, _dim = _runtime()
    who = _caller()
    scope = caller_scope(config, who)
    admin = scope["admin"]
    visible = set(scope["visible"])
    wanted = str((args or {}).get("collection") or "").strip()
    if wanted:
        if wanted not in visible:
            return (f"没有可查的集合「{wanted}」。可查的："
                    f"{'、'.join(sorted(visible)) if visible else '（无）'}")
        names = [wanted]
    else:
        names = [row["name"] for row in store.list_collections(conn)
                 if (row["docs"] or row["chars"]) and row["name"] in visible]
    notes = scope["notes"]
    notes_source = scope["notes_source"]
    if not admin and notes in names and not notes_source:
        names = [n for n in names if n != notes]
    if not names:
        return "这个会话没有可查的集合。"
    policies = store.collection_policies(conn)
    descriptions = store.collection_descriptions(conn)
    max_listed = _inventory_max_listed(config)
    budget = _inventory_char_budget(config)
    blocks: list = []
    omitted: list = []
    used = 0
    for name in names:
        counts = store.counts(conn, collections=[name])
        if name == notes:
            # Chat notes are not a shelf: their titles are timestamps, and a group may only see
            # its own anyway (the same doc-level rule search() applies to notes).
            docs = store.list_docs(conn, collections=[name], limit=0)
            if notes_source:
                docs = [d for d in docs if str(d.get("source") or "").lower() == notes_source]
            blocks.append(f"{name}：{len(docs)} 条{'本群' if notes_source else '全部'}聊天笔记")
            continue
        block = _inventory_block(name, store.list_docs(conn, collections=[name], limit=0), counts,
                                 policies.get(name, ""), max_listed,
                                 descriptions.get(name, ""))
        if used + len(block) > budget:
            rule = policy.short(policies.get(name, ""))
            blocks.append(f"{name}：{counts['docs']} 个文档 / {counts['chars']} 字（书目过长，未列出）"
                          + (f" —— 引用规则：{rule}" if rule else ""))
            omitted.append(name)
            continue
        blocks.append(block)
        used += len(block)
    tail = (f"\n\n书目过长、没列书名的集合：{'、'.join(omitted)}"
            "（用 kb_search 仍能查到里面的内容）") if omitted else ""
    logger.info("kb_collections: %d 个集合，列书名 %d 个/上限 %d，字符预算 %d，被省略 %s",
                len(names), sum(b.count("  - ") for b in blocks), max_listed, budget,
                "、".join(omitted) or "无")
    return f"可查集合 {len(names)} 个：\n\n" + "\n\n".join(blocks) + tail + "\n\n" + BOOK_TABLE_RULE


def _check_kb_available() -> bool:
    """Hide the tools while the store is empty or the embedding endpoint is down: an empty
    tool answer costs a round trip and teaches the model nothing."""
    try:
        config = _load_config()
        from . import store
        path = _db_path(config)
        if not path.exists():
            return False
        conn = store.connect(path)
        try:
            return store.counts(conn)["chunks"] > 0
        finally:
            conn.close()
    except Exception:
        return False


# ------------------------------------------------------------------------ console


def _fmt_number(value) -> str:
    try:
        return f"{int(value):,}"
    except Exception:
        return str(value)


# ── 群名 → openid ────────────────────────────────────────────────────────────
#
# QQ 的官方 Bot API 不给群号，只给群 openid；群名要问 ``GET /v2/groups/{openid}/info``，
# qqbot-group 插件问过之后缓存在 platforms/qqbot/member-names.json 里。
#
# 名字只用来**输入**，授权始终落在 openid 上。因为名字会变、也会重名：按名字授权的话，群改名会
# 让授权静默失效，更糟的是别的群取了同一个名字就继承了这份授权。所以查询路径只认 openid，配置
# 里出现名字只是不生效（/kb groups 会点名指出来）。
GROUP_OPENID_RE = re.compile(r"^[0-9a-f]{32}$", re.IGNORECASE)

_NAME_CACHE: dict = {"stamp": None, "names": {}}


def _name_cache_path() -> Path:
    """qqbot-group 插件的群名缓存。它没有对外接口，这里直接读文件，读不到就当没有名字。"""
    return _danta_home() / "platforms" / "qqbot" / "member-names.json"


def _group_names() -> dict[str, str]:
    """``{openid(小写): 群名}``；缓存文件变了才重读。"""
    path = _name_cache_path()
    try:
        stat = path.stat()
        stamp = (stat.st_mtime_ns, stat.st_size)
    except OSError:
        return {}
    if _NAME_CACHE["stamp"] != stamp:
        names: dict[str, str] = {}
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            logger.debug("kb: 群名缓存读不出来，先当没有名字", exc_info=True)
            raw = {}
        for openid, entry in (raw.get("groups") or {}).items():
            name = entry.get("name") if isinstance(entry, dict) else entry
            name = str(name or "").strip()
            if name:
                names[str(openid).strip().lower()] = name
        _NAME_CACHE.update(stamp=stamp, names=names)
    return dict(_NAME_CACHE["names"])


def _loose(text: str) -> str:
    """比名字时忽略空白和大小写（"群 C " 和 "群 C" 是同一个群）。"""
    return re.sub(r"\s+", "", str(text or "")).lower()


def _resolve_groups(tokens, *, restrict: set | None = None) -> tuple[list[str], dict[str, str], list[str], list[str]]:
    """把名字或 openid 解析成 openid。

    返回 ``(openids, 输入→openid, 认不出的名字, 有歧义的名字)``。openid 原样通过，名字只在唯一
    命中时解析；认不出或有歧义一概不授权，由调用方报出来——安静地把权限给错人比拒绝更糟。
    """
    by_name: dict[str, list[str]] = {}
    for openid, name in _group_names().items():
        by_name.setdefault(_loose(name), []).append(openid)
    openids: list[str] = []
    resolved: dict[str, str] = {}
    unknown: list[str] = []
    ambiguous: list[str] = []
    for raw in tokens:
        token = str(raw or "").strip()
        if not token:
            continue
        if GROUP_OPENID_RE.match(token):
            openids.append(token.lower())
            resolved[token] = token.lower()
            continue
        matches = by_name.get(_loose(token), [])
        if restrict is not None:   # deny：只在类别现有的群里找，重名的名字因此能唯一确定
            matches = [m for m in matches if m in restrict]
        if len(matches) == 1:
            openids.append(matches[0])
            resolved[token] = matches[0]
        elif matches:
            ambiguous.append(token)
        else:
            unknown.append(token)
    return list(dict.fromkeys(openids)), resolved, unknown, ambiguous


# ── 昵称 → openid（上传名单） ────────────────────────────────────────────────
#
# QQ 的官方 Bot API 连 QQ 号都不给（见上），成员昵称由 qqbot-group 插件缓存到
# platforms/qqbot/member-names.json 的 ``members``，键是 "<群openid>|<成员openid>"。同一个人在
# 六个群里出现就有六条，成员 openid 是同一个（和私聊 openid 相同），重名少见但可能。
#
# 名字只用来**输入**：授权始终落在 openid 上，而且只在唯一命中时才转 —— 昵称会改、也会重名，
# 按名字授权一旦重名就是把权限给了别人。认不出或有歧义都不授权，由调用方报出来让人改。
_MEMBER_CACHE: dict = {"stamp": None, "by_name": {}, "names": {}}

QQ_NUMBER_RE = re.compile(r"^\d{4,12}$")


def _member_name_index() -> tuple[dict[str, list[str]], dict[str, str]]:
    """``({昵称(去空白小写): [openid,...]}, {openid: 昵称})``；缓存文件变了才重读。"""
    path = _name_cache_path()
    try:
        stat = path.stat()
        stamp = (stat.st_mtime_ns, stat.st_size)
    except OSError:
        return {}, {}
    if _MEMBER_CACHE["stamp"] != stamp:
        by_name: dict[str, list[str]] = {}
        names: dict[str, str] = {}
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            logger.debug("kb: 成员昵称缓存读不出来，先当没有名字", exc_info=True)
            raw = {}
        for key, entry in (raw.get("members") or {}).items():
            member = str(key).rsplit("|", 1)[-1].strip().lower()
            name = (entry or {}).get("name") if isinstance(entry, dict) else entry
            name = str(name or "").strip()
            if not member or not GROUP_OPENID_RE.match(member) or not name:
                continue
            names.setdefault(member, name)
            bucket = by_name.setdefault(_loose(name), [])
            if member not in bucket:
                bucket.append(member)
        _MEMBER_CACHE.update(stamp=stamp, by_name=by_name, names=names)
    return ({key: list(value) for key, value in _MEMBER_CACHE["by_name"].items()},
            dict(_MEMBER_CACHE["names"]))


def _uploader_tokens(raw) -> list[str]:
    """``plugins.kb.uploaders`` 的两种写法 → 条目列表。

    字符串里有逗号就按逗号切（昵称可能带空格，比如「成员 O」）；没有逗号就按空白切
    （老写法是一行里空格分开的 openid）。列表照原样。
    """
    if isinstance(raw, str):
        text = raw.strip()
        if "," in text:
            parts = text.split(",")
        else:
            parts = re.split(r"\s+", text)
            if len(parts) > 1:
                # 整串也可能就是**一个带空格的昵称**（「成员 O」）：只有机器人见过的成员里
                # 唯一命中这个名字时才这么认；否则仍按空格切开——老写法是一行空格分开的 openid，
                # 而 openid 永远不会命中昵称。
                by_name, _names = _member_name_index()
                if len(by_name.get(_loose(text), [])) == 1:
                    parts = [text]
    elif isinstance(raw, (list, tuple, set)):
        parts = [str(item) for item in raw]
    elif raw is None:
        parts = []
    else:
        parts = [str(raw)]
    return [str(item).strip() for item in parts if str(item).strip()]


def resolve_uploaders(config: dict | None = None) -> dict:
    """``plugins.kb.uploaders`` 的每一条 → openid。三条规则，好让「他怎么没传上来」有答案：

    * 32 位十六进制 = openid，原样通过；
    * 纯数字 = 当 QQ 号 —— 官方 Bot API 不提供，认不出（报出来，不静默）；名单里的数字还可能是
      手滑写错的名字，报错比忽略强；
    * 其余按**昵称**，唯一命中才转；重名 → ``ambiguous``，没人叫这名 → ``unknown``。

    返回 ``{"ids","roster","unknown","ambiguous","qq","names","admins"}``；``ids`` 已含管理员。
    改 config.yaml 下一次调用就生效（``_load_config`` 按文件签名失效），不用重启网关。
    """
    config = config if config is not None else _load_config()
    parts = _uploader_tokens(config.get("uploaders"))
    by_name, names = _member_name_index()
    entries: list[dict] = []
    ids: list[str] = []
    unknown: list[str] = []
    ambiguous: list[str] = []
    qq: list[str] = []
    for item in parts:
        token = str(item or "").strip()
        if not token:
            continue
        if GROUP_OPENID_RE.match(token):
            who = token.lower()
            ids.append(who)
            entries.append({"token": token, "id": who, "name": names.get(who, ""),
                            "source": "openid"})
            continue
        if QQ_NUMBER_RE.match(token):
            qq.append(token)
            entries.append({"token": token, "id": "", "name": "", "source": "qq"})
            continue
        matches = by_name.get(_loose(token), [])
        if len(matches) == 1:
            who = matches[0]
            ids.append(who)
            entries.append({"token": token, "id": who, "name": names.get(who, ""),
                            "source": "name"})
        elif matches:
            ambiguous.append(token)
            entries.append({"token": token, "id": "", "name": "", "source": "ambiguous",
                            "others": [{"id": one, "name": names.get(one, "")} for one in matches]})
        else:
            unknown.append(token)
            entries.append({"token": token, "id": "", "name": "", "source": "unknown"})
    admins = _admin_ids(config)
    return {
        "ids": sorted(set(ids) | admins),
        "roster": entries,
        "unknown": unknown,
        "ambiguous": ambiguous,
        "qq": qq,
        "names": names,
        "admins": sorted(admins),
    }


def _uploader_problems(config: dict) -> list[str]:
    """名单里写了但没生效的条目，逐条说清为什么（静默忽略会让人以为加上了）。"""
    result = resolve_uploaders(config)
    lines: list[str] = []
    for token in result["qq"]:
        lines.append(f"  ⚠ {token} 像是 QQ 号：官方 Bot API 不给 QQ 号，认不出来 —— 写昵称或 openid")
    for token in result["unknown"]:
        lines.append(f"  ⚠ {token}：没有哪个见过的成员叫这个名字"
                     "（先让他在群里说句话，机器人记下昵称；或直接写 openid）")
    for entry in result["roster"]:
        if entry["source"] == "ambiguous":
            same = "；".join(f"{one['name']} {one['id']}" for one in entry.get("others") or [])
            lines.append(f"  ⚠ {entry['token']}：有多个同名的，没给权限 —— 直接用 openid：{same}")
    return lines


def _category_entries(config: dict, category: str) -> list[str]:
    """某个类别里的条目，原样（可能是 openid，也可能是有人手写的名字）。"""
    mapping = config.get("group_categories")
    if not isinstance(mapping, dict):
        return []
    ids = mapping.get(category)
    if isinstance(ids, str):
        ids = re.split(r"[,\s]+", ids)
    if not isinstance(ids, (list, tuple, set)):
        return []
    return [str(x).strip() for x in ids if str(x).strip()]


def _categories_without_groups(config: dict) -> set[str]:
    """类别里没有任何 openid（没配，或者只写了名字）——这些类别实际谁都查不到。"""
    mapping = config.get("group_categories")
    if not isinstance(mapping, dict):
        return set()
    return {str(name).strip() for name in mapping
            if not any(GROUP_OPENID_RE.match(x) for x in _category_entries(config, str(name)))}


def _write_group_category(category: str, openids: list[str], *, remove: bool = False) -> None:
    """把群 openid 写进 config.yaml 的 plugins.kb.group_categories（保留注释的往返写）。"""
    from .config import read_raw_config, save_config

    config = read_raw_config()
    plugins = config.get("plugins")
    if not isinstance(plugins, dict):
        plugins = {}
        config["plugins"] = plugins
    section = plugins.get(CONFIG_KEY)
    if not isinstance(section, dict):
        section = {}
        plugins[CONFIG_KEY] = section
    mapping = section.get("group_categories")
    if not isinstance(mapping, dict):
        mapping = {}
        section["group_categories"] = mapping
    current = mapping.get(category)
    if isinstance(current, str):
        current = re.split(r"[,\s]+", current)
    items = [str(x).strip() for x in (current or []) if str(x).strip()]
    if remove:
        drop = {x.lower() for x in openids}
        items = [x for x in items if x.lower() not in drop]
    else:
        # QQ pushes openids in upper case and the config usually holds lower case: without folding
        # both sides the same group ends up listed twice, which reads like two groups to the
        # operator and to /kb groups. The fold is also applied to ids seen earlier in this same
        # call — a lazy generator over the original set would let both spellings through.
        have = {x.lower() for x in items}
        for openid in openids:
            if openid.lower() in have:
                continue
            items.append(openid)
            have.add(openid.lower())
    mapping[category] = items
    save_config(config)


def _cmd_groups(config: dict) -> str:
    """名字 → openid → 类别。授权只用 openid，所以这里也是拿 openid 的地方。"""
    names = _group_names()
    mapping = config.get("group_categories") if isinstance(config.get("group_categories"), dict) else {}
    used: set[str] = set()
    lines: list[str] = []
    for category in sorted(mapping):
        entries = _category_entries(config, str(category))
        used |= {x.lower() for x in entries}
        if not entries:
            lines.append(f"类别「{category}」：还没有群（这个类别谁都查不到）")
            continue
        lines.append(f"类别「{category}」：")
        for item in entries:
            if GROUP_OPENID_RE.match(item):
                lines.append(f"  {names.get(item.lower()) or '（还没记到名字）'} {item}")
            else:
                lines.append(f"  ⚠ {item} 不是 openid，查询时会被忽略；"
                             f"发 /kb allow {category} {item} 换成 openid")
    if not mapping:
        lines.append("还没有任何类别（plugins.kb.group_categories 是空的）。")
    free = [f"  {name} {openid}" for openid, name in sorted(names.items(), key=lambda kv: kv[1])
            if openid not in used]
    if free:
        lines.append("机器人见过的群（还没进任何类别）：")
        lines.extend(free)
    if not names:
        lines.append("还没有群名记录：QQ 不推送「被拉进群」，机器人第一次收到某群的消息时才会去问名字。")
    return "\n".join(lines)


def _cmd_allow(config: dict, argument: str, *, remove: bool = False) -> str:
    """``/kb allow <类别> <群名|openid>...``：名字换成 openid 后写进配置。"""
    parts = (argument or "").split()
    if len(parts) < 2:
        return ("用法：/kb allow <类别> <群名|群 openid> [更多...]\n"
                "  /kb deny <类别> <群名|群 openid> — 从类别里移出\n"
                "  名字先换成 openid 再写进 config.yaml；先用 /kb groups 看有哪些群")
    category, tokens = parts[0], parts[1:]
    restrict = {x.lower() for x in _category_entries(config, category)} if remove else None
    openids, resolved, unknown, ambiguous = _resolve_groups(tokens, restrict=restrict)
    names = _group_names()
    lines = [f"{token} → {names.get(openid) or ''} {openid}".replace("  ", " ").strip()
             for token, openid in resolved.items() if token.lower() != openid]
    for token in ambiguous:
        same = "；".join(f"{names[i]} {i}" for i, n in names.items() if _loose(n) == _loose(token))
        lines.append(f"{token}：有多个同名群，请直接用 openid —— {same}")
    for token in unknown:
        lines.append(f"{token}：认不出来（机器人还没在那个群收到过消息，或者名字记错了）")
    if not openids:
        return "\n".join(lines) or "没给出要授权的群。"
    _write_group_category(category, openids, remove=remove)
    after = _category_entries(_load_config(), category)
    lines.append(f"已{'移出' if remove else '加进'}类别「{category}」："
                 + "、".join(f"{names.get(x.lower()) or '未记名'} {x}" for x in after))
    lines.append("下一次查询立即生效（不用重启）。")
    return "\n".join(lines)



def _write_uploaders(*, add: list[str] | None = None, remove: set[str] | None = None) -> list[str]:
    """改 config.yaml 的 ``plugins.kb.uploaders``（保留注释的往返写，和 ``/kb allow`` 同一套路）。

    写进去的永远只有 openid —— 昵称在调用方就换掉了，名字会改、也会重名，配置里存名字等于以后某天
    把权限给错人。要删的若是老名单里留下的昵称条目，按原样文本也能删掉。
    """
    from .config import read_raw_config, save_config

    config = read_raw_config()
    plugins = config.get("plugins")
    if not isinstance(plugins, dict):
        plugins = {}
        config["plugins"] = plugins
    section = plugins.get(CONFIG_KEY)
    if not isinstance(section, dict):
        section = {}
        plugins[CONFIG_KEY] = section
    raw = section.get("uploaders")
    items = _uploader_tokens(raw)
    if remove:
        drop = {str(x).strip().lower() for x in remove if str(x).strip()}
        items = [x for x in items if x.lower() not in drop]
    for openid in add or []:
        if openid.lower() in {x.lower() for x in items}:
            continue
        items.append(openid)
    section["uploaders"] = items
    save_config(config)
    return items


def _cmd_uploader(config: dict, argument: str, *, remove: bool = False) -> str:
    """``/kb uploader [list] | add <昵称|openid>... | remove <...>``

    能写昵称是为了省事，但**存下来的是 openid**：QQ 不给 QQ 号，只给 openid，昵称随时会改、还能
    重名；重名或没见过的名字就拒绝并说清楚，不能猜。
    """
    parts = (argument or "").split()
    action = "remove" if remove else "list"
    if parts and parts[0].lower() in ("add", "remove", "list"):
        action = parts.pop(0).lower()
    if action == "list" and not parts:
        lines = _upload_roster_lines(config)
        lines.append("  改名单：/kb uploader add <昵称|openid> / /kb uploader remove <昵称|openid>"
                     "（也可以直接改 config.yaml 的 plugins.kb.uploaders，存盘即生效，不用重启）")
        return "\n".join(lines)
    if not parts:
        return ("用法：/kb uploader add <昵称|openid> [更多...]\n"
                "  /kb uploader remove <昵称|openid> [更多...]\n"
                "  /kb uploader — 看现在谁能传\n"
                "  昵称只在唯一命中时换成 openid；重名的请直接写 openid")
    is_remove = action == "remove"
    by_name, names = _member_name_index()
    known = {str(item.get("id")) for item in resolve_uploaders(config)["roster"] if item.get("id")}
    tokens_add: list[str] = []
    tokens_del: set[str] = set()
    lines: list[str] = []
    for token in parts:
        token = token.strip()
        if not token:
            continue
        if GROUP_OPENID_RE.match(token):
            openid = token.lower()
        elif QQ_NUMBER_RE.match(token):
            lines.append(f"{token}：这像是 QQ 号 —— 官方 Bot API 不给 QQ 号，认不出来。"
                         "写昵称，或让操作者在别处换 openid。")
            continue
        else:
            matches = by_name.get(_loose(token), [])
            if len(matches) == 1:
                openid = matches[0]
                lines.append(f"{token} → {names.get(openid) or ''} {openid}".replace("  ", " ").strip())
            elif matches:
                same = "；".join(f"{names.get(one) or '（没记到名字）'} {one}" for one in matches)
                lines.append(f"{token}：有多个同名的（{same}），没动 —— 请直接写 openid")
                continue
            elif is_remove:
                tokens_del.add(token)          # 老名单里可能就留着这个名字，按原样删
                lines.append(f"{token}：没记到这个名字，按原样从名单里删（若在的话）")
                continue
            else:
                lines.append(f"{token}：没有哪个见过的成员叫这个名字 —— 先让他在群里说句话，"
                             "或直接写 openid")
                continue
        if is_remove:
            tokens_del.add(openid)
        else:
            tokens_add.append(openid)
    if action == "remove":
        if not tokens_del:
            return "\n".join(lines) or "没给出要从名单里移出的人。"
        after = _write_uploaders(remove=tokens_del)
    else:
        if not tokens_add:
            return "\n".join(lines) or "没给出要加进名单的人。"
        after = _write_uploaders(add=tokens_add)
    fresh = resolve_uploaders(_load_config())
    who = "、".join(f"{fresh['names'].get(x) or '未记名'} {x}" for x in fresh["ids"])
    lines.append(f"现在能传书的人（{len(fresh['ids'])}）：{who}")
    for problem in _uploader_problems(_load_config()):
        lines.append(problem)
    lines.append(f"config.yaml 里现在是 {len(after)} 条；存盘即生效，不用重启网关。")
    return "\n".join(lines)


def _access_label(access: str, categories: list[str] | None = None) -> str:
    from . import store
    if access == store.ACCESS_ALLOWLIST:
        return "白名单可查"
    if access == store.ACCESS_GROUPS:
        return f"类别可查：{'/'.join(categories)}" if categories else "groups 未配类别（实际只有你能查）"
    return "仅管理员"


def _cmd_status(config: dict) -> str:
    from . import policy, store

    conn, embedder, _config, dim = _runtime()
    lines = []
    ok, reason = embedder.available()
    lines.append(f"嵌入后端：{'正常' if ok else '不可用'} — {embedder.model} @ {embedder.base_url}"
                 + (f"（{reason}）" if not ok else f"（{dim or '?'} 维）"))
    total = store.counts(conn)
    lines.append(f"总量：{total['docs']} 个文档 / {total['chunks']} 块 / {_fmt_number(total['chars'])} 字"
                 + (f" / 待嵌入 {total['pending']} 块" if total["pending"] else ""))
    lines.append(f"库文件：{_db_path(config)}")
    collections = store.list_collections(conn)
    if collections:
        categories = store.collection_categories(conn)
        empty = _categories_without_groups(config)
        lines.append("集合：")
        for item in collections:
            cats = categories.get(item["name"]) or []
            label = _access_label(item["access"], cats)
            if cats and all(name in empty for name in cats):
                label += "（类别里还没有群）"
            rule = policy.label(item.get("cite_policy"))
            lines.append(f"  {item['name']}：{item['docs']} 个文档 / {_fmt_number(item['chars'])} 字"
                         f"（{label}；引用规则 {rule}）")
    else:
        lines.append("集合：还没有内容，先用 /kb add <路径|链接> 入库")
    lines.append("上传：")
    lines.extend(_upload_roster_lines(config))
    lines.extend(_upload_usage_lines(config))
    return "\n".join(lines)


def _cmd_list(config: dict, collection: str = "") -> str:
    from . import store
    conn, _embedder, _config, _dim = _runtime()
    collections = store.list_collections(conn)
    if collection:
        docs = store.list_docs(conn, collections=[collection], limit=0)
    else:
        docs = store.list_docs(conn, limit=0)
    if not docs:
        return "知识库是空的。用 /kb add <路径|链接> 入库（管理员私聊里用）。"
    lines = [f"共 {len(docs)} 个文档" + (f"（集合 {collection}）" if collection else "") + "："]
    for index, row in enumerate(docs, start=1):
        flag = ""
        meta = {}
        try:
            meta = json.loads(row.get("meta") or "{}")
        except Exception:
            meta = {}
        if meta.get("quality"):
            flag = f" ⚠{','.join(meta['quality'])}"
        pending = f"，待嵌入 {row['pending']}" if row["pending"] else ""
        lines.append(f"{index}. 《{row['title']}》 [{row['collection']}] {row['pages']} 页 / "
                     f"{_fmt_number(row['chars'])} 字 / {row['chunks']} 块{pending}{flag}")
    return "\n".join(lines)


def _cmd_search(config: dict, argument: str) -> str:
    argument = (argument or "").strip()
    hits = int(config.get("console_hits") or 3)
    match = re.match(r"^(-n\s*(\d+)\s+)?(.*)$", argument)
    if match and match.group(2):
        hits = max(1, min(MAX_K, int(match.group(2))))
        argument = (match.group(3) or "").strip()
    if not argument:
        return "用法：/kb search <关键词或一句原话>  或  /kb search -n 6 <关键词>"
    result = search(argument, k=hits, admin=True)
    if not result.hits:
        return f"没搜到「{argument}」。可以 /kb list 看看库里有什么。"
    lines = [f"「{argument}」命中 {len(result.hits)} 段（channels={result.channels}）"]
    for index, hit in enumerate(result.hits, start=1):
        locator = _hit_locator(hit.label, hit.page, hit.ordinal)
        lines.append(f"\n[{index}] 《{hit.title}》 {locator}\n{hit.text}")
        if len("\n".join(lines)) > 3000:
            lines.append("\n（输出到长度上限，剩下的段没列出）")
            break
    return "\n".join(lines)


def _cmd_rm(config: dict, argument: str, admin: bool) -> str:
    from . import ingest, store
    argument = (argument or "").strip()
    if not argument.isdigit():
        return "用法：/kb rm <编号>（编号来自 /kb list）"
    index = int(argument)
    conn, _embedder, _config, _dim = _runtime()
    docs = store.list_docs(conn, limit=0)
    if not 1 <= index <= len(docs):
        return f"编号得在 1-{len(docs)} 之间。"
    row = docs[index - 1]
    title = ingest.drop_document(conn, None, int(row["id"]), who="QQ 群里删的")
    if not title:
        return "这本没删掉（可能已经不在库里了）。"
    return f"已移到回收站《{title}》（{row['chunks']} 块）。要恢复或彻底删掉，用本机面板的书库页。"


def _cmd_access(config: dict, argument: str) -> str:
    from . import store
    parts = (argument or "").split()
    conn, _embedder, _config, _dim = _runtime()
    if len(parts) == 1:                       # 只给集合名时报告现状，不改
        name = parts[0]
        access = store.collection_access(conn).get(name, store.ACCESS_ALLOWLIST)
        cats = store.collection_categories(conn).get(name, [])
        return f"集合「{name}」现在：{_access_label(access, cats)}"
    if len(parts) < 2 or parts[1] not in store.VALID_ACCESS:
        return ("用法：/kb access <集合名> allowlist|admin|groups [类别...]\n"
                "  allowlist=机器人会答的人都可查　admin=只有你能查\n"
                "  groups=只有列出的类别可查（类别→群的映射在 plugins.kb.group_categories）\n"
                "例：/kb access 书籍 groups reading")
    try:
        store.set_collection_access(conn, parts[0], parts[1], parts[2:])
    except ValueError as exc:
        return f"没改成：{exc}"
    return f"集合「{parts[0]}」现在：{_access_label(parts[1], parts[2:])}"


def _looks_like_path(text: str) -> bool:
    return bool(re.search(r"[\\/]|^[A-Za-z]:", text))


def _strict_target(text: str) -> bool:
    """能确定是目标而不是集合名：链接，或磁盘上真实存在的路径。"""
    return bool(re.match(r"^https?://\S+$", text, re.IGNORECASE)) or Path(text).exists()


def _split_add_argument(argument: str) -> tuple[str, str]:
    """``<路径|链接> [集合]`` → (目标, 集合名)。

    路径带空格要加引号。不加引号时先按“整段就是路径”理解（这是老行为，不能因为加了集合名就把
    ``C:\\我的 资料\\书.pdf`` 拆坏）；整段不是真实路径时，才从最后一个空格、再第一个空格处切，且只
    接受“后半段不像路径”的切法，否则宁可报路径不存在。
    """
    text = (argument or "").strip()
    if not text:
        return "", ""
    if text[0] in "\"'":
        end = text.find(text[0], 1)
        if end > 0:
            return text[1:end], text[end + 1:].strip()
    if _strict_target(text):
        return text, ""
    for head, sep, tail in (text.rpartition(" "), text.partition(" ")):
        head, tail = head.strip(), tail.strip()
        if not sep or not head:
            continue
        if _strict_target(head):
            return head, tail
        if _looks_like_path(head) and tail and not _looks_like_path(tail):
            return head, tail
    return text, ""


def _collection_for_add(config: dict, wanted: str) -> tuple[str, str]:
    """入库的目标集合，外加一句给操作者的提示。

    新建的集合先设成 admin：一个还没人决定过归属的集合默认 allowlist，等于每个被服务的群都能
    查，那是替操作者做了公开决定。
    """
    from . import store

    name = (wanted or "").strip() or DEFAULT_COLLECTION
    conn = _connect(config)
    if name in store.collection_access(conn):
        return name, ""
    store.set_collection_access(conn, name, store.ACCESS_ADMIN)
    return name, (f"集合「{name}」是新建的，现在只有你能查；"
                  f"要放开就发 /kb access {name} groups <类别>")


def _cmd_add(config: dict, argument: str, *, notify=None) -> str:
    target, wanted = _split_add_argument(argument)
    if not target:
        return "用法：/kb add <本地路径|网页链接> [集合]"
    is_url = bool(re.match(r"^https?://", target, re.IGNORECASE))
    path = None if is_url else Path(target)
    if path is not None and not path.exists():
        return f"路径不存在：{path}"      # 先确认目标存在，再建集合：拼错一个路径不该留下空集合
    collection, hint = _collection_for_add(config, wanted)
    if is_url:
        return _start_background(_ingest_url_job, config, target, notify=notify,
                                 collection=collection, note=hint)
    return _start_background(_ingest_path_job, config, str(path), notify=notify,
                             collection=collection, note=hint)
def _start_background(worker, config: dict, target: str, *, notify=None, note: str = "",
                      **kwargs) -> str:
    """Ingestion can take minutes (or hours for a directory): run it off the gateway thread
    and report the result through the notify callback instead of blocking the reply."""
    from . import store

    def run() -> None:
        try:
            summary = worker(config, target, notify=notify, **kwargs)
        except Exception as exc:
            logger.warning("kb: ingestion failed for %s: %s", target, exc, exc_info=True)
            summary = f"入库失败：{type(exc).__name__}: {exc}"
        if notify:
            try:
                notify(summary)
            except Exception:
                logger.debug("kb: notify callback failed", exc_info=True)

    thread = threading.Thread(target=run, name="kb-ingest", daemon=True)
    thread.start()
    return (f"已开始入库：{target}" + (f"\n{note}" if note else "")
            + "\n跑完会发消息告诉你结果。")


def _ingest_path_job(config: dict, target: str, *, notify=None, collection: str = "") -> str:
    from . import ingest
    conn = _connect(config)
    embedder = _embedder(config)
    ocr_options = _ocr_options(config)
    name = collection or DEFAULT_COLLECTION
    path = Path(target)
    if path.is_dir():
        results = ingest.ingest_directory(conn, embedder, path, collection=name,
                                          ocr_options=ocr_options)
        skipped = [r for r in results if r.skipped]
        lines = [f"目录 {path.name}：{len(results)} 个文件，{len(results) - len(skipped)} 个入库"]
        for item in results[:12]:
            lines.append("· " + item.summary())
        if len(results) > 12:
            lines.append(f"（余下 {len(results) - 12} 个省略）")
        done, failed, left = ingest.embed_pending(conn, embedder)
        lines.append(f"嵌入：新增 {done} 块" + (f"，失败 {failed}" if failed else "")
                     + (f"，还剩 {left}" if left else ""))
        return "\n".join([f"集合：{name}"] + lines)
    result = ingest.ingest_file(conn, embedder, path, collection=name, ocr_options=ocr_options,
                                on_duplicate="keep")   # 控制台里不静默丢弃：相似就两份都留并在结果里注明
    return f"集合：{name}\n" + result.summary()


def _ingest_url_job(config: dict, target: str, *, notify=None, collection: str = "") -> str:
    from . import ingest
    text, title = fetch_url_text(target)
    if not _page_is_readable(text):
        return (f"抓不到正文：{target}"
                f"（只拿到 {len((text or '').strip())} 字，可能是要浏览器渲染的页面）")
    conn = _connect(config)
    embedder = _embedder(config)
    name = collection or "网页"
    result = ingest.ingest_text(conn, embedder, text, title=title, collection=name,
                                source=target, source_type="html")
    return (f"集合：{name}\n网页 {title}：{result.chars} 字 → {result.chunks} 块，"
            f"已嵌入 {result.embedded}")

def fetch_url_text(url: str) -> tuple[str, str]:
    """Fetch and reduce a page to text (httpx + the extractor in ``extract.py``).

    Only http(s) URLs reach this path — the caller is the web-intake tool, which validates the
    scheme — and the page is the operator's own material, so this does not add a second SSRF
    policy on top of the transport's.
    """
    if not str(url).lower().startswith(("http://", "https://")):
        return "", str(url)
    try:
        import httpx
        from . import extract
        response = httpx.get(url, timeout=30.0, follow_redirects=True,
                             headers={"User-Agent": "Mozilla/5.0 (kb-ingest)"})
        response.raise_for_status()
        markup = response.text
        title = url
        found = re.search(r"<title[^>]*>(.*?)</title>", markup, re.IGNORECASE | re.DOTALL)
        if found:
            title = extract.clean_text(found.group(1))[:120] or url
        blocks = extract.html_blocks(markup, title=title)
        return "\n\n".join(b.text for b in blocks), title
    except Exception as exc:
        logger.warning("kb: fetch failed for %s: %s", url, exc)
        return "", url


def _page_is_readable(text: str) -> bool:
    """正文短到不像一篇文章的抓取结果按失败处理。

    ``fetch_url_text`` 抓不到时退回 httpx，拿回来的是 JS 外壳（实测豆瓣笔记 20 字），长度非零，
    旧逻辑会把它当正文写成「有标题、没内容」的文档。这里给入库这条路一个下限。
    """
    return len(str(text or "").strip()) >= URL_INTAKE_MIN_CHARS


def _cmd_help() -> str:
    return (
        "/kb — 知识库（只在管理员私聊里可用）\n"
        "/kb status — 嵌入后端、总量、集合、库文件位置\n"
        "/kb list [集合] — 有哪些文档\n"
        "/kb search [-n N] <关键词或原话> — 直接看命中的原文\n"
        "/kb add <本地路径|网页链接> [集合] — 入库（目录递归，后台跑完通知你；新集合先建成仅你可查）\n"
        "/kb rm <编号> — 把文档移进回收站（编号来自 /kb list；可恢复，彻底删在面板里）\n"
        "/kb dup keep|replace|cancel [编号] — 回答上传时的查重提问（10 分钟不答 = 不入库）\n"
        "/kb access [集合 [allowlist|admin|groups [类别...]]] — 谁能查这个集合\n"
        "/kb groups — 群名 → openid，以及每个类别里有谁\n"
        "/kb allow <类别> <群名|openid>... — 把一个群加进类别（名字会换成 openid 存下来）\n"
        "/kb deny <类别> <群名|openid>... — 从类别里移出\n"
        "/kb uploader [add|remove <昵称|openid>] — 谁能传书：私聊发给机器人，或在群里发（昵称换成 openid 存下来）\n"
        "/kb reembed --yes — 换嵌入模型后重嵌入（后台）\n"
        "/kb classify — 扫一遍全部文档，出「这本书该归哪个集合」的报告（只判不搬）\n"
        "/kb classify apply — 按那份报告落库（把握不够的留在原地）\n"
        "命令行等价：kb.py status|list|add|search|rm|access|reembed\n"
        "命令行另有 kb.py export --to <目标库> <集合> — 把一个集合（含向量）复制成独立的库文件"
    )


def _cmd_kb(raw: str) -> str:
    """Handler for /kb. Fails closed: anything that is not the operator's own surface is
    refused, and so is a group chat even for the operator (the console is a private surface)."""
    argument = (raw or "").strip()
    config = _load_config()
    who = _caller()
    parts = argument.split(None, 1)
    command = (parts[0] if parts else "status").lower()
    rest = parts[1] if len(parts) > 1 else ""
    if not who.get("local"):
        if str(who.get("chat_type") or "").lower() not in DM_CHAT_TYPES:
            return ""  # groups never see the console (silent, like the ACL drops)
        if not _is_admin_caller(config):
            # 上传者未必是管理员，但上传回执必须由他回一句 keep/replace/cancel：
            # 只放行 dup 这一个子命令，其余照旧静默拒绝。
            if command in ("dup", "重复") and _is_uploader(config, who):
                return _cmd_dup(config, who, rest)
            return ""
    try:
        if command in ("status", "状态", ""):
            return _cmd_status(config)
        if command in ("list", "列表"):
            return _cmd_list(config, rest.strip())
        if command in ("search", "s", "查"):
            return _cmd_search(config, rest)
        if command in ("add", "入库"):
            return _cmd_add(config, rest, notify=None)
        if command in ("rm", "del", "删除"):
            return _cmd_rm(config, rest, admin=True)
        if command in ("dup", "重复"):
            return _cmd_dup(config, who, rest)
        if command == "access":
            return _cmd_access(config, rest)
        if command in ("groups", "群"):
            return _cmd_groups(config)
        if command in ("allow", "允许"):
            return _cmd_allow(config, rest)
        if command in ("deny", "移除"):
            return _cmd_allow(config, rest, remove=True)
        if command in ("uploader", "uploaders", "上传名单"):
            return _cmd_uploader(config, rest)
        if command == "reembed":
            if rest.strip() != "--yes":
                return "重嵌入会把所有向量清掉重算，确认请发 /kb reembed --yes"
            return _start_background(_reembed_job, config, "--yes", notify=None)
        if command in ("classify", "分类"):
            return _cmd_classify(config, rest)
        if command in ("help", "帮助", "?"):
            return _cmd_help()
        return _cmd_help()
    except Exception as exc:
        logger.warning("kb console error: %s", exc, exc_info=True)
        return f"出错了：{type(exc).__name__}: {exc}"


def _reembed_job(config: dict, target: str, *, notify=None) -> str:
    from . import ingest
    conn = _connect(config)
    embedder = _embedder(config)
    done, failed, left = ingest.reembed(conn, embedder)
    return f"重嵌入完成：{done} 块" + (f"，失败 {failed}" if failed else "") + (f"，剩余 {left}" if left else "")


# -------------------------------------------------------------------------- 上传（QQ 路径）
# 形状：准入 → 立刻回执 → 串行入库 → 查重 → 两步回执（设计见 plugins\kb\DESIGN_upload.md）。
# 与 /kb add 的区别只有一个，但很关键：上传的人不一定是操作者，所以每一条消息都要发给**他**，
# 而不是发给管理员；10 分钟内没回答的疑似重复不入库。

UPLOAD_PENDING_COLLECTION = "待整理"   # §9②：上传的书进这个集合（access=admin，只有操作者能查）
UPLOAD_PENDING_DESCRIPTION = (
    "上传待整理：把文件发给机器人——私聊直接发，群里由名单里的人发（或引用文件 @ 机器人）——"
    "书先落这里（只有管理员能看见）。看过再挪到正式集合。")
UPLOAD_DECISION_TTL = 600              # §4：疑似重复 10 分钟不回 → 不入库
UPLOAD_STATE_FILENAME = "uploads.json"
UPLOAD_AUDIT_FILENAME = "kb-upload.jsonl"
DM_CHAT_TYPES = ("dm", "c2c", "direct", "private")

_UPLOAD_LOCK = threading.RLock()
_UPLOAD_SLOTS: threading.BoundedSemaphore | None = None
_UPLOAD_SLOTS_SIZE = 0
_UPLOAD_TIMERS: dict = {}


def _upload_dir() -> Path:
    return _danta_home() / STATE_SUBDIR / "uploads"


def _upload_state_path() -> Path:
    return _danta_home() / STATE_SUBDIR / UPLOAD_STATE_FILENAME


def _load_upload_state() -> dict:
    """Quota + pending decisions. A corrupt file must not stop uploads: start over instead."""
    try:
        raw = json.loads(_upload_state_path().read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            raw.setdefault("quota", {})
            raw.setdefault("pending", {})
            return raw
    except FileNotFoundError:
        pass
    except Exception as exc:
        logger.warning("kb: uploads.json 读不动（%s），按空的算", exc)
    return {"quota": {}, "pending": {}}


def _save_upload_state(state: dict) -> None:
    path = _upload_state_path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix(".json.tmp")
        temp.write_text(json.dumps(state, ensure_ascii=False, indent=1), encoding="utf-8")
        temp.replace(path)
    except Exception as exc:
        logger.warning("kb: uploads.json 写不进去（%s）", exc)


def _today() -> str:
    return time.strftime("%Y-%m-%d")


def _uploader_ids(config: dict | None = None) -> set[str]:
    """Who may upload: ``plugins.kb.uploaders`` plus the operator, implicitly.

    名单条目可以是 openid，也可以是**昵称**（``resolve_uploaders``：唯一命中才转，重名或没人叫
    这个名字都不授权）。改 config.yaml 下一次判断就生效，不用重启网关。
    """
    return set(resolve_uploaders(config)["ids"])


def _is_uploader(config: dict | None = None, who: dict | None = None) -> bool:
    """A private-chat caller allowed to upload. Groups are not an upload surface: user openids
    arrive from every room, so honouring one there would hand upload rights to a whole room."""
    who = who or _caller()
    if who.get("local"):
        return True
    if str(who.get("chat_type") or "").strip().lower() in GROUP_CHAT_TYPES:
        return False
    user = str(who.get("user_id") or "").strip().lower()
    return bool(user) and user in _uploader_ids(config)


def _quota_used(state: dict, uploader: str) -> int:
    return int((state.get("quota", {}).get(_today(), {}) or {}).get(uploader, 0) or 0)


def _charge_upload(state: dict, uploader: str) -> int:
    """Count one upload against today's quota; returns the new count."""
    quota = state.setdefault("quota", {})
    day = quota.setdefault(_today(), {})
    day[uploader] = int(day.get(uploader, 0) or 0) + 1
    for stale in [d for d in quota if d != _today()]:      # 只留今天，这个文件不该长大
        quota.pop(stale, None)
    return day[uploader]


def _release_upload(state: dict, uploader: str) -> None:
    """Give the charge back when the upload never started (no free slot, unreadable file)."""
    day = (state.get("quota", {}) or {}).get(_today(), {}) or {}
    if day.get(uploader):
        day[uploader] = max(1, int(day[uploader])) - 1


def _upload_slots(config: dict):
    """The serial queue (``upload_queue_max``). One slot = one upload in flight; a caller with
    no free slot is told to try later instead of piling a second 300 MB book onto the embedder."""
    global _UPLOAD_SLOTS, _UPLOAD_SLOTS_SIZE
    size = max(1, int(config.get("upload_queue_max") or 1))
    with _UPLOAD_LOCK:
        if _UPLOAD_SLOTS is None or _UPLOAD_SLOTS_SIZE != size:
            _UPLOAD_SLOTS = threading.BoundedSemaphore(size)
            _UPLOAD_SLOTS_SIZE = size
        return _UPLOAD_SLOTS


def _new_token() -> str:
    return f"{int(time.time()):x}{os.urandom(3).hex()}"


def _safe_upload_name(name: str, *, limit: int = 80) -> str:
    """A filesystem-safe name that *keeps its extension* (Fix 33).

    The clamp used to run over the whole string, and the QQ cache prefix spent the budget: a
    90-character ``doc_<hex>_<title>.epub`` was staged as ``…Psychopedis`` with no suffix, so the
    extractor answered ``ValueError: unsupported file type: `` and the uploader got a failure
    receipt for a perfectly good book (2026-10-11 21:59, group upload of 《开放马克思主义1》).
    Shorten the stem, never the extension.
    """
    safe = re.sub(r"[^\w.一-鿿\-]+", "_", str(name or "")).strip("._-") or "upload"
    if len(safe) <= limit:
        return safe
    stem, dot, ext = safe.rpartition(".")
    if dot and stem and len(ext) <= 12:
        return f"{stem[:max(1, limit - len(ext) - 1)]}.{ext}"
    return safe[:limit]


# The QQ adapter caches every download as ``doc_<hex>_<the sender's file name>``; that prefix is a
# transport detail and must not reach a receipt or a book title (Fix 33).
_ADAPTER_CACHE_PREFIX_RE = re.compile(r"^doc_[0-9a-fA-F]{6,}_")


def _upload_display_name(raw: str) -> str:
    name = str(raw or "").strip()
    stripped = _ADAPTER_CACHE_PREFIX_RE.sub("", name).strip()
    return stripped or name or "文件"


def _stage_upload(source: Path, token: str, name: str) -> Path | None:
    """Copy the file into ``$DANTA_HOME/knowledge/uploads/`` before anything else.

    QQ's download cache path carries an ``rkey`` that expires; the uploader gets ten minutes to
    answer a duplicate question, and the answer has to be able to re-ingest the same bytes.
    """
    try:
        target_dir = _upload_dir()
        target_dir.mkdir(parents=True, exist_ok=True)
        safe = _safe_upload_name(_upload_display_name(name))
        staged = target_dir / f"{token}__{safe}"
        with open(source, "rb") as src, open(staged, "wb") as dst:
            while True:
                chunk = src.read(1024 * 1024)
                if not chunk:
                    break
                dst.write(chunk)
        return staged
    except Exception as exc:
        logger.warning("kb: 上传文件转存失败（%s）", exc)
        return None


def _drop_staged(path: str) -> None:
    if not path:
        return
    try:
        Path(path).unlink()
    except FileNotFoundError:
        pass
    except Exception as exc:
        logger.debug("kb: 删不掉暂存文件 %s（%s）", path, exc)


def _audit_upload(entry: dict) -> None:
    """One JSON line per upload in ``logs/kb-upload.jsonl`` — who uploaded what, and what the
    duplicate check decided. Same shape as the QQ audit log so one reader can scan both."""
    try:
        path = _danta_home() / "logs" / UPLOAD_AUDIT_FILENAME
        path.parent.mkdir(parents=True, exist_ok=True)
        record = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
        record.update(entry)
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    except Exception as exc:
        logger.debug("kb: 上传审计写不进去（%s）", exc)


def _visible_title(title: str, config: dict, *, uploader: str = "") -> str:
    """Full book title for someone on the DM allowlist, a truncated one for anyone else.

    An uploader who is not on the private-chat allowlist may see library *existence* and a
    similarity percentage (that is what makes the duplicate question answerable at all), but not
    a title they would not otherwise be allowed to read.
    """
    text = str(title or "").strip() or "（无书名）"
    allowed = bool(uploader) and uploader in _dm_allowlist_ids(config)
    if allowed:
        return text
    limit = max(4, int(config.get("dup_title_visible_chars") or 12))
    return text if len(text) <= limit else text[:limit] + "…"


def _upload_usage_lines(config: dict) -> list[str]:
    """Today's upload counts and open duplicate questions, for ``/kb status``.

    名单里的人用**昵称**显示（openid 是人认不出来的 32 位串）；不在名单里的（名单改过之后还有人
    在传）点名说一下，别让人以为系统漏了。
    """
    with _UPLOAD_LOCK:
        state = _load_upload_state()
    quota = max(0, int(config.get("upload_daily_quota") or 0))
    roster = resolve_uploaders(config)
    names = roster["names"]
    known = set(roster["ids"])
    out: list[str] = []
    for uploader, used in sorted(((state.get("quota") or {}).get(_today()) or {}).items(),
                                 key=lambda item: -int(item[1] or 0)):
        who = names.get(str(uploader).lower()) or str(uploader)
        if str(uploader).lower() not in known:
            who += "（已不在上传名单里）"
        out.append(f"  {who}：今天 {int(used or 0)} 本" + (f"/{quota}" if quota else "（不限）"))
    for pending in (state.get("pending") or {}).values():
        created = float(pending.get("created") or time.time())
        left = max(0, int((created + UPLOAD_DECISION_TTL - time.time()) / 60))
        owner = str(pending.get("uploader") or "").lower()
        out.append(f"  待定 #{pending.get('doc_id')}"
                   f"《{_visible_title(str(pending.get('title') or ''), config, uploader=owner)}》"
                   f"—— 等 {names.get(owner) or owner} 答复，还剩 {left} 分钟")
    if not out:
        out.append("  今天还没有人上传" + (f"（每人上限 {quota} 本/天）" if quota else "（现在不限本数）"))
    return out


def _upload_roster_lines(config: dict) -> list[str]:
    """能传书的人（名字 + openid 前 8 位），以及名单里写坏了的条目。"""
    result = resolve_uploaders(config)
    names = result["names"]
    parts: list[str] = []
    for who in result["ids"]:
        label = names.get(who, "")
        tag = "管理员" if who in set(result["admins"]) else "名单"
        parts.append(f"{label} {who[:8]}…（{tag}）" if label else f"{who}（{tag}）")
    out = [f"  能传书的人（{len(result['ids'])}）：" + ("、".join(parts) if parts else "无")]
    out.extend(_uploader_problems(config))
    return out


def _upload_audit_tail(limit: int = 6) -> list[dict]:
    """The last few upload audit rows, newest first (``logs/kb-upload.jsonl``).

    The panel needs this: 「他到底传没传进来」的答案在审计里，而审计是一行行 JSON，不该让人去翻。
    """
    if limit <= 0:
        return []
    path = _danta_home() / "logs" / UPLOAD_AUDIT_FILENAME
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []
    out: list[dict] = []
    for line in reversed(lines[-limit * 4:]):
        try:
            row = json.loads(line)
        except Exception:
            continue
        if isinstance(row, dict):
            out.append(row)
        if len(out) >= limit:
            break
    return out


def upload_status(config: dict) -> dict:
    """谁能传、今天每人传了几本、有谁在等答复、最近几次上传 —— 面板要用的一份结构化数据。

    ``/kb status`` 用的是上面那几行文本；这里是同一份依据的字典版（面板画表格用）。面板的集合表
    是照库里已有的行画的，而上传的落点是 access=admin 且一开始是空的：没有这一块，整条上传路径
    在面板上就是不可见的（2026-10-11 操作者问「我怎么确认」，翻不到任何东西）。
    """
    with _UPLOAD_LOCK:
        state = _load_upload_state()
    quota = max(0, int(config.get("upload_daily_quota") or 0))
    resolved = resolve_uploaders(config)
    allowed = set(resolved["ids"])
    names = resolved["names"]
    admins = set(resolved["admins"])
    used = (state.get("quota") or {}).get(_today()) or {}
    waiting: list[dict] = []
    for pending in (state.get("pending") or {}).values():
        created = float(pending.get("created") or time.time())
        owner = str(pending.get("uploader") or "").lower()
        waiting.append({
            "doc_id": int(pending.get("doc_id") or 0),
            "title": _visible_title(str(pending.get("title") or ""), config, uploader=owner),
            "uploader": owner,
            "name": names.get(owner, ""),
            "left_minutes": max(0, int((created + UPLOAD_DECISION_TTL - time.time()) / 60)),
            "similarity": round(float(pending.get("similarity") or 0), 4),
        })
    waiting.sort(key=lambda item: item["left_minutes"])
    return {
        "collection": UPLOAD_PENDING_COLLECTION,
        "quota": quota,
        "unlimited": quota <= 0,
        "ttl_minutes": int(UPLOAD_DECISION_TTL // 60),
        "roster": [{"id": who, "name": names.get(who, ""), "admin": who in admins}
                   for who in sorted(allowed)],
        "roster_problems": _uploader_problems(config),
        "dm": sorted(_dm_allowlist_ids(config)),
        "today": [{"id": str(who), "used": int(count or 0), "in_roster": str(who) in allowed,
                   "name": names.get(str(who).lower(), "")}
                  for who, count in sorted(used.items(), key=lambda item: -int(item[1] or 0))],
        "waiting": waiting,
        "recent": _upload_audit_tail(),
    }


def _notify_text(text: str, *, to_user: str = "", chat_id: str = "", to_chat: bool = False,
                 at_user: str = "", anchor: str = "", anchor_ts: float = 0.0) -> None:
    """Send one line through the transport plugin (it owns the adapter).

    ``to_user`` is the DM target; ``to_chat`` sends to the group instead (the first receipt of a
    group upload). With neither, the old behaviour: the admins.

    ``at_user`` asks the transport to really @ somebody (QQ needs ``<@openid>`` for that, and it
    only renders in a group). ``anchor``/``anchor_ts`` are the passive anchor of the message that
    started this job: QQ answers a spent window with a 400, so the transport decides whether the
    anchor is still usable instead of sending blindly. Neither is required.
    """
    if _CTX is None:
        logger.debug("kb: no plugin context yet; notification dropped")
        return
    payload = {"text": text}
    if to_user:
        payload["to_user"] = to_user
    if chat_id:
        payload["chat_id"] = chat_id
    if to_chat:
        payload["to_chat"] = True
    if at_user:
        payload["at_user"] = at_user
    if anchor:
        payload["anchor"] = anchor
    if anchor_ts:
        payload["anchor_ts"] = float(anchor_ts)
    try:
        _CTX.emit("notify", payload)
    except Exception as exc:
        logger.debug("kb: notify emit failed (%s)", exc)


def _pending_for(state: dict, uploader: str, key: str = "") -> tuple[str, dict] | None:
    """The pending decision this uploader is answering: by token, by doc id, or «the only one»."""
    wanted = str(key or "").strip().lower()
    rows = [(t, p) for t, p in (state.get("pending") or {}).items()
            if str(p.get("uploader") or "").lower() == uploader]
    if wanted:
        for token, pending in rows:
            if token.lower() == wanted or str(pending.get("doc_id")) == wanted:
                return token, pending
        return None
    if len(rows) == 1:
        return rows[0]
    return None


def _expire_uploads(*, reply=None) -> list[str]:
    """Drop stale pending decisions, their staged files, and (if asked) say so.

    Driven by a timer *and* swept on every ``/kb dup`` / upload, because a plugin reload loses
    the timers while the ``uploads.json`` entries survive on disk.
    """
    now = time.time()
    expired: list[tuple[str, dict]] = []
    with _UPLOAD_LOCK:
        state = _load_upload_state()
        for token, pending in list((state.get("pending") or {}).items()):
            created = float(pending.get("created") or 0)
            if not created or now - created < UPLOAD_DECISION_TTL:
                continue
            state["pending"].pop(token, None)
            expired.append((token, pending))
        if expired:
            _save_upload_state(state)
    messages: list[str] = []
    for token, pending in expired:
        _drop_staged(str(pending.get("path") or ""))
        _UPLOAD_TIMERS.pop(token, None)
        name = str(pending.get("title") or "那本书")
        message = f"《{name}》10 分钟没等到你的答复，按不入库处理了（库里已有很可能是它的那一本）。"
        messages.append(message)
        _audit_upload({"event": "decision", "outcome": "expired", "doc_id": pending.get("doc_id"),
                       "name": name, "uploader": pending.get("uploader")})
        if reply is not None:
            reply(message, str(pending.get("uploader") or ""))
    return messages


def _schedule_expiry(token: str, reply=None) -> None:
    def fire() -> None:
        _expire_uploads(reply=reply)

    timer = threading.Timer(UPLOAD_DECISION_TTL + 5, fire)
    timer.daemon = True
    _UPLOAD_TIMERS[token] = timer
    timer.start()


def _upload_result_message(result, config: dict, *, uploader: str, name: str) -> tuple[str, str]:
    """(message, outcome) for an ingest that actually ran. Duplicates are reported, not hidden."""
    dup = getattr(result, "dup", None)
    if getattr(result, "skipped", False) and dup is not None and dup.level == "exact":
        return (f"《{name}》库里已经有一模一样的了：#{dup.doc_id}"
                f"《{_visible_title(dup.title, config, uploader=uploader)}》。没有重复入库。",
                "exact")
    if getattr(result, "skipped", False):
        return (f"《{name}》没入库（{result.reason}）。", "skip")
    line = f"《{name}》已入库：#{result.doc_id}，{result.pages} 页 / {result.chars} 字 → " \
           f"{result.chunks} 块，已嵌入 {result.embedded}"
    line += f"（{result.reason}）" if result.reason else ""
    if dup is not None and dup.level != "none":
        # ``dup_similarity_threshold`` is a percentage floor (0 = report every hint). It exists so
        # the operator can quiet the long tail of weak hints without touching the thresholds that
        # actually decide anything (``store.MAYBE_JACCARD`` / ``store.DUP_JACCARD``).
        try:
            floor = float(config.get("dup_similarity_threshold") or 0)
        except (TypeError, ValueError):
            floor = 0.0
        if dup.similarity * 100 >= floor:
            line += (f"\n注意：库里还有一本很可能是它：#{dup.doc_id}"
                     f"《{_visible_title(dup.title, config, uploader=uploader)}》"
                     f"（相似度 {dup.similarity * 100:.0f}%）。两份都留着了。")
    return line, "ingested"


def _classify_log_path(config: dict) -> Path:
    raw = str(config.get("classify_log") or "").strip() or "logs/kb-classify.jsonl"
    path = Path(raw)
    return path if path.is_absolute() else (_danta_home() / path)


def _classify_report_path(config: dict) -> Path:
    raw = str(config.get("classify_report") or "").strip() or "knowledge/classify-report.jsonl"
    path = Path(raw)
    return path if path.is_absolute() else (_danta_home() / path)


def _cmd_classify(config: dict, rest: str) -> str:
    """`/kb classify` 出报告（只判不搬），`/kb classify apply` 才落库。"""
    mode = str(rest or "").strip().lower()
    if mode not in ("", "report", "报告", "apply", "落库", "--apply"):
        return "用法：/kb classify 出报告（只判不搬）；/kb classify apply 按报告落库"
    threading.Thread(target=lambda: _classify_job(config, mode, notify=None),
                     name="kb-classify", daemon=True).start()
    if mode in ("apply", "落库", "--apply"):
        return "开始按报告落库（后台跑，跑完发消息告诉你）。"
    return "开始扫全部文档出分类报告（后台跑，跑完发消息告诉你）。"


def _classify_job(config: dict, target: str, *, notify=None) -> str:
    """回溯：先把「打算怎么归」写成报告；`apply` 读那份报告才真的搬书。

    报告先行的理由是几百本书一次搬完不可逆（`群聊记录` 这种非主题集合还会被搬错），
    所以判定与落库分成两条命令：两边都调同一个 `classify.decide`，口径不会分叉。
    """
    from . import classify as classify_mod

    conn = _connect_fresh(config)
    mode = str(target or "").strip().lower()
    report = _classify_report_path(config)
    try:
        threshold = float(config.get("classify_min_confidence",
                                     classify_mod.DEFAULT_MIN_CONFIDENCE))
    except (TypeError, ValueError):
        threshold = classify_mod.DEFAULT_MIN_CONFIDENCE
    if mode in ("apply", "落库", "--apply"):
        if not report.exists():
            text = f"还没出过报告（{report}）。先发 /kb classify。"
        else:
            proposals = []
            for line in report.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    proposals.append(json.loads(line))
                except (TypeError, ValueError):
                    continue
            counts = classify_mod.apply_proposals(conn, proposals, config=config,
                                                  log_path=_classify_log_path(config))
            text = (f"分类报告已落库：挪走 {counts['moved']} 本，"
                    f"把握不够留在原地 {counts['low']} 本，跳过 {counts['skipped']} 本"
                    f"（非主题集合、已在目标集合、书不存在），失败 {counts['failed']} 本。"
                    f"明细见 {_classify_log_path(config)}。")
        _notify_admins(text)
        if notify:
            notify(text)
        return text
    choices = classify_mod._choices_from(config)
    llm = (_CTX.llm if _CTX is not None else None)
    rows = conn.execute("SELECT id, title, collection FROM docs ORDER BY id").fetchall()
    report.parent.mkdir(parents=True, exist_ok=True)
    tally: dict[str, int] = {}
    below = unjudged = scanned = 0
    lines: list[str] = []
    for row in rows:
        doc_id = int(row["id"])
        was = str(row["collection"])
        if was in classify_mod.NON_SUBJECT_COLLECTIONS:
            continue
        verdict = classify_mod.decide(
            conn, llm, title=str(row["title"] or ""),
            filename=classify_mod.doc_filename(conn, doc_id),
            body=classify_mod.excerpt(conn, doc_id), choices=choices)
        scanned += 1
        if not verdict.ok:
            unjudged += 1
        elif verdict.collection:
            tally[verdict.collection] = tally.get(verdict.collection, 0) + 1
            if verdict.confidence < threshold:
                below += 1
        lines.append(json.dumps({"doc_id": doc_id, "title": str(row["title"] or ""),
                                 "was": was, "proposed": verdict.collection,
                                 "confidence": round(verdict.confidence, 4),
                                 "ok": verdict.ok, "reason": verdict.reason,
                                 "model": verdict.model, "note": verdict.note},
                                ensure_ascii=False))
        if scanned % 25 == 0:
            logger.info("kb: 分类回溯进行中 %s 本", scanned)
    report.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    top = "，".join(f"{name} {count}" for name, count in
                    sorted(tally.items(), key=lambda kv: -kv[1]))
    text = (f"分类报告出来了：扫了 {scanned} 本（非主题集合跳过）。模型想归：{top or '（没有）'}。"
            f"其中把握不足 {below} 本、没判出 {unjudged} 本，都要人过目。"
            f"报告在 {report}；要落库发 /kb classify apply。")
    _notify_admins(text)
    if notify:
        notify(text)
    return text


def _member_groups(member: str) -> tuple[str, ...]:
    """这个成员出现在哪些群里：``member-names.json`` 的 ``members`` 键是「群|成员」。"""
    path = _name_cache_path()
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        members = raw.get("members") or {}
    except Exception:
        logger.debug("kb: 成员昵称缓存读不出来，按「不在任何群」算", exc_info=True)
        return ()
    wanted = str(member or "").strip().lower()
    if not wanted:
        return ()
    found: list[str] = []
    for key in members:
        chat, _, who = str(key).partition("|")
        if who.strip().lower() == wanted and chat.strip():
            found.append(chat.strip().lower())
    return tuple(dict.fromkeys(found))


def _group_collections(config: dict, chat_id: str, known: set[str], conn) -> tuple[str, ...]:
    """这个群查得到的、够格的分类候选。

    类别由 ``group_categories`` 给这个群，可见性由 ``store.collections_visible_to`` 算——两个
    都要满足，这才是「上传的那个群里读得到」。没配类别的群得到空元组：那个群一本都查不到，分类
    就不该替它猜（2026-10-13 操作者的规则：群 D收的文件不许落到「其它资料」）。读不到 store
    也返回空：宁可不分类，也不把书归到读者看不见的地方。
    """
    from . import store

    cats = _caller_categories(config, {"chat_id": chat_id, "chat_type": "group"})
    if not cats:
        return ()
    try:
        visible = store.collections_visible_to(conn, admin=False, categories=cats)
    except Exception as exc:
        logger.warning("kb: 读不到群可见集合（%s），这次不自动分类", exc)
        return ()
    return tuple(name for name in visible if name in known)


def _upload_choices(config: dict, *, uploader: str, chat_id: str, chat_type: str,
                    conn) -> tuple[str, ...] | None:
    """这本书允许被自动归到哪些集合；``None`` = 不限制。

    群上传：只能归到那个群查得到的候选——上传的地方就是书要露面的地方。私聊上传按人算：管理员
    不限，名单里的人取他所在各群可得集合的并集（操作者 2026-10-13 的选择：谁读得到就归给谁）。
    """
    from . import classify as classify_mod

    known = set(classify_mod._choices_from(config))
    if str(chat_type or "").strip().lower() in GROUP_CHAT_TYPES:
        return _group_collections(config, str(chat_id or ""), known, conn)
    member = str(uploader or "").strip().lower()
    if not member or member in _admin_ids(config):
        return None
    out: set[str] = set()
    for chat in _member_groups(member):
        out.update(_group_collections(config, chat, known, conn))
    return tuple(sorted(out))


def _announce_classification(config: dict, result: dict, *, uploader: str, name: str,
                             chat_id: str, chat_type: str, msg_id: str,
                             started: float, done_line: str = "") -> None:
    """把「这本书归到哪了」告诉上传者。

    群上传就在那个群里 **真 @ 他**（他刚在那儿传的书，书也是在那儿露的面）；私聊上传就私聊他
    ——私聊里 @ 不出东西。没归成的时候不许说「归好了」：只说留在待整理，并把管理员也叫上，
    因为待整理只有管理员看得见。

    ``done_line`` 非空 = 群上传「传好了」那句并进同一条消息（操作者 2026-10-13：同一次上传只
    @ 一次）；私聊那条结果回执此时由调用方省掉，失败/重复仍然走私聊。
    """
    action = str(result.get("action") or "")
    title = str(result.get("title") or name or "那本书")
    doc_id = int(result.get("doc_id") or 0)
    tag = f"#{doc_id} " if doc_id else ""
    group = chat_type in GROUP_CHAT_TYPES
    pending = str(config.get("uploads_collection") or UPLOAD_PENDING_COLLECTION)
    reason = str(result.get("note") or result.get("reason") or "").strip()
    confidence = float(result.get("confidence") or 0) * 100
    if done_line:
        if action == "moved":
            line = f"{done_line}归到「{result.get('collection')}」了（把握 {confidence:.0f}%）。"
        elif action in ("low", "kept", "failed", "same"):
            line = f"{done_line}没归到它查得到的那个集合里，先留在「{pending}」，等管理员过目。"
        else:
            # off / skipped / error：分类没跑成或没轮到它，别拿分类说事，只把「传好了」说清楚。
            line = done_line
        _notify_text(line, to_user=uploader, chat_id=chat_id, to_chat=True, at_user=uploader,
                     anchor=msg_id, anchor_ts=started)
        if action in ("low", "kept", "failed", "same"):
            _notify_admins(f"知识库：{line}分类结果是「{result.get('collection') or '无'}」"
                           f"（把握 {confidence:.0f}%"
                           f"{'，' + reason if reason else ''}）。")
        return
    if action == "moved":
        line = (f"《{title}》{tag}归到「{result.get('collection')}」了"
                f"（把握 {float(result.get('confidence') or 0) * 100:.0f}%）。")
        _notify_text(line, to_user=uploader, chat_id=chat_id, to_chat=group,
                     at_user=uploader if group else "",
                     anchor=msg_id if group else "",
                     anchor_ts=started if group else 0.0)
        return
    if action in ("low", "kept", "failed", "same"):
        line = f"《{title}》{tag}没归到现有那几个集合里，先留在「{pending}」，等管理员过目。"
        _notify_text(line, to_user=uploader, chat_id=chat_id)
        _notify_admins(f"知识库：{line}分类结果是「{result.get('collection') or '无'}」"
                       f"（把握 {float(result.get('confidence') or 0) * 100:.0f}%"
                       f"{'，' + reason if reason else ''}）。")


def _classify_upload(config: dict, *, doc_id: int, uploader: str, name: str, chat_id: str,
                     chat_type: str, msg_id: str, started: float, done_line: str = "") -> dict:
    """入库之后给这本书定集合：够了就挪、不够就留在原地，然后按场合通知上传者。

    跑在上传线程里、**回执之后** —— 上传者已经知道书进来了，所以这一步失败只丢一次分类，
    不会丢回执。``done_line`` 非空 = 群上传：「传好了」那句和分类结果合成一条 @ 他，所以
    连「分类关着」这种情况也得走一趟通知，否则群里等不到那句话。
    """
    from . import classify as classify_mod

    if not bool(config.get("classify_enabled", True)) or not doc_id:
        result = {"doc_id": doc_id, "action": "off"}
    else:
        conn = None
        try:
            conn = _connect_fresh(config)
            pending = str(config.get("uploads_collection") or UPLOAD_PENDING_COLLECTION)
            result = classify_mod.classify_doc(
                conn, (_CTX.llm if _CTX is not None else None), int(doc_id), config=config,
                allowed_from=(pending,),
                choices=_upload_choices(config, uploader=uploader, chat_id=chat_id,
                                        chat_type=chat_type, conn=conn),
                log_path=_classify_log_path(config))
        except Exception as exc:
            logger.warning("kb: 分类失败（%s）", exc, exc_info=True)
            result = {"doc_id": doc_id, "action": "error", "note": f"{type(exc).__name__}: {exc}"}
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass
    try:
        _announce_classification(config, result, uploader=uploader, name=name, chat_id=chat_id,
                                 chat_type=chat_type, msg_id=msg_id, started=started,
                                 done_line=done_line)
    except Exception:
        logger.debug("kb: 分类通知失败", exc_info=True)
    return result


def _upload_job(config: dict, *, staged: str, token: str, uploader: str, name: str,
                collection: str, reply, chat_id: str = "", chat_type: str = "",
                msg_id: str = "") -> None:
    """Run one upload: check duplicates, decide, and tell the uploader what happened."""
    from . import ingest, store
    started = time.time()
    conn = None
    outcome = "error"
    doc_id = 0
    dup_payload = None
    classified = None
    try:
        conn = _connect_fresh(config)
        embedder = _embedder(config)
        target = collection or UPLOAD_PENDING_COLLECTION
        store.ensure_collection(conn, target, access=store.ACCESS_ADMIN)
        policy = str(config.get("dup_policy") or "ask").strip().lower()
        on_duplicate = policy if policy in ("ask", "keep", "skip") else "ask"
        result = ingest.ingest_file(conn, embedder, staged, collection=target,
                                    fallback_title=Path(name).stem or None,
                                    ocr_options=_ocr_options(config), on_duplicate=on_duplicate)
        doc_id = int(getattr(result, "doc_id", 0) or 0)
        dup = getattr(result, "dup", None)
        dup_payload = dup.as_dict() if dup is not None else None
        if dup is not None and dup.level == "likely" and getattr(result, "skipped", False):
            # 两步回执的第二步：问上传者。库里不动，暂存件留着等答复（§4）。
            title = _visible_title(dup.title, config, uploader=uploader)
            with _UPLOAD_LOCK:
                state = _load_upload_state()
                state.setdefault("pending", {})[token] = {
                    "uploader": uploader, "doc_id": dup.doc_id, "title": name,
                    "matched": dup.title, "path": staged, "collection": target,
                    "created": time.time(), "similarity": round(float(dup.similarity), 4),
                }
                _save_upload_state(state)
            outcome = "ask"
            reply(f"《{name}》库里可能已经有一本了：#{dup.doc_id}《{title}》"
                  f"（相似度 {dup.similarity * 100:.0f}%"
                  f"{'，' + '；'.join(dup.reasons) if dup.reasons else ''}）。\n"
                  f"没入库，等你定：\n"
                  f"· /kb dup keep {dup.doc_id} —— 两本都留\n"
                  f"· /kb dup replace {dup.doc_id} —— 用新传的这份换掉旧的那本\n"
                  f"· /kb dup cancel {dup.doc_id} —— 不入库\n"
                  f"{UPLOAD_DECISION_TTL // 60} 分钟没答复就按不入库处理。", uploader)
            _schedule_expiry(token, reply)
            return
        message, outcome = _upload_result_message(result, config, uploader=uploader, name=name)
        group = chat_type in GROUP_CHAT_TYPES
        done_line = ""
        if outcome == "ingested" and doc_id and group:
            # 群上传：结果那条不私聊，「传好了」和「归到哪」并成群里一条 @（同一次上传只 ping 一次）。
            done_line = (f"传好了：《{name}》#{doc_id} 已入库，{result.pages} 页 / "
                         f"{result.chars} 字。")
            if dup is not None and str(getattr(dup, "level", "none")) != "none":
                reply(message, uploader)   # 疑似重复这类细节仍旧走私聊
        else:
            reply(message, uploader)
        _drop_staged(staged)
        # 回执先发出去，再定集合：分类要调一次模型，不让上传者多等这几秒。
        if outcome == "ingested" and doc_id:
            classified = _classify_upload(config, doc_id=doc_id, uploader=uploader, name=name,
                                          chat_id=chat_id, chat_type=chat_type, msg_id=msg_id,
                                          started=started, done_line=done_line)
    except Exception as exc:
        logger.warning("kb: 上传入库失败（%s）", exc, exc_info=True)
        outcome = "error"
        reply(f"《{name}》入库失败：{type(exc).__name__}: {exc}", uploader)
        _drop_staged(staged)
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass
        slots = _UPLOAD_SLOTS
        if slots is not None:
            try:
                slots.release()
            except ValueError:
                pass
        _audit_upload({"event": "upload", "outcome": outcome, "uploader": uploader,
                       "name": name, "doc_id": doc_id, "collection": collection
                       or UPLOAD_PENDING_COLLECTION, "dup": dup_payload,
                       "classify": (classified or {}).get("action"),
                       "classify_to": (classified or {}).get("collection"),
                       "seconds": round(time.time() - started, 2)})


def handle_upload(config: dict, *, path: str, uploader: str = "", chat_id: str = "",
                  chat_type: str = "", collection: str = "", reply=None,
                  ack=None, msg_id: str = "") -> str:
    """The QQ upload entry point. Returns the first receipt (the caller sends it straight away);
    the outcome arrives later through ``reply``.

    Order matters: size and quota are checked before anything is downloaded or copied, because
    ``max_upload_mb`` used to be a config key nobody read and a 3 GB file would be staged only
    to fail inside the extractor.
    """
    source = Path(str(path or ""))
    # Fix 33: receipts and titles show the name the sender used, not the adapter's cache file.
    name = _upload_display_name(source.name)
    if not str(path or "").strip() or not source.exists():
        return f"没收到文件（{name}）：临时路径已经失效，请重发一次。"
    try:
        size = source.stat().st_size
    except OSError as exc:
        return f"读不到 {name}：{exc}"
    limit_mb = float(config.get("max_upload_mb") or 300)
    if size <= 0:
        return f"{name} 是空文件，没有可入库的内容。"
    if size > limit_mb * 1024 * 1024:
        _audit_upload({"event": "upload", "outcome": "too_big", "uploader": uploader,
                       "name": name, "bytes": size})
        return f"{name} 有 {size / 1048576:.1f} MB，超过上限 {limit_mb:.0f} MB。分卷或压缩后再传。"
    quota = max(0, int(config.get("upload_daily_quota") or 0))
    with _UPLOAD_LOCK:
        state = _load_upload_state()
        used = _quota_used(state, uploader)
        if quota and used >= quota:
            return f"你今天已经传了 {used} 本，到上限（{quota} 本/天）了。明天再传，或让操作者调 plugins.kb.upload_daily_quota。"
        slots = _upload_slots(config)
        got_slot = slots.acquire(blocking=False)
        if got_slot:
            _charge_upload(state, uploader)
            used = _quota_used(state, uploader)
        _save_upload_state(state)
    if not got_slot:
        return "前面还有一本正在入库，等它跑完再传一次（这次不算你的额度）。"
    token = _new_token()
    staged = _stage_upload(source, token, name)
    if staged is None:
        with _UPLOAD_LOCK:
            state = _load_upload_state()
            _release_upload(state, uploader)
            _save_upload_state(state)
        try:
            slots.release()
        except ValueError:
            pass
        return f"{name} 转存失败（磁盘或权限），没有入库。"
    plan = f"（今天第 {used} 本" + (f"/{quota}" if quota else "，不限本数") + "）"
    if chat_type in GROUP_CHAT_TYPES:
        # Fix 38：群里传书先在那个群回一句「正在传书」，收尾是同一个群里真 @ 他一条
        # （见 _announce_classification 的 done_line 分支）——一个人传一本书只 ping 他一次。
        ack_text = f"正在传书：《{name}》（{size / 1048576:.1f} MB）{plan}，传好我在这儿 @ 你。"
    else:
        ack_text = (f"已收到《{name}》（{size / 1048576:.1f} MB）{plan}，"
                    f"正在查库里有没有，稍后告诉你结果。")
    if ack is not None:
        ack(ack_text)
    thread = threading.Thread(target=_upload_job, name="kb-upload", daemon=True,
                              kwargs={"config": config, "staged": str(staged), "token": token,
                                      "uploader": uploader, "name": name,
                                      "collection": collection, "reply": reply,
                                      "chat_id": chat_id, "chat_type": chat_type,
                                      "msg_id": msg_id})
    thread.start()
    return ack_text


def _cmd_dup(config: dict, who: dict, rest: str) -> str:
    """``/kb dup keep|replace|cancel [编号]`` — the second half of the two-step receipt."""
    uploader = str(who.get("user_id") or "").strip().lower()
    if not uploader:
        return "这条命令要在私聊里用。"
    if not _is_uploader(config, who):
        return ""
    _expire_uploads()
    parts = (rest or "").split()
    action = (parts[0] if parts else "").lower()
    key = parts[1] if len(parts) > 1 else ""
    if action in ("", "help", "?"):
        return ("用法：/kb dup keep|replace|cancel [编号]\n"
                "编号来自上传回执（例如「/kb dup keep 57」）。10 分钟没答复就按不入库处理。")
    if action not in ("keep", "replace", "cancel", "保留", "替换", "取消"):
        return "只能用 keep（两本都留）、replace（换掉旧的）、cancel（不入库）。"
    alias = {"保留": "keep", "替换": "replace", "取消": "cancel"}
    action = alias.get(action, action)
    with _UPLOAD_LOCK:
        state = _load_upload_state()
        found = _pending_for(state, uploader, key)
        if found is None:
            rows = [p for p in (state.get("pending") or {}).values()
                    if str(p.get("uploader") or "").lower() == uploader]
            if not rows:
                return "现在没有等你答复的上传。（等太久的已经按不入库处理了。）"
            return ("有多个待定，请带编号：" +
                    "、".join(f"#{p.get('doc_id')}《{p.get('title')}》" for p in rows))
        token, pending = found
        state["pending"].pop(token, None)
        _save_upload_state(state)
    timer = _UPLOAD_TIMERS.pop(token, None)
    if timer is not None:
        timer.cancel()
    name = str(pending.get("title") or "那本书")
    doc_id = int(pending.get("doc_id") or 0)
    staged = str(pending.get("path") or "")
    if action == "cancel":
        _drop_staged(staged)
        _audit_upload({"event": "decision", "outcome": "cancel", "uploader": uploader,
                       "name": name, "doc_id": doc_id})
        return f"好，《{name}》没入库，库里还是原来那本（#{doc_id}）。"
    if not Path(staged).exists():
        _audit_upload({"event": "decision", "outcome": "missing_staged", "uploader": uploader,
                       "name": name, "doc_id": doc_id})
        return f"暂存的那份《{name}》找不到了（可能被清理过），请重新传一次。"
    from . import ingest, store
    conn = None
    try:
        conn = _connect_fresh(config)
        embedder = _embedder(config)
        target = str(pending.get("collection") or UPLOAD_PENDING_COLLECTION)
        store.ensure_collection(conn, target, access=store.ACCESS_ADMIN)
        result = ingest.ingest_file(conn, embedder, staged, collection=target,
                                    ocr_options=_ocr_options(config), on_duplicate=action)
        message, outcome = _upload_result_message(result, config, uploader=uploader, name=name)
        _audit_upload({"event": "decision", "outcome": action, "result": outcome,
                       "uploader": uploader, "name": name, "doc_id": int(result.doc_id or 0)})
        _drop_staged(staged)
        if action == "replace":
            message += f"\n（旧的 #{doc_id} 已经删掉了）"
        return message
    except Exception as exc:
        logger.warning("kb: dup %s 处理失败（%s）", action, exc, exc_info=True)
        _audit_upload({"event": "decision", "outcome": "error", "uploader": uploader,
                       "name": name, "doc_id": doc_id, "error": str(exc)})
        _drop_staged(staged)
        return f"处理失败：{type(exc).__name__}: {exc}（暂存件已删，请重传）"
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass


# -------------------------------------------------------------------------- intake


def intake_text(config: dict, text: str, *, title: str, collection: str, source: str = "",
                source_type: str = "text", label: str = "") -> str:
    """Small, synchronous intake used by chat hooks (a quote from a group, a pasted excerpt)."""
    from . import ingest
    conn = _connect(config)
    embedder = _embedder(config)
    result = ingest.ingest_text(conn, embedder, text, title=title, collection=collection,
                                source=source, source_type=source_type, label=label)
    return result.summary()


def intake_file(config: dict, path: str, *, collection: str = "", on_duplicate: str = "skip") -> str:
    from . import ingest
    conn = _connect(config)
    embedder = _embedder(config)
    result = ingest.ingest_file(conn, embedder, path, collection=collection or str(
        config.get("uploads_collection") or UPLOADS_COLLECTION), ocr_options=_ocr_options(config),
        on_duplicate=on_duplicate)
    return result.summary()


def _ocr_options(config: dict):
    """OCR settings for a path, from plugin config (``plugins.kb.ocr_*``)."""
    from . import ocr
    return ocr.options_from_config(config, home=_danta_home())


def register(ctx) -> None:
    """Wire the plugin: tools, prompt section, console commands, chat intake."""
    global _CTX
    _CTX = ctx
    from . import store

    ctx.register_tool(name="kb_search", toolset=TOOLSET, schema=TOOL_SEARCH_SCHEMA,
                      handler=tool_kb_search, check_fn=_check_kb_available,
                      description="本地知识库检索（返回原文与出处）", emoji="📚")
    ctx.register_tool(name="kb_read", toolset=TOOLSET, schema=TOOL_READ_SCHEMA,
                      handler=tool_kb_read, check_fn=_check_kb_available,
                      description="读某段命中附近的上下文", emoji="📖")
    ctx.register_tool(name="kb_collections", toolset=TOOLSET, schema=TOOL_COLLECTIONS_SCHEMA,
                      handler=tool_kb_collections, check_fn=_check_kb_available,
                      description="清点知识库：集合与书名", emoji="📋")

    if bool((_load_config().get("factcheck") or {}).get("enabled", True)):
        ctx.register_tool(name="kb_factcheck", toolset=TOOLSET, schema=TOOL_FACTCHECK_SCHEMA,
                          handler=tool_kb_factcheck, check_fn=_check_kb_available,
                          description="核查：拿书库里的证据判断一段话是否符合事实、核对引文出处",
                          emoji="🔍")
        # 工具描述能告诉模型“有这个工具”，但不足以保证它真去用：被问“这话对不对”时，模型先
        # 想到的往往是自己的知识。这一段是那一步的硬提醒（随会话冻结，改完重启网关生效）。
        try:
            ctx.register_system_prompt_section(
                "kb-factcheck",
                "被要求核查、核实、查证某句话是否符合事实，或核对一句引文的出处时，"
                "先调 kb_factcheck 拿证据再回答，不要凭印象下结论。判定词只有四种："
                "书里有直接支持 / 书里明确反驳 / 部分支持 / 库里没有能判定的材料；"
                "库里没找到不等于这句话是错的，只能照实说库里没有。观点、评价、预测不核查。")
        except Exception as exc:
            logger.debug("kb: 核查提示词段落没注册上（%s）", exc)

    try:
        ctx.register_system_prompt_section("kb.usage", SYSTEM_PROMPT_SECTION, position="after_memory")
    except Exception as exc:
        logger.warning("kb: system prompt section not registered (%s)", exc)

    try:
        ctx.register_command("kb", _cmd_kb, description="知识库：状态/入库/检索/删除/权限",
                             args_hint="[status|list|search|add|rm|access|uploader|reembed]", argument_mode="raw")
    except Exception as exc:
        logger.warning("kb: /kb command not registered (%s)", exc)

    # Internal names must not reach a group even if some engine notice quotes them.
    # (Bare regex strings, each starting with >= 2 literal characters: the registry pre-screens
    # candidates with a substring check before running the pattern.)
    try:
        ctx.register_redaction_patterns([
            r"kb_(?:search|read|collections)",
            r"kb\.(?:db|py)",
            r"knowledge[\\/]kb",
            r"danta_plugin_kb",
        ])
    except Exception as exc:
        logger.debug("kb: redaction patterns not registered (%s)", exc)

    # Chat intake. The transport plugin (qqbot-group) owns the adapter, so it emits events
    # with what it saw (a file, a quote, a bare URL) and this plugin does the storage work.
    try:
        ctx.subscribe("qqbot-group:kb-intake", _on_intake_event)
    except Exception as exc:
        logger.debug("kb: intake subscription not registered (%s)", exc)

    # 上传的落点先建出来。面板的集合表是照库里已有的行画的：没有这一行时「传上来的书去了哪」
    # 在面板上完全看不见（以前只有第一次成功入库才自建）。已存在就不动——操作者可能改过描述。
    try:
        store.ensure_collection(_connect(_load_config()), UPLOAD_PENDING_COLLECTION,
                                access=store.ACCESS_ADMIN, description=UPLOAD_PENDING_DESCRIPTION)
    except Exception as exc:
        logger.debug("kb: 待整理集合没建上（%s）", exc)

    logger.info("kb: ready (store=%s, embed=%s)", _db_path(_load_config()),
                _load_config().get("embed_model"))

    # 预热只热 ``plugins.kb.warm_groups`` 里显式列出的群：群之间的可见集合不同，旧行为按
    # 「全库」预热，键和 search() 永远对不上，1 GB 常驻内存白占，还会把真正要用的条目挤出
    # 缓存。读矩阵 1~8 s 花在后台，用户第一条查询不用等；失败只记 debug，插件照常加载。
    try:
        from . import retrieve
        config = _load_config()
        db_path = _db_path(config)
        precision = str(config.get("vector_precision") or "fp32")
        for names, doc_scopes in _warm_scopes(config):
            retrieve.warm_up(db_path, names, _DIM, precision=precision, doc_scopes=doc_scopes,
                             delay=0.0)
    except Exception as exc:
        logger.debug("kb: 矩阵预热未启动（%s）", exc)


def _on_intake_event(**payload) -> None:
    """Handle an intake event from a transport plugin.

    The event bus spreads the payload as keyword arguments
    (``plugins_dispatch._deliver_event``: ``run(callback, **payload)``), so this signature takes
    kwargs and rebuilds the dict. Known keys: ``kind`` = ``file``|``text``|``url``, one of
    ``path``/``text``, plus ``title``, ``collection``, ``source``, ``source_type``, ``label``,
    ``notify``, ``chat_id``. Failures are logged, never raised: a chat hook must not break a turn.
    """
    try:
        payload = dict(payload)
        kind = str(payload.get("kind") or "").strip().lower()
        config = _load_config()
        notified = False
        if kind == "file":
            if not config.get("auto_file_intake", True):
                return
            path = str(payload.get("path") or "")
            uploader = str(payload.get("from_user") or "").strip()
            chat_id = str(payload.get("chat_id") or "")
            chat_type = str(payload.get("chat_type") or "").strip().lower()
            if not uploader:
                summary = intake_file(config, path,
                                      collection=str(payload.get("collection") or ""))
            else:
                group_upload = chat_type in GROUP_CHAT_TYPES

                def reply(text: str, to_user: str = "") -> None:
                    # 结果发给上传者本人（他不是管理员，回执不能只进管理员私聊）。
                    _notify_text(text, to_user=to_user or uploader, chat_id=chat_id)

                def ack(text: str) -> None:
                    # 群里传的：先在那个群里回一句「已收到」，结果仍然私聊发给他。
                    _notify_text(text, to_user=uploader, chat_id=chat_id, to_chat=group_upload)

                summary = handle_upload(config, path=path, uploader=uploader.lower(),
                                        chat_id=chat_id, chat_type=chat_type,
                                        collection=str(payload.get("collection") or ""),
                                        reply=reply, ack=ack,
                                        msg_id=str(payload.get("msg_id") or ""))
                notified = True
        elif kind == "text":
            summary = intake_text(config, str(payload.get("text") or ""),
                                  title=str(payload.get("title") or "聊天记录"),
                                  collection=str(payload.get("collection") or CHAT_NOTES_COLLECTION),
                                  source=_normalise_source(str(payload.get("source") or "")),
                                  source_type=str(payload.get("source_type") or "text"),
                                  label=str(payload.get("label") or ""))
        elif kind == "url":
            if not config.get("auto_url_intake", True):
                return
            text, title = fetch_url_text(str(payload.get("text") or ""))
            if not _page_is_readable(text):
                logger.warning("kb: 网页正文太短（%d 字），按抓取失败处理，不入库：%s",
                               len(str(text or "").strip()), payload.get("text"))
                if payload.get("notify") and payload.get("chat_id"):
                    _notify_admins(f"知识库：{payload.get('text')} 没抓到正文"
                                   f"（只拿到 {len(str(text or '').strip())} 字），"
                                   "可能要先用浏览器打开再存。")
                return
            from . import ingest
            conn = _connect(config)
            result = ingest.ingest_text(conn, _embedder(config), text, title=title,
                                        collection="网页", source=str(payload.get("text") or ""),
                                        source_type="html")
            summary = result.summary()
        else:
            logger.warning("kb: unknown intake kind %r", kind)
            return
        logger.info("kb: intake done — %s", summary)
        if not notified and payload.get("notify") and payload.get("chat_id"):
            _notify_admins(f"知识库：{summary}")
    except Exception as exc:
        logger.warning("kb: intake failed: %s", exc, exc_info=True)


def _notify_admins(text: str) -> None:
    """Ask the transport plugin to deliver a message (it owns the adapter). The event name is
    published as ``kb:notify``; qqbot-group subscribes to it and sends the DM."""
    if _CTX is None:
        logger.debug("kb: no plugin context yet; notification dropped")
        return
    try:
        _CTX.emit("notify", {"text": text})
    except Exception as exc:
        logger.debug("kb: notify emit failed (%s)", exc)
