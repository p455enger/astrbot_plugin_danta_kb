"""Engine access for danta-core.

The kb package is loaded by path under the module name ``danta_plugin_kb`` — the same name and
the same trick ``bin/kb.py`` uses. Relative imports inside ``plugins/kb`` need a real package
spec, and reusing the name means the two entry points never load two different copies of the
module globals (the vector matrix cache lives there and is expensive).
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
import threading
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Iterable

_MODULE_NAME = "danta_plugin_kb"
_DEFAULT_HOME_NAME = "danta-data"


def resolve_home(explicit: str | os.PathLike | None = None) -> Path:
    """--home > DANTA_HOME > ``~/danta-data``."""
    for candidate in (explicit, os.environ.get("DANTA_HOME")):
        if candidate:
            return Path(str(candidate)).expanduser().resolve()
    return Path.home().joinpath(_DEFAULT_HOME_NAME).resolve()


def resolve_engine_dir(home: Path) -> Path:
    """Where the kb package lives.

    Installed layout: ``<repo>/danta-core/danta_core/engine.py`` → ``<repo>/plugins/kb``.
    Deployed layout: ``<home>/plugins/kb``. The first existing candidate wins.
    """
    repo_copy = Path(__file__).resolve().parents[2] / "plugins" / "kb"
    home_copy = Path(home) / "plugins" / "kb"
    for candidate in (repo_copy, home_copy):
        if (candidate / "__init__.py").is_file():
            return candidate
    raise FileNotFoundError(
        f"找不到 kb 引擎：试过 {repo_copy} 与 {home_copy}。"
        "用 --home 指向 Danta 运行目录，或把 plugins/kb 随包部署。"
    )


def load_kb(home: Path | None = None):
    """Import the kb plugin package, once per process."""
    existing = sys.modules.get(_MODULE_NAME)
    if existing is not None and getattr(existing, "__danta_core__", False):
        return existing
    resolved = resolve_home(home)
    # 显式 --home 优先：kb 包从 DANTA_HOME 解析数据目录，setdefault 会被继承来的旧值卡住。
    os.environ["DANTA_HOME"] = str(resolved)
    plugin_dir = resolve_engine_dir(resolved)
    spec = importlib.util.spec_from_file_location(
        _MODULE_NAME,
        plugin_dir / "__init__.py",
        submodule_search_locations=[str(plugin_dir)],
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"加载失败：{plugin_dir / '__init__.py'}")
    module = importlib.util.module_from_spec(spec)
    module.__danta_core__ = True
    sys.modules[_MODULE_NAME] = module
    spec.loader.exec_module(module)
    return module


class DantaEngine:
    """Thin, thread-safe facade over the kb plugin.

    Reads are concurrent; writes (ingest) take an exclusive lock because SQLite still serialises
    writers and the upload path already assumes one worker at a time.
    """

    def __init__(self, home: str | os.PathLike | None = None):
        self.home = resolve_home(home)
        self._write_lock = threading.RLock()
        self._kb = None
        self._config: dict[str, Any] | None = None
        self._embedder = None
        self._ledger = None

    # -- lazy handles -------------------------------------------------------

    @property
    def kb(self):
        if self._kb is None:
            self._kb = load_kb(self.home)
        return self._kb

    @property
    def config(self) -> dict[str, Any]:
        if self._config is None:
            self._config = dict(self.kb._load_config())
        return self._config

    def reload_config(self) -> dict[str, Any]:
        self._config = dict(self.kb._load_config())
        self._embedder = None
        return self._config

    @property
    def conn(self):
        # One connection per thread: sqlite connections are not safe to share for concurrent
        # statements, and the daemon serves searches and panel writes on different threads.
        return self.kb._connect(self.config)

    @property
    def embedder(self):
        if self._embedder is None:
            self._embedder = self.kb_embedder()
        return self._embedder

    @property
    def ledger(self):
        if self._ledger is None:
            from .ledger import FileLedger

            # config is already the flattened kb-plugin section (see DantaEngine.config).
            kb_cfg = self.config
            self._ledger = FileLedger(
                self.home,
                days=int(kb_cfg.get("book_files_window_days") or 3),
                max_items=int(kb_cfg.get("book_files_max_items") or 100),
            )
        return self._ledger

    def kb_embedder(self):
        from danta_plugin_kb import embed as embed_mod

        return embed_mod.build_embedder(self.config, home=self.home)

    def ocr_options(self, lang: str = "", dpi: int = 0):
        """OCR settings from config, with a per-book language/DPI override.

        The panel lets the uploader say what language a scan is in; without that, the global
        ``ocr_lang`` decides, which misreads a Russian book as Chinese when the default is
        ``chi_sim``.
        """
        self.kb
        from danta_plugin_kb import ocr as ocr_mod

        options = ocr_mod.options_from_config(self.config, home=self.home)
        changes: dict[str, Any] = {}
        cleaned = str(lang or "").strip()
        if cleaned:
            changes["lang"] = cleaned
        if dpi and int(dpi) > 0:
            changes["dpi"] = int(dpi)
        return replace(options, **changes) if changes else options

    def ocr_options_for(self, path: str | Path, lang: str = "", dpi: int = 0):
        """OCR options with ``auto`` resolved against the file itself.

        Returns ``(options, info)`` where ``info`` is the detection report (empty when the
        language was explicit). Detection is per book: two sample pages, not every page.
        """
        self.kb
        from danta_plugin_kb import ocr as ocr_mod  # noqa: PLC0415 - engine.kb loads the package

        options = self.ocr_options(lang, dpi)
        if str(options.lang or "").strip().lower() != ocr_mod.AUTO_LANG:
            return options, {}
        info = ocr_mod.detect_language(Path(str(path)), tesseract=options.tesseract,
                                       dpi=options.dpi, backend=options.backend)
        detected = str(info.get("lang") or "")
        if detected:
            options = replace(options, lang=detected)
        else:
            fallback = ocr_mod.installed_languages(options.tesseract)
            options = replace(options, lang=fallback[0] if fallback else ocr_mod.DEFAULT_LANG)
            info.setdefault("reason", "自动识别没有结果")
        return options, info

    # -- reads --------------------------------------------------------------

    def search(self, query: str, *, k: int = 6, collections: Iterable[str] | None = None,
               admin: bool | None = None) -> dict[str, Any]:
        """One search. ``admin`` stays ``None`` by default so the kb plugin resolves the caller.

        Passing ``None`` through matters: a stdio MCP client has no identity, but a call that
        bound a session (``/api/agent/*``) does, and forcing ``True`` here would hand every remote
        adapter the whole-library view regardless of who is asking.
        """
        query = str(query or "").strip()
        if not query:
            raise ValueError("query 不能为空")
        k = max(1, min(int(k or 6), 12))
        names = [str(n).strip() for n in (collections or []) if str(n).strip()]
        result = self.kb.search(
            query,
            k=k,
            collections=names or None,
            admin=admin,
            interactive=True,
            embedder=self.embedder,
        )
        return {
            "query": query,
            "hits": [_hit_dict(hit) for hit in result.hits],
            "channels": dict(result.channels),
            "notes": list(result.notes),
            "exact_quote": bool(result.exact_quote),
        }

    def read(self, doc_id: int, ordinal: int, span: int = 2) -> dict[str, Any]:
        self.kb  # registers danta_plugin_kb in sys.modules before submodule imports
        from danta_plugin_kb import store

        span = max(0, min(int(span), 4))
        rows = store.neighbours(self.conn, int(doc_id), int(ordinal), span=span)
        if not rows:
            raise ValueError(f"没有这个块：doc {doc_id} ordinal {ordinal}")
        doc = store.doc_row(self.conn, int(doc_id))
        return {
            "doc_id": int(doc_id),
            "ordinal": int(ordinal),
            "title": str(doc["title"]) if doc else "",
            "chunks": [
                {
                    "ordinal": int(row["ordinal"]),
                    "page": row["page"],
                    "label": row["label"],
                    "text": row["text"],
                }
                for row in rows
            ],
        }

    def collections(self) -> list[dict[str, Any]]:
        self.kb
        from danta_plugin_kb import store

        return [
            {
                "name": row["name"],
                "access": row["access"],
                "docs": int(row["docs"]),
                "chars": int(row["chars"]),
                "cite_policy": row["cite_policy"],
            }
            for row in store.list_collections(self.conn)
        ]

    def status(self) -> dict[str, Any]:
        conn = self.conn
        from danta_plugin_kb import store

        docs = conn.execute("SELECT COUNT(*) FROM docs").fetchone()[0]
        chunks = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        pending = conn.execute("SELECT COUNT(*) FROM chunks WHERE embedded = 0").fetchone()[0]
        model, dim = store.embedding_signature(conn)
        return {
            "home": str(self.home),
            "db": str(self.kb._db_path(self.config)),
            "docs": int(docs),
            "chunks": int(chunks),
            "pending_embeddings": int(pending),
            "collections": len(self.collections()),
            "embedding_model": model,
            "dim": int(dim),
            "version": _version(),
        }

    # -- writes -------------------------------------------------------------

    def ingest(self, path: str, *, collection: str = "", on_duplicate: str = "skip",
               ocr_lang: str = "") -> dict[str, Any]:
        # Touching .kb loads the plugin package under the name danta_plugin_kb; the submodule
        # import below needs that registration, and a bare --ingest process has not loaded it yet.
        self.kb
        from danta_plugin_kb import ingest as ingest_mod

        source = Path(str(path)).expanduser()
        if not source.is_absolute() or not source.is_file():
            raise ValueError(f"不是可读的绝对文件路径：{path}")
        target = collection.strip() or str(self.config.get("uploads_collection") or "待整理")
        options, lang_info = self.ocr_options_for(source, ocr_lang)
        with self._write_lock:
            embedder = self.kb_embedder()
            result = ingest_mod.ingest_file(
                self.conn,
                embedder,
                source,
                collection=target,
                fallback_title=source.stem,
                on_duplicate=on_duplicate,
                ocr_options=options,
            )
        return {
            "doc_id": int(result.doc_id),
            "title": result.title,
            "collection": target,
            "pages": int(result.pages),
            "chars": int(result.chars),
            "chunks": int(result.chunks),
            "embedded": int(result.embedded),
            "skipped": bool(result.skipped),
            "reason": result.reason,
            "ocr": bool(result.ocr),
            "ocr_lang": str(options.lang or ""),
            "ocr_detect": lang_info,
            "flags": list(result.flags),
            "dup_level": (result.dup.level if result.dup is not None else "none"),
            "dup_doc_id": (int(result.dup.doc_id) if result.dup is not None else 0),
            "summary": result.summary(),
        }

    def autofill_fp16(self, *, max_slabs: int = 512) -> dict[str, int]:
        """给等副本的 slab 补 float16 副本（见 ``store.quantize_pending``）。

        写锁不能省：补一块副本是「读 pending 列表 → 写副本 → 翻 flag」，中间若被别处的 slab
        重写插进来，副本会挂到一个已经不存在的 slab 上。代价是每块一条短事务（128 KB 写），
        ``max_slabs`` 又封了顶，所以它不会挡住并发的检索。
        """
        self.kb  # 预热 kb 插件，danta_plugin_kb 别名在这之后才可导入
        from danta_plugin_kb import store as store_mod

        with self._write_lock:
            return store_mod.quantize_pending(self.conn, max_slabs=max_slabs)


def _hit_dict(hit) -> dict[str, Any]:
    return {
        "chunk_id": int(hit.chunk_id),
        "doc_id": int(hit.doc_id),
        "collection": hit.collection,
        "ordinal": int(hit.ordinal),
        "page": hit.page,
        "label": hit.label,
        "title": hit.title,
        "source_type": hit.source_type,
        "score": round(float(hit.score), 6),
        "text": hit.text,
    }


def _version() -> str:
    try:
        from . import __version__
    except Exception:
        return "0"
    return str(__version__)
