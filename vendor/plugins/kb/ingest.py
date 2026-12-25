"""Ingestion: file/text -> extract -> chunk -> embed -> store.

Ingestion is idempotent and resumable. Idempotent because the document hash decides
whether a file needs re-reading at all (re-ingesting the same book must not double its
chunks). Resumable because embedding is the slow part: chunks are written first and marked
``embedded = 0``, then filled in batches, so a job that is interrupted (or a laptop that
goes to sleep) continues where it stopped instead of starting over.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Sequence

from . import chunk as chunker
from . import embed as embedder_mod
from . import extract, fingerprint, ocr as ocr_mod, store

Progress = Callable[[str], None]


@dataclass
class DupReport:
    """What the duplicate check found, in one object for the three consumers (QQ receipt,
    ``/kb`` command, the receipt text itself).

    ``level`` is only ``exact`` / ``likely`` / ``none``: a decision the caller can act on.
    The score and ``strong`` flag say *how* likely, because the wording differs between
    "库里已经有一模一样的" and "有点像，你确认一下" — and because a weak hit must never read
    like a verdict. ``similarity`` is the Jaccard of the MinHash sketches (``jaccard``) when
    both sides have one, and ``1 - hamming/64`` for a v4 record that does not.
    """

    level: str = "none"                  # exact | likely | none
    doc_id: int = 0
    title: str = ""
    collection: str = ""
    similarity: float = 0.0
    distance: int = 0
    jaccard: float | None = None
    strong: bool = False
    reasons: list[str] = field(default_factory=list)

    def describe(self) -> str:
        """One short clause, e.g. ``可能已有 #42《苏联史 第一卷》（相似度 92%，书名相同）``."""
        if self.level == "none" or not self.doc_id:
            return ""
        if self.level == "exact":
            head = f"库里已有一模一样的 #{self.doc_id}《{self.title}》"
        else:
            head = f"库里可能已有 #{self.doc_id}《{self.title}》（相似度 {self.similarity * 100:.0f}%）"
        return f"{head}{'，' + '；'.join(self.reasons) if self.reasons else ''}"

    def as_dict(self) -> dict:
        return {"level": self.level, "doc_id": self.doc_id, "title": self.title,
                "collection": self.collection, "similarity": round(self.similarity, 4),
                "distance": self.distance, "jaccard": (None if self.jaccard is None
                                                       else round(self.jaccard, 4)),
                "strong": self.strong, "reasons": list(self.reasons)}


def _title_key(title: str) -> str:
    """书名规范化，只用来排序与解释，不参与定罪：去空白/标点、去版次与册次。"""
    import re as _re
    text = _re.sub(r"[\s·・\-—_.,:：;；()（）\[\]【】《》\"'“”‘’]+", "", str(title or ""))
    text = _re.sub(r"(第[0-9一二三四五六七八九十]+版|[上下中]册?|卷[0-9一二三四五六七八九十]+)", "", text)
    return text.lower()


def probe_duplicate(conn, *, collection: str, sha256: str = "", text: str = "",
                    title: str = "", pages: int = 0, chars: int = 0,
                    fp: dict | None = None,
                    collections: Iterable[str] | None = None) -> tuple[DupReport, dict | None]:
    """L0 (identical bytes) then L1 (same body, different file). Returns the report and the
    fingerprint it computed, so the caller can store exactly what it compared — one pass over a
    65 MB book, and the same value later written to ``docs.meta``.

    ``collections=None`` searches the whole library on purpose: the duplicate of an upload
    into ``待整理`` is usually sitting in ``哲学资料``, and a check scoped to the upload
    target would report "new book" for every book already in the library.
    """
    if sha256:
        existing = store.find_doc_by_hash(conn, collection, sha256)
        if existing is None and collections is None:
            existing = conn.execute(
                "SELECT * FROM docs WHERE sha256 = ? ORDER BY id LIMIT 1", (sha256,)).fetchone()
        if existing is not None:
            reasons = [f"文件完全相同（集合「{existing['collection']}」）"]
            if str(existing["title"]) != str(title or ""):
                reasons.append(f"入库时叫《{existing['title']}》")
            return DupReport(level="exact", doc_id=int(existing["id"]),
                             title=str(existing["title"]),
                             collection=str(existing["collection"]), similarity=1.0,
                             distance=0, strong=True, reasons=reasons), None
    if fp is None:
        if not text:
            return DupReport(), None
        fp = fingerprint.fingerprint_of(text, chars=chars)
        if int(fp.get("sh") or 0) < store.MIN_DISTINCT_SHINGLES:
            # 文本太短或太单调（见 store.MIN_DISTINCT_SHINGLES）：不比，也不记一个比不了的指纹。
            return DupReport(), None
    hits = store.find_similar_docs(conn, simhash=fingerprint.parse(fp) or 0,
                                   sketch=fingerprint.parse_sketch(fp),
                                   exclude_sha=sha256, collections=collections, limit=3)
    if not hits:
        return DupReport(), fp
    best = hits[0]
    reasons: list[str] = []
    if str(best["collection"]) != str(collection):
        reasons.append(f"在集合「{best['collection']}」里")
    if _title_key(title) and _title_key(title) == _title_key(best["title"]):
        reasons.append("书名相同")
    if pages and int(best["pages"] or 0) and int(best["pages"]) != int(pages):
        delta = abs(int(best["pages"]) - int(pages)) / float(pages)
        if delta <= 0.05:
            reasons.append(f"页数 {best['pages']} vs {pages}")
    if best["jaccard"] is not None:
        strong = float(best["jaccard"]) >= store.DUP_JACCARD
    else:                                    # a v4 record: the legacy hamming band
        strong = int(best["distance"] or 64) <= store.DUP_MAX_DISTANCE
    report = DupReport(level="likely", doc_id=int(best["id"]), title=str(best["title"]),
                       collection=str(best["collection"]), similarity=float(best["similarity"]),
                       distance=int(best["distance"] or 0), jaccard=best["jaccard"],
                       strong=strong, reasons=reasons)
    return report, fp



@dataclass
class IngestResult:
    doc_id: int = 0
    title: str = ""
    chunks: int = 0
    embedded: int = 0
    chars: int = 0
    pages: int = 0
    skipped: bool = False
    reason: str = ""
    flags: list[str] = field(default_factory=list)
    ocr: bool = False
    dup: "DupReport | None" = None

    def summary(self) -> str:
        if self.skipped:
            return f"{self.title}：跳过（{self.reason}）"
        flags = f" 质量标记={','.join(self.flags)}" if self.flags else ""
        path = "OCR → " if self.ocr else ""
        # 没有跳过、却一块也没嵌入时，`reason` 是唯一写着原因的地方。以前只在「跳过」时打印它，
        # 于是云端嵌入余额耗尽的那一天，摄入日志连着几十条都只写「已嵌入 0」，管理员通知也一样
        # ——失败看起来像没事发生。这里的 reason 只有失败路径会写（见本文件 :116 / :186）。
        why = f"（{self.reason}）" if self.reason else ""
        dup = ""
        if self.dup is not None and self.dup.level != "none" and self.dup.doc_id:
            dup = f"；库里另有 {self.dup.describe()}"
        return (f"{self.title}：{path}{self.pages} 页 / {self.chars} 字 → {self.chunks} 块，"
                f"已嵌入 {self.embedded}{why}{flags}{dup}")


def ensure_embedding_signature(conn, embedder, *, reset: bool = False) -> tuple[str, int]:
    """Keep one embedding model per store. Mixing vectors from two models silently ruins
    ranking, so a mismatch is an error with instructions rather than a quiet re-embed."""
    model, dim = store.embedding_signature(conn)
    if not model:
        probed = embedder.dim()
        store.set_embedding_signature(conn, embedder.model_id, probed)
        return embedder.model_id, probed
    if reset:
        store.reset_vectors(conn)
        probed = embedder.dim()
        store.set_embedding_signature(conn, embedder.model_id, probed)
        return embedder.model_id, probed
    if model != embedder.model_id:
        raise RuntimeError(
            f"知识库里的向量是 {model}（{dim} 维）生成的，现在配置的是 {embedder.model}。"
            f"换模型需要重嵌入：先跑 kb.py reembed --yes"
        )
    return model, dim


def ingest_file(conn, embedder, path: str | Path, *, collection: str = store.DEFAULT_COLLECTION,
                title: str | None = None, fallback_title: str | None = None, force: bool = False,
                do_embed: bool = True,
                target_chars: int = chunker.TARGET_CHARS, progress: Progress | None = None,
                ocr_options: ocr_mod.OcrOptions | None = None,
                on_duplicate: str = "skip", reporter=None, checkpoint=None) -> IngestResult:
    """Ingest one file. ``on_duplicate`` decides what a duplicate does:

    ``skip``/``ask`` — do not write, return the report (the QQ flow then asks the uploader);
    ``keep`` — write it beside the copy already there; ``replace`` — delete the old document
    first. None of them ever overwrites silently.
    """
    path = Path(path)
    data = extract.extract_file(path, title=title, fallback_title=fallback_title)
    # Dedupe before OCR, not after it. Extracting a scanned PDF is cheap (the pages are empty),
    # but OCR is minutes per book, and re-uploading a file already in the library used to spend
    # all of it before answering "内容没变". The identity is the file hash either way, so nothing
    # about which document counts as "the same one" changes here.
    existing = store.find_doc_by_hash(conn, collection, data.sha256)
    if existing is not None and not force:
        pending = conn.execute("SELECT COUNT(*) AS n FROM chunks WHERE doc_id = ? AND embedded = 0",
                               (int(existing["id"]),)).fetchone()
        if int(pending["n"]) == 0:
            report = DupReport(level="exact", doc_id=int(existing["id"]),
                               title=str(existing["title"]), collection=str(existing["collection"]),
                               similarity=1.0, strong=True,
                               reasons=["文件完全相同（集合「%s」）" % existing["collection"]])
            if on_duplicate in ("skip", "ask"):
                return IngestResult(doc_id=int(existing["id"]), title=str(existing["title"]),
                                    skipped=True, reason="内容没变", dup=report)
            if on_duplicate == "replace" and int(existing["id"]):
                store.delete_doc(conn, int(existing["id"]))
    ocr_problem = ""
    if data.source_type == "pdf":
        options = ocr_options or ocr_mod.OcrOptions()
        needed, why = ocr_mod.needs_ocr(pages=data.pages, chars=data.chars,
                                        empty_pages=int(data.meta.get("empty_pages") or 0),
                                        options=options)
        if needed:
            ocr_problem = _apply_ocr(data, path, options, why, progress, checkpoint=checkpoint)
    if not data.blocks:
        reason = "没有抽出文字（可能是扫描件）"
        if ocr_problem:
            reason = f"需要 OCR，但{ocr_problem}"
        return IngestResult(title=data.title, skipped=True, reason=reason)
    if "empty" in (data.meta.get("quality") or []):
        return IngestResult(title=data.title, skipped=True, reason="抽出的文字为空")

    # L1: same book, different file. Runs here (after extraction, before the write) because the
    # fingerprint needs the body, and it deliberately skips OCR above only for the L0 file hash.
    body = "\n".join(block.text for block in data.blocks)
    report, fp = probe_duplicate(conn, collection=collection, sha256=data.sha256, text=body,
                                 title=data.title, pages=data.pages, chars=data.chars)
    # ``likely`` is the same book as a *different* file: stop and wait for the uploader's answer
    # (``skip`` and ``ask`` behave the same here — the decision is the caller's to make).
    # ``exact`` reaching this point means the same bytes are already in the library but their
    # vectors are incomplete (the fully-embedded case returned "内容没变" above), which is a
    # re-ingest to fill vectors, not a duplicate to decide about — so it continues.
    if report.level == "likely" and on_duplicate in ("skip", "ask"):
        return IngestResult(title=data.title, skipped=True,
                            reason=report.describe() or "疑似重复", chars=data.chars,
                            pages=data.pages, dup=report)
    if report.level != "none" and on_duplicate == "replace" and report.doc_id:
        store.delete_doc(conn, report.doc_id)
        if progress:
            progress(f"按去重选择替换 #{report.doc_id}《{report.title}》")

    store.ensure_collection(conn, collection)
    meta = dict(data.meta or {})
    if fp:
        meta["fp"] = fp                    # exactly what L1 compared, so the store never re-guesses
    doc_id = store.insert_doc(
        conn, collection=collection, title=data.title, source=str(path), source_type=data.source_type,
        sha256=data.sha256, bytes_=data.bytes_, pages=data.pages, chars=data.chars, meta=meta,
    )
    chunks = chunker.chunk_blocks(data.blocks, target_chars=target_chars)
    store.replace_chunks(conn, doc_id, collection, chunks)
    result = IngestResult(doc_id=doc_id, title=data.title, chunks=len(chunks), chars=data.chars,
                          pages=data.pages, flags=list(data.meta.get("quality") or []),
                          ocr=bool(data.meta.get("ocr")),
                          dup=(report if report.level != "none" else None))
    if progress:
        progress(f"已写入 {data.title}（{len(chunks)} 块）")
    if reporter is not None:
        reporter.enter("切块")
    if do_embed and chunks:
        if reporter is not None:
            reporter.enter("嵌入")
        done, failed, _ = embed_pending(conn, embedder, collections=[collection],
                                        doc_ids=[doc_id], progress=progress,
                                        reporter=reporter, checkpoint=checkpoint)
        result.embedded = done
        if failed:
            result.reason = f"{failed} 块嵌入失败，可重跑补上"
    return result


def _ocr_markdown(data, path: Path, options: ocr_mod.OcrOptions, why: str,
                  progress: Progress | None, *, checkpoint=None) -> Path:
    """Produce the OCR markdown, locally or through ``options.delegate`` (a remote worker)."""
    if options.delegate is not None:
        return Path(options.delegate(path, why))
    ready, missing = options.available()
    if not ready:
        raise RuntimeError(missing)
    return ocr_mod.convert(path, out_dir=options.out_dir, tesseract=options.tesseract,
                           lang=options.lang, dpi=options.dpi, title=data.title,
                           progress=progress, checkpoint=checkpoint,
                           rebuild=bool(data.meta.get("broken_pdf")),
                           backend=options.backend, api_url=options.api_url,
                           api_key=options.api_key, chunk_pages=options.chunk_pages,
                           purpose=options.purpose, budget_cny=options.budget_cny,
                           cost_log=options.cost_log, mineru_exe=options.mineru_exe,
                           mineru_tier=options.mineru_tier,
                           mineru_chunk_pages=options.mineru_chunk_pages,
                           mineru_timeout=options.mineru_timeout,
                           mineru_model_source=options.mineru_model_source,
                           paddle_python=options.paddle_python)


def _apply_ocr(data, path: Path, options: ocr_mod.OcrOptions, why: str,
               progress: Progress | None, *, checkpoint=None) -> str:
    """Replace the empty extraction of a scanned PDF with OCR text. Returns a problem
    description on failure, "" on success.

    The PDF's hash is kept as the document identity, so re-ingesting the same scan is still
    'content unchanged' even though the text now comes from a derived markdown file.
    """
    if progress:
        progress(f"{path.name}：需要 OCR（{why}）")
    try:
        markdown = _ocr_markdown(data, path, options, why, progress, checkpoint=checkpoint)
        blocks = ocr_mod.blocks_from_markdown(markdown)
    except Exception as exc:
        return f"OCR 失败（{type(exc).__name__}: {exc}）"
    if not blocks:
        return "OCR 没有产出可用文字"
    data.blocks = blocks
    data.source_type = "pdf-ocr"
    data.meta["ocr"] = {"reason": why, "backend": options.backend, "lang": options.lang,
                       "dpi": options.dpi, "md": str(markdown)}
    # The quality flags were computed on the empty extraction; keeping them would report
    # every OCR'd book as 'empty' and skip it right after paying for the OCR.
    flags = extract.quality_flags(blocks)
    warning = ocr_mod.language_warning(data.title, blocks, options.lang)
    if warning:
        # The book is searchable enough to store; it is just the wrong script. Flag it now so
        # `--ocr-audit` and the panel both surface it instead of waiting for a reader to notice.
        flags.append("ocr_language")
        data.meta["ocr"]["suspect"] = warning
        if progress:
            progress(f"{path.name}：{warning}")
    if flags:
        data.meta["quality"] = flags
    else:
        data.meta.pop("quality", None)
    return ""


def ingest_text(conn, embedder, text: str, *, title: str, collection: str = store.DEFAULT_COLLECTION,
                source: str = "", source_type: str = "text", label: str = "",
                do_embed: bool = True, progress: Progress | None = None) -> IngestResult:
    """For material that never was a file: a QQ message, a web page, a quoted passage."""
    data = extract.extract_text(text, title=title, source_type=source_type, label=label)
    if not data.blocks:
        return IngestResult(title=title, skipped=True, reason="没有内容")
    store.ensure_collection(conn, collection)
    digest = extract.sha256_file  # noqa: F841 - documented: text hashes come from content below
    import hashlib
    # 先清掉落单的代理字符再编码：库里要写的就是清理后的文本，哈希与字节数也得照它算，否则
    # 同一个坏字形会让 sha 那一步先炸（text.encode 同样拒绝代理字符）。
    clean = extract.strip_surrogates(text)
    sha = hashlib.sha256(clean.encode("utf-8")).hexdigest()
    existing = store.find_doc_by_hash(conn, collection, sha)
    if existing is not None:
        return IngestResult(doc_id=int(existing["id"]), title=str(existing["title"]),
                            skipped=True, reason="相同内容已入库")
    # Every ingested document carries a body fingerprint, so a later upload of the same book in
    # another format has something to compare against without a backfill pass (store.set_doc_fp
    # merges it into docs.meta; the table is untouched).
    meta = dict(data.meta or {})
    body = "\n".join(block.text for block in data.blocks)
    fp = fingerprint.fingerprint_of(body, chars=data.chars)
    if int(fp.get("sh") or 0) >= store.MIN_DISTINCT_SHINGLES:
        meta["fp"] = fp
    doc_id = store.insert_doc(conn, collection=collection, title=title, source=source,
                              source_type=source_type, sha256=sha, bytes_=len(clean.encode("utf-8")),
                              pages=data.pages, chars=data.chars, meta=meta)
    chunks = chunker.chunk_blocks(data.blocks)
    store.replace_chunks(conn, doc_id, collection, chunks)
    result = IngestResult(doc_id=doc_id, title=title, chunks=len(chunks), chars=data.chars,
                          pages=data.pages, flags=list(data.meta.get("quality") or []))
    if do_embed and chunks:
        done, failed, _ = embed_pending(conn, embedder, collections=[collection],
                                        doc_ids=[doc_id], progress=progress)
        result.embedded = done
        if failed:
            result.reason = f"{failed} 块嵌入失败"
    return result


def ingest_directory(conn, embedder, root: str | Path, *, collection: str = store.DEFAULT_COLLECTION,
                     pattern: str = "**/*", limit: int = 0, force: bool = False,
                     progress: Progress | None = None,
                     ocr_options: ocr_mod.OcrOptions | None = None,
                     reporter=None, checkpoint=None) -> list[IngestResult]:
    root = Path(root)
    files = [p for p in sorted(root.glob(pattern)) if p.is_file() and extract.is_supported(p)]
    if limit:
        files = files[:limit]
    if progress:
        progress(f"发现 {len(files)} 个可读文件")
    if reporter is not None:
        reporter.enter("抽取")
        reporter.files(0, len(files), f"共 {len(files)} 个文件")
    out: list[IngestResult] = []
    for index, path in enumerate(files, start=1):
        if checkpoint is not None:
            checkpoint()
        if progress:
            progress(f"[{index}/{len(files)}] {path.name}")
        if reporter is not None:
            reporter.files(index - 1, len(files), path.name)
        try:
            out.append(ingest_file(conn, embedder, path, collection=collection, force=force,
                                   do_embed=False, progress=None, ocr_options=ocr_options,
                                   reporter=reporter, checkpoint=checkpoint))
        except Exception as exc:
            out.append(IngestResult(title=path.name, skipped=True, reason=f"{type(exc).__name__}: {exc}"))
        if reporter is not None:
            reporter.files(index, len(files), path.name)
    return out


def embed_pending(conn, embedder, *, collections: Iterable[str] | None = None,
                  doc_ids: Iterable[int] = (), max_chunks: int = 0, progress: Progress | None = None,
                  stop_flag: Callable[[], bool] | None = None,
                  reporter=None, checkpoint=None) -> tuple[int, int, int]:
    """Fill in missing vectors. Returns (embedded, failed, remaining).

    One batch is read, embedded and written back before the next is read, so the store is
    always consistent and can be queried while a long job is still running.

    ``checkpoint`` runs between batches: the panel's pause/cancel lives there, outside any
    transaction, so pausing never holds the SQLite write lock.
    """
    # One embedding model per store. A different 1024-dim model used to pass the ``if not
    # model`` check and its vectors were then written next to the old ones; the ranking was
    # silently meaningless. ``ensure_embedding_signature`` raises with re-embed instructions.
    _model, _dim = ensure_embedding_signature(conn, embedder)
    dim = _dim
    done = failed = 0
    total = _pending_count(conn, collections, doc_ids) if reporter is not None else 0
    if reporter is not None:
        reporter.enter("嵌入")
        reporter.chunks(0, total, f"待嵌入 {total} 块")
    while True:
        if checkpoint is not None:
            checkpoint()
        if max_chunks and done + failed >= max_chunks:
            break
        if stop_flag is not None and stop_flag():
            break
        rows = _pending_rows(conn, collections, doc_ids, limit=min(embedder.batch * 4, 64))
        if not rows:
            break
        texts = [_embed_input(conn, row) for row in rows]
        try:
            vectors = embedder.embed(texts)
        except Exception as exc:
            failed += len(rows)
            if progress:
                progress(f"嵌入失败：{exc}")
            break
        pairs = []
        for row, vector in zip(rows, vectors):
            if len(vector) != dim:
                failed += 1
                continue
            pairs.append((int(row["id"]), embedder_mod.to_blob(vector)))
        if not pairs:
            # 一条都没进 pairs 就必须在这里停：再循环一次读到的还是同一批行（它们仍然是
            # embedded=0），于是变成一个不结束、烧 CPU 的空转任务。
            if not vectors:
                # 后端回了 0 条向量（不是「维度不对」而是「什么都没回」）。这批块一块也没补上，
                # 必须计入 failed：否则调用方收到 (0, 0, N)，看起来像「没有待办」而不是失败。
                failed += len(rows)
                if progress:
                    progress(f"嵌入后端返回 0 条向量，这 {len(rows)} 块没补上；停下来")
                break
            # 维度全不对：实测库里记着 1024 维、嵌入器给 16 维时就是这样。报出去，让调用方
            # 看到「后端与库不匹配」。
            got = len(vectors[0])
            if progress:
                progress(f"嵌入后端与库不匹配：库里是 {dim} 维，后端返回 {got} 维；停下来")
            break
        done += store.store_vectors(conn, pairs)
        remaining = store.counts(conn, collections=collections)["pending"]
        if progress:
            progress(f"已嵌入 {done} 块（剩余 {remaining}）")
        if reporter is not None:
            reporter.chunks(done, total, f"已嵌入 {done}/{total} 块")
    return done, failed, store.counts(conn, collections=collections)["pending"]


def _pending_count(conn, collections: Iterable[str] | None, doc_ids: Iterable[int]) -> int:
    """How many chunks this call is responsible for. Used only to size the progress bar, so the
    doc-id scope has to be counted too — ``store.counts`` only takes collections."""
    sql = ["SELECT COUNT(*) AS n FROM chunks WHERE embedded = 0"]
    args: list = []
    if collections is not None:
        names = list(collections)
        if not names:
            return 0
        sql.append("AND collection IN (%s)" % ",".join("?" * len(names)))
        args += names
    wanted = [int(item) for item in doc_ids]
    if wanted:
        sql.append("AND doc_id IN (%s)" % ",".join("?" * len(wanted)))
        args += wanted
    return int(conn.execute(" ".join(sql), args).fetchone()["n"])


def _pending_rows(conn, collections: Iterable[str] | None, doc_ids: Iterable[int], *, limit: int):
    sql = ["SELECT c.id, c.text, c.label, d.title FROM chunks c JOIN docs d ON d.id = c.doc_id",
           "WHERE c.embedded = 0"]
    args: list = []
    if collections is not None:
        names = list(collections)
        if not names:
            return []
        sql.append("AND c.collection IN (%s)" % ",".join("?" * len(names)))
        args += names
    wanted = [int(item) for item in doc_ids]
    if wanted:
        sql.append("AND c.doc_id IN (%s)" % ",".join("?" * len(wanted)))
        args += wanted
    sql.append("ORDER BY c.id LIMIT ?")
    args.append(int(limit))
    return conn.execute(" ".join(sql), args).fetchall()


def _embed_input(conn, row) -> str:
    """What actually gets embedded: title and label in front of the passage. A dictionary
    entry or a page about *Gewohnheit* retrieves far better when the model sees which book
    and which section the words sit in — the stored ``text`` stays verbatim for quoting."""
    label = str(row["label"] or "").strip()
    title = str(row["title"] or "").strip()
    prefix = " · ".join(part for part in (title, label) if part)
    return f"{prefix}\n{row['text']}" if prefix else str(row["text"])


def reembed(conn, embedder, *, collections: Iterable[str] | None = None, progress: Progress | None = None) -> tuple[int, int, int]:
    store.reset_vectors(conn, collections=collections)
    store.set_embedding_signature(conn, embedder.model_id, embedder.dim())
    return embed_pending(conn, embedder, collections=collections, progress=progress)


def drop_document(conn, embedder, doc_id: int, *, who: str = "命令行") -> str:
    """删除一本书：默认进回收站（正文与向量一起存档，可恢复）。

    以前这里是 ``store.delete_doc``（物理删），现在所有删除入口都先经过回收站——群里说
    「删 3」和命令行 ``kb.py rm 3`` 是同一个人、同一个动作，两套语义只会让人以为删干净了。
    真的要抹掉用 ``kb.py rm --purge`` 或面板的「彻底删除」。
    """
    from . import library
    result = library.trash_docs(conn, [doc_id], who=who)
    if not result["ok"]:
        return ""
    return str(result["ok"][0]["title"])


def prune_empty(conn) -> int:
    """Remove documents whose text never made it into a chunk (a failed extraction that
    would otherwise sit in the list forever)."""
    rows = conn.execute(
        "SELECT id, title FROM docs WHERE id NOT IN (SELECT DISTINCT doc_id FROM chunks)"
    ).fetchall()
    for row in rows:
        store.delete_doc(conn, int(row["id"]))
    return len(rows)


def resolve_embedder(config: dict, *, home: str) -> embedder_mod.Embedder:
    """Build the embedder from plugin config (``plugins.kb``).

    No caller right now; kept working rather than left as a trap, because it reads
    ``embed_api_key`` the way the plugin did before it learned to resolve ``${VAR}`` — and
    passing that literal as a bearer token answers 401, which looks like a bad key, not a
    bad code path.
    """
    return embedder_mod.Embedder(
        base_url=str(config.get("embed_base_url") or embedder_mod.DEFAULT_BASE_URL),
        model=str(config.get("embed_model") or embedder_mod.DEFAULT_MODEL),
        api_key=embedder_mod.resolve_secret(config.get("embed_api_key"),
                                            home=home),
        timeout=float(config.get("embed_timeout") or 180.0),
        batch=int(config.get("embed_batch") or embedder_mod.DEFAULT_BATCH),
        model_id=str(config.get("embed_model_id") or ""),
    )
