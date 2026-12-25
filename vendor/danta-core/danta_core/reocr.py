"""Repair the text of a document that is already in the library, in place.

Two kinds of damage are handled here, and neither may be fixed by deleting and
re-uploading the file: the PDF hash is the document identity, so a re-upload is refused as
"内容没变" *before* OCR runs, and deleting the row would change its id, breaking every note,
link and reading position that points at it. So the document row and its id stay, and only
its chunks (and their vectors) are replaced.

* ``reocr_doc`` — the scan was OCR'd with the wrong language (a Chinese book read as
  German produces a wall of Latin fragments). The source PDF is found on disk, OCR'd again
  with the language someone chose, and the markdown is re-chunked.
* ``recode_doc`` — a PDF text layer whose bytes were decoded with the wrong codec: cp1251
  read as latin-1 turns ``ИСТОРИЯ`` into ``ÈÑÒÎÐÈß``. Re-decoding the characters is exact,
  so no OCR and no source file is needed.

``audit`` lists the documents that look damaged, so the repair is driven by evidence rather
than by remembering which upload went wrong.
"""

from __future__ import annotations

import json
import re
import tempfile
import time
from pathlib import Path
from typing import Sequence

_CJK = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
_CYRILLIC = re.compile(r"[\u0400-\u04ff]")
_LATIN = re.compile(r"[A-Za-z\u00c0-\u024f]")
_LETTER = re.compile(r"[^\W\d_]", re.UNICODE)
_WORDS = re.compile(r"[^\W\d_]+", re.UNICODE)
# A page of text from a real language is full of these; OCR run with the wrong alphabet
# produces short fragments that match none of them.
_STOPWORDS = frozenset("""
der die das und in im den von zu mit auf des dem ist nicht als sich auch werden wird eine
einer ein fuer bei aus nach ueber durch nur noch wie hat sind war the and of to is that for
with as was on by not from are this be which at it an le la les du de et en est un une
""".split())



class RepairError(Exception):
    """A repair that cannot run, with the reason code the CLI/panel shows."""

    def __init__(self, message: str, code: str = "bad_request"):
        super().__init__(message)
        self.code = code


def _modules(engine=None):
    if engine is not None:
        engine.kb  # loading the kb plugin registers the danta_plugin_kb package
    from danta_plugin_kb import chunk as chunker
    from danta_plugin_kb import ingest as ingest_mod
    from danta_plugin_kb import ocr as ocr_mod
    from danta_plugin_kb import store

    return chunker, ingest_mod, ocr_mod, store


def share(pattern: re.Pattern[str], text: str) -> float:
    """Fraction of the letters in ``text`` that match ``pattern``.

    Every Unicode letter counts, including CJK: ``\\w`` excludes ideographs, so counting
    letters with a ``[^\\W\\d_]`` regex made a Chinese book's CJK share look like 0 and its
    Latin share look like 100%.
    """
    letters = sum(1 for char in text if char.isalpha())
    if not letters:
        return 0.0
    return len(pattern.findall(text)) / letters


def shares(text: str) -> dict[str, float]:
    return {"cjk": share(_CJK, text), "cyrillic": share(_CYRILLIC, text),
            "latin": share(_LATIN, text)}


def short_share(text: str) -> float:
    """Share of words with one or two letters: high in OCR noise, low in real prose."""
    words = _WORDS.findall(text)
    if not words:
        return 1.0
    return sum(1 for word in words if len(word) <= 2) / len(words)


def stopword_share(text: str) -> float:
    words = [word.lower() for word in _WORDS.findall(text)]
    if not words:
        return 0.0
    return sum(1 for word in words if word in _STOPWORDS) / len(words)


def junk_ratio(text: str) -> float:
    """How much of the text is not letters, digits, whitespace or ordinary punctuation.

    A wrong-language OCR keeps the glyph shapes but loses the letters: the result is a
    soup of symbols, which is exactly what this ratio measures.
    """
    sample = re.sub(r"[\s\w.,;:!?()\[\]{}\"'«»—–\-/]", "", text, flags=re.UNICODE)
    return len(sample) / max(1, len(text))


_CP1251_EXTRA = {0xA8: "\u0401", 0xB8: "\u0451"}


def recode_cp1251(text: str) -> str:
    """cp1251 Cyrillic bytes that were decoded as latin-1, put back as Cyrillic.

    Char by char rather than ``text.encode("latin-1").decode("cp1251")``: the chunks are real
    prose and contain punctuation outside latin-1 (''—'' ‘…'), which made the whole-line
    re-decode raise and hid the damage. Only the latin-1 range 0xC0–0xFF (and Ё/ё) can be
    cp1251 Cyrillic read as latin-1, so only those are remapped.
    """
    out: list[str] = []
    for char in text:
        code = ord(char)
        if 0xC0 <= code <= 0xFF:
            out.append(chr(0x0410 + (code - 0xC0)))
        elif code in _CP1251_EXTRA:
            out.append(_CP1251_EXTRA[code])
        else:
            out.append(char)
    return "".join(out)


def suggest_lang(*, title: str, text: str = "", current: str = "") -> str:
    """The OCR language implied by the title (the body of a broken OCR says nothing)."""
    if share(_CJK, title or "") >= 0.3:
        return "chi_sim"
    if share(_CYRILLIC, title or "") >= 0.3:
        return "rus"
    if share(_LATIN, title or "") >= 0.3:
        return current or "eng"
    return current


def describe(engine, doc_id: int) -> dict:
    """One document's script profile, for the audit report and for dry runs."""
    _chunker, _ingest, _ocr, store = _modules(engine)
    conn = engine.conn
    row = store.doc_row(conn, doc_id)
    if row is None:
        raise RepairError(f"没有这篇文档：{doc_id}", code="not_found")
    text = _sample_text(conn, doc_id)
    return {
        "id": int(row["id"]),
        "collection": row["collection"],
        "title": row["title"],
        "source": row["source"],
        "source_type": row["source_type"],
        "pages": row["pages"],
        "chars": row["chars"],
        **shares(text),
        "junk": junk_ratio(text),
        "short_share": short_share(text),
        "stopword_share": stopword_share(text),
        "recode_gain": share(_CYRILLIC, recode_cp1251(text)) - share(_CYRILLIC, text),
        "ocr_lang": _ocr_lang(row["meta"]),
    }


def _ocr_lang(meta: str) -> str:
    try:
        return str(json.loads(meta or "{}").get("ocr", {}).get("lang") or "")
    except (ValueError, TypeError):
        return ""


def _sample_text(conn, doc_id: int, limit: int = 8) -> str:
    """Text spread over the whole document, not its first pages.

    The opening pages are a cover, a title page and a table of contents, which are exactly
    the pages with the least text — judging a book's script by them flagged perfectly good
    Russian books as garbage.
    """
    rows = conn.execute(
        "SELECT text FROM chunks WHERE doc_id = ? AND chars >= 200 ORDER BY ordinal",
        (doc_id,)).fetchall()
    if not rows:
        rows = conn.execute("SELECT text FROM chunks WHERE doc_id = ? ORDER BY ordinal",
                            (doc_id,)).fetchall()
    if not rows:
        return ""
    stride = max(1, len(rows) // limit)
    picked = rows[::stride][:limit]
    return "\n".join(str(r["text"]) for r in picked)


def audit(engine, *, limit: int = 0) -> dict:
    """List the documents whose text looks damaged, by kind.

    ``kind`` is ``cp1251`` (a re-decode fixes it), ``glyph`` (the PDF drew characters from
    a font with no usable mapping — only OCR helps) or ``lang`` (OCR ran with the wrong
    language). ``lang`` is a suggestion from the title, not a measurement: the body of a
    wrong-language OCR contains no usable signal.
    """
    _chunker, _ingest, _ocr, store = _modules(engine)
    found: list[dict] = []
    for row in engine.conn.execute(
            "SELECT id FROM docs WHERE source_type <> 'chat-note' ORDER BY id"):
        row_id = int(row["id"])
        try:
            info = describe(engine, row_id)
        except Exception as exc:  # one broken row must not hide the rest
            found.append({"id": row_id, "kind": "error", "detail": f"{type(exc).__name__}: {exc}"})
            continue
        kind = _classify(info)
        if not kind:
            continue
        info["kind"] = kind
        info["lang"] = suggest_lang(title=info["title"], current=info["ocr_lang"])
        found.append(info)
        if limit and len(found) >= limit:
            break
    counts: dict[str, int] = {}
    for item in found:
        counts[item["kind"]] = counts.get(item["kind"], 0) + 1
    return {"docs": found, "counts": counts}


def _classify(info: dict) -> str:
    title_shares = shares(info["title"] or "")
    if info["recode_gain"] >= 0.4:
        return "cp1251"
    if info["source_type"] == "pdf-ocr":
        named = title_shares["cjk"] >= 0.3 or title_shares["cyrillic"] >= 0.3
        if info["cjk"] >= 0.2 or info["cyrillic"] >= 0.3:
            return ""
        # From here the body is Latin: either a Latin-script book (German, English, whose
        # title is only the Chinese translation) or OCR that read a Chinese scan as Latin.
        # Real prose has multi-letter words and stopwords; the wrong-alphabet output has
        # neither, only fragments like "T n Z)" or "SIRK-WMi".
        # German books score 0.27–0.32 on stopwords; a Chinese scan read as German keeps
        # the letters but not the words, so its stopword share stays under 0.15.
        if named and info["short_share"] > 0.25 and info["stopword_share"] < 0.15:
            return "lang"
        return ""
    text_scripts = max(info["cjk"], info["cyrillic"], info["latin"])
    if info["source_type"] == "pdf" and text_scripts < 0.5:
        # A real text layer has letters; if it has almost none, the font mapping was broken.
        return "glyph"
    return ""


def resolve_source(engine, row) -> Path | None:
    """The PDF behind a document, looked up where uploads have lived over the months.

    ``docs.source`` is the name at upload time; the file itself may already have been moved
    to the trash backup or the incoming folder, so the basename is searched there too.
    """
    home = Path(engine.home)
    raw = str(row["source"] or "")
    name = Path(raw).name
    wanted = []
    if raw:
        candidate = Path(raw)
        wanted.append(candidate if candidate.is_absolute() else home / candidate)
    if name:
        for base in (home / "knowledge" / "incoming", home / "backups" / "uploads-trash",
                     home / "knowledge" / "uploads"):
            if base.is_dir():
                wanted.extend(base.rglob(name))
    for path in wanted:
        try:
            if path.is_file():
                return path
        except OSError:
            continue
    return None


def reocr_doc(engine, doc_id: int, *, lang: str, dpi: int = 0, workers: int = 4,
              progress=None, embed: bool = True) -> dict:
    """Re-OCR one document from its source PDF, keeping the document id."""
    chunker, ingest_mod, ocr_mod, store = _modules(engine)
    conn = engine.conn
    row = store.doc_row(conn, doc_id)
    if row is None:
        raise RepairError(f"没有这篇文档：{doc_id}", code="not_found")
    if row["source_type"] == "chat-note":
        raise RepairError("群聊记录不是扫描件，不能重 OCR", code="bad_request")
    if not lang:
        raise RepairError("必须指定 OCR 语言，如 rus、chi_sim", code="bad_request")
    source = resolve_source(engine, row)
    if source is None:
        raise RepairError(f"找不到源文件：{row['source']}", code="source_missing")
    options = engine.ocr_options(lang, dpi)
    started = time.time()
    markdown = ocr_mod.convert(
        source, out_dir=options.out_dir, tesseract=options.tesseract, lang=options.lang,
        dpi=options.dpi, title=str(row["title"] or None), progress=progress,
        backend=options.backend, workers=workers, api_url=options.api_url,
        api_key=options.api_key, chunk_pages=options.chunk_pages, purpose=options.purpose,
        budget_cny=options.budget_cny, cost_log=options.cost_log,
        mineru_exe=options.mineru_exe, mineru_tier=options.mineru_tier,
        mineru_chunk_pages=options.mineru_chunk_pages, mineru_timeout=options.mineru_timeout,
        mineru_model_source=options.mineru_model_source,
        paddle_python=options.paddle_python)
    blocks = ocr_mod.blocks_from_markdown(markdown)
    if not blocks:
        raise RepairError("OCR 没有产出可用文字", code="empty")
    chunks = chunker.chunk_blocks(blocks)
    collection = str(row["collection"])
    store.replace_chunks(conn, doc_id, collection, chunks)
    text = "\n".join(chunk.text for chunk in chunks)
    meta = _meta(row["meta"])
    meta["ocr"] = {"reason": "reocr", "backend": options.backend, "lang": options.lang,
                   "dpi": options.dpi, "md": str(markdown), "at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    meta.pop("quality", None)
    # A re-OCR can pick the wrong language too (auto or a bad suggestion). Keep the warning
    # on the document so `--ocr-audit` and the panel show it instead of the text quietly staying
    # unreadable; the repair itself still counts as done because the caller asked for it.
    suspect = ocr_mod.language_warning(str(row["title"] or ""), blocks, options.lang)
    if suspect:
        meta["ocr"]["suspect"] = suspect
        if progress:
            progress(suspect)
    store.write_locked(
        conn,
        "UPDATE docs SET chars = ?, pages = ?, source_type = 'pdf-ocr', meta = ?, updated_at = ?"
        " WHERE id = ?",
        (len(text), len({chunk.page for chunk in chunks if chunk.page is not None}),
         json.dumps(meta, ensure_ascii=False), time.strftime("%Y-%m-%dT%H:%M:%S"), doc_id))
    embedded = _embed(engine, ingest_mod, [collection], [doc_id], progress) if embed else 0
    return {
        "ok": True,
        "id": doc_id,
        "title": row["title"],
        "collection": collection,
        "lang": options.lang,
        "dpi": options.dpi,
        "source": str(source),
        "pages": len(blocks),
        "chunks": len(chunks),
        "chars": len(text),
        "cjk": round(share(_CJK, text), 3),
        "cyrillic": round(share(_CYRILLIC, text), 3),
        "embedded": embedded,
        "suspect": suspect,
        "seconds": round(time.time() - started, 1),
    }


def recode_doc(engine, doc_id: int, *, progress=None, embed: bool = True) -> dict:
    """Re-decode a cp1251-as-latin-1 text layer, in place, without the source file."""
    _chunker, ingest_mod, _ocr, store = _modules(engine)
    conn = engine.conn
    row = store.doc_row(conn, doc_id)
    if row is None:
        raise RepairError(f"没有这篇文档：{doc_id}", code="not_found")
    if row["source_type"] == "pdf-ocr":
        raise RepairError("这篇的正文来自 OCR，不是文本层乱码，应改用重 OCR", code="bad_request")
    updates: list[tuple[str, int, int]] = []
    for chunk in conn.execute("SELECT id, text FROM chunks WHERE doc_id = ? ORDER BY ordinal",
                              (doc_id,)):
        old = str(chunk["text"])
        fixed = recode_cp1251(old)
        if not fixed:
            continue
        if share(_CYRILLIC, fixed) >= 0.4 and share(_CYRILLIC, fixed) > share(_CYRILLIC, old) + 0.3:
            updates.append((fixed, len(fixed), int(chunk["id"])))
    if not updates:
        raise RepairError("没有发现 cp1251 乱码：这篇的正文不需要转码", code="nothing_to_do")
    ids = [item[2] for item in updates]
    with conn:
        store.remove_vectors(conn, [int(r["id"]) for r in conn.execute(
            "SELECT id FROM chunks WHERE doc_id = ?", (doc_id,)).fetchall()])
        conn.executemany("UPDATE chunks SET text = ?, chars = ? WHERE id = ?", updates)
        conn.execute(f"UPDATE chunks SET embedded = 0 WHERE id IN ({','.join('?' * len(ids))})",
                     ids)
    if progress:
        progress(f"转码 {len(updates)} 块，重新嵌入中")
    embedded = _embed(engine, ingest_mod, [str(row["collection"])], [doc_id], progress) if embed else 0
    return {"ok": True, "id": doc_id, "title": row["title"], "chunks": len(updates),
            "embedded": embedded}


def _embed(engine, ingest_mod, collections: Sequence[str], doc_ids: Sequence[int],
           progress=None) -> int:
    embedder = engine.kb_embedder()
    if embedder is None:
        return 0
    done, _failed, _remaining = ingest_mod.embed_pending(
        engine.conn, embedder, collections=list(collections), doc_ids=list(doc_ids),
        progress=progress if callable(progress) else None)
    return int(done)


def _meta(raw: str) -> dict:
    try:
        value = json.loads(raw or "{}")
    except ValueError:
        return {}
    return value if isinstance(value, dict) else {}


def work_dir() -> Path:
    """A scratch directory for a re-OCR run that is not the library's own OCR output."""
    return Path(tempfile.mkdtemp(prefix="danta-reocr-"))
