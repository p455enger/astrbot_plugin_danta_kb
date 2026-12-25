"""Import source manuscripts and export finished books for the translation workflow.

Import uses the kb plugin's extractors (epub/pdf/docx/html/txt/md) so both pipelines read files
the same way. Export writes epub / md / pdf; the accepted-segment text is the only source of truth
(segments whose status is not ``accepted`` never reach a book file).
"""

from __future__ import annotations

import html
import re
import zipfile
from pathlib import Path
from typing import Any

from . import trans

SKIP_TITLE_RE = re.compile(
    r"^(contents|copyright|title page|dedication|maps?|illustrations|abbreviations|"
    r"bibliography|notes|index|acknowledg|glossary|frontmatter|cover|half title|"
    r"table of contents|list of|about the author|also by)",
    re.IGNORECASE,
)
HEADING_RE = re.compile(
    r"^\s*(?:第[一二三四五六七八九十百零〇\d]+[章节部篇卷回讲].*|"
    r"(?:Chapter|Part)\s+[\wIVXLC]+\b.*|"
    r"(?:Introduction|Preface|Prologue|Epilogue|Conclusion|Afterword)\b.*)$",
    re.IGNORECASE,
)


def _clean(text: str) -> str:
    text = text.replace("\u00ad", "").replace("\ufeff", "").replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _skip(title: str) -> bool:
    return bool(SKIP_TITLE_RE.match((title or "").strip()))


def _split_headings(text: str) -> list[tuple[str, str]]:
    """Split plain text into (title, body) at chapter-heading lines."""
    lines = text.splitlines()
    chapters: list[tuple[str, str]] = []
    title = ""
    buf: list[str] = []
    for line in lines:
        if HEADING_RE.match(line) and len(line.strip()) <= 80:
            if "".join(buf).strip():
                chapters.append((title, "\n".join(buf).strip()))
            title = line.strip()
            buf = []
        else:
            buf.append(line)
    if "".join(buf).strip():
        chapters.append((title, "\n".join(buf).strip()))
    if not chapters:
        # No headings: cut every ~20k chars on a paragraph boundary; the owner renames in the panel.
        chunks = []
        cur: list[str] = []
        size = 0
        for para in text.split("\n\n"):
            cur.append(para)
            size += len(para)
            if size >= 20000:
                chunks.append("\n\n".join(cur).strip())
                cur, size = [], 0
        if cur and "\n\n".join(cur).strip():
            chunks.append("\n\n".join(cur).strip())
        chapters = [(f"第 {i} 节", body) for i, body in enumerate(chunks, 1)]
    return [(t or f"第 {i} 节", b) for i, (t, b) in enumerate(chapters, 1) if b.strip()]


_IMPORT_SUFFIXES = (".txt", ".md", ".epub", ".fb2", ".pdf", ".docx", ".html", ".htm")


def _importable(path: Path) -> bool:
    """True for files the translation importer can read; ``book.fb2.zip`` counts as a book."""
    return (path.name.lower().endswith(".fb2.zip")
            or path.suffix.lower() in _IMPORT_SUFFIXES)


def _epub_chapters(path: Path) -> list[tuple[str, str]]:
    from danta_plugin_kb import extract as kb_extract  # noqa: PLC0415

    data = kb_extract.extract_file(path)
    chapters: list[tuple[str, str]] = []
    for i, block in enumerate(data.blocks, 1):
        label = (block.label or "").split(" · ")
        title = label[-1].strip() if len(label) > 1 and label[-1].strip() else ""
        if not title:
            first = block.text.strip().splitlines()[0] if block.text.strip() else ""
            title = first[:60] if first and len(first) <= 60 else f"第 {i} 节"
        chapters.append((title, block.text))
    return chapters


def _docx_or_pdf_chapters(path: Path) -> list[tuple[str, str]]:
    from danta_plugin_kb import extract as kb_extract  # noqa: PLC0415

    data = kb_extract.extract_file(path)
    text = "\n\n".join(b.text for b in data.blocks)
    return _split_headings(_clean(text))


def import_book(engine, path: str, title: str = "", owner: str = "") -> dict[str, Any]:
    src = Path(str(path or "")).expanduser()
    if not src.exists():
        raise trans.TransError(f"找不到文件：{src}", code="not_found")
    files: list[Path] = []
    if src.is_dir():
        files = sorted(p for p in src.iterdir() if p.is_file() and _importable(p))
        if not files:
            raise trans.TransError("目录里没有可导入的 txt/md/epub/fb2/pdf/docx/html 文件")
    else:
        files = [src]
    chapters: list[tuple[str, str]] = []
    engine.kb  # 先注入 danta_plugin_kb 路径，extract 只在该插件包里
    for f in files:
        suffix = f.suffix.lower()
        try:
            if suffix == ".epub" or suffix == ".fb2" or f.name.lower().endswith(".fb2.zip"):
                part = _epub_chapters(f)
            else:
                part = _docx_or_pdf_chapters(f)
        except Exception as exc:  # noqa: BLE001 - extraction failure is a user-facing error
            raise trans.TransError(f"{f.name} 解析失败：{type(exc).__name__}: {exc}") from exc
        if len(files) > 1:
            part = [(t, b) for t, b in part]
        chapters.extend(part)
    chapters = [(t, b) for t, b in chapters if b.strip()]
    if not chapters:
        raise trans.TransError("没有从文件里切出章节")
    conn = trans.connect(engine.home)
    try:
        ts = trans._now()
        book_title = str(title or "").strip() or src.stem
        # owner_openid ends up in a <option value="..."> in trans.js. Validate here instead
        # of trusting the import form, so a quote in the field cannot break out of the tag.
        owner_key = str(owner or "").strip().lower()
        if owner_key and not re.fullmatch(r"[0-9a-z_:.-]{1,64}", owner_key):
            raise trans.TransError("负责人 openid 格式不对（只能是字母、数字、_:.-）",
                                   code="bad_request")
        cur = conn.execute(
            "INSERT INTO books (title, source_path, format, reader_profile, owner_openid, "
            "status, lang, chapter_total, segment_total, created_at, updated_at) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (book_title, str(src), files[0].suffix.lower().lstrip("."), "popular",
             owner_key, "draft", "en", len(chapters), 0, ts, ts),
        )
        book_id = int(cur.lastrowid)
        for idx, (ch_title, body) in enumerate(chapters, 1):
            body = _clean(body)
            conn.execute(
                "INSERT INTO chapters (book_id, idx, title, action, merge_into, chars, src_text, "
                "status) VALUES (?,?,?,?,?,?,?,?)",
                (book_id, idx, ch_title[:200], "skip" if _skip(ch_title) else "translate",
                 0, len(body), body, "pending"),
            )
        conn.commit()
        return {"ok": True, "book_id": book_id,
                "message": f"导入 {len(chapters)} 章"}
    finally:
        conn.close()


# ------------------------------------------------------------------ export


def _collect(conn, book_id: int) -> tuple[dict[str, Any], list[tuple[str, str]]]:
    book = conn.execute("SELECT * FROM books WHERE id=?", (book_id,)).fetchone()
    if book is None:
        raise trans.TransError(f"没有这本书：{book_id}", code="not_found")
    chunks: list[tuple[str, str]] = []
    for ch in conn.execute(
            "SELECT * FROM chapters WHERE book_id=? AND action='translate' ORDER BY idx", (book_id,)):
        segs = conn.execute(
            "SELECT accepted_text FROM segments WHERE chapter_id=? AND status='accepted' "
            "AND accepted_text<>'' ORDER BY idx", (ch["id"],)).fetchall()
        if not segs:
            continue
        body = "\n\n".join(s["accepted_text"].strip() for s in segs if s["accepted_text"].strip())
        if body:
            chunks.append((ch["title"], body))
    if not chunks:
        raise trans.TransError("还没有任何已采纳的段，导出的书是空的", code="empty")
    return dict(book), chunks


def _safe_name(title: str) -> str:
    name = re.sub(r'[\\/:*?"<>|]+', "_", title).strip() or "book"
    return name[:80]


def _write_md(book: dict[str, Any], chunks: list[tuple[str, str]], out: Path) -> None:
    parts = [f"# {book['title']}\n"]
    for title, body in chunks:
        parts.append(f"## {title}\n\n{body}")
    out.write_text("\n\n".join(parts) + "\n", encoding="utf-8")


def _xhtml(title: str, body: str) -> str:
    paras = "\n".join(f"<p>{html.escape(p.strip())}</p>"
                      for p in body.split("\n\n") if p.strip())
    return ("<?xml version='1.0' encoding='utf-8'?>\n"
            "<!DOCTYPE html>\n"
            "<html xmlns='http://www.w3.org/1999/xhtml' xml:lang='zh-CN'>\n"
            f"<head><meta charset='utf-8'/><title>{html.escape(title)}</title></head>\n"
            f"<body><h2>{html.escape(title)}</h2>\n{paras}\n</body></html>\n")


def _write_epub(book: dict[str, Any], chunks: list[tuple[str, str]], out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w") as zf:
        zf.writestr(zipfile.ZipInfo("mimetype"), "application/epub+zip",
                    compress_type=zipfile.ZIP_STORED)
        zf.writestr("META-INF/container.xml",
                    "<?xml version='1.0' encoding='utf-8'?>\n"
                    "<container version='1.0' xmlns='urn:oasis:names:tc:opendocument:xmlns:container'>"
                    "<rootfiles><rootfile full-path='OEBPS/content.opf' "
                    "media-type='application/oebps-package+xml'/></rootfiles></container>\n")
        manifest = ["<item id='nav' href='nav.xhtml' media-type='application/xhtml+xml' "
                    "properties='nav'/>"]
        spine = []
        for i, (title, body) in enumerate(chunks, 1):
            name = f"chap{i:03d}.xhtml"
            zf.writestr(f"OEBPS/{name}", _xhtml(title, body))
            manifest.append(f"<item id='c{i}' href='{name}' media-type='application/xhtml+xml'/>")
            spine.append(f"<itemref idref='c{i}'/>")
        nav_items = "".join(
            f"<li><a href='chap{i:03d}.xhtml'>{html.escape(t)}</a></li>"
            for i, (t, _) in enumerate(chunks, 1))
        zf.writestr("OEBPS/nav.xhtml",
                    "<?xml version='1.0' encoding='utf-8'?>\n<!DOCTYPE html>\n"
                    "<html xmlns='http://www.w3.org/1999/xhtml' "
                    "xmlns:epub='http://www.idpf.org/2007/ops' xml:lang='zh-CN'><body>"
                    f"<nav epub:type='toc'><ol>{nav_items}</ol></nav></body></html>\n")
        zf.writestr("OEBPS/content.opf",
                    "<?xml version='1.0' encoding='utf-8'?>\n"
                    "<package xmlns='http://www.idpf.org/2007/opf' version='3.0' "
                    "unique-identifier='bookid'><metadata "
                    "xmlns:dc='http://purl.org/dc/elements/1.1/'>"
                    f"<dc:identifier id='bookid'>danta-trans-{book['id']}</dc:identifier>"
                    f"<dc:title>{html.escape(book['title'])}</dc:title>"
                    "<dc:language>zh-CN</dc:language>"
                    "<meta property='dcterms:modified'>2026-01-01T00:00:00Z</meta></metadata>"
                    f"<manifest>{''.join(manifest)}</manifest>"
                    f"<spine>{''.join(spine)}</spine></package>\n")


def _write_pdf(book: dict[str, Any], chunks: list[tuple[str, str]], out: Path) -> None:
    try:
        import fitz  # PyMuPDF
    except Exception as exc:  # noqa: BLE001
        raise trans.TransError(f"缺少 PyMuPDF，无法导出 PDF：{exc}") from exc
    doc = fitz.open()
    size = fitz.paper_size("a4")
    margin = 56
    width, height = size[0], size[1]

    def page():
        pg = doc.new_page(width=width, height=height)
        return [pg, margin + 30]

    state = page()
    for title, body in chunks:
        pg, y = state
        rc = pg.insert_textbox(fitz.Rect(margin, y, width - margin, height - margin),
                               title, fontsize=16, fontname="china-s", align=0)
        y = height - margin + 10 if rc < 0 else y + 34
        for para in body.split("\n\n"):
            para = para.strip()
            if not para:
                continue
            while para:
                pg, y = state
                rect = fitz.Rect(margin, y, width - margin, height - margin)
                rc = pg.insert_textbox(rect, para, fontsize=10.5, fontname="china-s",
                                       lineheight=1.45, align=3)
                if rc >= 0:
                    y += (height - margin - y) - rc + 8
                    state = [pg, y]
                    para = ""
                else:
                    # Not enough room: find how much fit by writing on a fresh page and retrying.
                    pg2, y2 = page()
                    rect2 = fitz.Rect(margin, y2, width - margin, height - margin)
                    fitted = pg2.insert_textbox(rect2, para, fontsize=10.5, fontname="china-s",
                                                lineheight=1.45, align=3)
                    if fitted < 0:
                        # A single paragraph taller than one page: cut it near a page's worth.
                        cut = max(200, int((height - 2 * margin) / 14) * 40)
                        part, para = para[:cut], para[cut:]
                        pg3, y3 = page()
                        pg3.insert_textbox(fitz.Rect(margin, y3, width - margin, height - margin),
                                           part, fontsize=10.5, fontname="china-s",
                                           lineheight=1.45, align=3)
                        state = page()
                    else:
                        state = page()
    doc.save(str(out))
    doc.close()


def export_book(engine, book_id: int, fmt: str = "md") -> dict[str, Any]:
    fmt = (fmt or "md").strip().lower()
    if fmt not in ("md", "epub", "pdf"):
        raise trans.TransError("format 只能是 epub / md / pdf")
    conn = trans.connect(engine.home)
    try:
        book, chunks = _collect(conn, book_id)
        expected = int(conn.execute(
            "SELECT COUNT(*) FROM chapters WHERE book_id=? AND action='translate'",
            (book_id,)).fetchone()[0])
    finally:
        conn.close()
    out_dir = Path(engine.home).joinpath(*trans.EXPORT_SUBDIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{_safe_name(book['title'])}.{fmt}"
    if fmt == "md":
        _write_md(book, chunks, out)
    elif fmt == "epub":
        _write_epub(book, chunks, out)
    else:
        _write_pdf(book, chunks, out)
    updated = trans.connect(engine.home)
    try:
        # 「完成」only when every chapter that must be translated actually made it into the
        # file. A partial export used to mark the book done and stop the console from showing
        # the chapters that were never accepted.
        complete = len(chunks) >= expected
        if complete:
            updated.execute("UPDATE books SET status='done', updated_at=? WHERE id=?",
                            (trans._now(), book_id))
        else:
            updated.execute("UPDATE books SET updated_at=? WHERE id=?",
                            (trans._now(), book_id))
        updated.commit()
    finally:
        updated.close()
    message = f"已导出 {fmt}：{len(chunks)} 章 → {out}"
    if len(chunks) < expected:
        message += f"（还有 {expected - len(chunks)} 章没有定稿，书的状态保持原样）"
    return {"ok": True, "path": str(out), "format": fmt, "complete": complete,
            "message": message}
