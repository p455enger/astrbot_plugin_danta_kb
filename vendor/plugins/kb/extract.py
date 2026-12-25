"""Turn a document into (locator, text) blocks.

The locator is the whole point: whoever reads a retrieved passage has to be able to open
the book at the right page. So each extractor reports the best locator its format allows —
PDF page numbers, epub spine index plus chapter heading, line ranges for plain text — and
never invents one.

Formats: pdf (pypdf), epub (zip + OPF spine), txt/md, docx, html. Nothing here talks to
the network or to an LLM.
"""

from __future__ import annotations

import hashlib
import html as _html
import re
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from xml.etree import ElementTree

PDF_SUFFIXES = (".pdf",)
EPUB_SUFFIXES = (".epub",)
FB2_SUFFIXES = (".fb2", ".fb2.zip")
TEXT_SUFFIXES = (".txt", ".md", ".markdown", ".text", ".rst", ".csv", ".log")
DOCX_SUFFIXES = (".docx",)
HTML_SUFFIXES = (".html", ".htm", ".xhtml")
SUPPORTED_SUFFIXES = (PDF_SUFFIXES + EPUB_SUFFIXES + FB2_SUFFIXES + TEXT_SUFFIXES
                      + DOCX_SUFFIXES + HTML_SUFFIXES)
# A German line break inside a word ("Frei-\nheit") should be joined, but a hyphen that
# separates words must not be ("Vor- und Nachteile"). Distinguishing them without a
# dictionary: keep the hyphen when the fragment before it is a common prefix or a very
# short word, join otherwise.
_GERMAN_PREFIXES = {
    "vor", "nach", "ab", "zu", "an", "auf", "aus", "bei", "in", "mit", "über", "unter",
    "durch", "um", "ein", "gegen", "ohne", "statt", "zwischen", "selbst", "nicht", "sich",
    "und", "oder", "der", "die", "das", "den", "dem", "des", "als", "wie", "so", "nur",
}
_HYPHEN_BREAK = re.compile(r"([A-Za-zÄÖÜäöüß]{2,})-\s*\n\s*([a-zäöüß])")
_HYPHEN_ANY = re.compile(r"([A-Za-zÄÖÜäöüß]{2,})-\n\s*([A-Za-zÄÖÜäöüß])")
_SENTENCE_END = re.compile(r"[.!?:;。！？：；”»)\]]\s*$")
_WS = re.compile(r"[ \t\u00a0\u2000-\u200a]+")


@dataclass
class Block:
    """One locatable unit of text: a page, a chapter, a line range."""

    text: str
    page: int | None = None
    label: str = ""


@dataclass
class Extracted:
    title: str
    source_type: str
    blocks: list[Block] = field(default_factory=list)
    pages: int = 0
    sha256: str = ""
    bytes_: int = 0
    meta: dict = field(default_factory=dict)

    @property
    def chars(self) -> int:
        return sum(len(b.text) for b in self.blocks)


def effective_suffix(path: str | Path) -> str:
    """The suffix that decides the extractor.

    ``Path.suffix`` answers ``.zip`` for the FictionBook package ``book.fb2.zip``, which says where
    the text lives, so the two-part suffix has to be recognised before the generic one.
    """
    name = Path(path).name.lower()
    if name.endswith(".fb2.zip"):
        return ".fb2.zip"
    return Path(name).suffix


def is_supported(path: str | Path) -> bool:
    return effective_suffix(path) in SUPPORTED_SUFFIXES


def extract_file(path: str | Path, *, title: str | None = None,
                 fallback_title: str | None = None) -> Extracted:
    """Extract one file.

    ``title`` wins over everything; ``fallback_title`` is used only when the extractor had nothing
    better than the name of the file on disk (Fix 33: the staged copy may carry a shortened name, so
    the caller hands in the name the sender actually used).
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(str(path))
    suffix = effective_suffix(path)
    if suffix in PDF_SUFFIXES:
        try:
            out = _extract_pdf(path)
        except Exception as exc:
            # A page tree with non-page objects makes pypdf refuse the file, but the pages still
            # render. Report the page count with no blocks so needs_ocr() routes it to OCR,
            # which rebuilds the pages as images before reading them.
            out = _pdf_render_only(path, exc)
    elif suffix in EPUB_SUFFIXES:
        out = _extract_epub(path)
    elif suffix in FB2_SUFFIXES:
        out = _extract_fb2(path)
    elif suffix in DOCX_SUFFIXES:
        out = _extract_docx(path)
    elif suffix in HTML_SUFFIXES:
        out = _extract_html_file(path)
    elif suffix in TEXT_SUFFIXES:
        out = _extract_text_file(path)
    else:
        raise ValueError(f"unsupported file type: {path.suffix or '（无扩展名）'}（{path.name}）")
    out.title = title or out.title or path.stem
    if fallback_title and not title and out.title == path.stem:
        # Every extractor falls back to the name of the file on disk, and that copy may have been
        # shortened on the way in (Fix 33); the sender's own name is the better title then.
        out.title = fallback_title
    out.bytes_ = path.stat().st_size
    out.sha256 = sha256_file(path)
    out.meta.setdefault("file_name", path.name)
    if out.meta.get("file_name") != out.title:
        out.meta.setdefault("original_title", out.meta["file_name"])
    flags = quality_flags(out.blocks)
    if flags:
        out.meta["quality"] = flags
    return _sanitize(out)


def extract_text(text: str, *, title: str, source_type: str = "text", label: str = "") -> Extracted:
    """Used for text that arrives without a file: a QQ message, a web page, a chat quote."""
    blocks = _blocks_from_plain(text, page=None, label_prefix=label)
    out = Extracted(title=title, source_type=source_type, blocks=blocks, pages=1)
    flags = quality_flags(out.blocks)
    if flags:
        out.meta["quality"] = flags
    return _sanitize(out)


def sha256_file(path: str | Path, *, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            data = handle.read(chunk)
            if not data:
                break
            digest.update(data)
    return digest.hexdigest()


# ---------------------------------------------------------------------------- pdf


def _pdf_render_only(path: Path, exc: Exception) -> Extracted:
    """Fallback for a PDF pypdf refuses: pages counted with pymupdf, no text, OCR decides next."""
    pages = 0
    try:
        import pymupdf

        doc = pymupdf.open(path)
        try:
            pages = int(doc.page_count)
        finally:
            doc.close()
    except Exception:
        pages = 0
    return Extracted(title=path.stem, source_type="pdf", blocks=[], pages=pages,
                     meta={"broken_pdf": f"{type(exc).__name__}: {exc}"[:300]})


def _extract_pdf(path: Path) -> Extracted:
    try:
        from pypdf import PdfReader
    except ImportError:  # pymupdf alone is enough; pypdf adds the bookmark tree
        PdfReader = None  # type: ignore[assignment]
    if PdfReader is None:
        fallback = _extract_pdf_pymupdf(path, 0)
        if fallback is None:
            raise RuntimeError("reading PDFs needs pymupdf or pypdf (uv pip install pypdf)")
        return fallback
    reader = PdfReader(str(path))
    if getattr(reader, "is_encrypted", False):
        try:
            reader.decrypt("")
        except Exception:
            pass
    total = len(getattr(reader, "pages", []) or [])
    sections = _pdf_outline_pages(reader)
    blocks: list[Block] = []
    empty_pages = 0
    for index, page in enumerate(reader.pages, start=1):
        try:
            raw = page.extract_text() or ""
        except Exception:
            raw = ""
        text = clean_text(_join_lines(raw))
        if not text:
            empty_pages += 1
            continue
        section = _pdf_section_at(sections, index)
        label = f"{section} · p.{index}" if section else f"p.{index}"
        blocks.append(Block(text=text, page=index, label=label))
    meta = {"empty_pages": empty_pages}
    if sections:
        meta["outline_pages"] = len(sections)
    try:
        info = reader.metadata or {}
        for key, target in (("/Title", "pdf_title"), ("/Author", "author"), ("/Producer", "producer")):
            value = info.get(key)
            if value:
                meta[target] = str(value)[:200]
    except Exception:
        pass
    if blocks:
        return Extracted(title=path.stem, source_type="pdf", blocks=blocks,
                         pages=total, meta=meta)
    # Some publisher PDFs carry a text layer that pypdf cannot read (fonts without a
    # ToUnicode map, text inside XObjects) even though other readers see plain text. Left
    # alone, that turns a 280-page book into a 280-page OCR job in the wrong language. Try
    # pymupdf before accepting "no text at all".
    fallback = _extract_pdf_pymupdf(path, total)
    if fallback is not None and fallback.blocks:
        merged = dict(meta)
        merged.update(fallback.meta)
        merged["text_backend"] = "pymupdf"
        return Extracted(title=path.stem, source_type="pdf", blocks=fallback.blocks,
                         pages=total or fallback.pages, meta=merged)
    return Extracted(title=path.stem, source_type="pdf", blocks=blocks,
                     pages=total, meta=meta)


def _extract_pdf_pymupdf(path: Path, total: int) -> Extracted | None:
    """Read the text layer with pymupdf when pypdf finds nothing (see caller)."""
    try:
        try:
            import pymupdf as _fitz
        except ImportError:  # older installs expose the module as fitz
            import fitz as _fitz
    except ImportError:
        return None
    try:
        doc = _fitz.open(str(path))
    except Exception:
        return None
    try:
        if getattr(doc, "needs_pass", False):
            try:
                doc.authenticate("")
            except Exception:
                return None
        sections: list[tuple[int, int, str]] = []
        try:
            for level, title, page in doc.get_toc(simple=True) or []:
                clean = clean_text(str(title or ""))
                if clean and _pdf_title_ok(clean) and 1 <= int(page) <= doc.page_count:
                    sections.append((int(page), max(0, int(level) - 1), clean[:_PDF_LABEL_MAX]))
        except Exception:
            sections = []
        if len(sections) < 3:
            sections = []
        else:
            sections.sort(key=lambda row: row[0])
        blocks: list[Block] = []
        empty_pages = 0
        for index, page in enumerate(doc, start=1):
            try:
                raw = page.get_text("text") or ""
            except Exception:
                raw = ""
            text = clean_text(_join_lines(raw))
            if not text:
                empty_pages += 1
                continue
            section = _pdf_section_at(sections, index)
            label = f"{section} · p.{index}" if section else f"p.{index}"
            blocks.append(Block(text=text, page=index, label=label))
        meta: dict[str, object] = {"empty_pages": empty_pages}
        if sections:
            meta["outline_pages"] = len(sections)
        return Extracted(title=path.stem, source_type="pdf", blocks=blocks,
                         pages=int(total or doc.page_count), meta=meta)
    finally:
        try:
            doc.close()
        except Exception:
            pass


_PDF_LABEL_MAX = 80
# A bookmark stays in force for the pages after it, but an incomplete outline makes a
# section look eternal: the 黑格尔词典 has 16 bookmarks over 423 pages, so its last entry
# would label pages 212-423 as '10. Anschauung' — including 200 pages that are not that
# section. On the 17 usable outlines on this shelf the widest gap between two bookmarks is
# 42 pages, so 60 truncates the stale labels without touching a real chapter.
_PDF_SECTION_CARRY = 60
# Publisher bookmarks are not always chapter names: some PDFs ship the split file names
# ('5107990-9783050037110_11.pdf'), a bare counter ('01'), or a counter with a stub
# ('01bbb'). A label like that is worse than no label, so titles are screened before use.
_PDF_TITLE_FILE = re.compile(r"\.(?:pdf|xml|x?html?|epub)$", re.IGNORECASE)
_PDF_TITLE_WORD = re.compile(r"[A-Za-z\u00c4\u00d6\u00dc\u00e4\u00f6\u00fc\u00df]{4,}")
_PDF_TITLE_CJK = re.compile(r"[\u3400-\u9fff\u3040-\u30ff]")


def _pdf_title_ok(title: str) -> bool:
    """Whether a bookmark title names a section, rather than being an export by-product."""
    if _PDF_TITLE_FILE.search(title):
        return False
    if len(_PDF_TITLE_CJK.findall(title)) >= 2:
        return True
    return bool(_PDF_TITLE_WORD.search(title))


def _pdf_outline_pages(reader) -> list[tuple[int, int, str]]:
    """[(page, depth, title)] from the PDF bookmark tree, in document order.

    Bookmarked PDFs are the majority of the shelf (~21 of 31), and a real outline is the
    publisher's own chapter list — better than anything inferred from typography. A
    destination that cannot be resolved is skipped rather than guessed at, and an outline
    whose titles are mostly unusable is dropped as a whole: a book where half the bookmarks
    are junk has no reliable structure to report.
    """
    try:
        outline = reader.outline
    except Exception:
        return []
    raw: list[tuple[int, int, str]] = []

    def walk(items, depth: int) -> None:
        for item in items:
            if isinstance(item, list):
                walk(item, depth + 1)
                continue
            try:
                number = reader.get_destination_page_number(item)
            except Exception:
                continue
            title = clean_text(str(getattr(item, "title", "") or ""))
            if number is None or number < 0 or not title:
                continue
            raw.append((int(number) + 1, depth, title[:_PDF_LABEL_MAX]))

    try:
        walk(outline, 0)
    except Exception:
        pass
    out = [row for row in raw if _pdf_title_ok(row[2])]
    if len(out) * 2 < len(raw) or len(out) < 3:
        return []
    out.sort(key=lambda row: row[0])
    return out


def _pdf_section_at(sections: list[tuple[int, int, str]], page: int) -> str:
    """The most specific section title in force at ``page`` (deepest bookmark so far).

    Returns "" when every candidate bookmark started more than :data:`_PDF_SECTION_CARRY`
    pages earlier: past that point the outline has stopped describing the book, and a label
    that is merely old is worse than the bare page number.
    """
    best: tuple[int, str] | None = None
    for start, depth, title in sections:
        if start > page:
            break
        if page - start > _PDF_SECTION_CARRY:
            continue
        if best is None or depth >= best[0]:
            best = (depth, title)
    return best[1] if best else ""


# --------------------------------------------------------------------------- epub


class _HtmlTextExtractor:
    """Minimal HTML -> text with heading capture. stdlib only, no readability heuristics."""

    _BLOCK_TAGS = {"p", "div", "br", "li", "tr", "section", "article", "blockquote", "pre"}
    _SKIP_TAGS = {"script", "style", "head", "nav", "svg"}

    def __init__(self) -> None:
        self.parts: list[str] = []
        self.headings: list[str] = []
        self._skip_depth = 0
        self._heading: str | None = None
        self._heading_tag = ""

    def feed(self, markup: str) -> None:
        from html.parser import HTMLParser

        outer = self

        class _Parser(HTMLParser):
            def handle_starttag(self, tag, attrs):
                tag = tag.lower()
                if tag in outer._SKIP_TAGS:
                    outer._skip_depth += 1
                if tag in ("h1", "h2", "h3", "h4"):
                    outer._heading_tag = tag
                    outer._heading = ""
                if tag in outer._BLOCK_TAGS:
                    outer.parts.append("\n")

            def handle_endtag(self, tag):
                tag = tag.lower()
                if tag in outer._SKIP_TAGS and outer._skip_depth:
                    outer._skip_depth -= 1
                if tag in ("h1", "h2", "h3", "h4"):
                    if outer._heading is not None:
                        text = clean_text(outer._heading)
                        if text:
                            outer.headings.append(text)
                    outer._heading = None
                    outer._heading_tag = ""
                    outer.parts.append("\n")
                if tag in outer._BLOCK_TAGS:
                    outer.parts.append("\n")

            def handle_data(self, data):
                if outer._skip_depth:
                    return
                if outer._heading is not None:
                    outer._heading += data
                else:
                    outer.parts.append(data)

        parser = _Parser(convert_charrefs=True)
        parser.feed(markup)
        parser.close()

    @property
    def text(self) -> str:
        return "".join(self.parts)


def _epub_spine(zip_file: zipfile.ZipFile) -> list[tuple[str, str]]:
    """[(href, chapter_title)] in reading order, resolved from container.xml -> OPF."""
    container = ElementTree.fromstring(zip_file.read("META-INF/container.xml"))
    opf_path = ""
    for node in container.iter():
        if node.tag.endswith("rootfile"):
            opf_path = node.attrib.get("full-path", "")
            break
    if not opf_path:
        raise ValueError("epub has no OPF rootfile")
    opf = ElementTree.fromstring(zip_file.read(opf_path))
    base = opf_path.rsplit("/", 1)[0] + "/" if "/" in opf_path else ""
    manifest: dict[str, str] = {}
    for node in opf.iter():
        if node.tag.endswith("item") and "id" in node.attrib:
            manifest[node.attrib["id"]] = node.attrib.get("href", "")
    spine: list[tuple[str, str]] = []
    for node in opf.iter():
        if node.tag.endswith("itemref"):
            href = manifest.get(node.attrib.get("idref", ""), "")
            if href:
                spine.append((base + href, ""))
    if not spine:  # fall back to every xhtml in the archive, in name order
        spine = [(n, "") for n in sorted(zip_file.namelist()) if n.lower().endswith((".xhtml", ".html", ".htm"))]
    return spine


_EPUB_PAGE_RANGE = re.compile(
    r"(?:^|/)([A-Za-z]{2,6})(\d{2})[-_](?:[^/]*?)(\d{6,})-(\d{6,})\.(?:x?html?|xml)$",
    re.IGNORECASE)  # the digitale-bibliothek.de volumes are .xml, others .xhtml/.html


def _epub_label_from_href(href: str, fallback: str) -> str:
    """A digitised dictionary names each file by volume and page range
    (``hwph01-1-0003881-0003978.xml`` = volume 1, pages 3881-3978). That is a far better
    citation than a spine index, so it is used when present."""
    match = _EPUB_PAGE_RANGE.search(str(href or ""))
    if not match:
        return fallback
    _stem, _volume, start, end = match.groups()
    start_num, end_num = int(start), int(end)
    if start_num == end_num:
        return f"数字版 S.{start_num}"
    return f"数字版 S.{start_num}-{end_num}"


def _extract_epub(path: Path) -> Extracted:
    blocks: list[Block] = []
    with zipfile.ZipFile(path) as zip_file:
        spine = _epub_spine(zip_file)
        for index, (href, _) in enumerate(spine, start=1):
            try:
                markup = zip_file.read(href).decode("utf-8", errors="replace")
            except KeyError:
                continue
            extractor = _HtmlTextExtractor()
            extractor.feed(markup)
            text = clean_text(extractor.text)
            if not text:
                continue
            heading = extractor.headings[0] if extractor.headings else ""
            position = _epub_label_from_href(href, "")
            # 数字版位置 + 章节标题都保留：位置用于定位，标题用于给人看。
            # 印刷卷页无法从数字版恢复（正文里没有卷/页眉），所以不假装知道卷号。
            label = " · ".join(part for part in (position, heading) if part) or f"第 {index} 节"
            blocks.append(Block(text=text, page=index, label=label))
    return Extracted(title=path.stem, source_type="epub", blocks=blocks, pages=len(blocks))


# ------------------------------------------------------------------ fb2


# FictionBook has no page numbers, so a citation restores "which section" the way epub restores
# a spine index: one block per section, label = the section title chain. Elements that carry no
# reading text (cover images are base64 in <binary>) are skipped rather than decoded.
_FB2_BLOCK_TAGS = {
    "p", "subtitle", "v", "text", "td", "th", "name", "empty-line", "poem",
    "stanza", "epigraph", "cite", "annotation", "li", "tr", "date",
}
_FB2_SKIP_TAGS = {"binary", "image", "coverpage", "stylesheet"}
_FB2_DECL = re.compile(r"^\s*<\?xml[^>]*\?>", re.IGNORECASE)


def _fb2_tag(node: ElementTree.Element) -> str:
    return str(node.tag).rsplit("}", 1)[-1].lower()


def _fb2_children(node: ElementTree.Element, name: str) -> list[ElementTree.Element]:
    return [child for child in node if _fb2_tag(child) == name]


def _fb2_find(node: ElementTree.Element, *names: str) -> list[ElementTree.Element]:
    """Depth-first lookup for a child path such as ("description", "title-info", "book-title")."""
    current = [node]
    for name in names:
        found: list[ElementTree.Element] = []
        for parent in current:
            found.extend(_fb2_children(parent, name))
        if not found:
            return []
        current = found
    return current


def _fb2_flat_text(node: ElementTree.Element, *, stop: tuple[str, ...] = ("section", "title")) -> str:
    """Reading text of one node, not descending into ``stop`` children and their subtrees."""
    parts: list[str] = []

    def walk(parent: ElementTree.Element) -> None:
        for child in parent:
            tag = _fb2_tag(child)
            if tag in _FB2_SKIP_TAGS or tag in stop:
                continue
            if tag in _FB2_BLOCK_TAGS:
                parts.append("\n")
            if child.text:
                parts.append(child.text)
            walk(child)
            if tag in _FB2_BLOCK_TAGS:
                parts.append("\n")
            if child.tail:
                parts.append(child.tail)

    if node.text:
        parts.append(node.text)
    walk(node)
    return clean_text("".join(parts))


def _fb2_parse(data: bytes) -> ElementTree.Element:
    """Parse FB2 bytes, falling back to a manual decode when the declaration is missing or wrong.

    ElementTree honours an ``encoding=`` declaration and handles windows-1251 and utf-16 on its own.
    Only when that fails are the bytes decoded here; the declaration is stripped first because
    ElementTree refuses a str that carries one. cp1251 comes first because an undeclared FB2 is
    almost always an old Russian file.
    """
    try:
        return ElementTree.fromstring(data)
    except ElementTree.ParseError:
        pass
    for encoding in ("utf-8-sig", "cp1251", "gb18030", "big5", "utf-16", "latin-1"):
        try:
            text = data.decode(encoding)
        except (UnicodeDecodeError, LookupError):
            continue
        text = _FB2_DECL.sub("", text, count=1)
        try:
            return ElementTree.fromstring(text)
        except ElementTree.ParseError:
            continue
    raise ValueError("FB2 解析失败：XML 编码无法识别")


def _fb2_load(path: Path) -> ElementTree.Element:
    """Read and parse the XML, unzipping the .fb2.zip package first."""
    if effective_suffix(path) == ".fb2.zip":
        with zipfile.ZipFile(path) as zip_file:
            names = [n for n in zip_file.namelist() if n.lower().endswith(".fb2")]
            if not names:
                raise ValueError("fb2.zip 里没有 .fb2 文件")
            pick = max(names, key=lambda n: zip_file.getinfo(n).file_size)
            data = zip_file.read(pick)
    else:
        data = path.read_bytes()
    return _fb2_parse(data)


def _fb2_title_info_text(node: ElementTree.Element) -> str:
    return clean_text("".join(node.itertext()))


def _extract_fb2(path: Path) -> Extracted:
    root = _fb2_load(path)
    title = ""
    for node in _fb2_find(root, "description", "title-info", "book-title"):
        title = _fb2_title_info_text(node) or title
        break

    meta: dict = {}
    authors: list[str] = []
    for author in _fb2_find(root, "description", "title-info", "author"):
        bits = [_fb2_title_info_text(part)
                for field in ("first-name", "middle-name", "last-name", "nickname")
                for part in _fb2_children(author, field)]
        name = " ".join(bit for bit in bits if bit)
        if name:
            authors.append(name)
    if authors:
        meta["authors"] = authors
    languages = [_fb2_title_info_text(node) for node in
                 _fb2_find(root, "description", "title-info", "lang")]
    if any(languages):
        meta["lang"] = next(lang for lang in languages if lang)
    sequences = _fb2_find(root, "description", "title-info", "sequence")
    if sequences:
        seq_name = clean_text(str(sequences[0].attrib.get("name") or ""))
        seq_number = str(sequences[0].attrib.get("number") or "").strip()
        if seq_name or seq_number:
            meta["sequence"] = (seq_name + (f" #{seq_number}" if seq_number else "")).strip()

    blocks: list[Block] = []
    page = 0

    def walk_section(section: ElementTree.Element, chain: list[str], page_no: int) -> None:
        titles = [text for text in
                  (_fb2_flat_text(node) for node in _fb2_children(section, "title")) if text]
        # A notes body is already prefixed with 「注释」; repeating the same title in the label
        # ("注释 · 注释") reads like two different places.
        titles = [text for text in titles if not chain or text != chain[-1]]
        chain = chain + titles
        text = _fb2_flat_text(section)
        if text:
            label = " · ".join(chain[-3:]) or f"第 {page_no} 节"
            blocks.append(Block(text=text, page=page_no, label=label))
        for child in _fb2_children(section, "section"):
            walk_section(child, chain, page_no)

    for body in [child for child in root if _fb2_tag(child) == "body"]:
        body_name = clean_text(str(body.attrib.get("name") or ""))
        prefix = ["注释"] if body_name == "notes" else ([body_name] if body_name else [])
        sections = _fb2_children(body, "section")
        if not sections:
            text = _fb2_flat_text(body)
            if text:
                page += 1
                blocks.append(Block(text=text, page=page,
                                    label=" · ".join(prefix) or f"第 {page} 节"))
            continue
        for section in sections:
            page += 1
            walk_section(section, prefix, page)

    return Extracted(title=title or path.stem, source_type="fb2", blocks=blocks,
                     pages=len(blocks), meta=meta)


# ------------------------------------------------------------------ text / docx


def _extract_text_file(path: Path) -> Extracted:
    text = read_text_any(path)
    blocks = _blocks_from_plain(text, page=None)
    return Extracted(title=path.stem, source_type="md" if path.suffix.lower() in (".md", ".markdown") else "txt",
                     blocks=blocks, pages=0)


def read_text_any(path: Path) -> str:
    return _decode_bytes(path.read_bytes())


def _decode_bytes(data: bytes) -> str:
    for encoding in ("utf-8-sig", "utf-8", "gb18030", "cp1251", "big5", "utf-16", "latin-1"):
        try:
            return data.decode(encoding)
        except (UnicodeDecodeError, LookupError):
            continue
    return data.decode("utf-8", errors="replace")


def _blocks_from_plain(text: str, *, page: int | None, label_prefix: str = "") -> list[Block]:
    """Split plain text into blocks by markdown headings or blank lines, keeping line numbers."""
    lines = text.splitlines()
    blocks: list[Block] = []
    buffer: list[str] = []
    start_line = 1
    heading = label_prefix

    def flush(end_line: int) -> None:
        nonlocal buffer, start_line
        body = clean_text("\n".join(buffer))
        if body:
            label = heading or f"行 {start_line}-{max(start_line, end_line)}"
            blocks.append(Block(text=body, page=page if page is not None else start_line, label=label))
        buffer = []
        start_line = end_line + 1

    for number, line in enumerate(lines, start=1):
        stripped = line.strip()
        is_heading = bool(re.match(r"^#{1,6}\s+\S", stripped))
        if is_heading:
            flush(number - 1)
            heading = re.sub(r"^#{1,6}\s+", "", stripped)[:120]
            start_line = number + 1
            continue
        if not stripped:
            flush(number)
            continue
        buffer.append(line)
    flush(len(lines))
    return blocks


def _extract_docx(path: Path) -> Extracted:
    with zipfile.ZipFile(path) as zip_file:
        xml = zip_file.read("word/document.xml")
    root = ElementTree.fromstring(xml)
    ns = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    blocks: list[Block] = []
    index = 0
    for para in root.iter(f"{ns}p"):
        text = "".join(node.text or "" for node in para.iter(f"{ns}t"))
        text = clean_text(text)
        if not text:
            continue
        index += 1
        blocks.append(Block(text=text, page=index, label=f"段 {index}"))
    return Extracted(title=path.stem, source_type="docx", blocks=blocks, pages=index)


def _extract_html_file(path: Path) -> Extracted:
    markup = read_text_any(path)
    return Extracted(title=path.stem, source_type="html", blocks=html_blocks(markup), pages=0)


def html_blocks(markup: str, *, title: str = "") -> list[Block]:
    extractor = _HtmlTextExtractor()
    extractor.feed(markup)
    text = clean_text(extractor.text)
    if not text:
        return []
    label = extractor.headings[0] if extractor.headings else (title or "")
    return [Block(text=text, page=None, label=label)]


# ----------------------------------------------------------------- text hygiene


_SURROGATES = re.compile(r"[\ud800-\udfff]")


def strip_surrogates(text: str) -> str:
    """去掉落单的代理字符（U+D800–U+DFFF）。

    pdfminer 在字体的 ToUnicode 表坏掉时会还回半个代理对（实测：一本 640 页的中文 PDF 在某页
    产出 '\\udbc3'）。Python 的 sqlite3 拒绝把这种字符编码成 UTF-8，于是写入在 replace_chunks
    里炸掉——文档行已经落了、块一个没写，库里留下一本「有字数、0 块」的空书，而每次重新入库都
    会再炸一次。有效字符（BMP 之外的）在 Python 里是**一个**码点，不会以代理对出现，所以这里
    删掉的只可能是坏数据。宁可丢一个坏字形，也不要为它丢掉整本书。
    """
    return _SURROGATES.sub("", text) if text else text


def _sanitize(out: "Extracted") -> "Extracted":
    """所有抽取路径的出口：块正文与书名里不留落单代理字符。"""
    for block in out.blocks:
        block.text = strip_surrogates(block.text)
    out.title = strip_surrogates(out.title)
    return out


def clean_text(text: str) -> str:
    text = _html.unescape(text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", text)
    text = _WS.sub(" ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = "\n".join(line.strip() for line in text.split("\n"))
    return text.strip()


def _join_lines(page_text: str) -> str:
    """PDF pages come as hard-wrapped lines. Merge them into paragraphs, joining words
    that were hyphen-broken across a line, so a quoted passage reads like the book."""
    lines = [line.rstrip() for line in page_text.split("\n")]
    out: list[str] = []
    for line in lines:
        if not line.strip():
            out.append("")
            continue
        if out and out[-1]:
            previous = out[-1]
            fragment = _HYPHEN_BREAK.search(previous[-40:] + "\n" + line[:40])
            if fragment and fragment.group(1).lower() not in _GERMAN_PREFIXES:
                out[-1] = previous[:-1].rstrip() + line.lstrip() if previous.endswith("-") else previous + line.lstrip()
                continue
            if not _SENTENCE_END.search(previous) and line[:1].islower():
                out[-1] = previous + " " + line.lstrip()
                continue
            if not _SENTENCE_END.search(previous) and len(previous) > 40 and len(line) > 40:
                # a long line that continues mid-sentence: PDF wrapping, not a new paragraph
                out[-1] = previous + " " + line.lstrip()
                continue
        out.append(line)
    return "\n".join(out)


def quality_flags(blocks: list[Block]) -> list[str]:
    """Cheap sanity flags stored per document so a bad extraction is visible in /kb list
    instead of quietly polluting retrieval."""
    text = "\n".join(b.text for b in blocks)
    letters = [ch for ch in text if ch.isalpha()]
    if not text.strip():
        return ["empty"]
    flags: list[str] = []
    if len(text) < 200:
        flags.append("low_text")
    if letters:
        cyrillic = sum(1 for ch in letters if "\u0400" <= ch <= "\u04ff")
        if cyrillic / len(letters) > 0.02 and cyrillic > 200:
            flags.append("cyrillic_mix")
        cjk = sum(1 for ch in letters if "\u4e00" <= ch <= "\u9fff")
        latin = sum(1 for ch in letters if ch.isascii())
        if cjk and latin and min(cjk, latin) / max(cjk, latin) > 0.35:
            flags.append("mixed_cjk_latin")
    if blocks and all(b.page is None for b in blocks) is False:
        pages = [b.page for b in blocks if b.page]
        if pages and len(text) / max(1, len(pages)) < 80:
            flags.append("sparse_pages")
    return flags
