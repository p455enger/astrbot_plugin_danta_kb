"""Scanned PDFs -> markdown, via tesseract or PaddleOCR; also the decision of *when* to do it.

A PDF without a text layer yields no blocks, so ingestion used to drop the book and report
"可能是扫描件". The reader then had to notice, find ``bin/ocr-pdf.py``, run it by hand and
ingest the result. This module makes that path automatic: :func:`needs_ocr` decides,
:func:`convert` produces the markdown, and ``ingest.py`` feeds the markdown back in.

The markdown is written to disk rather than kept in memory because OCR is lossy. A page of
300 dpi tesseract output is worth spot-checking against the scan, and the file is also the
only cheap way to re-ingest without paying for OCR twice.

Page numbers come from the printed header/footer, not the PDF page index: a scanned book's
first twenty pages are front matter, so the printed page is offset from the PDF page by a
consistent amount. The offset is taken as the median over the whole book, which survives a
few pages where the header is missing or the number is a fig.
"""

from __future__ import annotations

import difflib
import html
import importlib.util
import json
import os
import re
import statistics
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

Progress = Callable[[str], None]

DEFAULT_TESSERACT = Path(os.environ.get("TESSERACT_EXE") or
                         Path(os.environ.get("LOCALAPPDATA", "")) /
                         "Programs" / "Tesseract-OCR" / "tesseract.exe")
DEFAULT_LANG = "deu"
DEFAULT_DPI = 300

# Which engine turns a page image into lines. Tesseract stays the default: it is already
# installed on the machines that run OCR, and its output is what the rest of this module was
# tuned against. PaddleOCR is opt-in per config (``ocr_backend``) because it brings ~700 MB of
# paddlepaddle + models and needs a moment to warm up.
BACKEND_TESSERACT = "tesseract"
BACKEND_PADDLE = "paddle"
# DeepSeek's OCR endpoint bills per page, not per token: 1.5 元 / 1000 页, and it returns the
# page text with layout information instead of line boxes. On this library's scans it fixes
# exactly the errors tesseract makes (wrong characters, mangled tables of contents) without any
# local model, so it is the backend for scanned books that matter.
BACKEND_DEEPSEEK = "deepseek"
# MinerU（OpenDataLab）本地解析：版面分析 + 阅读顺序 + 表格/公式，OCR 阶段用的是 PaddleOCR 的
# PP-OCRv6 模型（模型目录里就是 OCR/paddleocr/*）。它的 CLI 按页输出 markdown（带 `<!-- page N
# of M -->` 分隔），flash 档在 CPU 上实测约 2.4 秒/页，不联网、不按页计费；standard/advanced
# 档需要额外的 VLM 模型，CPU 上不现实，所以默认只接 flash 档。
BACKEND_MINERU = "mineru"
# 自动路由：中文/英文走 MinerU（版面好、CPU 快），其他语言走 PaddleOCR 的多语种识别模型。
# MinerU 4 的 flash 档只带 CH/EN 识别模型（OCR/paddleocr/ch_PP-OCRv6_*），俄文、德文的变音会丢，
# 所以不能一本通吃。
BACKEND_AUTO = "auto"
BACKENDS = (BACKEND_TESSERACT, BACKEND_PADDLE, BACKEND_DEEPSEEK, BACKEND_MINERU, BACKEND_AUTO)

DEFAULT_DEEPSEEK_OCR_URL = "https://api.deepseek.com/v1/tools/ocr"
# 官方价：文件解析 / OCR 1.5 元 / 1000 页，按成功页计费。
DEEPSEEK_PAGE_PRICE_CNY = 0.0015
# 单请求实测 150 页 13.6 秒；接口有 180 秒与 1000 页两条上限，留一半余量给上传和慢页。
DEFAULT_DEEPSEEK_CHUNK_PAGES = 400

# MinerU：命令行一次解析一段页，CPU 上 50 页约 2 分钟，超时给足。
DEFAULT_MINERU_TIER = "flash"
DEFAULT_MINERU_CHUNK_PAGES = 50
DEFAULT_MINERU_TIMEOUT = 3600.0
DEFAULT_MINERU_MODEL_SOURCE = "modelscope"



def _module_present(name: str) -> bool:
    """Whether a backend's package is installed, without paying for its import."""
    return importlib.util.find_spec(name) is not None


def unknown_backend_message(backend: str) -> str:
    return f"未知 OCR 后端：{backend!r}（可选：{', '.join(BACKENDS)}）"


# A page of body text scanned at 300 dpi holds well over 200 characters. A file averaging
# fewer than this is either a scan or a picture book; both need OCR or nothing gets read.
MIN_CHARS_PER_PAGE = 200
# Books keep blank pages between chapters. Past this share, the "text" is unusable.
MAX_EMPTY_RATIO = 0.6
# Refuse rather than start a job that would run for hours without anyone watching.
MAX_PAGES = 3000
# How far past the page count a printed page number may run. Printing can be off by a little
# against the file (a cover or a plate not counted), but a real page number is never 20 pages
# beyond the end of the document.
_PAGE_SLACK = 20
# How far a printed page number may sit from the position of its own page in the file. This is
# the front matter's length, give or take: rarely more than a few dozen pages, never a hundred.
# It is needed because footnotes begin with page references to *other* books ('154 页, 索非亚…'),
# which look exactly like a page number at the start of a line; on 季米特洛夫日记选编 those
# references outnumber the misread footers and would pull the whole-book offset off target.
_MAX_OFFSET = 100

_NUMBER = re.compile(r"(?<![0-9A-Za-z])([0-9]{1,4})(?![0-9A-Za-z])")


def _default_out_dir() -> Path:
    from .config import home

    return home() / "knowledge" / "ocr"


@dataclass
class OcrOptions:
    """Where the OCR settings come from: plugin config (``plugins.kb.ocr_*``)."""

    enabled: bool = True
    backend: str = BACKEND_TESSERACT
    lang: str = DEFAULT_LANG
    dpi: int = DEFAULT_DPI
    tesseract: Path = DEFAULT_TESSERACT
    out_dir: Path = field(default_factory=_default_out_dir)
    min_chars_per_page: int = MIN_CHARS_PER_PAGE
    max_empty_ratio: float = MAX_EMPTY_RATIO
    max_pages: int = MAX_PAGES
    # DeepSeek OCR: endpoint, key, per-request page count and which output shape to ask for.
    api_url: str = DEFAULT_DEEPSEEK_OCR_URL
    api_key: str = ""
    chunk_pages: int = DEFAULT_DEEPSEEK_CHUNK_PAGES
    purpose: str = "text_recognition"
    # 单本预算（元）；0 表示不设上限，只记账。
    budget_cny: float = 0.0
    cost_log: Path | None = None
    # MinerU: 可执行文件、档位、每段页数与模型来源（modelscope 国内快，huggingface 默认）。
    mineru_exe: str = ""
    mineru_tier: str = DEFAULT_MINERU_TIER
    mineru_chunk_pages: int = DEFAULT_MINERU_CHUNK_PAGES
    mineru_timeout: float = DEFAULT_MINERU_TIMEOUT
    mineru_model_source: str = DEFAULT_MINERU_MODEL_SOURCE
    # PaddleOCR 走独立虚拟环境里的解释器（paddlepaddle 与 danta 的依赖容易打架）。
    # 留空 = 在当前进程内调用 paddleocr（要求它已装在 danta 的 venv 里）。
    paddle_python: str = ""
    # Run OCR somewhere else: ``delegate(pdf_path, reason) -> markdown path``. The daemon sets
    # this to hand a scan to a remote worker; None means OCR in this process.
    delegate: Callable[[Path, str], Path] | None = None

    def available(self) -> tuple[bool, str]:
        """Whether this backend can run at all, so the caller can fall back to a clear message."""
        try:
            import pymupdf  # noqa: F401
        except ImportError:
            return False, "缺少 pymupdf（uv pip install pymupdf）"
        if self.backend == BACKEND_TESSERACT:
            if not Path(self.tesseract).exists():
                return False, f"找不到 tesseract：{self.tesseract}"
        elif self.backend == BACKEND_PADDLE:
            if not _module_present("paddleocr"):
                return False, "缺少 paddleocr（uv pip install paddleocr paddlepaddle）"
        elif self.backend == BACKEND_DEEPSEEK:
            if not self.api_key:
                return False, "缺少 DeepSeek key（ocr_deepseek_key / DEEPSEEK_API_KEY）"
            try:
                import httpx  # noqa: F401
            except ImportError:
                return False, "缺少 httpx（uv pip install httpx）"
        elif self.backend == BACKEND_MINERU:
            if not self.mineru_exe:
                return False, "缺少 mineru 可执行文件（ocr_mineru_exe）"
            if not Path(self.mineru_exe).exists():
                return False, f"找不到 mineru：{self.mineru_exe}"
        elif self.backend == BACKEND_AUTO:
            ready: list[str] = []
            if self.mineru_exe and Path(self.mineru_exe).exists():
                ready.append("mineru")
            if self.paddle_python and Path(self.paddle_python).exists():
                ready.append("paddle")
            elif _module_present("paddleocr"):
                ready.append("paddle")
            if self.api_key:
                ready.append("deepseek")
            if not ready:
                return False, "auto 路由没有可用后端（配 mineru / paddle / deepseek 至少一个）"
        else:
            return False, unknown_backend_message(self.backend)
        return True, ""


def needs_ocr(*, pages: int, chars: int, empty_pages: int,
              options: OcrOptions | None = None) -> tuple[bool, str]:
    """Decide from extraction statistics whether a PDF should be OCR'd.

    Two independent signals, because they catch different failures: a scan has almost no
    text at all, while a "searchable" scan has text only on the pages someone ran OCR over.
    """
    options = options or OcrOptions()
    if not options.enabled:
        return False, "OCR 已关闭"
    if pages <= 0:
        return False, "页数未知"
    if pages > options.max_pages:
        return False, f"页数 {pages} 超过上限 {options.max_pages}"
    empty_ratio = empty_pages / pages
    if empty_ratio >= options.max_empty_ratio:
        return True, f"{empty_pages}/{pages} 页没有文字层"
    per_page = chars / pages
    if per_page < options.min_chars_per_page:
        return True, f"平均每页仅 {per_page:.0f} 字（阈值 {options.min_chars_per_page}）"
    return False, f"平均每页 {per_page:.0f} 字，有文字层"


def _rebuild_pdf(doc, pdf: Path, dpi: int, tmp_dir: Path):
    """Rebuild every page as an image in a fresh PDF. A broken page tree lets pages draw but makes
    the OCR loop choke on them (non-page objects), so read what renders and forget the rest.

    Some damaged files answer a render with a blank page instead of raising; a book rebuilt from
    them would be OCRed only in part. Refuse that instead of indexing half a book.
    """
    import pymupdf

    rebuilt = pymupdf.open()
    blank = 0
    total = doc.page_count
    for index in range(total):
        try:
            pix = doc.load_page(index).get_pixmap(dpi=dpi)
        except Exception:
            blank += 1
            continue
        if len(set(pix.samples[::997])) <= 1:
            blank += 1
        page = rebuilt.new_page(width=pix.width * 72 / dpi, height=pix.height * 72 / dpi)
        page.insert_image(page.rect, pixmap=pix)
    if total and blank / total > 0.4:
        rebuilt.close()
        raise RuntimeError(f"页树损坏：{blank}/{total} 页是空白占位，无法完整 OCR（建议先用 qpdf/pikepdf 修复）")
    target = tmp_dir / f"{Path(pdf).stem}-rebuilt.pdf"
    rebuilt.save(target)
    rebuilt.close()
    return pymupdf.open(target), target


def render(pdf: Path, page_index: int, dpi: int, tmp_dir: Path) -> Path:
    import pymupdf

    doc = pymupdf.open(pdf)
    pix = doc[page_index].get_pixmap(dpi=dpi)
    out = tmp_dir / f"{pdf.stem[:20]}-{page_index + 1}.png"
    pix.save(out)
    return out


# tesseract is a console program, and the daemon runs under pythonw with no console of its
# own: without this flag every OCR'd page opens a fresh console window over whatever else the
# user is doing. CREATE_NO_WINDOW gives the child a hidden console; elsewhere it must be 0.
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0


def _ocr_page_tesseract(png: Path, tesseract: Path, lang: str) -> str:
    proc = subprocess.run([str(tesseract), str(png), "stdout", "-l", lang],
                          capture_output=True, text=True, encoding="utf-8", errors="replace",
                          creationflags=_NO_WINDOW)
    if proc.returncode != 0:
        raise RuntimeError(f"tesseract 失败（{proc.returncode}）：{proc.stderr.strip()[:200]}")
    return proc.stdout


# -- language detection -----------------------------------------------------
#
# A single global ``ocr_lang`` reads a Russian scan as Chinese, and asking the uploader every
# time is what people forget. Detection runs once per book, before its OCR: two rendered pages
# and a few tesseract calls, which is nothing next to OCRing the book itself.
#
# Two signals, cheapest first. OSD reports the *script* from one page, which already separates
# Cyrillic/Han/Latin. Only scripts with several installed packs need more: the Latin packs
# (deu/eng/fra) share a script, so their word confidences are compared.

AUTO_LANG = "auto"

# Script names as tesseract's OSD spells them, mapped to the packs that cover them.
SCRIPT_LANGS: dict[str, tuple[str, ...]] = {
    "Cyrillic": ("rus",),
    "Latin": ("deu", "eng", "fra"),
    "Han": ("chi_sim", "chi_tra"),
    "Greek": ("ell",),
    "Arabic": ("ara",),
    "Hebrew": ("heb",),
    "Thai": ("tha",),
    "Devanagari": ("hin",),
    "Japanese": ("jpn",),
    "Korean": ("kor",),
}

# Used only when OSD cannot name a script at all (no osd.traineddata, blank first pages).
_LANG_PREFERENCE = ("rus", "chi_sim", "deu", "eng", "fra")
# osd only does orientation/script detection and equ is an equation model: ``-l`` accepts
# them, but neither can read a page, so they must not show up as OCR choices or as the
# auto-detection fallback.
_NON_LANGUAGE_PACKS = frozenset({"osd", "equ"})


def installed_languages(tesseract: Path = DEFAULT_TESSERACT) -> list[str]:
    """Readable language packs next to ``tesseract``; empty when the install is unreadable."""
    tessdata = Path(tesseract).parent / "tessdata"
    try:
        return sorted(path.stem for path in tessdata.glob("*.traineddata")
                      if path.stem not in _NON_LANGUAGE_PACKS)
    except OSError:
        return []


def _tesseract_text(png: Path, tesseract: Path, *, lang: str, psm: int,
                    extra: tuple[str, ...] = ()) -> str:
    command = [str(tesseract), str(png), "stdout"]
    if lang:
        command += ["-l", lang]
    command += ["--psm", str(psm), *extra]
    proc = subprocess.run(command, capture_output=True, text=True, encoding="utf-8",
                          errors="replace", creationflags=_NO_WINDOW)
    if proc.returncode != 0:
        raise RuntimeError(f"tesseract 失败（{proc.returncode}）：{proc.stderr.strip()[:200]}")
    return proc.stdout


def _parse_osd(text: str) -> tuple[str, float]:
    """Script name and confidence out of ``tesseract --psm 0`` output."""
    script, confidence = "", 0.0
    for line in text.splitlines():
        key, _sep, value = line.partition(":")
        key = key.strip().lower()
        if key == "script":
            script = value.strip()
        elif key == "script confidence":
            try:
                confidence = float(value.strip())
            except ValueError:
                pass
    return script, confidence


def _parse_tsv_confidence(text: str) -> tuple[float, int]:
    """Mean confidence of the word rows in ``tesseract ... tsv`` output."""
    total = 0.0
    words = 0
    for line in text.splitlines():
        columns = line.split("\t")
        if len(columns) < 12 or columns[0].strip() == "level":
            continue
        try:
            level = int(columns[0])
            confidence = float(columns[10])
        except ValueError:
            continue
        word = columns[11].strip()
        if level == 5 and confidence > 0 and len(word) >= 2:
            total += confidence
            words += 1
    return (total / words if words else 0.0), words


def detect_language(pdf: Path, *, tesseract: Path = DEFAULT_TESSERACT, dpi: int = DEFAULT_DPI,
                    sample_pages: int = 2, backend: str = BACKEND_TESSERACT) -> dict:
    """Guess which installed language pack a scan needs.

    Returns ``{"lang", "script", "method", "scores", "samples", "reason"}``; ``lang`` is empty
    only when no usable pack exists. OSD names the script from the first sample page that
    yields one; a script with several installed packs (Latin) is decided by comparing word
    confidences over the same pages.
    """
    available = installed_languages(tesseract)
    result: dict = {"lang": "", "script": "", "method": "", "scores": {}, "samples": 0,
                    "reason": ""}
    if backend != BACKEND_TESSERACT:
        result["reason"] = f"{backend} 后端不支持自动识别语言"
        return result
    if not available:
        result["reason"] = f"没有找到语言包：{Path(tesseract).parent / 'tessdata'}"
        return result
    import pymupdf

    try:
        doc = pymupdf.open(pdf)
        total = doc.page_count
        doc.close()
    except Exception as exc:
        result["reason"] = f"打不开这个 PDF：{exc}"
        return result
    samples = max(1, min(int(sample_pages), total))
    tmp_dir = Path(tempfile.mkdtemp(prefix="ocr-lang-"))
    pages: list[Path] = []
    try:
        for index in range(samples):
            try:
                pages.append(render(Path(pdf), index, dpi, tmp_dir))
            except Exception:
                continue
        result["samples"] = len(pages)
        if not pages:
            result["reason"] = "没有可用的样张"
            return result
        scripts: list[str] = []
        for png in pages:
            try:
                script, _confidence = _parse_osd(
                    _tesseract_text(png, tesseract, lang="", psm=0))
            except RuntimeError:
                continue
            if script:
                scripts.append(script)
        script = max(set(scripts), key=scripts.count) if scripts else ""
        result["script"] = script
        candidates = [name for name in SCRIPT_LANGS.get(script, ()) if name in available]
        if not candidates and not script:
            candidates = [name for name in _LANG_PREFERENCE if name in available]
        if not candidates:
            result["lang"] = available[0]
            result["method"] = "fallback"
            result["reason"] = f"没有 {script or '这种文字'} 的语言包，先用 {available[0]}"
            return result
        if len(candidates) == 1:
            result["lang"] = candidates[0]
            result["method"] = "osd"
            return result
        scored: dict[str, float] = {}
        counts: dict[str, int] = {}
        for name in candidates:
            best = (0.0, 0)
            for png in pages:
                try:
                    confidence, words = _parse_tsv_confidence(
                        _tesseract_text(png, tesseract, lang=name, psm=3, extra=("tsv",)))
                except RuntimeError:
                    continue
                if (confidence, words) > best:
                    best = (confidence, words)
            scored[name] = round(best[0], 1)
            counts[name] = best[1]
        if not scored:
            result["lang"] = candidates[0]
            result["method"] = "fallback"
            result["reason"] = "没取到置信度，用首选语言包"
            return result
        ranked = sorted(scored, key=lambda name: (counts.get(name, 0) >= 3, scored[name]),
                        reverse=True)
        result["lang"] = ranked[0]
        result["method"] = "confidence"
        result["scores"] = scored
        return result
    finally:
        for png in pages:
            try:
                png.unlink()
            except OSError:
                pass
        try:
            tmp_dir.rmdir()
        except OSError:
            pass


# PaddleOCR's language names are not tesseract's codes: tesseract says 'rus' where PaddleOCR
# says 'ru', and its Chinese models are 'ch'/'chinese_cht'. Only mapped languages are accepted;
# an unmapped code would otherwise silently OCR Russian as English, which reads as bad OCR
# rather than as a config mistake.
_PADDLE_LANG = {
    "rus": "ru", "eng": "en", "deu": "de", "fra": "fr", "ita": "it", "spa": "es",
    "por": "pt", "nld": "nl", "pol": "pl", "ukr": "uk", "ces": "cs", "swe": "sv",
    "chi_sim": "ch", "chi_tra": "chinese_cht", "jpn": "japan", "kor": "korean",
    "ara": "ar", "hin": "hi", "tur": "tr", "vie": "vi",
}

# One engine per language. Construction loads the detection and recognition models (and on the
# first run downloads them), which costs tens of seconds; per page that would dwarf the OCR.
_PADDLE_ENGINES: dict[str, object] = {}
_PADDLE_LOCK = threading.Lock()


def _paddle_lang(lang: str) -> str:
    try:
        return _PADDLE_LANG[lang]
    except KeyError:
        raise ValueError(
            f"PaddleOCR 后端不支持语言 {lang!r}（支持：{', '.join(sorted(_PADDLE_LANG))}）"
        ) from None


def _paddle_engine(lang: str):
    from paddleocr import PaddleOCR

    with _PADDLE_LOCK:
        engine = _PADDLE_ENGINES.get(lang)
        if engine is None:
            # Document orientation/unwarping off: a page already rendered straight by
            # pymupdf does not need another model guessing whether it is upside down, and
            # that guess can rotate a page's text away from reading order.
            engine = PaddleOCR(lang=lang, use_doc_orientation_classify=False,
                               use_doc_unwarping=False, use_textline_orientation=False)
            _PADDLE_ENGINES[lang] = engine
        return engine


def _box_origin(box) -> tuple[float, float]:
    """Top-left corner of a detected line's box, for reading-order sorting."""
    try:
        return (min(float(point[1]) for point in box), min(float(point[0]) for point in box))
    except (TypeError, ValueError, IndexError):
        return 0.0, 0.0


def _paddle_page_items(page) -> list[tuple[object, str]]:
    """(box, text) pairs from one page of PaddleOCR output.

    PaddleOCR 3.x returns dict-like results keyed ``rec_texts`` / ``rec_polys`` (sometimes
    wrapped under ``res``; the 2.x shape is ``[[box, (text, score)], ...]``). Both are read so
    a pinned older version keeps working.
    """
    data = page
    if not isinstance(data, dict):
        # 3.x wraps its result object; 2.x returned a plain list of [box, (text, score)].
        wrapped = getattr(page, "json", None)
        if isinstance(wrapped, dict):
            data = wrapped
    if isinstance(data, dict) and isinstance(data.get("res"), dict):
        data = data["res"]
    if isinstance(data, dict):
        texts = data.get("rec_texts") or []
        boxes = data.get("rec_polys")
        if boxes is None:
            boxes = data.get("dt_polys") or []
        return [(boxes[i] if i < len(boxes) else None, text)
                for i, text in enumerate(texts) if text]
    items: list[tuple[object, str]] = []
    for item in data or []:
        try:
            box, payload = item[0], item[1]
            text = payload[0] if isinstance(payload, (list, tuple)) else payload
        except (TypeError, IndexError):
            continue
        if text:
            items.append((box, str(text)))
    return items


def _paddle_lines(result) -> list[str]:
    """PaddleOCR output as text lines in reading order.

    convert() depends on tesseract's shape: one line per output line, header first. PaddleOCR
    returns lines with boxes instead, so they are sorted top-to-bottom (banded by 8 px so a
    line whose detections sit a few pixels apart stays together) and left-to-right.
    """
    rows: list[tuple[float, float, str]] = []
    for page in result:
        for order, (box, text) in enumerate(_paddle_page_items(page)):
            y, x = _box_origin(box) if box is not None else (float(order), 0.0)
            rows.append((y, x, text))
    rows.sort(key=lambda row: (round(row[0] / 8), row[1]))
    return [text for _y, _x, text in rows]


def _ocr_page_paddle(png: Path, lang: str) -> str:
    engine = _paddle_engine(_paddle_lang(lang))
    result = engine.predict(input=str(png))
    return "\n".join(_paddle_lines(result))


def ocr_page(png: Path, tesseract: Path, lang: str, *,
             backend: str = BACKEND_TESSERACT) -> str:
    """One page image -> its text, one line per line, in reading order.

    ``tesseract`` is only read by the tesseract backend; it stays a positional parameter so
    every existing caller keeps working unchanged.
    """
    if backend == BACKEND_TESSERACT:
        return _ocr_page_tesseract(png, tesseract, lang)
    if backend == BACKEND_PADDLE:
        return _ocr_page_paddle(png, lang)
    raise ValueError(unknown_backend_message(backend))


def page_number_candidates(lines: list[str], *, limit: int = 3,
                           max_value: int = 1999) -> list[tuple[int, int]]:
    """Plausible printed page numbers: [(value, line index)], head candidates before footers.

    Every candidate is kept, not just the first, because a running head mixes the two:
    '20 Otfried Höffe' leads with the page number while '2 Ethik als praktische Philosophie
    21' leads with the *chapter* number and ends with the page. Which candidate was the real
    one is decided later, against the whole-book offset.

    The last few non-empty lines are read as well as the first few, because the printed number
    is a running head in some books and a footer in others (季米特洛夫日记选编 on top, '10'
    centred at the bottom). Head candidates come first so a book that has both keeps its old
    answer. Within a line only the ends count, so a footnote marker deep in the text is never
    mistaken for a page number.

    max_value is the caller's "this cannot be a page number" bound, normally the page count plus
    slack. It matters because a table of contents leads every line with a *year* ('1934 签薯…'),
    which is at the start of a line and therefore shaped exactly like a page number; on the 508
    page 季米特洛夫日记选编 those years outvote the real footers and drag the whole-book offset
    to 1922. A year is far larger than the page count, so the bound removes them.

    What this function cannot judge — whether a number is anywhere near the page it sits on —
    is left to the caller, which is the only one that knows the page's position.
    """
    positions = [index for index, line in enumerate(lines) if line.strip()]
    out: list[tuple[int, int]] = []
    seen: set[int] = set()
    for index in positions[:limit] + positions[-limit:]:
        if index in seen:  # a short page overlaps the two slices
            continue
        seen.add(index)
        stripped = lines[index].strip()
        for match in _NUMBER.finditer(stripped):
            value = int(match.group(1))
            if not 0 < value <= max_value:
                continue
            # The line is the number alone, or the number sits at one of its ends. Body
            # text never puts a bare number there. Both ends are collected because a running
            # head can hold two numbers, the chapter's and the page's.
            if stripped == match.group(1) or match.start() == 0 or match.end() == len(stripped):
                out.append((value, index))
    return out


_CJK_RANGE = "\u3000-\u303f\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uff00-\uffef"
_IS_CJK = re.compile(f"[{_CJK_RANGE}]")
_IS_ASCII_WORD = re.compile(r"[0-9A-Za-z]")


def _join_cjk_spaces(line: str) -> str:
    """Remove the spaces tesseract's chi_sim puts between Chinese characters.

    It reads '武 器' where the page says '武器'. Besides looking wrong in a citation, the spaces
    break keyword search: chunks_fts is an FTS5 trigram index, and '季 米 特 洛 夫' shares no
    trigram with the query '季米特洛夫', so the book would only ever be reachable through the
    dense channel. A space between a digit and a character is kept ('1941 年 1 月' stays as
    printed), and text without Chinese in it is returned untouched.
    """
    if not re.search(r"[ \u3000]", line) or not _IS_CJK.search(line):
        return line
    out: list[str] = []
    for index, ch in enumerate(line):
        if ch not in (" ", "\u3000"):
            out.append(ch)
            continue
        prev = line[index - 1] if index else ""
        nxt = line[index + 1] if index + 1 < len(line) else ""
        cjk_prev, cjk_next = bool(_IS_CJK.match(prev)), bool(_IS_CJK.match(nxt))
        if not (cjk_prev or cjk_next):
            out.append(ch)  # ordinary Latin text
        elif (cjk_prev and _IS_ASCII_WORD.match(nxt)) or (cjk_next and _IS_ASCII_WORD.match(prev)):
            out.append(ch)  # '1941 年' / '年 1': the space is how the page prints it
    return "".join(out)


def _norm_line(line: str) -> str:
    return re.sub(r"\s+", "", line)


def _similar(a: str, b: str, ratio: float = 0.7) -> bool:
    if a == b:
        return True
    if not a or not b or abs(len(a) - len(b)) > max(len(a), len(b)) * 0.5:
        return False
    return difflib.SequenceMatcher(None, a, b).ratio() >= ratio


def _running_head(lines_per_page: list[list[str]], *, max_chars: int = 30,
                  share: float = 0.25, sample: int = 200) -> str:
    """The line the scanner reads at the top of nearly every page: the running title, normalised.

    Tesseract reads that small bold line differently on every page ('英关律茹大厅池迹猎',
    '姜关妓草无口汞迹猎' for 季米特洛夫日记选编), so it cannot be found by equality — it is found
    by asking which first line most other first lines are *similar* to. A book without a running
    head has body text up there instead, which resembles nothing, and nothing is returned.
    """
    heads = []
    for lines in lines_per_page[:sample]:
        first = next((line.strip() for line in lines if line.strip()), "")
        if first and len(first) <= max_chars:
            heads.append(_norm_line(first))
    checked = min(len(lines_per_page), sample)
    if len(heads) < 4:
        return ""
    best, hits = "", 0
    for candidate in heads:
        count = sum(1 for other in heads if _similar(candidate, other))
        if count > hits:
            best, hits = candidate, count
    return best if hits >= max(2, share * checked) else ""


def page_markdown(lines: list[str], page_no: int, *, marker: str = "S") -> str:
    body = "\n".join(_join_cjk_spaces(line) for line in lines).strip()
    if not body:
        return ""
    return f"## {marker}.{page_no}\n\n{body}\n"


_SUPERSCRIPT = re.compile(r"\$\^\{([^}]*)\}\$")
_LAYOUT_BOX = re.compile(r"<\|box\|>\[\[[^\]]*\]\]<\|/box\|>")
_LAYOUT_TOKEN = re.compile(r"<\|[^|>]+\|>")
_MD_HEADING = re.compile(r"^#{1,6}\s*")
# DeepSeek 用 markdown 的 _斜体_ / *斜体* 标书名和强调；这些标记进正文只会污染检索。
_MD_EMPHASIS = re.compile(r"(?<![\w*_])[_*]([^_*\n]{1,160})[_*](?![\w*_])")


def _clean_api_page(text: str) -> str:
    """DeepSeek 的页文本是 markdown +（版面模式下）坐标 token，归一成本模块后续用的纯文本行。

    带坐标的 ``<|box|>[[x1,y1,x2,y2]]<|/box|>`` 先删，再删剩下的 ``<|ref|>`` 之类标记；
    ``$^{①}$`` 还原成 ``①``，标题前的 ``#`` 去掉——页码和页眉的判定都在行级别上做，markdown
    标记只会干扰。
    """
    body = _LAYOUT_BOX.sub("", text or "")
    body = _LAYOUT_TOKEN.sub("", body)
    body = _SUPERSCRIPT.sub(r"\1", body)
    lines: list[str] = []
    for line in body.splitlines():
        line = _MD_HEADING.sub("", line).strip()
        line = line.replace("**", "").replace("__", "")
        line = _MD_EMPHASIS.sub(r"\1", line).strip()
        lines.append(line)
    return "\n".join(lines)


def _deepseek_call(path: Path, *, url: str, key: str, purpose: str,
                   timeout: float = 240.0) -> dict:
    """一次识别调用；402/400/413 不重试，429/5xx/网络错误退避重试。"""
    import httpx

    last = ""
    for attempt in range(1, 4):
        try:
            with httpx.Client(timeout=timeout) as client:
                with open(path, "rb") as fh:
                    response = client.post(url, headers={"Authorization": f"Bearer {key}"},
                                           data={"purpose": purpose},
                                           files={"file": (path.name, fh, "application/pdf")})
        except Exception as exc:  # noqa: BLE001 - 网络问题按可重试处理
            last = f"{type(exc).__name__}: {exc}"
        else:
            if response.status_code == 200:
                payload = response.json()
                if "error" in payload:
                    raise RuntimeError(
                        f"DeepSeek OCR 失败：{payload['error'].get('message') or payload['error']}")
                return payload
            body = response.text[:200]
            if response.status_code == 402:
                raise RuntimeError(f"DeepSeek 余额不足（402）：{body}")
            if response.status_code in (400, 413):
                raise RuntimeError(f"DeepSeek OCR 拒绝这个文件（{response.status_code}）：{body}")
            last = f"HTTP {response.status_code}: {body}"
        if attempt < 3:
            time.sleep(3.0 * attempt)
    raise RuntimeError(f"DeepSeek OCR 重试后仍失败：{last}")


def _deepseek_pages(pdf: Path, *, total: int, api_url: str, api_key: str, chunk_pages: int,
                    purpose: str, budget_cny: float, cost_log: Path | None, tmp_dir: Path,
                    say: Progress, checkpoint=None, title: str = "") -> list[str]:
    """把 PDF 分块送 DeepSeek OCR，按文件页序返回每页文本。

    接口上限 180 秒 / 1000 页 / 100 MiB，所以默认按 400 页切；150 页实测 13.6 秒，余量足够。
    识别失败的页保持空字符串，交给后面的“空页”统计，不让整本书失败。
    """
    import pymupdf

    doc = pymupdf.open(pdf)
    chunk = max(1, int(chunk_pages or DEFAULT_DEEPSEEK_CHUNK_PAGES))
    texts: list[str] = [""] * total
    recognized = 0
    cost = 0.0
    for start in range(0, total, chunk):
        if checkpoint is not None:
            checkpoint()
        end = min(start + chunk, total)
        part = tmp_dir / f"deepseek-{start + 1:05d}-{end:05d}.pdf"
        out = pymupdf.open()
        out.insert_pdf(doc, from_page=start, to_page=end - 1)
        out.save(part)
        out.close()
        payload = _deepseek_call(part, url=api_url, key=api_key, purpose=purpose)
        for page in payload.get("pages") or []:
            index = start + int(page.get("index") or 0)
            if 0 <= index < total:
                texts[index] = _clean_api_page(str(page.get("text") or ""))
        pages_done = int(payload.get("page_count") or len(payload.get("pages") or []))
        recognized += pages_done
        cost = recognized * DEEPSEEK_PAGE_PRICE_CNY
        say(f"DeepSeek OCR {end}/{total} 页，本段 {pages_done} 页，累计约 {cost:.2f} 元")
        try:
            part.unlink()
        except OSError:
            pass
    doc.close()
    if cost_log is not None:
        _log_ocr_cost(cost_log, title=title, pages=recognized, cost=cost,
                      endpoint=api_url, purpose=purpose)
    if budget_cny and cost > budget_cny:
        say(f"注意：本次 OCR 约 {cost:.2f} 元，超过单本预算 {budget_cny:.2f} 元")
    return texts


def _log_ocr_cost(path: Path, *, title: str, pages: int, cost: float, endpoint: str,
                  purpose: str) -> None:
    import json

    record = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "title": title, "pages": pages,
              "cost_cny": round(cost, 4), "purpose": purpose, "endpoint": endpoint}
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    except OSError:
        pass


_MINERU_PAGE_MARK = re.compile(r"^<!--\s*page\s+(\d+)\s+of\s+(\d+)\s*-->\s*$", re.IGNORECASE)
_TAG = re.compile(r"<[^>]+>")


def _mineru_clean_line(line: str) -> str:
    """MinerU 的 markdown 里带 HTML（``<strong>``、脚注的 ``<small><span>``）和 ``#`` 标题。

    这里统一还原成纯文本行：页码/页眉的判定都在行级别上做，标签只会干扰；脚注在标签去掉后
    正文仍然保留。
    """
    text = _TAG.sub("", line)
    text = html.unescape(text)
    return text.strip().lstrip("#").strip()


def _mineru_parse_slice(exe: str, pdf: Path, start: int, end: int, *, tier: str, out: Path,
                        timeout: float, model_source: str) -> list[list[str]]:
    """跑一段 ``mineru parse``（页码从 1 开始），按页拆成行。"""
    command = [exe, "parse", str(pdf), "--pages", f"{start}-{end}", "--tier", tier,
               "-o", str(out), "--wait", str(int(timeout)), "--force"]
    env = dict(os.environ)
    if model_source:
        env["MINERU_MODEL_SOURCE"] = model_source
    proc = subprocess.run(command, capture_output=True, text=True, encoding="utf-8",
                          errors="replace", timeout=timeout + 120, env=env)
    if proc.returncode != 0 or not out.is_file():
        detail = ((proc.stderr or proc.stdout or "").strip().splitlines() or [""])[-1]
        raise RuntimeError(f"mineru 解析失败（{start}-{end} 页，rc={proc.returncode}）：{detail}")
    pages: list[list[str]] = []
    current: list[str] = []
    saw_marker = False
    for raw in out.read_text(encoding="utf-8", errors="replace").splitlines():
        match = _MINERU_PAGE_MARK.match(raw.strip())
        if match:
            if saw_marker:
                pages.append(current)
            current, saw_marker = [], True
            continue
        line = _mineru_clean_line(raw)
        if line:
            current.append(line)
    if saw_marker:
        pages.append(current)
    return pages


def _mineru_pages(pdf: Path, *, total: int, exe: str, tier: str, chunk_pages: int,
                  timeout: float, model_source: str, tmp_dir: Path, say: Progress,
                  checkpoint=None) -> list[str]:
    """把 PDF 分段送 MinerU，返回按文件页序排列的每页文本。

    段内页码从 1 重新计数，所以必须按 ``start`` 平移；单段解析失败只让这一段为空，不拖垮整本。
    """
    texts: list[str] = [""] * total
    chunk = max(1, int(chunk_pages or DEFAULT_MINERU_CHUNK_PAGES))
    failed = 0
    for start in range(0, total, chunk):
        if checkpoint is not None:
            checkpoint()
        end = min(start + chunk, total)
        out = tmp_dir / f"mineru-{start + 1:05d}-{end:05d}.md"
        try:
            pages = _mineru_parse_slice(exe, pdf, start + 1, end, tier=tier, out=out,
                                        timeout=timeout, model_source=model_source)
        except Exception as exc:  # noqa: BLE001 - 单段失败只记录，继续下一段
            failed += 1
            say(f"MinerU 第 {start + 1}-{end} 页失败：{exc}")
            continue
        for offset, lines in enumerate(pages):
            index = start + offset
            if 0 <= index < total:
                texts[index] = "\n".join(lines)
        say(f"MinerU 已解析 {end}/{total} 页（本段 {len(pages)} 页）")
    if failed and failed * chunk >= total:
        raise RuntimeError("MinerU 所有分段都失败，见 daemon 日志")
    return texts


_PADDLE_BRIDGE_SOURCE = '''"""PaddleOCR bridge: run by the PaddleOCR virtualenv, prints one JSON text list.

Called by danta_plugin_kb.ocr through the configured interpreter so paddlepaddle never has to
share a venv with danta-core. Reads PNG paths in the given order and writes their recognized
lines (reading order) as a JSON array to --out.
"""
import argparse
import json
from pathlib import Path


def _page_items(page):
    data = page
    if not isinstance(data, dict):
        wrapped = getattr(page, "json", None)
        if isinstance(wrapped, dict):
            data = wrapped
    if isinstance(data, dict) and isinstance(data.get("res"), dict):
        data = data["res"]
    if isinstance(data, dict):
        texts = data.get("rec_texts") or []
        boxes = data.get("rec_polys")
        if boxes is None:
            boxes = data.get("dt_polys") or []
        return [(boxes[i] if i < len(boxes) else None, text)
                for i, text in enumerate(texts) if text]
    items = []
    for item in data or []:
        try:
            box, payload = item[0], item[1]
            text = payload[0] if isinstance(payload, (list, tuple)) else payload
        except (TypeError, IndexError):
            continue
        if text:
            items.append((box, str(text)))
    return items


def _origin(box):
    try:
        return (min(float(point[1]) for point in box), min(float(point[0]) for point in box))
    except (TypeError, ValueError, IndexError):
        return 0.0, 0.0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lang", default="ch")
    parser.add_argument("--out", required=True)
    parser.add_argument("--png", action="append", default=[])
    args = parser.parse_args()

    from paddleocr import PaddleOCR

    engine = PaddleOCR(lang=args.lang, use_doc_orientation_classify=False,
                       use_doc_unwarping=False, use_textline_orientation=False)
    texts = []
    for png in args.png:
        rows = []
        for page in engine.predict(input=png) or []:
            for order, (box, text) in enumerate(_page_items(page)):
                y, x = _origin(box) if box is not None else (float(order), 0.0)
                rows.append((round(y / 8), x, text))
        rows.sort(key=lambda row: (row[0], row[1]))
        texts.append("\\n".join(text for _y, _x, text in rows))
    Path(args.out).write_text(json.dumps(texts, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
'''


def _write_paddle_bridge(directory: Path) -> Path:
    """把 bridge 脚本写进指定目录（幂等）并返回路径。"""
    path = Path(directory) / "paddle_bridge.py"
    if not path.is_file() or path.read_text(encoding="utf-8") != _PADDLE_BRIDGE_SOURCE:
        path.write_text(_PADDLE_BRIDGE_SOURCE, encoding="utf-8", newline="\n")
    return path


def _paddle_pages_external(pdf: Path, *, total: int, python: str, bridge: Path, lang: str,
                           tmp_dir: Path, say: Progress, checkpoint=None,
                           dpi: int = DEFAULT_DPI, batch: int = 12) -> list[str]:
    """用独立 venv 里的 PaddleOCR 批量识别；每批一次进程，避免每页付一次 import 成本。"""
    code = _paddle_lang(lang)
    texts: list[str] = [""] * total
    step = max(1, int(batch))
    for start in range(0, total, step):
        if checkpoint is not None:
            checkpoint()
        end = min(start + step, total)
        sub = tmp_dir / f"paddle-{start + 1:05d}-{end:05d}"
        sub.mkdir(parents=True, exist_ok=True)
        pngs = [str(render(pdf, index, dpi, sub)) for index in range(start, end)]
        out = sub / "result.json"
        command = [python, str(bridge), "--lang", code, "--out", str(out)]
        for png in pngs:
            command.extend(["--png", png])
        proc = subprocess.run(command, capture_output=True, text=True, encoding="utf-8",
                              errors="replace", timeout=3600)
        if proc.returncode != 0 or not out.is_file():
            detail = ((proc.stderr or proc.stdout or "").strip().splitlines() or [""])[-1]
            raise RuntimeError(f"PaddleOCR 失败（{start + 1}-{end} 页，rc={proc.returncode}）：{detail}")
        data = json.loads(out.read_text(encoding="utf-8"))
        for offset, text in enumerate(data):
            index = start + offset
            if index < total:
                texts[index] = text
        say(f"PaddleOCR 已识别 {end}/{total} 页（{code} 模型）")
    return texts


def convert(pdf: Path, *, out_dir: Path, tesseract: Path = DEFAULT_TESSERACT,
            lang: str = DEFAULT_LANG, dpi: int = DEFAULT_DPI, title: str | None = None,
            progress: Progress | None = None, checkpoint=None, rebuild: bool = False,
            backend: str = BACKEND_TESSERACT, workers: int = 1,
            api_url: str = DEFAULT_DEEPSEEK_OCR_URL, api_key: str = "",
            chunk_pages: int = DEFAULT_DEEPSEEK_CHUNK_PAGES, purpose: str = "text_recognition",
            budget_cny: float = 0.0, cost_log: Path | None = None,
            mineru_exe: str = "", mineru_tier: str = DEFAULT_MINERU_TIER,
            mineru_chunk_pages: int = DEFAULT_MINERU_CHUNK_PAGES,
            mineru_timeout: float = DEFAULT_MINERU_TIMEOUT,
            mineru_model_source: str = DEFAULT_MINERU_MODEL_SOURCE,
            paddle_python: str = "") -> Path:
    """OCR every page. Returns the markdown path; page headings carry the printed number.

    ``backend`` picks the engine per page; both engines yield the same shape (text lines in
    reading order), so page-number detection, running-head removal and markdown assembly below
    are shared and behave identically.

    ``rebuild`` renders each page into a fresh image-only PDF first; it is for files whose page
    tree is broken (extraction refused) but whose pages still draw."""
    import pymupdf

    if backend not in BACKENDS:
        raise ValueError(unknown_backend_message(backend))
    say = progress or (lambda _text: None)
    stem = Path(pdf).stem
    doc = pymupdf.open(pdf)
    total = doc.page_count
    if total > MAX_PAGES:
        raise RuntimeError(f"{total} 页超过 OCR 上限 {MAX_PAGES}")
    if backend == BACKEND_AUTO:
        backend = BACKEND_MINERU if str(lang).lower().startswith("chi") else BACKEND_PADDLE
        say(f"自动路由：语言 {lang} → {backend}")
    engine = "" if backend == BACKEND_TESSERACT else f"{backend}/"
    if backend == BACKEND_DEEPSEEK:
        say(f"《{stem}》 {total} 页 → DeepSeek OCR（按页计费，约 "
            f"{total * DEEPSEEK_PAGE_PRICE_CNY:.2f} 元）")
    elif backend == BACKEND_MINERU:
        say(f"《{stem}》 {total} 页 → MinerU（{mineru_tier} 档，本地、约 "
            f"{total * 2.5 / 60:.0f} 分钟）")
    else:
        say(f"《{stem}》 {total} 页 → OCR（{engine}{lang} @ {dpi}dpi）")
    tmp_dir = Path(tempfile.mkdtemp(prefix="ocr-pdf-"))
    if rebuild:
        doc, pdf = _rebuild_pdf(doc, pdf, dpi, tmp_dir)
    # Every page is read first and its header candidates only *recorded*; which candidate is
    # the page number, and which line therefore gets stripped, is decided after the median
    # offset of the whole book is known.
    pages: list[tuple[int, list[str], list[tuple[int, int]]]] = []
    empty = 0
    started = time.time()
    finished = 0

    def finish(index: int, text: str) -> None:
        nonlocal empty, finished
        lines = text.splitlines()
        while lines and not lines[0].strip():
            lines.pop(0)
        while lines and not lines[-1].strip():
            lines.pop()
        if not any(line.strip() for line in lines):
            empty += 1
        # Both bounds are needed and they answer different questions: max_value asks "can this
        # be a page number in this book at all", the distance asks "can it be the number of
        # *this* page".
        cands = [item for item in page_number_candidates(lines, max_value=total + _PAGE_SLACK)
                 if abs(item[0] - (index + 1)) <= _MAX_OFFSET]
        pages.append((index + 1, lines, cands))
        finished += 1
        if finished % 20 == 0 or finished == total:
            rate = (time.time() - started) / finished
            say(f"{finished}/{total} 页，{rate:.1f} 秒/页，"
                f"剩余约 {(total - finished) * rate / 60:.0f} 分钟")

    if backend == BACKEND_DEEPSEEK:
        texts = _deepseek_pages(pdf, total=total, api_url=api_url, api_key=api_key,
                               chunk_pages=chunk_pages, purpose=purpose,
                               budget_cny=budget_cny, cost_log=cost_log, tmp_dir=tmp_dir,
                               say=say, checkpoint=checkpoint, title=title or stem)
        for index, text in enumerate(texts):
            finish(index, text)
    elif backend == BACKEND_MINERU:
        texts = _mineru_pages(pdf, total=total, exe=mineru_exe, tier=mineru_tier,
                             chunk_pages=mineru_chunk_pages, timeout=mineru_timeout,
                             model_source=mineru_model_source, tmp_dir=tmp_dir, say=say,
                             checkpoint=checkpoint)
        for index, text in enumerate(texts):
            finish(index, text)
    elif backend == BACKEND_PADDLE and paddle_python:
        bridge = _write_paddle_bridge(tmp_dir)
        texts = _paddle_pages_external(pdf, total=total, python=paddle_python, bridge=bridge,
                                       lang=lang, tmp_dir=tmp_dir, say=say,
                                       checkpoint=checkpoint, dpi=dpi)
        for index, text in enumerate(texts):
            finish(index, text)
    elif workers <= 1:
        for index in range(total):
            if checkpoint is not None:
                checkpoint()
            png = render(pdf, index, dpi, tmp_dir)
            text = ocr_page(png, tesseract, lang, backend=backend)
            try:
                png.unlink()
            except OSError:
                pass
            finish(index, text)
    else:
        # tesseract is one process per page, so the pages are independent; the render is the
        # only shared resource and it opens its own pymupdf document. This is what makes
        # re-OCR of a 500-page book take minutes instead of an hour.
        from concurrent.futures import ThreadPoolExecutor

        def render_page(index: int) -> tuple[int, str]:
            if checkpoint is not None:
                checkpoint()
            png = render(pdf, index, dpi, tmp_dir)
            try:
                return index, ocr_page(png, tesseract, lang, backend=backend)
            finally:
                try:
                    png.unlink()
                except OSError:
                    pass

        with ThreadPoolExecutor(max_workers=workers) as pool:
            for index, text in pool.map(render_page, range(total)):
                finish(index, text)

    # The offset is the same on nearly every page, so the median survives both the pages
    # whose header was not recognised and the candidates that are chapter numbers.
    offsets = [value - page_index for page_index, _lines, cands in pages
               for value, _row in cands]
    offset = int(statistics.median(offsets)) if offsets else 0
    fallback = 0
    unnumbered = 0
    dropped_heads = 0
    running = _running_head([lines for _idx, lines, _c in pages])
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{stem}.md"
    chunks = [f"# {title or stem}\n"]
    for page_index, lines, cands in pages:
        page_no, head_index = None, -1
        for value, row in cands:
            if abs(value - (page_index + offset)) <= 3:
                page_no, head_index = value, row
                break
        # A page before the printed numbering starts — cover, title page, table of contents —
        # has no number to extend, and the offset would run it negative ('S.-10'). Extending it
        # anyway invents a locator that no reader can look up, so those pages are labelled by
        # where they are in the file instead, which is checkable.
        marker = "S"
        if page_no is None:
            page_no = page_index + offset
            fallback += 1
            if page_no <= 0:
                page_no, marker = page_index, "F"
                unnumbered += 1
        # Two lines are dropped from the body: the one holding the page number (it is already in
        # the citation) and the running title the scanner repeated at the top of the page.
        drop = {head_index} if head_index >= 0 else set()
        if running:
            for row, line in enumerate(lines):
                if line.strip():
                    if _similar(_norm_line(line.strip()), running):
                        drop.add(row)
                        dropped_heads += 1
                    break
        body = [line for row, line in enumerate(lines) if row not in drop]
        block = page_markdown(body, page_no, marker=marker)
        if block:
            chunks.append(block)
    out_path.write_text("\n".join(chunks), encoding="utf-8", newline="\n")
    say(f"页码偏移 {offset:+d}（{len(offsets)} 个候选，{total - fallback} 页对上），"
        f"退回偏移 {fallback} 页（其中 {unnumbered} 页无印页码，按文件页标注）。"
        + (f"去掉页眉 {dropped_heads} 页。" if running else "")
        + f"空页 {empty}，总用时 {(time.time() - started) / 60:.1f} 分钟")
    say(f"写出 {out_path}（{out_path.stat().st_size / 1024:.0f} KB）")
    return out_path


_SCRIPT_TESTS = {
    "cjk": lambda ch: "\u3400" <= ch <= "\u4dbf" or "\u4e00" <= ch <= "\u9fff",
    "cyrillic": lambda ch: "\u0400" <= ch <= "\u04ff",
    "latin": lambda ch: ch.isascii(),
}
_LANG_BY_SCRIPT = {"cjk": "chi_sim", "cyrillic": "rus", "latin": "eng"}
_SCRIPT_LABEL = {"cjk": "中文", "cyrillic": "俄文", "latin": "拉丁字母"}


def script_share(text: str, script: str) -> float:
    """Share of the letters in *text* that belong to *script* (0 when there are none)."""
    test = _SCRIPT_TESTS.get(script)
    if test is None:
        raise ValueError(f"未知字形：{script}")
    letters = [ch for ch in text if ch.isalpha()]
    if not letters:
        return 0.0
    return sum(1 for ch in letters if test(ch)) / len(letters)


def dominant_script(text: str, *, floor: float = 0.3) -> str:
    """The script most of the letters use, or "" when it is too mixed to call."""
    scores = {name: script_share(text, name) for name in _SCRIPT_TESTS}
    name, score = max(scores.items(), key=lambda item: item[1])
    return name if score >= floor else ""


def _words(text: str) -> list[str]:
    return [word.lower() for word in re.findall(r"[^\W_]+", text or "")]


_STOPWORDS = {
    lang: frozenset(words.split())
    for lang, words in {
        "deu": "der die das und ist nicht ein eine zu den von mit sich des auf für im dem "
               "als auch es an werden aus er hat dass sie nach wird bei einer um am sind noch "
               "wie einem über einen so zum war haben nur oder aber vor zur bis mehr durch man "
               "sein wurde sei in",
        "eng": "the of and to in is that for it as was with be by on not he this are or his "
               "from at which but have an they you were her she there one all we can has had "
               "been would their will when more who its my your our",
        "fra": "le la les de des du un une et est en que qui dans pour par sur pas au aux ce "
               "cette il elle ils elles nous vous son sa ses ont être avoir plus",
    }.items()
}


def _share_of_words(text: str, vocabulary: frozenset[str]) -> float:
    words = _words(text)
    if not words:
        return 0.0
    return sum(1 for word in words if word in vocabulary) / len(words)


def _short_word_share(text: str) -> float:
    words = _words(text)
    if not words:
        return 0.0
    return sum(1 for word in words if len(word) <= 2) / len(words)


def _reads_like_language(text: str, lang: str) -> bool:
    """Rough "is this really <lang>" test, from the shape of the words.

    German/English/French prose is dense in stopwords; OCR of Chinese with a Latin model
    produces Latin fragments that are not. Russian prose is Cyrillic, which the caller
    checks separately.
    """
    if lang not in _STOPWORDS:
        return True
    return _share_of_words(text, _STOPWORDS[lang]) >= 0.15


def language_warning(title: str, blocks, lang: str = "") -> str:
    """Say when an OCR body is probably the wrong language.

    The pattern this catches: a book titled in one script was scanned with a language model
    for another one. Chinese read as German yields long Latin fragments that pass the "empty"
    check and get stored - searchable in theory, unreadable in practice. Distinct from a
    translated work filed under its Chinese title, where the body is still a real Russian or
    German text: those are recognised by Cyrillic letters or by real stopwords and left alone.
    """
    body = "\n".join(str(getattr(block, "text", "") or "") for block in blocks or [])
    letters = [ch for ch in body if ch.isalpha()]
    if not letters:
        return ""
    title_script = dominant_script(title or "")
    if title_script not in ("cjk", "cyrillic"):
        return ""
    label = _SCRIPT_LABEL[title_script]
    body_share = script_share(body, title_script)
    if body_share >= 0.02:
        return ""
    # The body lost the title's script. That is fine when it is a genuine text in another
    # script (Russian original under a Chinese catalogue title, Chinese translation of a
    # Russian title): the letters are real words in a known language.
    other = "cyrillic" if title_script == "cjk" else "cjk"
    if script_share(body, other) >= 0.5:
        return ""
    if any(_reads_like_language(body, name) for name in _STOPWORDS):
        return ""
    return (f"书名是{label}，但正文里{label}字只占 {body_share * 100:.1f}%，"
            f"其余也不像任何一种已装语言的正常文字：OCR 语言可能设错了"
            f"（建议 {_LANG_BY_SCRIPT[title_script]}）。")


def options_from_config(config: dict, *, home: Path | None = None) -> OcrOptions:
    """Build OCR settings from plugin config (``plugins.kb.ocr_*``).

    An empty config still yields a working default: OCR is on, German, 300 dpi, markdown
    under ``knowledge/ocr``. The alternative — needing six config keys before a scanned book
    can be read — is how the manual script came to be the only path in the first place.
    """
    if home is None:
        from .config import home as _danta_home
        home = _danta_home()
    root = Path(home)
    from .embed import resolve_secret

    return OcrOptions(
        enabled=bool(config.get("ocr_enabled", True)),
        backend=str(config.get("ocr_backend") or BACKEND_TESSERACT),
        lang=str(config.get("ocr_lang") or DEFAULT_LANG),
        dpi=int(config.get("ocr_dpi") or DEFAULT_DPI),
        tesseract=Path(str(config.get("ocr_tesseract") or DEFAULT_TESSERACT)),
        out_dir=Path(str(config.get("ocr_out_dir") or (root / "knowledge" / "ocr"))),
        min_chars_per_page=int(config.get("ocr_min_chars_per_page") or MIN_CHARS_PER_PAGE),
        max_empty_ratio=float(config.get("ocr_max_empty_ratio") or MAX_EMPTY_RATIO),
        max_pages=int(config.get("ocr_max_pages") or MAX_PAGES),
        api_url=str(config.get("ocr_deepseek_url") or DEFAULT_DEEPSEEK_OCR_URL),
        api_key=resolve_secret(config.get("ocr_deepseek_key") or "${DEEPSEEK_API_KEY}",
                               home=root),
        chunk_pages=int(config.get("ocr_deepseek_chunk_pages")
                        or DEFAULT_DEEPSEEK_CHUNK_PAGES),
        purpose=str(config.get("ocr_deepseek_purpose") or "text_recognition"),
        budget_cny=float(config.get("ocr_budget_cny") or 0.0),
        cost_log=Path(str(config.get("ocr_cost_log") or (root / "logs" / "ocr-cost.jsonl"))),
        mineru_exe=str(config.get("ocr_mineru_exe") or ""),
        mineru_tier=str(config.get("ocr_mineru_tier") or DEFAULT_MINERU_TIER),
        mineru_chunk_pages=int(config.get("ocr_mineru_chunk_pages")
                               or DEFAULT_MINERU_CHUNK_PAGES),
        mineru_timeout=float(config.get("ocr_mineru_timeout") or DEFAULT_MINERU_TIMEOUT),
        mineru_model_source=str(config.get("ocr_mineru_model_source")
                                or DEFAULT_MINERU_MODEL_SOURCE),
        paddle_python=str(config.get("ocr_paddle_python") or ""),
    )


def blocks_from_markdown(path: Path) -> list:
    """The OCR markdown back as blocks, one per ``## S.<page>`` heading.

    Re-extracting the file with the generic markdown reader would give every block a
    ``page`` equal to its *line number*, which then leaks into citations; the printed page
    number carried by the heading is what belongs there.

    ``## F.<n>`` marks a page that carries no printed number (front matter); its label says
    so rather than passing a file position off as a printed page.
    """
    from .extract import Block, clean_text

    blocks: list[Block] = []
    heading = re.compile(r"^##\s+([SF])\.(\d{1,5})\s*$")
    page: int | None = None
    label = ""
    buffer: list[str] = []

    def flush() -> None:
        nonlocal buffer
        body = clean_text("\n".join(buffer))
        if body and page is not None:
            blocks.append(Block(text=body, page=page, label=label))
        buffer = []

    for line in Path(path).read_text(encoding="utf-8").splitlines():
        match = heading.match(line)
        if match:
            flush()
            number = int(match.group(2))
            page = number
            label = f"S.{number}" if match.group(1) == "S" else f"文件页 {number}"
            continue
        if line.startswith("# "):
            continue
        buffer.append(line)
    flush()
    return blocks
