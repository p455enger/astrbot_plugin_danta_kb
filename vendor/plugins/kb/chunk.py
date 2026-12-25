"""Split blocks into retrievable chunks.

Two competing needs:

* **Quotable** — a chunk is what gets pasted back as evidence, so it must be verbatim
  text, long enough to carry a complete argument (a one-line chunk proves nothing) and
  short enough to read on a phone.
* **Locatable** — chunks never span two pages or two chapters. A citation is only useful
  if "p.317" is exactly where the passage is, so bleeding across a page boundary is worse
  than a slightly short chunk.

Neighbours overlap by a tail of the previous chunk, because the sentence that makes a
passage intelligible often starts in the previous chunk; hits are de-duplicated later.
"""

from __future__ import annotations

import re

from .store import Chunk

TARGET_CHARS = 700
OVERLAP_CHARS = 80
MIN_CHARS = 60
MAX_HARD_SPLIT = 4000  # a single unit longer than this gets sliced regardless of punctuation

_SENTENCE_END = re.compile(r"(?<=[。！？!?；;])|(?<=[.])(?=\s+[A-ZÄÖÜ])|(?<=[.])(?=\s+\d)")
_PARA = re.compile(r"\n\s*\n")


def chunk_blocks(blocks, *, target_chars: int = TARGET_CHARS,
                 overlap_chars: int = OVERLAP_CHARS) -> list[Chunk]:
    out: list[Chunk] = []
    ordinal = 0
    for block in blocks:
        pieces = _split_block(block.text, target_chars, overlap_chars)
        lemma = _lemma_hint(block.text, block.label)
        for index, piece in enumerate(pieces):
            ordinal += 1
            label = block.label if not lemma or index else f"{block.label} · {lemma}"
            out.append(Chunk(ordinal=ordinal, text=piece, page=block.page, label=label))
    return out


# A dictionary entry starts with its headword: a short opening line that is not a sentence.
_LEMMA_MAX = 70
_LEMMA_LINE = re.compile(r"^[^\n]{2,%d}$" % _LEMMA_MAX)


def _lemma_hint(text: str, label: str) -> str:
    """First line of a section, when it reads as a headword rather than a sentence.

    Dictionary volumes are digitised page by page: the locator says ``Bd.1 S.3881-3978``,
    which does not tell the reader *which entry* the passage belongs to. The entry title is
    right there in the first line, so it is folded into the citation.
    """
    first = (text.split("\n", 1)[0] or "").strip()
    if not first or not _LEMMA_LINE.match(first):
        return ""
    if first.endswith((".", "!", "?", ":", ";", ",")):
        return ""
    if first.lower() in (label or "").lower():
        return ""
    return first


def _split_block(text: str, target: int, overlap: int) -> list[str]:
    units = _units(text, target)
    pieces: list[str] = []
    current = ""
    for unit in units:
        if not unit:
            continue
        if len(unit) > MAX_HARD_SPLIT:
            for slice_ in _hard_split(unit, target):
                units_extra = slice_
                if current:
                    pieces.append(current)
                    current = _tail(current, overlap) + "\n" + units_extra
                else:
                    current = units_extra
                if len(current) >= target:
                    pieces.append(current)
                    current = _tail(current, overlap)
            continue
        if current and len(current) + len(unit) + 1 > target * 1.2:
            pieces.append(current)
            current = _tail(current, overlap) + "\n" + unit
        elif current:
            current = current + "\n" + unit
        else:
            current = unit
    if current.strip():
        pieces.append(current)
    return [p.strip() for p in pieces if len(p.strip()) >= 1]


def _units(text: str, target: int = TARGET_CHARS) -> list[str]:
    """Paragraphs first, then sentences: never glue two unrelated paragraphs into one
    chunk when a boundary is available, but keep each piece as large as allowed."""
    out: list[str] = []
    for para in _PARA.split(text):
        para = para.strip()
        if not para:
            continue
        if len(para) <= target:
            out.append(para)
            continue
        buffer = ""
        for sentence in _SENTENCE_END.split(para):
            sentence = sentence.strip()
            if not sentence:
                continue
            candidate = f"{buffer} {sentence}".strip() if buffer else sentence
            if len(candidate) > target and buffer:
                out.append(buffer)
                buffer = sentence
            else:
                buffer = candidate
        if buffer:
            out.append(buffer)
    return out


def _hard_split(text: str, target: int) -> list[str]:
    out: list[str] = []
    index = 0
    while index < len(text):
        end = min(len(text), index + target)
        if end < len(text):
            window = text[index:end]
            cut = max(window.rfind("。"), window.rfind("！"), window.rfind("？"),
                      window.rfind(". "), window.rfind(", "), window.rfind("，"),
                      window.rfind(" "))
            if cut > target // 2:
                end = index + cut + 1
        out.append(text[index:end].strip())
        index = end
    return [piece for piece in out if piece]


def _tail(text: str, overlap: int) -> str:
    """The last ~overlap characters of *text*, snapped to a sentence or word boundary so
    the overlap does not start mid-word."""
    if overlap <= 0 or len(text) <= overlap:
        return ""
    window = text[max(0, len(text) - overlap * 2):]
    match = None
    for match in _SENTENCE_END.finditer(window):
        pass
    if match and len(window) - match.end() <= overlap:
        return window[match.end():].strip()
    space = window.rfind(" ")
    if space != -1 and len(window) - space <= overlap:
        return window[space + 1:].strip()
    return window[-overlap:].strip()
