"""One gated translation of a Chinese question into the scope's main source language.

The library holds German, English and Russian books catalogued under Chinese titles: the body was
never translated, so a Chinese question shares no characters with the text that answers it. Dense
retrieval is cross-lingual in principle but not in practice — on the cross-lingual eval set
(60 Chinese questions written from foreign-language bodies, ``scratch/retrieval-eval/golden-xl``)
the production path put the source book in the top 5 for 33% of questions, against 95% for
Chinese-bodied books. Adding one translated variant of the question raised that to 48%.

Why one language and not three: three variants scored the same recall@5 (0.483) while paying two
extra translations and 2.2x the search time. One variant is also faster than the untranslated
query, because a Chinese question triggers the whole-library literal scan and a foreign one does
not.

Why a gate: a pasted paragraph of Chinese (the golden set's 60-160 character excerpts) loses
recall when translated, because the translation dilutes the verbatim match that was doing the
work. So only short questions are translated, and only when the scope's foreign books really
are mostly in one language — measured over the documents, not guessed from a table.

The language of a collection comes from its documents: each doc votes by the script of its first
few blocks, and the collection belongs to the language where most of its non-Chinese docs sit.
That is what decides which language a Chinese question should be translated into: the books the
question cannot match lexically are exactly those foreign-bodied docs (measured 52/60 exact on
the cross-lingual set, against 27/60 for a whole-collection character count, because one large
dictionary outweighs a shelf of Russian archives in characters but not in documents).
"""

from __future__ import annotations

import re
import threading
import time
from collections import Counter

LANG_NAMES = {"de": "German", "en": "English", "ru": "Russian"}
FOREIGN = tuple(LANG_NAMES)

_SCRIPT_CYR = re.compile(r"[\u0400-\u04FF]")
_SCRIPT_CJK = re.compile(r"[\u4e00-\u9fff]")
_SCRIPT_LAT = re.compile(r"[A-Za-zÄÖÜäöüß]")
_UMLAUT = re.compile(r"[ÄÖÜäöüß]")

# A translation is only worth its latency when the scope's foreign docs really are mostly in one
# language; below this share the variant mostly adds candidates to throw away.
MIN_SHARE = 0.45
MIN_DOC_LETTERS = 200      # a doc must have this much sampled text to vote on its language
UMLAUT_RATE = 0.006        # above this a Latin-script doc is German, not English
MIX_TTL = 1800.0           # seconds; ingest changes the mix, but slowly
CACHE_TTL = 3600.0
CACHE_MAX = 512
MAX_TRANSLATE_CHARS = 40   # longer queries are pasted text, not questions

_CACHE: dict[tuple[str, str], tuple[float, str]] = {}
_MIX_CACHE: dict[str, tuple[float, dict[str, dict[str, int]]]] = {}
_LOCK = threading.Lock()

PROMPT = (
    "Translate the Chinese question into {lang}. Keep proper names and book titles in the "
    "spelling that language's books use. Answer with the translation only, no preamble, no "
    "quotes, no explanation."
)


def _classify(cyr: int, cjk: int, lat: int, uml: int) -> str:
    if cyr > max(cjk, lat):
        return "ru"
    if cjk > max(cyr, lat):
        return "zh"
    if lat:
        return "de" if uml / lat > UMLAUT_RATE else "en"
    return "other"


def doc_mix(conn) -> dict[str, dict[str, int]]:
    """Per collection: how many of its non-Chinese documents are written in each language.

    One doc = one vote, because a question is answered by a book, not by a character count: a
    300k-block English dictionary and a 1.7k-block Russian archive are equally one book.
    """
    now = time.monotonic()
    with _LOCK:
        hit = _MIX_CACHE.get("all")
        if hit and hit[0] > now:
            return hit[1]
    mix: dict[str, Counter] = {}
    for doc_id, collection in conn.execute("SELECT id, collection FROM docs").fetchall():
        cyr = cjk = lat = uml = 0
        for (text,) in conn.execute("SELECT text FROM chunks WHERE doc_id = ? LIMIT 3",
                                    (doc_id,)):
            text = text or ""
            cyr += len(_SCRIPT_CYR.findall(text))
            cjk += len(_SCRIPT_CJK.findall(text))
            lat += len(_SCRIPT_LAT.findall(text))
            uml += len(_UMLAUT.findall(text))
        if cyr + cjk + lat < MIN_DOC_LETTERS:
            continue
        language = _classify(cyr, cjk, lat, uml)
        if language in FOREIGN:
            mix.setdefault(collection, Counter())[language] += 1
    result = {name: dict(counter) for name, counter in mix.items()}
    with _LOCK:
        _MIX_CACHE["all"] = (now + MIX_TTL, result)
    return result


def scope_language(conn, collections) -> str | None:
    """The one language a translation should target for this scope, or None.

    Scope = the collections the search will look at. Aggregating by document keeps a small
    shelf of Russian archives from being buried by one huge German dictionary.
    """
    names = [name for name in (collections or ()) if name]
    if not names:
        return None
    mix = doc_mix(conn)
    scores = {language: 0 for language in FOREIGN}
    for name in names:
        for language, docs in (mix.get(name) or {}).items():
            if language in scores:
                scores[language] += docs
    total = sum(scores.values())
    if not total:
        return None
    best = max(scores, key=scores.get)
    return best if scores[best] >= MIN_SHARE * total else None


def _wanted(query: str, *, max_chars: int) -> bool:
    text = (query or "").strip()
    if not (4 <= len(text) <= max_chars):
        return False
    if "\n" in text:
        return False
    cjk = len(_SCRIPT_CJK.findall(text))
    return cjk >= 2 and cjk >= 0.5 * len(re.sub(r"\s+", "", text))


def _cached(key: tuple[str, str]) -> str | None:
    now = time.monotonic()
    with _LOCK:
        hit = _CACHE.get(key)
        if not hit:
            return None
        if hit[0] <= now:
            _CACHE.pop(key, None)
            return None
        return hit[1]


def _remember(key: tuple[str, str], value: str) -> None:
    with _LOCK:
        if len(_CACHE) >= CACHE_MAX:
            oldest = min(_CACHE, key=lambda k: _CACHE[k][0])
            _CACHE.pop(oldest, None)
        _CACHE[key] = (time.monotonic() + CACHE_TTL, value)


def translate(query: str, language: str, *, base_url: str, model: str, api_key: str,
              timeout: float) -> str | None:
    """The question in ``language``, or None when the model is unavailable or too slow."""
    key = (language, query.strip())
    hit = _cached(key)
    if hit:
        return hit
    try:
        import httpx

        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        with httpx.Client(timeout=timeout) as client:
            response = client.post(
                f"{base_url.rstrip('/')}/chat/completions", headers=headers,
                json={"model": model, "temperature": 0, "max_tokens": 160,
                      "messages": [{"role": "system",
                                    "content": PROMPT.format(lang=LANG_NAMES[language])},
                                   {"role": "user", "content": query.strip()}]})
        if response.status_code >= 400:
            return None
        data = response.json()
        text = (data.get("choices") or [{}])[0].get("message", {}).get("content", "")
    except Exception:
        return None
    text = str(text or "").strip().strip('"').strip("“”").strip()
    if len(text) < 3 or len(text) > 600:
        return None
    if language == "ru" and not _SCRIPT_CYR.search(text):
        return None
    if language in ("de", "en") and len(_SCRIPT_LAT.findall(text)) < 3:
        return None
    _remember(key, text)
    return text


def variant(conn, query: str, collections, config: dict, *, home=None) -> str | None:
    """A translated variant of ``query`` for this scope, or None when the gate stays shut."""
    if not config.get("translate_query"):
        return None
    max_chars = int(config.get("translate_max_chars") or MAX_TRANSLATE_CHARS)
    if not _wanted(query, max_chars=max_chars):
        return None
    names = [name for name in (collections or ())
             if name and name != str(config.get("chat_notes_collection") or "")]
    override = config.get("translate_langs") or {}
    language = None
    if isinstance(override, dict):
        for name in names:
            if name not in override:
                continue
            value = str(override.get(name) or "").strip().lower()
            if value in LANG_NAMES:
                language = value
                break
            if value in ("", "none", "off"):
                return None
    if language is None:
        language = scope_language(conn, names)
    if language is None:
        return None
    from .embed import resolve_secret

    key = resolve_secret(config.get("translate_api_key") or "${SILICONFLOW_API_KEY}", home=home)
    return translate(query, language,
                     base_url=str(config.get("translate_base_url")
                                  or "https://api.siliconflow.cn/v1"),
                     model=str(config.get("translate_model") or "Qwen/Qwen2.5-72B-Instruct"),
                     api_key=key,
                     timeout=float(config.get("translate_timeout") or 1.5))
