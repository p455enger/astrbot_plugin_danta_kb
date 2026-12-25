"""Translation workflow v2 — the DSH-era rebuild of ``/trans``.

The design lives in the old notes (``archive-hermes/notes/trans-workflow-design.md``):
a human project owner runs the outline, terms and trial; an LLM produces 1–3 candidate
translations per segment; five deterministic checks flag machine-verifiable failures; a
worker pool accepts or returns each segment; accepted text is exported as a book.

This module is the whole backend: schema, segmentation, risk scoring, generation, checks,
review/decision bookkeeping, metrics and export. ``trans_files`` owns import/export file
formats, ``http`` only routes JSON calls into functions here.

Data lives in ``<home>/knowledge/trans.db`` (WAL, independent from kb.db) and work files in
``<home>/translations/``.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import re
import sqlite3
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Iterable

DB_SUBDIR = ("knowledge", "trans.db")
WORK_SUBDIR = ("translations",)
EXPORT_SUBDIR = ("translations", "export")

PROFILE_LABEL = {"rigorous": "严谨", "popular": "通俗", "author": "作者原味"}
SEG_STATUS = ("pool", "claimed", "returned", "accepted", "escalated", "frozen", "skipped")
BOOK_STATUS = ("draft", "trial", "live", "done", "archived")
CHECK_KINDS = ("term", "number", "coverage", "name", "leftover")
DEFAULT_DAILY_COST_CNY = 10.0
DEFAULT_SEGMENT_CHARS = 2500
DEFAULT_PRICE_IN = 2.0   # 元 / 百万 input tokens（DeepSeek V3.2 cache miss）
DEFAULT_PRICE_OUT = 3.0  # 元 / 百万 output tokens

SCHEMA = """
CREATE TABLE IF NOT EXISTS books (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  title TEXT NOT NULL, source_path TEXT NOT NULL DEFAULT '', format TEXT NOT NULL DEFAULT '',
  reader_profile TEXT NOT NULL DEFAULT 'popular', distort_json TEXT NOT NULL DEFAULT '{}',
  owner_openid TEXT NOT NULL DEFAULT '', status TEXT NOT NULL DEFAULT 'draft',
  lang TEXT NOT NULL DEFAULT '', chapter_total INTEGER NOT NULL DEFAULT 0,
  segment_total INTEGER NOT NULL DEFAULT 0, note TEXT NOT NULL DEFAULT '',
  created_at TEXT NOT NULL DEFAULT '', updated_at TEXT NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS chapters (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  book_id INTEGER NOT NULL REFERENCES books(id) ON DELETE CASCADE,
  idx INTEGER NOT NULL, title TEXT NOT NULL, action TEXT NOT NULL DEFAULT 'translate',
  merge_into INTEGER NOT NULL DEFAULT 0, chars INTEGER NOT NULL DEFAULT 0,
  src_text TEXT NOT NULL DEFAULT '', status TEXT NOT NULL DEFAULT 'pending',
  UNIQUE(book_id, idx)
);
CREATE INDEX IF NOT EXISTS ix_chapters_book ON chapters(book_id, idx);
CREATE TABLE IF NOT EXISTS terms (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  book_id INTEGER NOT NULL REFERENCES books(id) ON DELETE CASCADE,
  src TEXT NOT NULL, dst TEXT NOT NULL DEFAULT '', status TEXT NOT NULL DEFAULT 'pending',
  note TEXT NOT NULL DEFAULT '', actor TEXT NOT NULL DEFAULT '', ts TEXT NOT NULL DEFAULT '',
  UNIQUE(book_id, src)
);
CREATE TABLE IF NOT EXISTS segments (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  book_id INTEGER NOT NULL REFERENCES books(id) ON DELETE CASCADE,
  chapter_id INTEGER NOT NULL REFERENCES chapters(id) ON DELETE CASCADE,
  idx INTEGER NOT NULL, src_text TEXT NOT NULL, chars INTEGER NOT NULL DEFAULT 0,
  risk INTEGER NOT NULL DEFAULT 0, risk_flags TEXT NOT NULL DEFAULT '[]',
  status TEXT NOT NULL DEFAULT 'pool', claimed_by TEXT NOT NULL DEFAULT '',
  claimed_at TEXT NOT NULL DEFAULT '', accepted_candidate INTEGER NOT NULL DEFAULT 0,
  accepted_text TEXT NOT NULL DEFAULT '', rework_count INTEGER NOT NULL DEFAULT 0,
  updated_at TEXT NOT NULL DEFAULT '', UNIQUE(chapter_id, idx)
);
CREATE INDEX IF NOT EXISTS ix_segments_book ON segments(book_id, status);
CREATE TABLE IF NOT EXISTS candidates (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  segment_id INTEGER NOT NULL REFERENCES segments(id) ON DELETE CASCADE,
  no INTEGER NOT NULL, gen INTEGER NOT NULL DEFAULT 1, text TEXT NOT NULL DEFAULT '',
  diff TEXT NOT NULL DEFAULT '', selfcheck_json TEXT NOT NULL DEFAULT '{}',
  model TEXT NOT NULL DEFAULT '', cost_cny REAL NOT NULL DEFAULT 0,
  created_at TEXT NOT NULL DEFAULT '', UNIQUE(segment_id, gen, no)
);
CREATE TABLE IF NOT EXISTS checks (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  segment_id INTEGER NOT NULL, candidate_id INTEGER NOT NULL,
  kind TEXT NOT NULL, ok INTEGER, detail TEXT NOT NULL DEFAULT '', ts TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS ix_checks_cand ON checks(candidate_id);
CREATE TABLE IF NOT EXISTS reviews (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  segment_id INTEGER NOT NULL, candidate_id INTEGER NOT NULL DEFAULT 0,
  worker_openid TEXT NOT NULL DEFAULT '', decision TEXT NOT NULL, reason TEXT NOT NULL DEFAULT '',
  checklist_json TEXT NOT NULL DEFAULT '{}', ts TEXT NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS escalations (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  segment_id INTEGER NOT NULL, by_openid TEXT NOT NULL DEFAULT '', reason TEXT NOT NULL DEFAULT '',
  decision TEXT NOT NULL DEFAULT '', constraint_text TEXT NOT NULL DEFAULT '',
  decided_by TEXT NOT NULL DEFAULT '', decided_at TEXT NOT NULL DEFAULT '',
  ts TEXT NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS trial_reviews (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  book_id INTEGER NOT NULL, chapter_id INTEGER NOT NULL,
  verdict TEXT NOT NULL, note TEXT NOT NULL DEFAULT '', actor TEXT NOT NULL DEFAULT '',
  ts TEXT NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS metrics_daily (
  openid TEXT NOT NULL, date TEXT NOT NULL, judged INTEGER NOT NULL DEFAULT 0,
  accepted INTEGER NOT NULL DEFAULT 0, returned INTEGER NOT NULL DEFAULT 0,
  escalated INTEGER NOT NULL DEFAULT 0, auto_missed INTEGER NOT NULL DEFAULT 0,
  checklist_json TEXT NOT NULL DEFAULT '{}', PRIMARY KEY(openid, date)
);
CREATE TABLE IF NOT EXISTS calibration_segments (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  segment_id INTEGER NOT NULL, expected TEXT NOT NULL DEFAULT '',
  note TEXT NOT NULL DEFAULT '', ts TEXT NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS calibration_results (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  openid TEXT NOT NULL DEFAULT '', segment_id INTEGER NOT NULL, verdict TEXT NOT NULL DEFAULT '',
  correct INTEGER NOT NULL DEFAULT 0, ts TEXT NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS message_log (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  book_id INTEGER NOT NULL DEFAULT 0, segment_id INTEGER NOT NULL DEFAULT 0,
  to_openid TEXT NOT NULL DEFAULT '', kind TEXT NOT NULL DEFAULT '',
  payload TEXT NOT NULL DEFAULT '', ts TEXT NOT NULL DEFAULT ''
);
"""


class TransError(Exception):
    """Bad request / business rule violation; the HTTP layer maps it to 400."""

    def __init__(self, message: str, *, code: str = "bad_request"):
        super().__init__(message)
        self.code = code


# ------------------------------------------------------------------ paths / db


def db_path(home: Path | str) -> Path:
    return Path(home).joinpath(*DB_SUBDIR)


def work_dir(home: Path | str) -> Path:
    return Path(home).joinpath(*WORK_SUBDIR)


def _now() -> str:
    return _dt.datetime.now().astimezone().isoformat(timespec="seconds")


def _today() -> str:
    return _dt.datetime.now().astimezone().strftime("%Y-%m-%d")


def connect(home: Path | str) -> sqlite3.Connection:
    path = db_path(home)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA busy_timeout=30000")
    conn.executescript(SCHEMA)
    _migrate_checks_nullable(conn)
    return conn


def _migrate_checks_nullable(conn: sqlite3.Connection) -> None:
    """checks.ok 允许 NULL（不可判定）：旧库由 hermes 版建表为 NOT NULL，这里重建一次。"""
    cols = conn.execute("PRAGMA table_info(checks)").fetchall()
    ok_col = next((c for c in cols if c["name"] == "ok"), None)
    if not ok_col or not int(ok_col["notnull"] or 0):
        return
    conn.executescript(
        "ALTER TABLE checks RENAME TO checks_old;"
        "CREATE TABLE checks ("
        "  id INTEGER PRIMARY KEY AUTOINCREMENT,"
        "  segment_id INTEGER NOT NULL, candidate_id INTEGER NOT NULL,"
        "  kind TEXT NOT NULL, ok INTEGER, detail TEXT NOT NULL DEFAULT '',"
        "  ts TEXT NOT NULL DEFAULT ''"
        ");"
        "INSERT INTO checks(id, segment_id, candidate_id, kind, ok, detail, ts)"
        "  SELECT id, segment_id, candidate_id, kind, ok, detail, ts FROM checks_old;"
        "DROP TABLE checks_old;"
    )
    conn.execute("CREATE INDEX IF NOT EXISTS ix_checks_cand ON checks(candidate_id)")


def _dump(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False)


def _load(raw: str, default: Any) -> Any:
    try:
        return json.loads(raw) if raw else default
    except (TypeError, ValueError):
        return default


# ------------------------------------------------------------------ config / costs


def _cfg(engine, *keys: str, default: Any = None) -> Any:
    engine.kb  # loading the kb plugin registers danta_plugin_kb in sys.modules
    from danta_plugin_kb.config import cfg_get  # noqa: PLC0415

    return cfg_get(engine.config, *keys, default=default)


def translate_config(engine) -> dict[str, Any]:
    node = _cfg(engine, "worksheet", "translate", default={}) or {}
    node = dict(node) if isinstance(node, dict) else {}
    out = {
        "model": str(node.get("model") or "deepseek-chat"),
        "base_url": str(node.get("base_url") or "https://api.deepseek.com/v1"),
        "api_key": str(node.get("api_key") or ""),
        "temperature": float(node.get("temperature") or 0.3),
        "max_tokens": int(node.get("max_tokens") or 8000),
        "segment_chars": int(node.get("segment_chars") or DEFAULT_SEGMENT_CHARS),
        "daily_cost_cny": float(node.get("daily_cost_cny") or DEFAULT_DAILY_COST_CNY),
        "price_in": float(node.get("price_in") or DEFAULT_PRICE_IN),
        "price_out": float(node.get("price_out") or DEFAULT_PRICE_OUT),
        "max_rework": int(node.get("max_rework") or 2),
        "trial_max_segments": int(node.get("trial_max_segments") or 24),
    }
    if not out["api_key"]:
        out["api_key"] = os.environ.get("DEEPSEEK_API_KEY", "")
    if not out["api_key"]:
        out["api_key"] = _env_key(engine.home, "DEEPSEEK_API_KEY")
    return out


def _env_key(home: Path | str, name: str) -> str:
    path = Path(home) / ".env"
    try:
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            if key.strip() == name:
                return value.strip().strip('"').strip("'")
    except OSError:
        pass
    return ""


def cost_today(conn: sqlite3.Connection) -> float:
    row = conn.execute(
        "SELECT COALESCE(SUM(cost_cny),0) FROM candidates WHERE substr(created_at,1,10)=?",
        (_today(),),
    ).fetchone()
    return float(row[0] or 0)


# ------------------------------------------------------------------ text helpers


_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z“‘\"'(])")
_NUM_RE = re.compile(r"\d+(?:[.,]\d+)*")
_HEADING_RE = re.compile(
    r"^\s*(?:第[一二三四五六七八九十百零〇\d]+[章节]|Chapter\s+\w+|Part\s+\w+|Introduction|Preface|Epilogue|Conclusion|Notes|Index|Appendix)\b.*$",
    re.IGNORECASE,
)


def _norm_space(text: str) -> str:
    text = text.replace("\u00ad", "").replace("\ufeff", "")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def split_sentences(text: str) -> list[str]:
    text = _norm_space(text)
    parts: list[str] = []
    for para in text.split("\n\n"):
        para = para.strip()
        if not para:
            continue
        parts.extend(s.strip() for s in _SENT_SPLIT.split(para) if s.strip())
    return parts


def seg_text(text: str, target: int = DEFAULT_SEGMENT_CHARS) -> list[str]:
    """Pack sentences into ≈target-char segments, keeping paragraph breaks as boundaries."""
    out: list[str] = []
    buf: list[str] = []
    size = 0
    for para in _norm_space(text).split("\n\n"):
        para = para.strip()
        if not para:
            continue
        if len(para) > target * 1.5:
            for sent in split_sentences(para):
                if size + len(sent) > target and buf:
                    out.append("\n".join(buf))
                    buf, size = [], 0
                buf.append(sent)
                size += len(sent)
        else:
            if size + len(para) > target and buf:
                out.append("\n".join(buf))
                buf, size = [], 0
            buf.append(para)
            size += len(para)
    if buf:
        out.append("\n".join(buf))
    return [s for s in out if len(s) >= 20]


def risk_flags(src: str, terms: Iterable[sqlite3.Row]) -> list[str]:
    flags: list[str] = []
    chars = max(len(src), 1)
    hits = [t for t in terms if t["src"] and t["src"].lower() in src.lower()]
    density = sum(len(t["src"]) for t in hits) / chars
    if density > 0.08:
        flags.append(f"术语密度 {density * 100:.0f}%")
    nums = _NUM_RE.findall(src)
    if len(nums) >= 3:
        flags.append(f"数字 {len(nums)} 个")
    if any(len(s) > 400 for s in split_sentences(src)):
        flags.append("超长句")
    if re.search(r"(Figure|Table|图|表)\s*\d", src):
        flags.append("含图表引用")
    return flags


# ------------------------------------------------------------------ LLM


def _chat(cfg: dict[str, Any], messages: list[dict[str, str]], *,
          temperature: float | None = None) -> tuple[str, dict[str, int]]:
    """One OpenAI-compatible chat call; returns (text, usage). Raises TransError on failure."""
    import urllib.error
    import urllib.request

    base = cfg["base_url"].rstrip("/")
    if not base.endswith("/chat/completions"):
        base += "/chat/completions"
    body: dict[str, Any] = {
        "model": cfg["model"],
        "messages": messages,
        "temperature": cfg["temperature"] if temperature is None else temperature,
        "max_tokens": cfg["max_tokens"],
        "stream": False,
    }
    data = json.dumps(body, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        base, data=data,
        headers={"Content-Type": "application/json",
                 "Authorization": "Bearer " + cfg["api_key"]},
    )
    last: Exception | None = None
    for _attempt in range(2):
        try:
            with urllib.request.urlopen(req, timeout=240) as resp:
                payload = json.loads(resp.read().decode("utf-8", "replace"))
            choice = (payload.get("choices") or [{}])[0]
            text = ((choice.get("message") or {}).get("content") or "").strip()
            if not text:
                raise TransError("模型返回空文本", code="llm")
            usage = payload.get("usage") or {}
            return text, {
                "prompt": int(usage.get("prompt_tokens") or 0),
                "completion": int(usage.get("completion_tokens") or 0),
            }
        except TransError:
            raise
        except Exception as exc:  # noqa: BLE001 - retry once, then surface
            last = exc
            time.sleep(1.5)
    raise TransError(f"LLM 调用失败：{last}", code="llm")


def _price(cfg: dict[str, Any], usage: dict[str, int]) -> float:
    return (usage["prompt"] / 1_000_000) * cfg["price_in"] + \
           (usage["completion"] / 1_000_000) * cfg["price_out"]


def _check_budget(engine, conn: sqlite3.Connection) -> None:
    cfg = translate_config(engine)
    spent = cost_today(conn)
    if spent >= cfg["daily_cost_cny"]:
        raise TransError(
            f"今日翻译成本 {spent:.2f} 元已达上限 {cfg['daily_cost_cny']:.2f} 元",
            code="budget",
        )


# ------------------------------------------------------------------ prompts


PROFILE_HINT = {
    "rigorous": "读者是研究者：术语严格、句子完整、保留原文限定语与论证层次，不要口语化。",
    "popular": "读者是普通成年读者：中文通顺自然、少欧化长句，难懂的概念可略作解释但不加内容。",
    "author": "读者要给作者本人核对：贴近原文句法、保留作者语气与修辞，宁可略生硬也不改写。",
}
TERMS_PROMPT = """你是图书翻译项目的术语抽取员。下面是一本英文书若干章节的节选。
请抽出需要全书统一译法的专名、术语、机构名、地名、历史概念（人名、普通名词不要）。
只输出 JSON 数组，每项 {"src": "英文原文", "dst": "建议中文译名", "note": "一句话说明"}。
最多 60 项；同一词不要重复。"""

TRANSLATE_PROMPT = """你是职业图书译者，把英文书稿译成简体中文。读者档位要求：{profile}
必须遵守的验收标准：术语守表；数字/单位/日期与原文一致；不漏译不多译；指代对象正确；
专名前后一致；用词前后一致；无语法错句；保留原文限定语（only/even/almost 等不能吞）。
{glossary}
{constraint}
只输出译文正文：不要标题、不要解释、不要 Markdown 围栏、不要「以下是译文」。"""

ALT_PROMPT = """你是职业图书译者。请为下面这段英文给出另一种中文译法（候选 {no}），
要与常见译法有实质差别（句式、词序或措辞层面），但仍遵守术语表与读者档位。
第一行只输出「差异：<不超过 60 字、说明与常规译法的实质不同点>」，空一行后输出译文正文。
不要 Markdown 围栏。"""


def _glossary_block(terms: list[sqlite3.Row]) -> str:
    approved = [t for t in terms if t["status"] == "approved" and t["dst"]]
    if not approved:
        return ""
    lines = ["术语表（必须遵守）："]
    for t in approved[:200]:
        lines.append(f"- {t['src']} => {t['dst']}")
    return "\n".join(lines)


def _parse_alt(text: str) -> tuple[str, str]:
    diff = ""
    lines = text.splitlines()
    for i, line in enumerate(lines[:3]):
        m = re.match(r"^\s*(?:差异|DIFF)\s*[:：]\s*(.*)$", line)
        if m:
            diff = m.group(1).strip()
            lines = lines[i + 1:]
            break
    body = "\n".join(lines).strip()
    body = re.sub(r"^```[a-zA-Z]*\s*", "", body)
    body = re.sub(r"\s*```$", "", body).strip()
    return body, diff


# ------------------------------------------------------------------ checks


def calculate_checks(src: str, dst: str, terms: list[sqlite3.Row]) -> list[dict[str, Any]]:
    """Five deterministic checks from the design; no LLM involved."""
    checks: list[dict[str, Any]] = []
    approved = [t for t in terms if t["status"] == "approved" and t["dst"]]
    if approved:
        relevant = [t for t in approved if t["src"].lower() in src.lower()]
        if relevant:
            hit = sum(1 for t in relevant if t["dst"] in dst)
            ratio = hit / len(relevant)
            missing = [t["src"] for t in relevant if t["dst"] not in dst][:6]
            checks.append({"kind": "term", "label": "术语", "ok": ratio >= 0.95,
                           "detail": f"{hit}/{len(relevant)} 命中" +
                                     (f"，缺 {', '.join(missing)}" if missing else "")})
        else:
            checks.append({"kind": "term", "label": "术语", "ok": True, "detail": "本段无术语"})
    else:
        checks.append({"kind": "term", "label": "术语", "ok": None, "detail": "无已批准术语"})
    src_nums = _NUM_RE.findall(src)
    if src_nums:
        missing_nums = [n for n in src_nums if n not in dst]
        checks.append({"kind": "number", "label": "数字", "ok": not missing_nums,
                       "detail": f"缺 {', '.join(missing_nums[:6])}" if missing_nums
                                 else f"{len(src_nums)} 个数字齐全"})
    else:
        checks.append({"kind": "number", "label": "数字", "ok": True, "detail": "原文无数字"})
    s_sent = max(len(split_sentences(src)), 1)
    d_sent = max(len(re.findall(r"[。！？!?…]+", dst)), 1)
    ratio = d_sent / s_sent
    checks.append({"kind": "coverage", "label": "覆盖", "ok": 0.8 <= ratio <= 1.35,
                   "detail": f"原 {s_sent} 句 / 译 {d_sent} 句（{ratio:.2f}）"})
    names = [t for t in approved if t["src"][:1].isupper() and t["src"].lower() in src.lower()]
    if names:
        bad = [t["src"] for t in names if t["dst"] not in dst]
        checks.append({"kind": "name", "label": "专名", "ok": not bad,
                       "detail": "缺 " + ", ".join(bad[:5]) if bad else "一致"})
    else:
        checks.append({"kind": "name", "label": "专名", "ok": None, "detail": "无可核对的专名"})
    runs = re.findall(r"[A-Za-z][A-Za-z ,.;'\"-]{7,}", src)
    leftovers = [r.strip() for r in runs if r.strip() in dst]
    length_ratio = len(dst) / max(len(src), 1)
    ok = not leftovers and 0.25 <= length_ratio <= 2.2
    checks.append({"kind": "leftover", "label": "残留/长度", "ok": ok,
                   "detail": (f"残留 {len(leftovers)} 处" if leftovers else "无残留") +
                             f"；长度比 {length_ratio:.2f}"})
    return checks


def _check_rows(conn: sqlite3.Connection, candidate_id: int, checks: list[dict[str, Any]]) -> None:
    ts = _now()
    for c in checks:
        ok = c["ok"]
        conn.execute(
            "INSERT INTO checks (segment_id, candidate_id, kind, ok, detail, ts) "
            "VALUES (?,?,?,?,?,?)",
            (0, candidate_id, c["kind"],
             None if ok is None else (1 if ok else 0), c["detail"], ts),
        )


def _checks_for(conn: sqlite3.Connection) -> dict[int, list[dict[str, Any]]]:
    """checks rows grouped by candidate_id."""
    out: dict[int, list[dict[str, Any]]] = {}
    for row in conn.execute("SELECT * FROM checks ORDER BY id"):
        out.setdefault(int(row["candidate_id"]), []).append({
            "kind": row["kind"],
            "ok": None if row["ok"] is None else bool(row["ok"]),
            "detail": row["detail"],
        })
    return out


# ------------------------------------------------------------------ book / chapter reads


def _book(conn: sqlite3.Connection, book_id: int) -> sqlite3.Row:
    row = conn.execute("SELECT * FROM books WHERE id=?", (book_id,)).fetchone()
    if row is None:
        raise TransError(f"没有这本书：{book_id}", code="not_found")
    return row


def _chapter_list(conn: sqlite3.Connection, book_id: int) -> list[dict[str, Any]]:
    book = conn.execute("SELECT reader_profile FROM books WHERE id=?", (book_id,)).fetchone()
    profile = (book["reader_profile"] if book else "") or "popular"
    rows = conn.execute(
        "SELECT idx, title, action, merge_into, chars, substr(src_text,1,80) AS src_head, "
        "substr(src_text,1,80) AS head FROM chapters WHERE book_id=? ORDER BY idx", (book_id,),
    ).fetchall()
    out = []
    for row in rows:
        item = dict(row)
        item.pop("head", None)
        item["reader_profile"] = profile
        out.append(item)
    return out


def _segment_stats(conn: sqlite3.Connection, book_id: int) -> dict[str, int]:
    out = {"total": 0, "pool": 0, "claimed": 0, "returned": 0, "accepted": 0,
           "escalated": 0, "frozen": 0, "skipped": 0}
    for row in conn.execute(
            "SELECT status, COUNT(*) n FROM segments WHERE book_id=? GROUP BY status", (book_id,)):
        out["total"] += int(row["n"])
        if row["status"] in out:
            out[row["status"]] = int(row["n"])
    return out


def book_cost(conn: sqlite3.Connection, book_id: int) -> float:
    row = conn.execute(
        "SELECT COALESCE(SUM(cost_cny),0) FROM candidates c JOIN segments s ON s.id=c.segment_id "
        "WHERE s.book_id=?", (book_id,),
    ).fetchone()
    return float(row[0] or 0)


def books(engine) -> dict[str, Any]:
    conn = connect(engine.home)
    try:
        cfg = translate_config(engine)
        rows = conn.execute("SELECT * FROM books ORDER BY updated_at DESC").fetchall()
        out = []
        for b in rows:
            stats = _segment_stats(conn, int(b["id"]))
            out.append({
                "id": int(b["id"]), "title": b["title"], "status": b["status"],
                "reader_profile": b["reader_profile"],
                "chapter_total": int(b["chapter_total"] or 0),
                "segment_total": int(b["segment_total"] or 0),
                "segment_stats": stats, "cost": book_cost(conn, int(b["id"])),
                "updated_at": b["updated_at"],
            })
        return {"ok": True, "books": out, "cost_today": cost_today(conn),
                "daily_cost_cny": cfg["daily_cost_cny"]}
    finally:
        conn.close()


def book_detail(engine, book_id: int) -> dict[str, Any]:
    conn = connect(engine.home)
    try:
        b = _book(conn, book_id)
        trial = conn.execute(
            "SELECT * FROM trial_reviews WHERE book_id=? ORDER BY id DESC LIMIT 1", (book_id,),
        ).fetchone()
        return {
            "ok": True,
            "book": {k: b[k] for k in b.keys()},
            "chapters": _chapter_list(conn, book_id),
            "stats": _segment_stats(conn, book_id),
            "trial": ({k: trial[k] for k in trial.keys()} if trial else None),
            "cost": book_cost(conn, book_id),
        }
    finally:
        conn.close()


# ------------------------------------------------------------------ outline / owner


def set_owner(engine, book_id: int, openid: str) -> dict[str, Any]:
    openid = (openid or "").strip().lower()
    if openid and not re.fullmatch(r"[0-9a-f]{32}", openid):
        raise TransError("openid 要是 32 位十六进制", code="bad_request")
    conn = connect(engine.home)
    try:
        _book(conn, book_id)
        conn.execute("UPDATE books SET owner_openid=?, updated_at=? WHERE id=?",
                     (openid, _now(), book_id))
        conn.commit()
        return {"ok": True, "message": "负责人已更新" if openid else "已清空负责人",
                "owner_openid": openid}
    finally:
        conn.close()


def save_outline(engine, book_id: int, chapters: list[dict[str, Any]],
                 order: list[int] | None) -> dict[str, Any]:
    conn = connect(engine.home)
    try:
        book = _book(conn, book_id)
        current = {int(r["idx"]): int(r["id"]) for r in conn.execute(
            "SELECT id, idx FROM chapters WHERE book_id=?", (book_id,))}
        wanted = {int(c.get("idx")) for c in chapters if c.get("idx") is not None}
        if not wanted or not wanted <= set(current):
            raise TransError("章节列表与书不一致，刷新后重试", code="bad_request")
        order = [int(i) for i in (order or []) if int(i) in current]
        order += [i for i in sorted(current) if i not in order]
        mapping = {old: new + 1 for new, old in enumerate(order)}
        # Two-phase renumbering. Writing the new idx values in one pass collides with
        # UNIQUE(book_id, idx) whenever a chapter moves backwards (new idx 1 while the old
        # idx 1 row still exists). Shift everything far away first, then write the targets.
        conn.execute("UPDATE chapters SET idx = idx + 1000000 WHERE book_id=?", (book_id,))
        profiles = set()
        changed = 0
        ts = _now()
        for c in chapters:
            old = int(c.get("idx"))
            new = mapping.get(old, old)
            title = str(c.get("title") or "").strip()
            action = str(c.get("action") or "translate")
            if action not in ("translate", "skip", "merge"):
                raise TransError(f"章节动作只能是 translate/skip/merge：{action}")
            merge_into = int(c.get("merge_into") or 0)
            merge_into = mapping.get(merge_into, merge_into)
            profile = str(c.get("reader_profile") or "")
            if profile in PROFILE_LABEL:
                profiles.add(profile)
            cur = conn.execute("SELECT title, action, merge_into FROM chapters WHERE id=?",
                               (current[old],)).fetchone()
            if cur is None:
                continue
            if (cur["title"], cur["action"], cur["merge_into"]) != (title, action, merge_into) or new != old:
                changed += 1
            conn.execute(
                "UPDATE chapters SET idx=?, title=?, action=?, merge_into=? WHERE id=?",
                (new, title, action, merge_into, current[old]),
            )
        note = ""
        if len(profiles) == 1:
            conn.execute("UPDATE books SET reader_profile=? WHERE id=?", (profiles.pop(), book_id))
        elif len(profiles) > 1:
            note = "各章档位不一致，已保留书级档位"
        conn.execute("UPDATE books SET updated_at=?, chapter_total=? WHERE id=?",
                     (ts, len(current), book_id))
        conn.commit()
        return {"ok": True, "changed": changed, "message": "目录已保存", "note": note}
    finally:
        conn.close()


# ------------------------------------------------------------------ terms


def list_terms(engine, book_id: int) -> dict[str, Any]:
    conn = connect(engine.home)
    try:
        _book(conn, book_id)
        rows = [dict(r) for r in conn.execute(
            "SELECT * FROM terms WHERE book_id=? ORDER BY status, id", (book_id,))]
        counts = {"pending": 0, "approved": 0, "rejected": 0}
        for r in rows:
            counts[r["status"]] = counts.get(r["status"], 0) + 1
        return {"ok": True, "terms": rows, "counts": counts}
    finally:
        conn.close()


def extract_terms(engine, book_id: int) -> dict[str, Any]:
    conn = connect(engine.home)
    try:
        _book(conn, book_id)
        cfg = translate_config(engine)
        if not cfg["api_key"]:
            raise TransError("没有 DeepSeek API key（config worksheet.translate.api_key 或 .env）",
                             code="config")
        _check_budget(engine, conn)
        chapters = conn.execute(
            "SELECT title, src_text FROM chapters WHERE book_id=? AND action='translate' "
            "ORDER BY chars DESC LIMIT 3", (book_id,)).fetchall()
        if not chapters:
            raise TransError("没有可抽取的翻译章节", code="bad_request")
        sample_parts = []
        budget = 40000
        for ch in chapters:
            text = ch["src_text"][:budget]
            sample_parts.append(f"## {ch['title']}\n{text}")
            budget -= len(text)
            if budget <= 0:
                break
        msgs = [{"role": "system", "content": TERMS_PROMPT},
                {"role": "user", "content": "\n\n".join(sample_parts)}]
        text, usage = _chat(cfg, msgs, temperature=0.2)
        data = _json_array(text)
        added = 0
        ts = _now()
        for item in data[:80]:
            src = str(item.get("src") or "").strip()
            dst = str(item.get("dst") or "").strip()
            note = str(item.get("note") or "").strip()
            if not src or not dst or len(src) > 80:
                continue
            cur = conn.execute("SELECT id FROM terms WHERE book_id=? AND src=?", (book_id, src))
            if cur.fetchone():
                continue
            conn.execute(
                "INSERT INTO terms (book_id, src, dst, status, note, actor, ts) "
                "VALUES (?,?,?,?,?,?,?)",
                (book_id, src, dst, "pending", note, "AI", ts),
            )
            added += 1
        conn.execute("UPDATE books SET updated_at=? WHERE id=?", (ts, book_id))
        conn.commit()
        cost = _price(cfg, usage)
        return {"ok": True, "count": added, "cost": cost,
                "message": f"抽出 {added} 条待审术语（{cost:.3f} 元）" if added else "没有新增术语"}
    finally:
        conn.close()


def _json_array(text: str) -> list[dict[str, Any]]:
    text = text.strip()
    m = re.search(r"\[[\s\S]*\]", text)
    raw = m.group(0) if m else text
    try:
        data = json.loads(raw)
    except ValueError:
        return []
    return [d for d in data if isinstance(d, dict)] if isinstance(data, list) else []


def update_term(engine, term_id: int, action: str, dst: str = "", note: str = "") -> dict[str, Any]:
    conn = connect(engine.home)
    try:
        row = conn.execute("SELECT * FROM terms WHERE id=?", (term_id,)).fetchone()
        if row is None:
            raise TransError(f"没有术语 {term_id}", code="not_found")
        ts = _now()
        if action == "approve":
            if not str(row["dst"] or "").strip():
                raise TransError("译名为空的术语不能通过", code="bad_request")
            conn.execute("UPDATE terms SET status='approved', actor=?, ts=? WHERE id=?",
                         ("负责人", ts, term_id))
            msg = "已通过"
        elif action == "reject":
            conn.execute("UPDATE terms SET status='rejected', note=?, actor=?, ts=? WHERE id=?",
                         ((note or row["note"]), "负责人", ts, term_id))
            msg = "已驳回"
        elif action == "edit":
            dst = (dst or "").strip()
            if not dst:
                raise TransError("新译名不能为空", code="bad_request")
            conn.execute("UPDATE terms SET dst=?, status='pending', actor=?, ts=? WHERE id=?",
                         (dst, "负责人", ts, term_id))
            msg = "译名已改"
        else:
            raise TransError("action 只能是 approve / reject / edit")
        conn.execute("UPDATE books SET updated_at=? WHERE id=?", (ts, row["book_id"]))
        conn.commit()
        return {"ok": True, "message": msg}
    finally:
        conn.close()


# ------------------------------------------------------------------ segmentation / generation


def _terms_for(conn: sqlite3.Connection, book_id: int) -> list[sqlite3.Row]:
    return conn.execute("SELECT * FROM terms WHERE book_id=? ORDER BY id", (book_id,)).fetchall()


def ensure_segments(engine, conn: sqlite3.Connection, chapter: sqlite3.Row) -> int:
    have = conn.execute("SELECT COUNT(*) FROM segments WHERE chapter_id=?",
                        (chapter["id"],)).fetchone()[0]
    if have:
        return int(have)
    cfg = translate_config(engine)
    terms = _terms_for(conn, int(chapter["book_id"]))
    pieces = seg_text(chapter["src_text"], cfg["segment_chars"])
    ts = _now()
    for i, src in enumerate(pieces, 1):
        flags = risk_flags(src, terms)
        conn.execute(
            "INSERT INTO segments (book_id, chapter_id, idx, src_text, chars, risk, risk_flags, "
            "status, updated_at) VALUES (?,?,?,?,?,?,?,?,?)",
            (chapter["book_id"], chapter["id"], i, src, len(src), 1 if flags else 0,
             _dump(flags), "pool", ts),
        )
    conn.commit()
    return len(pieces)


def _current_gen(conn: sqlite3.Connection, segment_id: int) -> int:
    row = conn.execute("SELECT COALESCE(MAX(gen),0) FROM candidates WHERE segment_id=?",
                       (segment_id,)).fetchone()
    return int(row[0] or 0)


def generate_segment(engine, conn: sqlite3.Connection, segment_id: int, *,
                     constraint: str = "") -> dict[str, Any]:
    cfg = translate_config(engine)
    if not cfg["api_key"]:
        raise TransError("没有 DeepSeek API key（config worksheet.translate.api_key 或 .env）",
                         code="config")
    _check_budget(engine, conn)
    seg = conn.execute("SELECT * FROM segments WHERE id=?", (segment_id,)).fetchone()
    if seg is None:
        raise TransError(f"没有段 {segment_id}", code="not_found")
    book = _book(conn, int(seg["book_id"]))
    terms = _terms_for(conn, int(seg["book_id"]))
    gen = _current_gen(conn, segment_id) + 1
    profile = PROFILE_HINT.get(book["reader_profile"], PROFILE_HINT["popular"])
    glossary = _glossary_block(terms)
    constraint_block = f"负责人追加约束：{constraint}" if constraint else ""
    sys_msg = TRANSLATE_PROMPT.format(profile=profile, glossary=glossary,
                                      constraint=constraint_block)
    user = f"原文：\n{seg['src_text']}"
    n = 3 if int(seg["risk"] or 0) else 1
    ts = _now()
    made = 0
    errors: list[str] = []
    for no in range(1, n + 1):
        if no == 1:
            messages = [{"role": "system", "content": sys_msg},
                        {"role": "user", "content": user}]
            temp = cfg["temperature"]
            parse_alt = False
        else:
            messages = [{"role": "system", "content": sys_msg + "\n\n" + ALT_PROMPT.format(no=no)},
                        {"role": "user", "content": user}]
            temp = min(0.3 + 0.2 * no, 0.9)
            parse_alt = True
        try:
            text, usage = _chat(cfg, messages, temperature=temp)
        except TransError as exc:
            errors.append(f"候选{no}: {exc}")
            continue
        diff = ""
        if parse_alt:
            text, diff = _parse_alt(text)
        checks = calculate_checks(seg["src_text"], text, terms)
        cost = _price(cfg, usage)
        cur = conn.execute(
            "INSERT INTO candidates (segment_id, no, gen, text, diff, selfcheck_json, model, "
            "cost_cny, created_at) VALUES (?,?,?,?,?,?,?,?,?)",
            (segment_id, no, gen, text, diff,
             _dump({"checks": checks, "usage": usage}), cfg["model"], cost, ts),
        )
        _check_rows(conn, int(cur.lastrowid), checks)
        made += 1
        if cost > 0:
            conn.execute("UPDATE books SET updated_at=? WHERE id=?", (ts, seg["book_id"]))
    conn.commit()
    if not made:
        raise TransError("候选全部生成失败：" + "；".join(errors[:2]), code="llm")
    return {"ok": True, "gen": gen, "made": made, "errors": errors,
            "message": f"第 {gen} 代 {made} 个候选"}


# ------------------------------------------------------------------ trial


def trial_start(engine, book_id: int) -> dict[str, Any]:
    conn = connect(engine.home)
    try:
        book = _book(conn, book_id)
        if not str(book["owner_openid"] or "").strip():
            raise TransError("先指定负责人，再起试译", code="bad_request")
        chapter = conn.execute(
            "SELECT * FROM chapters WHERE book_id=? AND action='translate' ORDER BY idx LIMIT 1",
            (book_id,)).fetchone()
        if chapter is None:
            raise TransError("没有可翻译的章节", code="bad_request")
        n = ensure_segments(engine, conn, chapter)
        segments = conn.execute("SELECT id FROM segments WHERE chapter_id=? ORDER BY idx",
                                (chapter["id"],)).fetchall()
        cfg = translate_config(engine)
        targets = [int(s["id"]) for s in segments][:cfg["trial_max_segments"]]
        generated = 0
        errors: list[str] = []
        for sid in targets:
            try:
                result = generate_segment(engine, conn, sid)
                generated += 1 if result.get("made") else 0
            except TransError as exc:
                errors.append(f"段 {sid}: {exc}")
                if exc.code in ("budget", "config", "llm"):
                    break
        ts = _now()
        conn.execute("UPDATE books SET status='trial', segment_total=?, updated_at=? WHERE id=?",
                     (_segment_stats(conn, book_id)["total"] or n, ts, book_id))
        conn.commit()
        return {"ok": True, "chapter": int(chapter["idx"]), "segments": len(targets),
                "generated": generated, "errors": errors,
                "message": f"第 {chapter['idx']} 章 {len(targets)} 段，生成 {generated} 段候选"}
    finally:
        conn.close()


def trial_review(engine, book_id: int, verdict: str, note: str = "") -> dict[str, Any]:
    if verdict not in ("ok", "reject"):
        raise TransError("verdict 只能是 ok / reject")
    conn = connect(engine.home)
    try:
        book = _book(conn, book_id)
        chapter = conn.execute(
            "SELECT id, idx FROM chapters WHERE book_id=? AND action='translate' ORDER BY idx LIMIT 1",
            (book_id,)).fetchone()
        if chapter is None:
            raise TransError("没有试译章", code="bad_request")
        ts = _now()
        conn.execute(
            "INSERT INTO trial_reviews (book_id, chapter_id, verdict, note, actor, ts) "
            "VALUES (?,?,?,?,?,?)",
            (book_id, chapter["id"], verdict, note, book["owner_openid"], ts))
        status = "live" if verdict == "ok" else "draft"
        conn.execute("UPDATE books SET status=?, updated_at=? WHERE id=?", (status, ts, book_id))
        conn.commit()
        return {"ok": True, "status": status,
                "message": "试译通过，进入生产" if verdict == "ok" else "试译驳回，回到草稿"}
    finally:
        conn.close()


# ------------------------------------------------------------------ segment listing


def list_segments(engine, book_id: int, *, chapter: int = 0, status: str = "",
                  risk: int | None = None, limit: int = 200,
                  offset: int = 0) -> dict[str, Any]:
    conn = connect(engine.home)
    try:
        _book(conn, book_id)
        where = ["s.book_id=?"]
        args: list[Any] = [book_id]
        if chapter:
            where.append("ch.idx=?")
            args.append(int(chapter))
        if status:
            where.append("s.status=?")
            args.append(status)
        if risk is not None:
            where.append("s.risk=?")
            args.append(1 if risk else 0)
        matches = " AND ".join(where)
        # A fixed LIMIT with no total made the console look complete when it was not.
        total = int(conn.execute(
            "SELECT COUNT(*) FROM segments s JOIN chapters ch ON ch.id=s.chapter_id "
            "WHERE " + matches, args).fetchone()[0])
        sql = ("SELECT s.*, ch.idx AS chapter_idx, ch.title AS chapter_title "
               "FROM segments s JOIN chapters ch ON ch.id=s.chapter_id "
               "WHERE " + matches + " ORDER BY ch.idx, s.idx LIMIT ? OFFSET ?")
        args.append(max(1, min(int(limit), 500)))
        args.append(max(0, int(offset)))
        rows = conn.execute(sql, args).fetchall()
        checks = _checks_for(conn)
        cands: dict[int, list[dict[str, Any]]] = {}
        for c in conn.execute("SELECT * FROM candidates ORDER BY gen DESC, no"):
            cands.setdefault(int(c["segment_id"]), []).append({
                "id": int(c["id"]), "no": int(c["no"]), "gen": int(c["gen"]),
                "text": c["text"], "diff": c["diff"], "cost_cny": float(c["cost_cny"]),
                "checks": checks.get(int(c["id"]), []),
            })
        out = []
        for s in rows:
            allc = cands.get(int(s["id"]), [])
            latest_gen = max((c["gen"] for c in allc), default=0)
            current = [c for c in allc if c["gen"] == latest_gen]
            older: dict[int, int] = {}
            for c in allc:
                if c["gen"] != latest_gen:
                    older[c["gen"]] = older.get(c["gen"], 0) + 1
            out.append({
                "id": int(s["id"]), "idx": int(s["idx"]),
                "chapter_idx": int(s["chapter_idx"]), "chapter_title": s["chapter_title"],
                "src_text": s["src_text"], "chars": int(s["chars"]),
                "risk": bool(s["risk"]), "risk_flags": _load(s["risk_flags"], []),
                "status": s["status"], "claimed_by": s["claimed_by"],
                "accepted_candidate": int(s["accepted_candidate"] or 0),
                "rework_count": int(s["rework_count"] or 0),
                "candidates": current,
                "older_gens": [{"gen": g, "count": n} for g, n in sorted(older.items())],
            })
        return {"ok": True, "segments": out, "total": total, "offset": max(0, int(offset)),
                "stats": _segment_stats(conn, book_id)}
    finally:
        conn.close()


# ------------------------------------------------------------------ decisions


def decide(engine, segment_id: int, decision: str, constraint: str = "",
           who: str = "") -> dict[str, Any]:
    conn = connect(engine.home)
    try:
        seg = conn.execute("SELECT * FROM segments WHERE id=?", (segment_id,)).fetchone()
        if seg is None:
            raise TransError(f"没有段 {segment_id}", code="not_found")
        ts = _now()
        if decision == "adopt":
            try:
                no = int(str(constraint).strip())
            except ValueError:
                raise TransError("采纳要填候选编号", code="bad_request") from None
            gen = _current_gen(conn, segment_id)
            cand = conn.execute(
                "SELECT * FROM candidates WHERE segment_id=? AND gen=? AND no=?",
                (segment_id, gen, no)).fetchone()
            if cand is None:
                raise TransError(f"第 {gen} 代没有候选 {no}", code="not_found")
            conn.execute(
                "UPDATE segments SET status='accepted', accepted_candidate=?, accepted_text=?, "
                "updated_at=? WHERE id=?", (no, cand["text"], ts, segment_id))
            conn.execute(
                "INSERT INTO reviews (segment_id, candidate_id, worker_openid, decision, reason, "
                "checklist_json, ts) VALUES (?,?,?,?,?,?,?)",
                (segment_id, cand["id"], who or "负责人", "accept", "", "{}", ts))
            msg = f"已采纳候选 {no}"
        elif decision == "rework":
            if not (constraint or "").strip():
                raise TransError("重译要写约束", code="bad_request")
            cur = conn.execute("SELECT rework_count FROM segments WHERE id=?",
                               (segment_id,)).fetchone()
            count = int(cur["rework_count"] or 0) + 1
            conn.execute("UPDATE segments SET status='returned', rework_count=?, updated_at=? "
                         "WHERE id=?", (count, ts, segment_id))
            conn.execute(
                "INSERT INTO reviews (segment_id, candidate_id, worker_openid, decision, reason, "
                "checklist_json, ts) VALUES (?,?,?,?,?,?,?)",
                (segment_id, 0, who or "负责人", "return", constraint, "{}", ts))
            conn.commit()
            try:
                res = generate_segment(engine, conn, segment_id, constraint=constraint)
                msg = f"已退回并重译为第 {res['gen']} 代" if res.get("ok") else "已退回"
            except TransError as exc:
                msg = f"已退回；重译失败：{exc}"
            conn.commit()
        elif decision == "case":
            conn.execute(
                "INSERT INTO escalations (segment_id, by_openid, reason, decision, "
                "constraint_text, decided_by, decided_at, ts) VALUES (?,?,?,?,?,?,?,?)",
                (segment_id, who or "负责人", constraint, "case", constraint, who or "负责人", ts, ts))
            msg = "已存为案例"
        else:
            raise TransError("decision 只能是 adopt / rework / case")
        conn.commit()
        return {"ok": True, "message": msg}
    finally:
        conn.close()


# ------------------------------------------------------------------ metrics


def metrics(engine, days: int = 30) -> dict[str, Any]:
    days = max(1, min(int(days or 30), 365))
    conn = connect(engine.home)
    try:
        cutoff = (_dt.datetime.now().astimezone() - _dt.timedelta(days=days)).isoformat()
        people: dict[str, dict[str, Any]] = {}
        for r in conn.execute(
                "SELECT worker_openid, decision, checklist_json, ts FROM reviews WHERE ts>=?",
                (cutoff,)):
            who = r["worker_openid"] or "未知"
            p = people.setdefault(who, {"openid": who, "judged": 0, "accepted": 0,
                                        "returned": 0, "escalated": 0, "auto_missed": 0,
                                        "checklist": {}})
            p["judged"] += 1
            if r["decision"] == "accept":
                p["accepted"] += 1
            elif r["decision"] == "return":
                p["returned"] += 1
            for k, v in _load(r["checklist_json"], {}).items():
                p["checklist"][k] = int(p["checklist"].get(k, 0) + int(v or 0))
        for p in people.values():
            p["return_rate"] = (p["returned"] / p["judged"]) if p["judged"] else None
            p["auto_miss_rate"] = (p["auto_missed"] / p["accepted"]) if p["accepted"] else None
            p["alert"] = bool(p["judged"] >= 20 and (p["return_rate"] or 0) > 0.5)
        bk_rows = []
        for b in conn.execute("SELECT id, title, status FROM books ORDER BY id"):
            bk_rows.append({"id": int(b["id"]), "title": b["title"], "status": b["status"],
                            "stats": _segment_stats(conn, int(b["id"]))})
        cfg = translate_config(engine)
        return {"ok": True, "report": {
            "generated_at": _now(), "cost_today": cost_today(conn),
            "daily_cost_cny": cfg["daily_cost_cny"],
            "people": sorted(people.values(), key=lambda p: -p["judged"]),
            "books": bk_rows,
        }}
    finally:
        conn.close()


def calibration(engine, limit: int = 30) -> dict[str, Any]:
    conn = connect(engine.home)
    try:
        segs = []
        for r in conn.execute(
                "SELECT c.*, s.idx AS segment_idx, s.src_text FROM calibration_segments c "
                "JOIN segments s ON s.id=c.segment_id ORDER BY c.id DESC LIMIT ?",
                (max(1, min(int(limit or 30), 100)),)):
            segs.append({"id": int(r["id"]), "segment_id": int(r["segment_id"]),
                         "segment_idx": int(r["segment_idx"]),
                         "src_text": r["src_text"], "expected": r["expected"],
                         "note": r["note"], "ts": r["ts"], "status": "待校准"})
        results = [dict(r) for r in conn.execute(
            "SELECT * FROM calibration_results ORDER BY id DESC LIMIT ?",
            (max(1, min(int(limit or 30), 100)),))]
        for r in results:
            r["correct"] = bool(r["correct"])
        return {"ok": True, "segments": segs, "results": results}
    finally:
        conn.close()


# ------------------------------------------------------------------ people


def people(engine) -> dict[str, Any]:
    engine.kb  # loading the kb plugin registers danta_plugin_kb in sys.modules
    from danta_plugin_kb.config import cfg_get  # noqa: PLC0415

    names: dict[str, str] = {}
    for openid in (cfg_get(engine.config, "kb", "uploaders", default=[]) or []):
        oid = str(openid).strip().lower()
        if oid:
            names.setdefault(oid, oid[:8])
    owner = _cfg(engine, "trans", "owner_group", default="")
    conn = connect(engine.home)
    try:
        for r in conn.execute("SELECT DISTINCT owner_openid FROM books"):
            oid = str(r["owner_openid"] or "").strip().lower()
            if oid:
                names.setdefault(oid, oid[:8])
        for r in conn.execute("SELECT DISTINCT claimed_by FROM segments"):
            oid = str(r["claimed_by"] or "").strip().lower()
            if oid:
                names.setdefault(oid, oid[:8])
    finally:
        conn.close()
    return {"ok": True, "people": [{"openid": k, "name": v} for k, v in names.items()],
            "owner_group": owner}
