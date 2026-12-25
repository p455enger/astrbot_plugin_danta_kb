"""上传的书自动归集合：一次结构化 LLM 调用 + 确定性落库。

设计边界（2026-10-13 与操作者拍板）：

- 只归到**已经存在的正式集合**（`plugins.kb.classify_collections`，默认取库里那五个），
  一次只给**一个主类**，不新建集合、不贴多标签。
- 判定失败、置信度不够、或模型给回一个不在名单里的名字 —— 书**留在原地**（QQ 上传落
  `待整理`），由人在面板上改。自动分类不许猜。
- 打这次分类的痕迹写进 `docs.meta["classify"]`（谁定的、置信度、理由），落库动作交给
  `library.set_collection`（它知道向量按集合分片，改集合必须连向量一起搬）。

模块本身不 import 包 `__init__`（会成环），日志路径与 llm 对象都由调用方传进来。
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

from . import store

logger = logging.getLogger(__name__)

#: 默认只在这些集合里选。真正的名单来自 config（`classify_collections`），这里只是回落。
DEFAULT_CHOICES: tuple[str, ...] = ("哲学资料", "历史资料", "经典原著", "原始档案", "其它资料")

#: 置信度下限。低于它的书留在原地等人改 —— 这个数是保守起点，未在真机数据上标定。
DEFAULT_MIN_CONFIDENCE = 0.6

#: 喂给模型的正文开头长度（字符）。分类看标题+开头就够，整本既慢又贵。
EXCERPT_CHARS = 1200

#: 一本书最多读几个块来拼摘要。
EXCERPT_CHUNKS = 4


@dataclass
class Classification:
    """一次判定的结果。``ok`` 只说「模型这一趟跑通了」，不代表可以直接落库。"""

    collection: str = ""
    confidence: float = 0.0
    reason: str = ""
    model: str = ""
    ok: bool = False
    note: str = ""

    def as_dict(self) -> dict:
        return {"collection": self.collection, "confidence": round(self.confidence, 4),
                "reason": self.reason, "model": self.model, "ok": self.ok, "note": self.note}


INSTRUCTIONS = """你是书库的分类员。下面是这本书的书名、文件名和正文开头。

把它归到下面这些集合里的**恰好一个**，只允许照抄括号里的名字：

{catalog}

只输出一个 JSON 对象，不要输出 JSON 之外的任何字：
{{"collection": "<上面其中一个集合名，原样照抄>", "confidence": <0 到 1 之间的小数>, "reason": "<一句话，说明凭什么这么归>"}}

规则：
- 判断不了、材料太少、或者这些集合都不合适时：collection 给空字符串 ""，confidence 给 0。
- 不要发明新的集合名，不要给多个候选。
- confidence 反映的是「这本书明显属于这一类」的把握，不是「随便挑一个也差不多」的把握。
"""


def _choices_from(config: dict | None) -> tuple[str, ...]:
    raw = (config or {}).get("classify_collections")
    if isinstance(raw, str):
        items = [part.strip() for part in raw.replace("，", ",").split(",")]
    elif isinstance(raw, (list, tuple)):
        items = [str(part).strip() for part in raw]
    else:
        items = []
    items = [item for item in items if item]
    return tuple(items) or DEFAULT_CHOICES


def _catalog(conn, choices: Sequence[str]) -> str:
    """把集合名单连同库里的描述一起给模型。

    描述是操作者自己写的（面板上那份），比在这里另写一套定义更可信：模型照它判，
    以后改 descriptions 就等于改分类标准，不用动代码。
    """
    lines: list[str] = []
    for name in choices:
        try:
            row = conn.execute("SELECT description FROM collections WHERE name = ?",
                               (name,)).fetchone()
            desc = str(row["description"] or "").strip() if row is not None else ""
        except Exception:  # noqa: BLE001 — 描述读不到不该让分类跑不成
            desc = ""
        lines.append(f"- {name}：{desc}" if desc else f"- {name}")
    return "\n".join(lines)


def excerpt(conn, doc_id: int, *, limit: int = EXCERPT_CHARS) -> str:
    """正文开头，按块顺序拼到 ``limit`` 字。"""
    parts: list[str] = []
    total = 0
    try:
        rows = conn.execute(
            "SELECT text FROM chunks WHERE doc_id = ? ORDER BY ordinal LIMIT ?",
            (int(doc_id), EXCERPT_CHUNKS)).fetchall()
    except Exception:  # noqa: BLE001
        return ""
    for row in rows:
        body = str(row["text"] or "").strip()
        if not body:
            continue
        parts.append(body)
        total += len(body)
        if total >= limit:
            break
    return "\n".join(parts)[:limit]


def _structured(llm, *, instructions: str, payload: str, max_tokens: int = 300) -> tuple[Any, str]:
    """一次结构化调用。(解析结果或 None, 模型名)。永不抛：跑不成就当没判定。"""
    result = llm.complete_structured(
        instructions=instructions, input=[{"type": "text", "text": payload}],
        system_prompt="你只输出 JSON。", json_mode=True, temperature=0.0, max_tokens=max_tokens)
    parsed = getattr(result, "parsed", None)
    if parsed is None:
        parsed = _json_from_text(str(getattr(result, "text", "") or ""))
    return parsed, str(getattr(result, "model", "") or "")


def _json_from_text(text: str) -> Any:
    candidate = text.strip()
    if not candidate:
        return None
    try:
        return json.loads(candidate)
    except (ValueError, TypeError):
        pass
    start, end = candidate.find("{"), candidate.rfind("}")
    if 0 <= start < end:
        try:
            return json.loads(candidate[start:end + 1])
        except (ValueError, TypeError):
            return None
    return None


def decide(conn, llm, *, title: str, filename: str, body: str,
           choices: Sequence[str]) -> Classification:
    """纯判定：不写库、不搬集合。``llm`` 为 None 时返回「没判定」。"""
    if llm is None:
        return Classification(note="模型不可用，没有分类")
    catalog = _catalog(conn, choices)
    payload = (f"书名：{title or '（无）'}\n"
               f"文件名：{filename or '（无）'}\n"
               f"正文开头：\n{body or '（没有正文）'}")
    try:
        parsed, model = _structured(
            llm, instructions=INSTRUCTIONS.format(catalog=catalog), payload=payload)
    except Exception as exc:  # noqa: BLE001 — 一次分类失败不许影响入库
        logger.info("kb: classify call failed (%s)", exc)
        return Classification(note=f"调用失败：{type(exc).__name__}")
    if not isinstance(parsed, dict):
        return Classification(model=model, note="没解析出 JSON")
    name = str(parsed.get("collection") or "").strip()
    try:
        confidence = float(parsed.get("confidence") or 0.0)
    except (TypeError, ValueError):
        confidence = 0.0
    confidence = max(0.0, min(1.0, confidence))
    reason = str(parsed.get("reason") or "").strip()[:120]
    if name and name not in choices:
        return Classification(collection="", confidence=confidence, reason=reason, model=model,
                              ok=True, note=f"模型给了名单外的集合「{name}」")
    return Classification(collection=name, confidence=confidence, reason=reason, model=model,
                          ok=True)


def _write_meta(conn, doc_id: int, info: dict) -> None:
    row = store.doc_row(conn, doc_id)
    if row is None:
        return
    try:
        meta = json.loads(row["meta"] or "{}")
        if not isinstance(meta, dict):
            meta = {}
    except (TypeError, ValueError):
        meta = {}
    meta["classify"] = info
    store.write_locked(conn, "UPDATE docs SET meta = ?, updated_at = ? WHERE id = ?",
                       (json.dumps(meta, ensure_ascii=False), store._now(), int(doc_id)))


def _audit(log_path: Path | str | None, entry: dict) -> None:
    if not log_path:
        return
    try:
        path = Path(log_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"ts": time.strftime("%Y-%m-%d %H:%M:%S"), **entry},
                                ensure_ascii=False) + "\n")
    except OSError as exc:
        logger.debug("kb: classify audit write failed (%s)", exc)


def classify_doc(conn, llm, doc_id: int, *, config: dict | None = None,
                 allowed_from: Iterable[str] | None = None,
                 choices: Sequence[str] | None = None,
                 log_path: Path | str | None = None) -> dict:
    """判一本书并（够格就）把它挪进目标集合。返回一份可写进日志/面板的结果。

    ``allowed_from`` 限定「只从哪些集合里挪」：QQ 上传这条路只挪 `待整理`（别覆盖人已经
    归好的书）；回溯那趟显式传 None 表示不限制，但 `群聊记录` 这类非主题集合永远不碰。

    ``choices`` 限定「能归到哪些集合」：群上传只给那个群查得到的候选（plugins/kb 的
    ``_upload_choices``）。显式传**空元组**是一个候选都没有——这时不调模型，直接留原地，免得
    模型在一份它够不着的名单里挑一个（操作者的规则：群里的书只能归到那个群读得到的集合）。
    """
    from . import library   # 局部 import：library 反过来会用到本模块的常量时不成环

    settings = config if isinstance(config, dict) else {}
    choices = tuple(choices) if choices is not None else _choices_from(settings)
    try:
        threshold = float(settings.get("classify_min_confidence", DEFAULT_MIN_CONFIDENCE))
    except (TypeError, ValueError):
        threshold = DEFAULT_MIN_CONFIDENCE
    pending = str(settings.get("uploads_collection") or "").strip()

    row = store.doc_row(conn, int(doc_id))
    if row is None:
        return {"doc_id": int(doc_id), "action": "missing"}
    was = str(row["collection"])
    try:
        meta = json.loads(row["meta"] or "{}")
        filename = str(meta.get("file_name") or "") if isinstance(meta, dict) else ""
    except (TypeError, ValueError):
        filename = ""
    started = time.time()
    if choices:
        result = decide(conn, llm, title=str(row["title"] or ""), filename=filename,
                        body=excerpt(conn, int(doc_id)), choices=choices)
    else:
        # 没有候选就别问模型：它会在一份够不着的名单里挑一个，而那个集合的读者看不到这本书。
        result = Classification(note="这个场合没有可归的集合，留原地")
    action = "kept"
    moved_to = ""
    limit = {str(x) for x in allowed_from} if allowed_from is not None else None
    if not result.ok:
        action = "kept"
    elif was in NON_SUBJECT_COLLECTIONS:
        action = "skipped"
    elif limit is not None and was not in limit:
        action = "skipped"
    elif not result.collection:
        action = "kept"
    elif result.collection == was:
        result.collection = was
        action = "same"
    elif result.confidence < threshold:
        action = "low"
    else:
        try:
            moved = library.set_collection(conn, [int(doc_id)], result.collection, create=False)
        except Exception as exc:  # noqa: BLE001 — 集合名只在库里没有时才会走到这里
            # create=False：名单里的集合若在库里不存在，set_collection 直接抛。分类从不新建集合，
            # 这里只把它记成一次失败，绝不让它冒到入库线程上。
            moved = {"ok": [], "failed": [{"id": doc_id, "reason": f"{type(exc).__name__}: {exc}"}]}
            result.note = result.note or f"落库失败：{type(exc).__name__}"
        if moved.get("ok"):
            action = "moved"
            moved_to = result.collection
        else:
            action = "failed"
    info = {"by": "auto", "collection": result.collection, "confidence": round(result.confidence, 4),
            "reason": result.reason, "model": result.model, "action": action,
            "from": was, "at": store._now(), "note": result.note}
    if action in ("moved", "same", "low", "kept"):
        _write_meta(conn, int(doc_id), info)
    _audit(log_path, {"doc_id": int(doc_id), "title": str(row["title"] or ""), "from": was,
                      "to": moved_to or result.collection, "confidence": info["confidence"],
                      "action": action, "reason": result.reason, "model": result.model,
                      "note": result.note, "seconds": round(time.time() - started, 2)})
    return {"doc_id": int(doc_id), "title": str(row["title"] or ""), "was": was, "action": action,
            "threshold": threshold, "pending": pending, **info}


def doc_filename(conn, doc_id: int) -> str:
    """入库时记下的原文件名（分类看它一眼：书名可能被截断，文件名常常更全）。"""
    row = store.doc_row(conn, doc_id)
    if row is None:
        return ""
    try:
        meta = json.loads(row["meta"] or "{}")
    except (TypeError, ValueError):
        return ""
    return str(meta.get("file_name") or "") if isinstance(meta, dict) else ""


def apply_proposals(conn, proposals: Iterable[dict], *, config: dict | None = None,
                    log_path: Path | str | None = None) -> dict:
    """按一份已经出好的报告落库：不重新调模型，只按阈值搬书。

    报告是「先看后落」的那一半：`classify_doc` 用在上传的实时路径上（判完就搬），这里用在
    回溯上（几百本书先出一份打算怎么归的报告，人点头之后再落）。两边调的是同一个 ``decide``，
    所以判定口径不会分叉。
    """
    from . import library

    settings = config if isinstance(config, dict) else {}
    try:
        threshold = float(settings.get("classify_min_confidence", DEFAULT_MIN_CONFIDENCE))
    except (TypeError, ValueError):
        threshold = DEFAULT_MIN_CONFIDENCE
    moved = low = skipped = failed = 0
    for item in proposals:
        if not isinstance(item, dict):
            skipped += 1
            continue
        try:
            doc_id = int(item.get("doc_id") or 0)
        except (TypeError, ValueError):
            skipped += 1
            continue
        proposed = str(item.get("proposed") or "").strip()
        try:
            confidence = float(item.get("confidence") or 0.0)
        except (TypeError, ValueError):
            confidence = 0.0
        row = store.doc_row(conn, doc_id) if doc_id else None
        if row is None or not proposed:
            skipped += 1
            continue
        was = str(row["collection"])
        if was in NON_SUBJECT_COLLECTIONS or was == proposed:
            skipped += 1
            continue
        info = {"by": "auto", "collection": proposed, "confidence": round(confidence, 4),
                "reason": str(item.get("reason") or ""), "model": str(item.get("model") or ""),
                "action": "low" if confidence < threshold else "moved",
                "from": was, "at": store._now(), "note": "回溯报告"}
        if confidence < threshold:
            low += 1
            _write_meta(conn, doc_id, info)
            _audit(log_path, {"doc_id": doc_id, "title": str(row["title"] or ""), "from": was,
                              "to": proposed, "confidence": round(confidence, 4),
                              "action": "low", "reason": info["reason"], "model": info["model"]})
            continue
        try:
            placed = library.set_collection(conn, [doc_id], proposed, create=False)
        except Exception as exc:  # noqa: BLE001 — 集合不在库里时 set_collection 直接抛
            logger.info("kb: classify apply failed for %s (%s)", doc_id, exc)
            placed = {"ok": []}
        if placed.get("ok"):
            moved += 1
            _write_meta(conn, doc_id, info)
        else:
            failed += 1
        _audit(log_path, {"doc_id": doc_id, "title": str(row["title"] or ""), "from": was,
                          "to": proposed, "confidence": round(confidence, 4),
                          "action": "moved" if placed.get("ok") else "failed",
                          "reason": info["reason"], "model": info["model"]})
    return {"moved": moved, "low": low, "skipped": skipped, "failed": failed}


#: 这些集合不是「主题」，自动分类不许往里挪、也不许从里面往外挪。
NON_SUBJECT_COLLECTIONS: frozenset[str] = frozenset({"群聊记录", "测试集合"})
