"""核查：用书库里的证据判断一段话是否符合事实，或核对一段引文的出处。

业界那条线（FEVER 的 SUPPORTS/REFUTES/NOT ENOUGH INFO、ClaimBuster 的 check-worthiness、SciFact
的逐证据立场判定、SAFE/FActScore 的"拆成原子事实再逐条核"）有四个共同结论，这里照做：

1. **先判断有没有真假可言**：观点、评价、预测不核查。人文书库里这类句子占多数，硬判会批量产出
   假反驳。
2. **拆成原子主张，逐条独立检索**，不是整段一起搜。
3. **先取证据、再判定**，判定那一步只看证据、看不到对话上下文——否则模型会附和提问者的立场。
4. **"证据不足"是一等公民**：库里只有几百本书，查不到不等于假。

判定由独立的 LLM 调用做（固定 rubric、强制 JSON），因为"能不能测"决定"能不能给群里用"。
没有直接证据时只允许输出"部分支持/无据"；LLM 不可用时返回证据但不给判定，绝不替它断言。
"""

from __future__ import annotations

import json
import logging
import re
import threading
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

from . import store

logger = logging.getLogger(__name__)

VERDICT_SUPPORT = "支持"
VERDICT_REFUTE = "反驳"
VERDICT_PARTIAL = "部分支持"
VERDICT_NONE = "无据"
VERDICTS = (VERDICT_SUPPORT, VERDICT_REFUTE, VERDICT_PARTIAL, VERDICT_NONE)
FIRM_VERDICTS = (VERDICT_SUPPORT, VERDICT_REFUTE)

KIND_VERIFIABLE = "verifiable"
KIND_INTERPRETATION = "interpretation"
KIND_VAGUE = "vague"
KINDS = (KIND_VERIFIABLE, KIND_INTERPRETATION, KIND_VAGUE)

# How much of the user's quote survives into the check: the transport truncates quotes at 500
# characters before the agent sees them, and this is the module's own ceiling for what it will
# treat as one quotation.
QUOTE_MAX_CHARS = 500

# Quote grading: the fraction of the quote's characters that line up in order with the best
# passage found. 0.92 is "the same words" (OCR and punctuation aside), 0.55 is "this is the same
# passage, worded differently" — below that the passage is merely on the same subject.
# Measured (quote vs the passage it came from): verbatim with editorial insertions 1.00, look-alike
# that was made up 0.16, paraphrase of the same content 0.20-0.29, unrelated quote that merely shared
# common words 0.49 before the MIN_BLOCK floor — 0.2 after it.
SIMILARITY_VERBATIM = 0.92
SIMILARITY_RELATED = 0.55
# Shortest shared run that counts as a real match: below this the two texts are "on the same
# subject", which in Chinese happens by accident between any two sentences about anything.
MIN_BLOCK = 4

# The four answers 引文核对 can give. "没有这句话" is about the library, not about the world:
# the library holds a few hundred books, so a miss is a miss, not a verdict on the quotation.
GRADE_VERBATIM = "确有此句（原样）"
GRADE_CLOSE = "部分吻合（不是原样）"
GRADE_MISS = "库里没有找到这句话（不等于不是他说的）"

_LOG_LOCK = threading.Lock()

_DROP = re.compile(r"[\s\W_]", re.UNICODE)


def normalise(text: str) -> str:
    """Case, width, punctuation and whitespace thrown away — what is left is what a quotation
    check compares. ``\\W`` is Unicode-aware, so CJK characters survive and punctuation does not.
    """
    folded = unicodedata.normalize("NFKC", str(text or "")).lower()
    return "".join(ch for ch in folded if not _DROP.match(ch))


def coverage(quote: str, candidate: str) -> float:
    """How much of *quote* appears, in order, inside *candidate* (0..1).

    ``SequenceMatcher.ratio`` divides by the total length of both strings, so a short quote inside
    a long passage scores low even when it is contained verbatim. This counts only the quote's side:
    the matched characters over the quote's own length.

    Only matching blocks of ``MIN_BLOCK`` characters or more count. Counting every block inflates
    the score on Chinese: unrelated sentences share two-character words by the dozen, and a made-up
    sentence that was merely on the same subject measured 0.56 before this floor was added.
    """
    left, right = normalise(quote), normalise(candidate)
    if not left or not right:
        return 0.0
    blocks = [block.size for block in _blocks(left, right)]
    return min(1.0, sum(size for size in blocks if size >= MIN_BLOCK) / len(left))


def longest_run(quote: str, candidate: str) -> int:
    """Longest run of characters the quote and the candidate share — the number shown next to a
    match that is not exact, so the reader can see for themselves how much was really identical.
    """
    left, right = normalise(quote), normalise(candidate)
    if not left or not right:
        return 0
    return max((block.size for block in _blocks(left, right)), default=0)


def _blocks(left: str, right: str):
    return SequenceMatcher(None, left, right, autojunk=False).get_matching_blocks()


DECOMPOSE_INSTRUCTIONS = """把用户给出的这段引文拆成可以核查的原子主张。

规则：
1. 只输出主张条数不超过 {max_claims} 条；同义或包含关系的主张合并成一条；按重要性排序。
   一句话里的并列成分（“既是 A 又是 B”）不要拆成多条：只有分属不同断言、可以各自单独判真假的才拆。
   一段引文如果只说了一件事，就只给一条主张。
2. 每条主张自己就能成立（不带"这段话说"这类指代），保留原文里的数字、日期、人名、书名。
3. kind 只有三种取值：
   - verifiable：有真假可言的陈述（数值、日期、归属、因果、定义、某人主张过什么）；
   - interpretation：解释、评价、价值判断、预测、修辞——没有真假可言；
   - vague：太笼统（"很多学者认为""某种意义上是这样"），无法核实。
4. source：引文如果声称出自某处（"《书名》里说""某某说过"），填 work（书名或篇名）、
   author（作者，可空）、locator（页码/章节，可空）；没有声称就填 null。
5. 只做拆分，不要核查，不要评价对错。

只输出 JSON，形如：
{{"items": [{{"text": "主张原文", "kind": "verifiable"}}],
  "source": {{"work": "书名", "author": "", "locator": "p.66"}}}}"""


JUDGE_INSTRUCTIONS = """你是核查员。给你一条主张和书库里检索到的若干证据段落，判断这些证据支持还是反驳这条主张。

判定只能取四个值：
- 支持：证据里明确表达了这条主张的内容（书里就是这么写的）。
- 反驳：证据里明确写了与这条主张相反的内容。
- 部分支持：主张的一部分有据、另一部分没据，或者证据只是相关但没有直接论断。
- 无据：证据里没有能判定这条主张的内容（出现相同的关键词不等于论断）。

硬规则：
1. 没有直接证据时不许给"支持"或"反驳"，只能用"部分支持"或"无据"。
2. 只用给出的证据，不许用你自己的知识补充，也不许因为"常识上不对"而下判定。
3. 主张如果是"某人/某书写过什么"，判的是"书库里是否这样记载"，不是那个人真说过没有。
4. evidence 只写你实际用到的证据编号；一条都没用到就写空数组。
5. reason 一句话，不超过 60 字，说明证据里写了什么；不要复述规则，不要写建议。

只输出 JSON，形如：{{"verdict": "支持", "reason": "书里写了……", "evidence": [1, 2], "confidence": "high"}}
confidence 取 high 或 low：证据直接、清楚是 high；需要推断或证据之间不一致是 low。"""


@dataclass(frozen=True)
class Claim:
    """One atomic piece of the quotation. ``kind`` decides whether it gets checked at all."""

    text: str
    kind: str = KIND_VERIFIABLE
    why: str = ""

    @property
    def checkable(self) -> bool:
        return self.kind == KIND_VERIFIABLE


@dataclass
class Evidence:
    """One retrieved passage, numbered the way the judge prompt numbers it."""

    index: int
    chunk_id: int
    doc_id: int
    title: str
    locator: str
    text: str
    score: float
    channels: tuple[str, ...] = ()
    # Only the quotation check fills this: how much of the quote lines up with this passage.
    similarity: float = 0.0
    # Which collection it came from and that collection's 引用规则（见 policy.py）。判定提示按它
    # 限制证据资格：档案只算记录，原著只算原文——两者都不能拿来判一条事实主张成立。
    collection: str = ""
    policy: str = ""

    @property
    def citation(self) -> str:
        return f"《{self.title}》 {self.locator}".strip()


@dataclass
class Judgement:
    verdict: str
    reason: str = ""
    evidence: list[int] = field(default_factory=list)
    confidence: str = "low"
    downgraded: str = ""
    model: str = ""


@dataclass
class CheckedClaim:
    claim: Claim
    evidence: list[Evidence] = field(default_factory=list)
    judgement: Judgement | None = None
    note: str = ""

    def cited(self) -> list[Evidence]:
        if self.judgement is None:
            return self.evidence[:1]
        by_index = {item.index: item for item in self.evidence}
        picked = [by_index[i] for i in self.judgement.evidence if i in by_index]
        return picked or self.evidence[:1]


@dataclass
class QuoteCheck:
    """The attribution question: does this quotation exist in the library, and where?"""

    quote: str
    claimed: str = ""
    grade: str = ""
    similarity: float = 0.0
    longest_run: int = 0
    best: Evidence | None = None
    alternatives: list[Evidence] = field(default_factory=list)
    in_claimed_work: bool = False


@dataclass
class FactCheckResult:
    mode: str
    text: str
    claims: list[CheckedClaim] = field(default_factory=list)
    quote: QuoteCheck | None = None
    source: dict = field(default_factory=dict)
    dropped: int = 0
    truncated: bool = False
    notes: list[str] = field(default_factory=list)
    seconds: float = 0.0
    llm_calls: int = 0
    models: list[str] = field(default_factory=list)
    channels: dict = field(default_factory=dict)
    blocks: int = 0

    def render(self, *, max_reason: int = 70) -> str:
        """The compact block the model rewrites in its own voice: verdict, one-line reason and
        citation per claim, evidence strength on the last line. Every line here is either a
        number that came from a query or a sentence the judge produced from the evidence.

        受限集合（原著/档案）在场时，末尾再跟一段纪律块：判定结论要落到「群里那句话」上，
        而规则要说的是「这批证据能证明到哪一步」——两件事，模型需要都在手边。
        """
        from . import policy

        parts: list[str] = []
        if self.quote is not None:
            parts.append(self._render_quote())
        if self.mode != "quote":
            parts.append(self._render_claims(max_reason=max_reason))
        for note in self.notes:
            parts.append(f"注意：{note}")
        discipline = policy.blocks(self._policies_in_play())
        if discipline:
            parts.append(discipline)
        return "\n\n".join(part for part in parts if part)

    def _policies_in_play(self) -> list[str]:
        """结果里出现过的引用规则（去重），供纪律块使用。"""
        out: list[str] = []
        evidence = [item for claim in self.claims for item in claim.cited()]
        if self.quote is not None:
            if self.quote.best is not None:
                evidence.append(self.quote.best)
            evidence.extend(self.quote.alternatives)
        for item in evidence:
            if item.policy and item.policy not in out:
                out.append(item.policy)
        return out

    def _render_claims(self, *, max_reason: int) -> str:
        lines: list[str] = []
        head = f"核查结果（{len(self.claims)} 条主张"
        if self.blocks:
            head += f"，库内 {self.blocks / 10000:.1f} 万块"
        lines.append(head + "）")
        if self.truncated:
            # 群里带进来的引用最多 QUOTE_MAX_CHARS 字；到这里就分不清“刚好这么长”和“被截过”，
            # 所以宁可声明一句，也不拿半个句子当真结论。
            lines.append(f"（只核了前 {QUOTE_MAX_CHARS} 字：群里的引用最长只带这么多）")
        for position, item in enumerate(self.claims, start=1):
            lines.append("")
            lines.append(f"[{position}] “{_short(item.claim.text, 60)}”")
            lines.extend(self._claim_lines(item, max_reason=max_reason))
        counts = [len(item.evidence) for item in self.claims]
        docs = {evidence.doc_id for item in self.claims for evidence in item.cited()}
        if any(counts):
            judged = [item for item in self.claims if item.judgement is not None]
            tail = f"证据：{sum(counts)} 条 / {len(docs)} 个文档"
            tail += "，" + _channels_phrase(self.channels)
            if len(judged) < len(self.claims):
                tail += "；有主张没做成判定"
            lines.append("")
            lines.append(tail)
        return "\n".join(lines)

    def _claim_lines(self, item: CheckedClaim, *, max_reason: int) -> list[str]:
        out: list[str] = []
        if not item.claim.checkable:
            # 没判定就不是失败：这类句子本来就不做对错判定。
            label = "这条不是可核查的事实（解释或评价）" if item.claim.kind == KIND_INTERPRETATION \
                else "这条太笼统，无法核实"
            out.append(f"    {label}")
        elif item.judgement is None:
            out.append(f"    未判定 —— {item.note or '判定这一步没跑成，下面是检索到的证据'}")
        else:
            verdict = _verdict_label(item.judgement.verdict)
            reason = _short(item.judgement.reason, max_reason)
            out.append(f"    {verdict}" + (f" —— {reason}" if reason else ""))
        cite = item.cited()
        if cite:
            from . import policy

            tag = policy.tag(cite[0].policy)
            out.append(f"    {cite[0].citation}" + (f" 等 {len(cite)} 段" if len(cite) > 1 else "")
                       + (f" {tag}" if tag else ""))
        return out

    def _render_quote(self) -> str:
        check = self.quote
        assert check is not None
        title = f"引文核对：{check.claimed}" if check.claimed else "引文核对"
        lines = [title, f"判定：{check.grade or '无法判定'}"]
        if self.truncated:
            lines.append(f"（只核了前 {QUOTE_MAX_CHARS} 字：群里的引用最长只带这么多）")
        if check.best is not None:
            from . import policy

            tag = policy.tag(check.best.policy)
            if check.grade == GRADE_MISS:
                # 没对上时这一段不是“出处”，只是最接近的一段，标题说清楚。
                lines.append(f"最接近的一段：{check.best.citation}" + (f" {tag}" if tag else ""))
            else:
                lines.append(f"出处：{check.best.citation}" + (f" {tag}" if tag else ""))
            lines.append(f"原文：“{_short(check.best.text, 160)}”")
            # 被核对的原文照抄不译（Fix 81）：它是要跟群里那句比对的证据本身，译过就没法比对。
            # 语言规则管的是回答里主动引用书内容的场合，这里是核对场景。
            lines.append("（上面这句是被核对的那段原文，照抄不译；判定结论与解释用中文写。）")
            detail = f"相似度：{check.similarity:.2f}"
            if check.similarity < SIMILARITY_VERBATIM and check.longest_run:
                detail += f"（跟它最长连续相同 {check.longest_run} 字）"
            lines.append(detail + f"（{SIMILARITY_VERBATIM:.2f} 以上算原样，"
                                  f"{SIMILARITY_RELATED:.2f}—{SIMILARITY_VERBATIM:.2f} 算部分吻合）")
        else:
            lines.append("库里没有任何一段跟它接近。")
        for other in check.alternatives[:2]:
            lines.append(f"另外的说法：《{other.title}》 {other.locator}"
                         f"（相似度 {other.similarity:.2f}）")
        return "\n".join(lines)


def _short(text: str, limit: int) -> str:
    flat = " ".join(str(text or "").split())
    return flat if len(flat) <= limit else flat[:limit].rstrip() + "…"


def _verdict_label(verdict: str) -> str:
    return {
        VERDICT_SUPPORT: "书里有直接支持",
        VERDICT_REFUTE: "书里明确反驳",
        VERDICT_PARTIAL: "部分支持",
        VERDICT_NONE: "库里没有能判定的材料",
    }.get(verdict, verdict or "未判定")


def _channels_phrase(channels: dict) -> str:
    if not channels:
        return "命中通道未知"
    live = {name for name, count in channels.items() if count}
    if {"bm25", "like", "dense"} <= live:
        return "三通道均命中"
    if not live:
        return "三通道都没有命中"
    order = [name for name in ("like", "dense", "bm25") if name in live]
    return "命中通道：" + "+".join(order)


# ------------------------------------------------------------------ LLM steps


def _structured(llm, *, instructions: str, payload: str, system: str, max_tokens: int = 900,
                temperature: float = 0.0) -> tuple[Any, str]:
    """One structured call. Returns (parsed-or-None, model name). Never raises: a failed call is
    reported by returning no parse, and every caller treats that as "do not judge"."""
    result = llm.complete_structured(
        instructions=instructions,
        input=[{"type": "text", "text": payload}],
        system_prompt=system, json_mode=True, temperature=temperature, max_tokens=max_tokens)
    parsed = getattr(result, "parsed", None)
    if parsed is None:
        text = getattr(result, "text", "") or ""
        parsed = _json_from_text(text)
    return parsed, str(getattr(result, "model", "") or "")


def _json_from_text(text: str) -> Any:
    """The parsers upstream strip fences but a model can still wrap JSON in prose; take the
    outermost braces as a last resort instead of losing the call."""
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


def split_claims(llm, text: str, *, max_claims: int,
                 models: list[str] | None = None) -> tuple[list[Claim], dict, int, str, int]:
    """(claims, source, dropped, problem_note, calls). ``llm`` may be None: then the whole
    quotation is treated as one claim, which is the honest fallback — no decomposition is a weaker
    check, not a wrong one. ``problem_note`` is only ever filled when something went wrong; which
    model answered goes into ``models``, which the caller logs rather than shows."""
    if llm is None:
        return [Claim(text=_short(text, 200))], {}, 0, "没做拆分（模型不可用），整段当成一条主张", 0
    parsed, model = _structured(
        llm, instructions=DECOMPOSE_INSTRUCTIONS.format(max_claims=max(1, int(max_claims))),
        payload=text, system="你只输出 JSON。")
    if models is not None and model:
        models.append(model)
    if not isinstance(parsed, dict):
        return ([Claim(text=_short(text, 200))], {}, 0,
                "拆分没解析出来，整段当成一条主张", 1)
    raw = parsed.get("items")
    claims: list[Claim] = []
    if isinstance(raw, list):
        for item in raw:
            if not isinstance(item, dict):
                continue
            body = str(item.get("text") or "").strip()
            if not body:
                continue
            kind = str(item.get("kind") or KIND_VERIFIABLE).strip().lower()
            claims.append(Claim(text=body, kind=kind if kind in KINDS else KIND_VERIFIABLE))
    source = parsed.get("source") if isinstance(parsed.get("source"), dict) else {}
    dropped = max(0, len(claims) - max(1, int(max_claims)))
    claims = claims[:max(1, int(max_claims))]
    note = ""
    if not claims:
        claims = [Claim(text=_short(text, 200))]
        note = "拆分结果为空，整段当成一条主张"
    return claims, source, dropped, note, 1


def judge_instructions(evidence: Sequence[Evidence]) -> str:
    """判定指令 + 本次证据的资格限制（受限集合在场时）。

    这是这套规则最容易漏的一条：``JUDGE_INSTRUCTIONS`` 把「支持」定义成「书里就是这么写的」，
    对研究文献成立，对**档案**与**原著**恰恰是反的——一段政治局报告写「饥荒主因是自然灾害」，
    按原指令会判「支持」，而那正是「把档案里的话当成事实」。所以限制写进指令本身，并点名
    verdict 取值。
    """
    from . import policy

    rules = {str(item.policy) for item in evidence if item.policy}
    if not (rules & {policy.CITE_ATTEST, policy.CITE_QUOTE_ONLY}):
        return JUDGE_INSTRUCTIONS
    return JUDGE_INSTRUCTIONS + "\n\n" + policy.JUDGE_NOTE


def judge(llm, claim: Claim, evidence: Sequence[Evidence],
          models: list[str] | None = None) -> tuple[Judgement | None, str]:
    """(judgement, note). No evidence → no call: the answer is '无据' by construction."""
    if not evidence:
        return Judgement(verdict=VERDICT_NONE, reason="库里没检索到相关段落", confidence="low"), ""
    if llm is None:
        return None, "模型不可用，未做判定"
    payload = "\n\n".join(f"[{item.index}] {item.citation}\n{item.text}" for item in evidence)
    body = f"主张：{claim.text}\n\n证据：\n{payload}"
    parsed, model = _structured(llm, instructions=judge_instructions(evidence), payload=body,
                                system="你只输出 JSON，只依据证据判断。", max_tokens=400)
    if models is not None and model:
        models.append(model)
    if not isinstance(parsed, dict):
        return None, "判定没解析出来"
    verdict = str(parsed.get("verdict") or "").strip()
    if verdict not in VERDICTS:
        return None, f"判定取值不认识（{verdict or '空'}）"
    known = {item.index for item in evidence}
    cited = [int(i) for i in (parsed.get("evidence") or [])
             if isinstance(i, (int, float, str)) and str(i).strip().lstrip("-").isdigit()
             and int(i) in known]
    judgement = Judgement(verdict=verdict, reason=str(parsed.get("reason") or "").strip(),
                          evidence=cited,
                          confidence="high" if str(parsed.get("confidence")).lower() == "high" else "low",
                          model=model)
    return _downgrade(judgement), ""


def _downgrade(judgement: Judgement) -> Judgement:
    """A firm verdict without a citation is not a finding. This is the rule that keeps the output
    honest when the judge ignores its instructions: 支持/反驳 need high confidence AND at least one
    cited passage, otherwise the verdict drops to a claim it can defend."""
    if judgement.verdict in FIRM_VERDICTS and (judgement.confidence != "high" or not judgement.evidence):
        original = judgement.verdict
        judgement.downgraded = original
        judgement.verdict = VERDICT_PARTIAL if judgement.evidence else VERDICT_NONE
        if not judgement.reason:
            judgement.reason = f"判定为{original}但没给出可引用的证据，按{judgement.verdict}处理"
    return judgement


# ------------------------------------------------------------------ retrieval


def _locator(hit) -> str:
    return getattr(hit, "label", "") or (f"p.{getattr(hit, 'page', None)}"
                                         if getattr(hit, "page", None) else
                                         f"块 {getattr(hit, 'ordinal', 0)}")


def _collection_policies(conn) -> dict:
    """``{集合: 引用规则}``；没有连接时返回空（这条路径本来就允许 ``conn=None``：离线测试与
    只做引文核对时不需要库）。"""
    if conn is None:
        return {}
    return store.collection_policies(conn)


def gather(conn, search_fn: Callable, claim: Claim, *, per_claim: int,
           top_k: int = 8, expand: int = 1, text_budget: int = 700) -> tuple[list[Evidence], dict]:
    """Retrieve and number the evidence for one claim: per-document dedup, the best passage per
    document, each widened by a neighbour chunk so a quoted half-sentence gets its sentence back.
    ``search_fn(query, k)`` is the caller's search — the plugin's own, so the caller's per-chat
    visibility rules (which collections, which chat notes) are enforced by the code path that
    already knows them."""
    result = search_fn(claim.text, top_k)
    policies = _collection_policies(conn)
    picked: list[Evidence] = []
    seen_docs: dict[int, int] = {}
    for hit in result.hits:
        doc_id = int(getattr(hit, "doc_id", 0))
        if doc_id in seen_docs:
            continue
        if len(picked) >= max(1, int(per_claim)):
            break
        text = _widen(conn, hit, expand=expand, budget=text_budget)
        collection = str(getattr(hit, "collection", "") or "")
        picked.append(Evidence(index=len(picked) + 1, chunk_id=int(getattr(hit, "chunk_id", 0)),
                               doc_id=doc_id, title=str(getattr(hit, "title", "")),
                               locator=_locator(hit), text=text,
                               score=float(getattr(hit, "score", 0.0) or 0.0),
                               collection=collection,
                               policy=policies.get(collection, "")))
        seen_docs[doc_id] = 1
    return picked, dict(getattr(result, "channels", {}) or {})


def _widen(conn, hit, *, expand: int, budget: int) -> str:
    """The passage plus its neighbours, up to *budget* characters, so the judge sees whole
    sentences instead of the middle of one."""
    text = str(getattr(hit, "text", "") or "")
    if expand <= 0 or len(text) >= budget:
        return text[:budget]
    try:
        rows = store.neighbours(conn, int(hit.doc_id), int(hit.ordinal), span=int(expand))
    except Exception as exc:  # a missing neighbour must not lose the evidence itself
        logger.debug("factcheck: 取相邻段失败 %s", exc)
        return text[:budget]
    if not rows:
        return text[:budget]
    parts = [str(row["text"] or "") for row in rows]
    joined = "\n".join(part for part in parts if part)
    return joined[:budget] if len(joined) > len(text) else text[:budget]


def quote_lookup(conn, search_fn: Callable, quote: str, *, claimed_work: str = "", claimed: str = "",
                 top_k: int = 6, expand: int = 1, text_budget: int = 700) -> QuoteCheck:
    """Find the quotation itself. The whole quote goes in as one search (the LIKE channel gives a
    long query weight 3, so this is the exact-quote path), then the best passage is graded by how
    much of the quote lines up with it character by character."""
    result = search_fn(quote, top_k)
    policies = _collection_policies(conn)
    check = QuoteCheck(quote=quote, claimed=claimed)
    candidates: list[Evidence] = []
    for position, hit in enumerate(result.hits, start=1):
        collection = str(getattr(hit, "collection", "") or "")
        candidates.append(Evidence(index=position, chunk_id=int(getattr(hit, "chunk_id", 0)),
                                   doc_id=int(getattr(hit, "doc_id", 0)),
                                   title=str(getattr(hit, "title", "")), locator=_locator(hit),
                                   text=_widen(conn, hit, expand=expand, budget=text_budget),
                                   score=float(getattr(hit, "score", 0.0) or 0.0),
                                   collection=collection,
                                   policy=policies.get(collection, "")))
    graded = [(coverage(quote, item.text), item) for item in candidates]
    graded.sort(key=lambda pair: pair[0], reverse=True)
    if not graded:
        check.grade = GRADE_MISS
        return check
    for score, item in graded:
        item.similarity = score
    check.similarity, check.best = graded[0]
    check.longest_run = longest_run(quote, graded[0][1].text)
    # 只有“另一本书里也有相近的说法”才值得列：同一本书的相邻段落是同一处，
    # 低于“同一段”线的也列了没用。
    check.alternatives = [item for score, item in graded[1:]
                          if item.doc_id != check.best.doc_id and score >= SIMILARITY_RELATED][:2]
    words = normalise(claimed_work)
    check.in_claimed_work = bool(words) and words in normalise(check.best.title)
    if check.similarity >= SIMILARITY_VERBATIM:
        check.grade = (GRADE_VERBATIM if not words or check.in_claimed_work
                       else f"确有此句，但不在所指的《{claimed_work}》里")
    elif check.similarity >= SIMILARITY_RELATED:
        check.grade = (GRADE_CLOSE if not words or check.in_claimed_work
                       else f"相近的说法只在《{check.best.title}》里，不在所指的《{claimed_work}》")
    else:
        check.grade = GRADE_MISS
    return check


# ------------------------------------------------------------------ the pipeline


def check(*, llm, conn, search_fn: Callable, text: str, source: str = "", mode: str = "auto",
          max_claims: int = 3, per_claim: int = 3,
          truncated: bool = False, blocks: int = 0, log_path: Path | str | None = None,
          who: str = "", where: str = "",
          quote_search_fn: Callable | None = None) -> FactCheckResult:
    """Run one fact check. ``mode`` = claim | quote | auto.

    ``auto`` splits the quotation into claims and, when the quotation names a source of its own
    ("《X》里说……"), also looks the quotation up as a quotation — the two questions are different
    (是否属实 vs 是否出自那里) and a passage that claims an origin should answer both.

    ``quote_search_fn`` lets the claim lookups and the quote lookup use different searches. The
    claim path runs one search per claim, so kb_factcheck passes a search with the slow literal
    channel off; the quote lookup is one search for the whole quotation and is exactly the place
    where "is this text in that book" matters, so it keeps the full search.
    """
    lookup = quote_search_fn or search_fn
    started = time.perf_counter()
    body = _short(text, QUOTE_MAX_CHARS).strip()
    result = FactCheckResult(mode="claim", text=body,
                             truncated=bool(truncated or len(str(text or "")) >= QUOTE_MAX_CHARS),
                             blocks=int(blocks))
    if not body:
        result.notes.append("没有可核查的内容")
        return result

    want_claims = mode in ("claim", "auto")
    claims: list[Claim] = []
    source_info: dict = {}
    if want_claims:
        claims, source_info, dropped, problem, calls = split_claims(
            llm, body, max_claims=max_claims, models=result.models)
        result.llm_calls += calls
        result.dropped = dropped
        if problem:
            result.notes.append(problem)
        if dropped:
            result.notes.append(f"只核了前 {max_claims} 条，还有 {dropped} 条没核")

    claimed_work = str(source_info.get("work") or source or "").strip()
    claimed = claimed_work + (f" {source_info['locator']}" if source_info.get("locator") else "")
    if mode == "quote" or (mode == "auto" and claimed_work):
        result.mode = "quote" if mode == "quote" else "auto"
        result.source = source_info
        result.quote = quote_lookup(conn, lookup, body, claimed_work=claimed_work, claimed=claimed)
        if mode == "quote":
            result.notes.extend(_quote_notes(result))
            result.seconds = time.perf_counter() - started
            _write_log(log_path, result, who=who, where=where)
            return result

    if want_claims:
        prepared: list[CheckedClaim] = []
        for claim in claims:
            item = CheckedClaim(claim=claim)
            if claim.checkable:
                item.evidence, channels = gather(conn, search_fn, claim, per_claim=per_claim)
                for name, count in channels.items():
                    result.channels[name] = int(result.channels.get(name, 0)) + int(count)
            prepared.append(item)
        _judge_all(llm, prepared, result)
        result.claims = prepared
        result.mode = "auto" if result.quote is not None else "claim"
    result.notes.extend(_quote_notes(result))
    result.seconds = time.perf_counter() - started
    _write_log(log_path, result, who=who, where=where)
    return result


def _judge_all(llm, items: Sequence[CheckedClaim], result: FactCheckResult) -> None:
    """Judge the claims whose evidence is in hand.

    Retrieval runs one claim at a time (one SQLite connection and one matrix cache are shared), but
    judging is a separate HTTP call per claim with no dependency between them, so those go out
    together: three claims cost one round trip instead of three.
    """
    targets = [item for item in items if item.claim.checkable]
    if not targets:
        return
    if llm is None or len(targets) == 1:
        for item in targets:
            item.judgement, item.note = judge(llm, item.claim, item.evidence, models=result.models)
    else:
        with ThreadPoolExecutor(max_workers=min(3, len(targets))) as pool:
            futures = [pool.submit(judge, llm, item.claim, item.evidence, result.models)
                       for item in targets]
            for item, future in zip(targets, futures):
                try:
                    item.judgement, item.note = future.result()
                except Exception as exc:  # one broken call must not lose the other claims
                    item.judgement, item.note = None, f"判定这一步出错：{exc}"
                    logger.warning("factcheck: 判定失败 %s", exc, exc_info=True)
    result.llm_calls += sum(1 for item in targets if item.judgement is not None and item.evidence)


def _quote_notes(result: FactCheckResult) -> list[str]:
    """The one sentence that keeps an attribution miss from reading as a refutation."""
    check = result.quote
    if check is None:
        return []
    notes = []
    if check.grade == GRADE_CLOSE:
        notes.append("相似度在这一档说明字句有出入：可能是另一个译本、被省略的插入语，或者只是转述；"
                     "盖住最接近的那段原文自己看一眼最准")
    if "没有找到" in (check.grade or ""):
        notes.append("库里的书有限，没找到只说明这份材料里没有，不代表这句话不存在或不是他说的")
    if check.claimed and not check.in_claimed_work and check.best is not None \
            and check.similarity >= SIMILARITY_RELATED:
        notes.append(f"库内最接近的文献是《{check.best.title}》，与所指出处不一致")
    return notes


def _write_log(log_path: Path | str | None, result: FactCheckResult, *, who: str = "",
               where: str = "") -> None:
    """One JSON line per check: what was asked, what was found, which evidence. This is the only
    way to measure later whether the checks were right, so it is written even when a step failed."""
    if not log_path:
        return
    record = {
        "at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "where": where, "who": who, "mode": result.mode,
        "text": result.text[:500], "seconds": round(result.seconds, 2),
        "llm_calls": result.llm_calls, "models": sorted(set(result.models)),
        "dropped": result.dropped,
        "claims": [{"text": item.claim.text, "kind": item.claim.kind,
                    "verdict": (item.judgement.verdict if item.judgement else None),
                    "downgraded": (item.judgement.downgraded if item.judgement else ""),
                    "confidence": (item.judgement.confidence if item.judgement else None),
                    "reason": (item.judgement.reason if item.judgement else item.note),
                    "evidence": [{"chunk_id": ev.chunk_id, "title": ev.title,
                                  "locator": ev.locator, "score": round(ev.score, 4)}
                                 for ev in item.cited()]}
                   for item in result.claims],
        "quote": ({"grade": result.quote.grade, "similarity": round(result.quote.similarity, 3),
                   "chunk_id": (result.quote.best.chunk_id if result.quote.best else 0),
                   "title": (result.quote.best.title if result.quote.best else ""),
                   "claimed": result.quote.claimed} if result.quote else None),
        "notes": result.notes,
    }
    try:
        path = Path(log_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(record, ensure_ascii=False)
        with _LOG_LOCK:
            with path.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")
    except Exception as exc:  # a log that cannot be written must not lose the answer
        logger.warning("factcheck: 日志写入失败 %s", exc)
