"""集合的引用规则：不是「谁能查」，而是「查到之后能怎么用」。

两类材料的**引用资格**不一样，而集合是库里唯一能挂这条信息的地方（``access`` 管可见性，
``description`` 是给人看的自由文本，都不表达这个）。两种规则：

* ``quote_only`` —— 经典原著：只引介原文，不由原文延伸。
* ``attest`` —— 原始档案：正文只作「某人/某文件在某时如此说」的记录，不当事实。

规则必须随**工具返回**到模型眼前，不能进 system prompt：那个提示是冻结的（保缓存，见
``plugins/kb/__init__.py`` 顶部），而集合是运行时会增删的。所以本模块只管文本与取值，
注入点在三个地方：

1. ``__init__.py::render_hits`` —— 逐条命中打标签 + 末尾一段纪律块；
2. ``__init__.py::_inventory_block`` —— 清点书库时每个集合带一句规则；
3. ``factcheck.py::judge`` —— 判定时限制证据资格（这是最容易漏的一条：核查工具原本把
   「书里就是这么写的」直接当作「支持」，对档案与原著都不成立）。

措辞刻意写成可判定的句子（能做什么/不能做什么/答不了时怎么办），而不是「谨慎」这类形容词：
形容词会让模型两极分化——要么只贴原文什么都不敢说，要么照旧解释。
"""

from __future__ import annotations

from typing import Iterable

from . import store

CITE_NONE = store.CITE_NONE
CITE_QUOTE_ONLY = store.CITE_QUOTE_ONLY
CITE_ATTEST = store.CITE_ATTEST
VALID = store.VALID_CITE_POLICIES

# 命中行里的短标签（跟书目、页码排在一起，模型第一眼就分得出这条命中受什么约束）。
TAGS = {
    CITE_QUOTE_ONLY: "〔只引介原文〕",
    CITE_ATTEST: "〔只作记录〕",
}

# 面板/命令行/清点里用的短名与一句话说明。
LABELS = {
    CITE_NONE: "无",
    CITE_QUOTE_ONLY: "只引介原文",
    CITE_ATTEST: "只作记录",
}
SHORT = {
    CITE_NONE: "",
    CITE_QUOTE_ONLY: "只引介原文（不由原文推结论；要解释请查注疏或研究文献）",
    CITE_ATTEST: "只作记录（「某人如此说」不等于事实；下事实断言须说明需旁证）",
}

# 命中末尾的纪律块。写全「可以/不可以/答不了怎么办」，因为模型最容易在这三处走偏。
BLOCKS = {
    CITE_QUOTE_ONLY: (
        "【引用规则·经典原著：只引介原文】\n"
        "上面命中里有原著本身。可以：写明《书名》与页码、照录原文（非中文的成段引文给中文译文，"
        "术语、书名、人名保留原文）、交代作者与成书或时代背景、"
        "解释术语的字面意思。\n"
        "不可以：替作者补充论证、由原文推出「因此/所以」的结论、把它当作某条主张成立的证据、"
        "替它与其他著作比较或排高低。\n"
        "翻译、抄录、整理章节名不算延伸：那是照录工作，不是解释，照做即可。\n"
        "用户问的是解释、评价、或「这段论证成不成立」时：说明这需要注疏或研究文献"
        "（库里若有，再 kb_search 去查），并可以先把原文引出来、说清它能回答到哪一步；"
        "不要用原著硬答，也不要只说「资料里没有」。"
    ),
    CITE_ATTEST: (
        "【引用规则·原始档案：只作记录】\n"
        "上面命中里有档案。它只能证明「某人、某文件在某时如此说」，不能证明该说法为真；"
        "档案里的发言、汇报、审讯、回忆、宣传与主观论述都不是事实。\n"
        "引用要带说话人、时间、文件性质；不要用档案判一条事实主张成立，"
        "要下事实断言时说明需要旁证。"
    ),
}

# 核查判定时追加的证据资格限制。直接点名 verdict 取值，让「支持/反驳」在受限证据上不可能成立。
JUDGE_NOTE = (
    "证据资格（本次证据里含有受限集合，先按这个判，与上面的硬规则冲突时以本节为准）：\n"
    "- 来自「经典原著」的段落只是原文：可以用它核对「这段话是否照录」，"
    "不能用来判定一条关于事实的主张；这类主张只能用「无据」，"
    "并在 reason 里说明「这只是原文，判断需要注疏或研究文献」。\n"
    "- 来自「原始档案」的段落只是记录：它最多证明「某人、某文件在某时如此说」。"
    "主张本身是「谁写过、说过什么」时，按记录判；主张是事实是否成立时，"
    "档案不能给出「支持」或「反驳」，最多「部分支持」，理由里要写明这只是记录。"
)

# 纪律块与核查限制的固定顺序：先原著后档案，跟面板里的顺序一致。
_ORDER = (CITE_QUOTE_ONLY, CITE_ATTEST)


def normalise(value) -> str:
    """未知取值一律当 ``none``：库里手改出来的脏值不该让检索渲染炸掉。"""
    text = str(value or "").strip().lower()
    return text if text in VALID else CITE_NONE


def tag(value) -> str:
    return TAGS.get(normalise(value), "")


def label(value) -> str:
    return LABELS.get(normalise(value), LABELS[CITE_NONE])


def short(value) -> str:
    return SHORT.get(normalise(value), "")


def blocks(values: Iterable[str]) -> str:
    """这些取值对应的纪律块（去重、固定顺序）。空集合返回空串。"""
    wanted = {normalise(value) for value in values} & set(_ORDER)
    return "\n\n".join(BLOCKS[value] for value in _ORDER if value in wanted)
