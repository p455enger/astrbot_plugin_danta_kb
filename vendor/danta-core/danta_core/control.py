"""配置台后端（①）：schema 驱动的 config.yaml 读写、备份、diff、回滚。

契约见 ``docs/ADMIN.md``「① control.py — 配置台」。本模块不认识 HTTP：失败一律抛
``ControlError``，http.py 按 ``.code`` 映射状态码（bad_request → 400、not_found → 404、
conflict → 409 …）。

契约没写死、这里按可验证的方式钉住的细节：

* ``SCHEMA`` 是编辑器唯一事实来源。``default`` 就是 ``plugins.kb`` 的代码默认值：
  扁平键逐字对齐 ``danta_plugin_kb.DEFAULTS``，嵌套键（``factcheck.*``、``limits.*``）
  对齐各自读取点的兜底值（``settings.get("enabled", True)`` 这一类）。
* ``values`` 是「代码默认值 + 磁盘覆盖」后的生效值；``raw`` 与它的唯一差别是 secret 的表示：
  ``values`` 里 secret 恒为 ``""``（表单留空 = 不改），``raw`` 里 secret 是 ``""`` 或
  ``env:NAME`` —— 磁盘上写的是 ``${NAME}`` / ``env:NAME`` 时给出变量名，字面密钥不回显。
* 写回走 ``danta_plugin_kb.config.read_raw_config()`` / ``save_config()``：ruamel 往返保留
  注释与键序，``save_config`` 自己保证原子写（临时文件 + ``os.replace``）。
* ``note`` 是给人看的备注，写进「写前备份」文件的头部注释；config.yaml 本身不加注释，
  否则每次从面板保存都会把文件撑长。
* 路径从 ``danta_plugin_kb.config.config_path()`` 推出（插件写的就是这个文件），
  备份目录是同目录下的 ``backups/config/`` —— 与契约的 ``<home>/backups/config`` 一致。
"""

from __future__ import annotations

import difflib
import json
import math
import os
import re
import time
from pathlib import Path
from typing import Any

BACKUP_SUBDIR = ("backups", "config")
BACKUP_PREFIX = "config-"
BACKUP_EXT = ".yaml"
TS_FORMAT = "%Y%m%d-%H%M%S"
KEY_TYPES = ("int", "float", "bool", "str", "enum", "list_str", "json")
RELOAD_MODES = ("now", "next", "restart")


class ControlError(Exception):
    """配置台的可预期失败；``code`` 供 http.py 映射状态码。"""

    def __init__(self, message: str, *, code: str = "bad_request"):
        super().__init__(message)
        self.code = code


# ------------------------------------------------------------------ schema


def _item(key: str, label: str, kind: str, default: Any, *, section: str,
          help: str = "", min: Any = None, max: Any = None,
          options: list[str] | None = None, reload: str = "now",
          secret: bool = False) -> dict[str, Any]:
    """One form field; the field set and order mirror ``docs/ADMIN.md`` exactly."""
    return {
        "key": key, "label": label, "type": kind, "default": default,
        "min": min, "max": max, "help": help, "section": section,
        "reload": reload, "secret": secret, "options": options,
    }


SCHEMA: list[dict[str, Any]] = [
    # ---------------------------------------------------------- 检索
    _item("top_k", "默认命中条数", "int", 6, section="检索", min=1, max=12,
          reload="next", help="kb_search 不指定 k 时返回几条（最多 12）"),
    _item("doc_quota", "每本书最多几条命中", "int", 1, section="检索",
          min=0, max=10, reload="next",
          help="0 = 不限制；1 = k 条命中覆盖 k 本书（同一本书的相邻段落用 kb_read 取）"),
    _item("book_pass", "主题查询逐书取段", "bool", False, section="检索", reload="next",
          help="书名匹配到 3 本以上时，从每本书各取一段最贴近问句的正文；更快覆盖多本书，"
               "但会挤掉部分普通命中"),
    _item("max_chars_per_hit", "单条命中字符上限", "int", 1400, section="检索",
          min=100, max=20000, reload="next", help="一条命中最多带多少字符正文"),
    _item("console_hits", "控制台命中条数", "int", 3, section="检索", min=1, max=12,
          reload="next", help="QQ 私聊控制台一次列几条"),
    _item("like_mode", "字面子串通道", "enum", "auto", section="检索",
          options=["auto", "always", "never"], reload="next",
          help="auto = 引号/整句/候选不足时才扫全文；always = 每条都扫；never = 从不扫"),
    _item("synonym_rewrite", "查询术语重写", "bool", True, section="检索",
          reload="next", help="中文术语/专名按表翻成俄文，每个译法多跑一条检索"),
    _item("synonym_rewrite_limit", "每条查询最多译几个术语", "int", 3, section="检索",
          min=0, max=20, reload="next"),
    _item("translate_query", "中文问句翻译检索", "bool", False, section="检索",
          reload="next", help="短问句先译成检索范围的主语言（德/英/俄），作为一条变体参与融合；"
                              "逐查询调用外部模型，超时或失败静默放弃"),
    _item("translate_model", "翻译模型", "str", "Qwen/Qwen2.5-72B-Instruct", section="检索",
          reload="next", help="须用能译准专名的大模型；7B 会把「权力意志」译错"),
    _item("translate_timeout", "翻译超时（秒）", "float", 1.5, section="检索",
          min=0.2, max=10.0, reload="next",
          help="超过就放弃本轮翻译、退回原查询，不阻塞检索"),
    _item("translate_max_chars", "翻译的最长问句（字）", "int", 40, section="检索",
          min=4, max=200, reload="next",
          help="更长的多是粘贴的段落；整句翻译会稀释原文逐字匹配，反而降低命中"),
    _item("vector_precision", "向量常驻宽度", "enum", "fp32", section="检索",
          options=["fp32", "fp16"], reload="next",
          help="fp32 最快；fp16 省一半内存，但扫描要分片转 fp32"),
    _item("degrade_cold_matrix", "冷矩阵不阻塞", "bool", True, section="检索",
          reload="next", help="首轮检索发现向量矩阵要整读时只走关键词，矩阵后台构建"),
    _item("cold_wait_seconds", "冷矩阵首轮最多等几秒", "float", 30.0, section="检索",
          min=0.0, max=600.0, reload="next"),
    _item("matrix_cache_bytes", "向量矩阵缓存字节预算", "int", 3_000_000_000, section="检索",
          min=0, max=16_000_000_000, reload="next",
          help="常驻向量矩阵占多少内存；fp16 一份约 1.29 GB，默认 3 GB 让两个检索范围同时常驻"),
    _item("route_enabled", "集合路由", "bool", True, section="检索", reload="next",
          help="按查询向量挑最可能的几个集合做稠密检索；关键词通道仍搜全库"),
    _item("route_top", "路由最多选几个集合", "int", 4, section="检索", min=1, max=12,
          reload="next", help="选中的集合越多越接近全量检索，也越慢"),
    _item("route_chunk_budget", "路由的块数预算", "int", 400_000, section="检索",
          min=10000, max=100_000_000, reload="next",
          help="选中的集合块数合计不超过这个值；大集合不会挤掉小集合"),
    _item("ann_enabled", "二值 ANN 索引", "bool", True, section="检索", reload="next",
          help="稠密通道改读 knowledge/kb.ann 的符号位索引（约 120 MB），不再组装 1.9 GB 的 "
               "fp16 矩阵；没有索引时自动退回旧路径"),
    _item("ann_candidates", "二值索引打分的候选块数", "int", 1200, section="检索",
          min=100, max=20000, reload="next",
          help="先用汉明距离粗筛这么多块，再用 fp16 精确重排；越大越准也越慢"),
    _item("fp16_autofill_seconds", "fp16 副本自动补齐间隔", "float", 600.0, section="检索",
          min=0.0, max=86400.0, reload="next",
          help="每隔几秒补一批等副本的 slab；入库/删文档会作废旧副本，0 = 关闭后台补齐"),
    _item("max_listed_docs", "每个集合最多列几本", "int", 200, section="检索",
          min=0, max=1000000, help="kb_collections 清点用；0 = 全列"),
    _item("list_char_budget", "书目字符预算", "int", 12000, section="检索",
          min=0, max=1000000, help="一次清点的总字符预算；0 = 不设预算"),
    # ---------------------------------------------------------- 嵌入
    _item("embed_backend", "嵌入后端", "enum", "ollama", section="嵌入",
          options=["ollama", "st"], reload="next",
          help="ollama = OpenAI 兼容 HTTP；st = 进程内 sentence-transformers"),
    _item("embed_base_url", "嵌入地址", "str", "http://127.0.0.1:11434/v1",
          section="嵌入", reload="next", help="OpenAI 兼容的 /v1 地址"),
    _item("embed_model", "嵌入模型名", "str", "bge-m3", section="嵌入", reload="next"),
    _item("embed_model_id", "向量身份", "str", "", section="嵌入", reload="next",
          help="记录在库里的向量身份；换权重时和 embed_model 一起改"),
    _item("embed_api_key", "嵌入 API Key", "str", "", section="嵌入", reload="next",
          secret=True, help="可写 ${ENV_NAME} 引用环境变量；读时不回显"),
    _item("embed_timeout", "嵌入超时（秒）", "float", 180.0, section="嵌入",
          min=1.0, max=3600.0, reload="next"),
    _item("embed_batch", "嵌入批大小", "int", 16, section="嵌入", min=1, max=256,
          reload="next"),
    _item("embed_fallback_base_url", "备用嵌入地址", "str", "", section="嵌入",
          reload="next", help="主地址失败时用它；留空 = 不用备用"),
    _item("embed_fallback_model", "备用嵌入模型名", "str", "", section="嵌入",
          reload="next", help="留空 = bge-m3（本机 Ollama 的名字）"),
    _item("embed_fallback_api_key", "备用嵌入 API Key", "str", "", section="嵌入",
          reload="next", secret=True),
    _item("model_cache_dir", "模型缓存目录", "str", "", section="嵌入", reload="next",
          help="st 后端下载权重的位置；留空 = <home>/models"),
    # ---------------------------------------------------------- 重排
    _item("rerank_enabled", "启用重排", "bool", False, section="重排", reload="next",
          help="把融合后的候选交给 cross-encoder 再截 top_k；失败只写 notes"),
    _item("rerank_model", "重排模型", "str", "BAAI/bge-reranker-v2-m3", section="重排",
          reload="next"),
    _item("rerank_base_url", "重排地址", "str", "https://api.siliconflow.cn/v1",
          section="重排", reload="next"),
    _item("rerank_api_key", "重排 API Key", "str", "${SILICONFLOW_API_KEY}", section="重排",
          reload="next", secret=True,
          help="默认引用环境变量；留空则复用 embed_api_key"),
    _item("rerank_timeout", "重排超时（秒）", "float", 10.0, section="重排",
          min=0.5, max=600.0, reload="next"),
    _item("rerank_retries", "重排重试次数", "int", 1, section="重排", min=0, max=10,
          reload="next"),
    _item("rerank_candidates", "重排候选数", "int", 40, section="重排", min=0, max=500,
          reload="next", help="送给重排的候选数；0 = 取 max(top_k*5, 池默认)"),
    _item("rerank_skip_exact_quote", "逐字命中时跳过重排", "bool", True, section="重排",
          reload="next"),
    _item("rerank_doc_level", "文档级重排", "bool", False, section="重排", reload="next",
          help="True = 按文档最高分重排，同一篇的块聚在一起"),
    # ---------------------------------------------------------- 预算
    _item("total_char_budget", "检索总字符预算", "int", 4200, section="预算",
          min=200, max=200000, reload="next", help="一次检索结果的总字符上限"),
    _item("limits.query_seconds", "查询耗时硬指标（秒）", "float", 3.0, section="预算",
          min=0.0, max=600.0, help="doctor 用它报警"),
    _item("limits.first_query_after_write_seconds", "写后首次查询硬指标（秒）", "float",
          3.0, section="预算", min=0.0, max=600.0),
    # ---------------------------------------------------------- 上传
    _item("uploads_collection", "上传落点集合", "str", "上传", section="上传"),
    _item("uploaders", "上传名单", "list_str", [], section="上传",
          help="QQ openid 或成员昵称，一行一个；管理员隐式在内"),
    _item("upload_daily_quota", "每人每天最多几本", "int", 5, section="上传",
          min=0, max=100000, help="0 = 不限本数"),
    _item("upload_queue_max", "同时跑几本", "int", 1, section="上传", min=1, max=10),
    _item("max_upload_mb", "单本大小上限（MB）", "int", 300, section="上传",
          min=1, max=100000),
    _item("dup_policy", "疑似重复怎么处置", "enum", "ask", section="上传",
          options=["ask", "keep", "skip"],
          help="ask = 回执问上传者；keep = 两份都留；skip = 不入库"),
    _item("dup_similarity_threshold", "相似书名提醒下限（%）", "int", 0, section="上传",
          min=0, max=100, help="0 = 每条都提"),
    _item("dup_title_visible_chars", "重复提醒里书名可见字数", "int", 12, section="上传",
          min=0, max=200),
    _item("auto_file_intake", "私聊/群文件自动入库", "bool", True, section="上传"),
    _item("auto_url_intake", "网页链接自动入库", "bool", True, section="上传"),
    # ---------------------------------------------------------- 事实核查
    _item("factcheck.enabled", "启用事实核查", "bool", True, section="事实核查"),
    _item("factcheck.like_channel", "核查时也扫字面通道", "bool", False, section="事实核查",
          help="开回来更全但每条主张多花约 4 秒"),
    _item("factcheck.max_claims", "最多核查几条主张", "int", 3, section="事实核查",
          min=1, max=20),
    _item("factcheck.evidence_per_claim", "每条主张最多几条证据", "int", 3, section="事实核查",
          min=1, max=20),
    _item("factcheck.log", "核查日志路径", "str", "logs/kb-factcheck.jsonl", section="事实核查",
          help="相对路径按 <home> 解析"),
    # ---------------------------------------------------------- 分类
    _item("classify_enabled", "启用自动分类", "bool", True, section="分类"),
    _item("classify_min_confidence", "自动分类置信度下限", "float", 0.6, section="分类",
          min=0.0, max=1.0),
    _item("classify_log", "分类日志路径", "str", "logs/kb-classify.jsonl", section="分类"),
    _item("classify_report", "分类报告路径", "str", "knowledge/classify-report.jsonl",
          section="分类"),
    _item("group_categories", "群 → 类别", "json", {}, section="分类",
          help="{群 openid: [类别, ...]}；集合 access=groups 时用它决定哪个群能查"),
    _item("chat_notes_collection", "群聊记录集合", "str", "群聊记录", section="分类"),
    # ---------------------------------------------------------- 其他
    _item("db_path", "数据库路径", "str", "", section="其他", reload="restart",
          help="留空 = <home>/knowledge/kb.db；改了要重启 daemon"),
    _item("warm_groups", "启动预热群", "list_str", [], section="其他", reload="restart",
          help="启动时把哪些群的检索范围预热进内存；改完要重启"),
    _item("ocr_enabled", "启用 OCR", "bool", True, section="其他"),
    _item("ocr_backend", "OCR 后端", "enum", "tesseract", section="其他",
          options=["tesseract", "paddle"],
          help="paddle 需另装 paddleocr + paddlepaddle(<3.3)"),
    _item("ocr_lang", "OCR 语言", "str", "deu", section="其他",
          help="tesseract 语言码，如 chi_sim / eng / rus / chi_sim+eng"),
    _item("ocr_dpi", "OCR 分辨率", "int", 300, section="其他", min=72, max=1200),
    _item("ocr_tesseract", "tesseract 可执行文件", "str", "", section="其他",
          help="留空 = 自动找 <LOCALAPPDATA>/Programs/Tesseract-OCR/tesseract.exe"),
    _item("ocr_out_dir", "OCR 中间产物目录", "str", "", section="其他",
          help="留空 = <home>/knowledge/ocr"),
    _item("ocr_min_chars_per_page", "判定扫描件的每页最少字符", "int", 200, section="其他",
          min=0, max=5000),
    _item("ocr_max_empty_ratio", "空白页比例上限", "float", 0.6, section="其他",
          min=0.0, max=1.0),
    _item("ocr_max_pages", "OCR 最多处理几页", "int", 3000, section="其他",
          min=1, max=100000),
]

BY_KEY: dict[str, dict[str, Any]] = {item["key"]: item for item in SCHEMA}

_ABSENT = object()


# ------------------------------------------------------------------ plugin access


def _plugin(engine):
    """The kb plugin's ``config`` module.

    ``danta_plugin_kb`` is loaded by path, so it is only importable after ``engine.kb`` has run.
    """
    engine.kb  # noqa: B018
    from danta_plugin_kb import config as kb_config  # noqa: PLC0415

    return kb_config


def _paths(kb_config) -> tuple[Path, Path]:
    config_path = Path(kb_config.config_path())
    backup_dir = config_path.parent.joinpath(*BACKUP_SUBDIR)
    return config_path, backup_dir


def _ensure_config_file(kb_config) -> Path:
    """Seed ``<home>/config.yaml`` so the comment-preserving writer has something to read.

    A brand-new home has no config yet; ``read_raw_config`` would raise FileNotFoundError.
    """
    path = Path(kb_config.config_path())
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("plugins:\n  kb: {}\n", encoding="utf-8")
    return path


# ------------------------------------------------------------------ document access


def _read_doc(kb_config) -> dict[str, Any]:
    """The round-trip document, or ``{}`` when the file does not exist yet."""
    path = Path(kb_config.config_path())
    if not path.is_file():
        return {}
    try:
        _yaml, doc = kb_config.roundtrip_load(path)
    except Exception as exc:  # yaml errors, encoding errors…
        raise ControlError(f"config.yaml 解析失败：{type(exc).__name__}: {exc}") from None
    return doc if isinstance(doc, dict) else {}


def _section(doc: dict[str, Any]) -> dict[str, Any]:
    plugins = doc.get("plugins")
    section = plugins.get("kb") if isinstance(plugins, dict) else None
    return section if isinstance(section, dict) else {}


def _kb_section(doc: dict[str, Any]) -> dict[str, Any]:
    """``plugins.kb``, rebuilding a non-dict parent rather than failing."""
    plugins = doc.get("plugins")
    if not isinstance(plugins, dict):
        plugins = {}
        doc["plugins"] = plugins
    section = plugins.get("kb")
    if not isinstance(section, dict):
        section = {}
        plugins["kb"] = section
    return section


def _walk(mapping: Any, dotted: str) -> Any:
    node = mapping
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            return _ABSENT
        node = node[part]
    return node


def _set_dotted(section: dict[str, Any], dotted: str, value: Any) -> None:
    parts = dotted.split(".")
    node = section
    for part in parts[:-1]:
        child = node.get(part)
        if not isinstance(child, dict):
            child = {}
            node[part] = child
        node = child
    node[parts[-1]] = value


# ------------------------------------------------------------------ coercion


_TRUE = {"1", "true", "yes", "on", "y", "t"}
_FALSE = {"0", "false", "no", "off", "n", "f", ""}


def _as_bool(value: Any, item: dict[str, Any]) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        text = value.strip().lower()
        if text in _TRUE:
            return True
        if text in _FALSE:
            return False
    raise ControlError(f"{item['label']} 要布尔值（true / false），收到「{value}」")


def _as_int(value: Any, item: dict[str, Any]) -> int:
    if isinstance(value, bool):
        raise ControlError(f"{item['label']} 要整数，收到布尔值")
    try:
        if isinstance(value, str):
            return int(value.strip())
        if isinstance(value, float):
            if not value.is_integer():
                raise ValueError(value)
            return int(value)
        return int(value)
    except (TypeError, ValueError):
        raise ControlError(f"{item['label']} 要整数，收到「{value}」") from None


def _as_float(value: Any, item: dict[str, Any]) -> float:
    if isinstance(value, bool):
        raise ControlError(f"{item['label']} 要数字，收到布尔值")
    try:
        out = float(value.strip() if isinstance(value, str) else value)
    except (TypeError, ValueError):
        raise ControlError(f"{item['label']} 要数字，收到「{value}」") from None
    if not math.isfinite(out):
        raise ControlError(f"{item['label']} 要是有限的数字，收到「{value}」")
    return out


def _as_str(value: Any, item: dict[str, Any]) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return str(value)
    raise ControlError(f"{item['label']} 要字符串，收到「{value}」")


def _as_list_str(value: Any, item: dict[str, Any]) -> list[str]:
    if not isinstance(value, (list, tuple)):
        raise ControlError(f"{item['label']} 要字符串列表，收到「{value}」")
    out: list[str] = []
    for entry in value:
        if isinstance(entry, bool) or not isinstance(entry, (str, int, float)):
            raise ControlError(f"{item['label']} 的每一项都要是字符串，收到「{entry}」")
        text = str(entry).strip()
        if text:
            out.append(text)
    return out


def _as_json(value: Any, item: dict[str, Any]) -> Any:
    if not isinstance(value, (dict, list)):
        raise ControlError(f"{item['label']} 要对象或数组，收到「{value}」")
    try:
        return json.loads(json.dumps(value, ensure_ascii=False))
    except (TypeError, ValueError):
        raise ControlError(f"{item['label']} 不是可序列化的 JSON 对象") from None


_COERCE = {
    "int": _as_int,
    "float": _as_float,
    "bool": _as_bool,
    "str": _as_str,
    "enum": _as_str,
    "list_str": _as_list_str,
    "json": _as_json,
}


def _check_bounds(item: dict[str, Any], value: Any) -> None:
    kind = item["type"]
    if item["options"] is not None:
        if value not in item["options"]:
            raise ControlError(
                f"{item['label']} 只能是 {' / '.join(item['options'])}，收到「{value}」")
    if kind in ("int", "float"):
        low, high = item["min"], item["max"]
        if low is not None and value < low:
            raise ControlError(f"{item['label']} 不能小于 {low}（收到 {value}）")
        if high is not None and value > high:
            raise ControlError(f"{item['label']} 不能大于 {high}（收到 {value}）")


def _read_value(item: dict[str, Any], value: Any) -> Any:
    """Normalize an on-disk value to the schema type; a broken disk value falls back to default."""
    if value is _ABSENT or value is None:
        return item["default"]
    kind = item["type"]
    try:
        if kind == "int":
            return _as_int(value, item)
        if kind == "float":
            return _as_float(value, item)
        if kind == "bool":
            return _as_bool(value, item)
        if kind in ("str", "enum"):
            return str(value)
        if kind == "list_str":
            if isinstance(value, (list, tuple)):
                return [str(entry).strip() for entry in value if str(entry).strip()]
            return item["default"]
        if kind == "json":
            return json.loads(json.dumps(value, ensure_ascii=False))
    except (ControlError, TypeError, ValueError):
        return item["default"]
    return item["default"]


def _secret_marker(raw: Any) -> str:
    """A secret reduced to what the panel may show: ``""`` or ``env:NAME`` (never the key)."""
    text = str(raw or "").strip()
    if text.startswith("${") and text.endswith("}"):
        name = text[2:-1].strip()
        return f"env:{name}" if name else ""
    if text.startswith("env:"):
        name = text[4:].strip()
        return f"env:{name}" if name else ""
    return ""


def _same(item: dict[str, Any], left: Any, right: Any) -> bool:
    if item["type"] == "json":
        dump = lambda value: json.dumps(value, sort_keys=True, ensure_ascii=False)  # noqa: E731
        return dump(left) == dump(right)
    if item["type"] in ("int", "float"):
        return float(left) == float(right)
    return left == right


# ------------------------------------------------------------------ reads


def read_config(engine) -> dict[str, Any]:
    """The full editor state: path, schema, effective values, redacted secrets, dirty flag."""
    kb_config = _plugin(engine)
    path, _backup_dir = _paths(kb_config)
    exists = path.is_file()
    section = _section(_read_doc(kb_config))

    values: dict[str, Any] = {}
    raw: dict[str, Any] = {}
    dirty = False
    for item in SCHEMA:
        disk = _walk(section, item["key"])
        effective = _read_value(item, disk)
        if item["secret"]:
            values[item["key"]] = ""
            raw[item["key"]] = _secret_marker(effective)
        else:
            values[item["key"]] = effective
            raw[item["key"]] = effective
        if disk is _ABSENT:
            continue
        if item["secret"]:
            text = str(disk or "").strip()
            default_text = str(item["default"] or "").strip()
            if text and text != default_text:
                dirty = True
        elif not _same(item, _read_value(item, disk), item["default"]):
            dirty = True

    return {
        "path": str(path),
        "exists": exists,
        "mtime": float(path.stat().st_mtime) if exists else 0.0,
        "schema": SCHEMA,
        "values": values,
        "raw": raw,
        "dirty": dirty,
    }


def list_backups(engine) -> dict[str, Any]:
    """Backup files under ``backups/config``, newest first."""
    kb_config = _plugin(engine)
    _config_path, backup_dir = _paths(kb_config)
    rows: list[dict[str, Any]] = []
    if backup_dir.is_dir():
        files = [p for p in backup_dir.iterdir()
                 if p.is_file() and p.suffix.lower() in (BACKUP_EXT, ".yml")]
        files.sort(key=_backup_order, reverse=True)
        for path in files:
            stat = path.stat()
            rows.append({"name": path.name, "size": int(stat.st_size),
                         "ts": float(stat.st_mtime)})
    return {"dir": str(backup_dir), "rows": rows}


def _backup_order(path: Path) -> tuple[int, int, str]:
    """Newest first; within the same timestamp the ``-2``/``-3`` suffix was written later."""
    match = re.search(r"-(\d+)$", path.stem)
    seq = int(match.group(1)) if match else 1
    return (path.stat().st_mtime_ns, seq, path.name)


def diff(engine, name: str) -> dict[str, Any]:
    """Unified diff from backup ``name`` to the file on disk right now."""
    kb_config = _plugin(engine)
    config_path, backup_dir = _paths(kb_config)
    backup_path = _backup_path(backup_dir, name)
    try:
        doc = _read_doc(kb_config)
    except ControlError:
        doc = {}  # a broken current file still deserves a diff
    # 两边的字面密钥都要脱敏：备份里可能存的是上一把钥匙。
    docs = [doc]
    try:
        _yaml, backup_doc = kb_config.roundtrip_load(backup_path)
    except Exception:
        backup_doc = None
    if isinstance(backup_doc, dict):
        docs.append(backup_doc)
    old = _redact(_text(backup_path), *docs)
    new = _redact(_text(config_path), *docs)
    unified = "\n".join(difflib.unified_diff(
        old.splitlines(), new.splitlines(),
        fromfile=str(backup_path), tofile=str(config_path), lineterm=""))
    return {"name": backup_path.name, "from": str(backup_path),
            "to": str(config_path), "unified": unified}


# ------------------------------------------------------------------ writes


def write_config(engine, updates: dict[str, Any], *, note: str = "") -> dict[str, Any]:
    """Validate, back up, and write ``updates`` with the comment-preserving round-trip."""
    if updates is None:
        updates = {}
    if not isinstance(updates, dict):
        raise ControlError("updates 必须是对象（key → 新值）")
    if not updates:
        return {"ok": True, "changed": [], "backup": "", "needs_restart": []}
    prepared = _prepare(updates)

    kb_config = _plugin(engine)
    config_path, backup_dir = _paths(kb_config)
    _ensure_config_file(kb_config)

    changed: list[str] = []
    needs_restart: list[str] = []
    backup = ""
    with engine._write_lock:
        doc = _read_doc(kb_config)
        section = _kb_section(doc)
        for item, value in prepared:
            disk = _walk(section, item["key"])
            if item["secret"]:
                same = isinstance(disk, str) and disk.strip() == value
            elif disk is _ABSENT:
                same = _same(item, item["default"], value)
            else:
                same = _same(item, _read_value(item, disk), value)
            if same:
                continue
            _set_dotted(section, item["key"], value)
            changed.append(item["key"])
            if item["reload"] == "restart":
                needs_restart.append(item["key"])
        if changed:
            backup = _backup_file(config_path, backup_dir, note=note)
            kb_config.save_config(doc)

    if changed:
        engine.reload_config()
    return {
        "ok": True,
        "changed": changed,
        "backup": backup,
        "needs_restart": needs_restart,
        "values": read_config(engine)["values"],
    }


def rollback(engine, name: str) -> dict[str, Any]:
    """Copy backup ``name`` back over config.yaml, keeping the current file as a backup first."""
    kb_config = _plugin(engine)
    config_path, backup_dir = _paths(kb_config)
    backup_path = _backup_path(backup_dir, name)
    try:
        kb_config.roundtrip_load(backup_path)
    except Exception as exc:
        raise ControlError(
            f"备份文件不是合法 YAML，没有回滚 {backup_path.name}："
            f"{type(exc).__name__}: {exc}") from None
    data = backup_path.read_bytes()

    pre = ""
    with engine._write_lock:
        if config_path.is_file():
            pre = _backup_file(config_path, backup_dir, suffix="-pre-rollback")
        config_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = config_path.with_name(config_path.name + ".tmp")
        tmp.write_bytes(data)
        os.replace(tmp, config_path)
    engine.reload_config()
    return {"ok": True, "backup": pre, "restored": backup_path.name}


# ------------------------------------------------------------------ write helpers


def _prepare(updates: dict[str, Any]) -> list[tuple[dict[str, Any], Any]]:
    """Validate every key before anything touches the file."""
    prepared: list[tuple[dict[str, Any], Any]] = []
    for raw_key, value in updates.items():
        key = str(raw_key)
        item = BY_KEY.get(key)
        if item is None:
            raise ControlError(f"未知配置项：{key}")
        if item["secret"]:
            if value is None or (isinstance(value, str) and not value.strip()):
                continue  # 空 = 不改
            prepared.append((item, str(value).strip()))
            continue
        if value is None:
            raise ControlError(f"{item['label']} 不能为空")
        coerced = _COERCE[item["type"]](value, item)
        _check_bounds(item, coerced)
        prepared.append((item, coerced))
    return prepared


def _backup_path(backup_dir: Path, name: str) -> Path:
    """A backup file inside ``backup_dir``; anything path-like is rejected."""
    text = str(name or "").strip()
    if not text:
        raise ControlError("缺少备份文件名")
    candidate = Path(text)
    if (candidate.name != text or text in (".", "..") or "/" in text or "\\" in text
            or candidate.suffix.lower() not in (BACKUP_EXT, ".yml")):
        raise ControlError(f"备份文件名不合法：{text}")
    path = backup_dir / text
    if not path.is_file():
        raise ControlError(f"没有这个备份：{text}", code="not_found")
    return path


def _backup_file(config_path: Path, backup_dir: Path, *, note: str = "",
                 suffix: str = "") -> str:
    """Copy the current config into ``backups/config``; never overwrites a backup."""
    data = config_path.read_bytes()
    if note and str(note).strip():
        header = "".join(f"# {line}".rstrip() + "\n"
                         for line in str(note).strip().splitlines())
        data = header.encode("utf-8") + data
    backup_dir.mkdir(parents=True, exist_ok=True)
    stem = BACKUP_PREFIX + time.strftime(TS_FORMAT) + suffix
    target = backup_dir / (stem + BACKUP_EXT)
    index = 2
    while target.exists():
        target = backup_dir / f"{stem}-{index}{BACKUP_EXT}"
        index += 1
    target.write_bytes(data)
    return target.name


def _text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def _redact(text: str, *docs: dict[str, Any]) -> str:
    """Replace literal secret values so a diff never echoes a key."""
    for doc in docs:
        section = _section(doc)
        for item in SCHEMA:
            if not item["secret"]:
                continue
            disk = _walk(section, item["key"])
            if not isinstance(disk, str) or not disk.strip() or _secret_marker(disk):
                continue
            text = text.replace(disk, "***")
    return text
