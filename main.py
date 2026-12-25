"""danta_kb（整合版）: 装到 AstrBot 即用的 danta 本地书库。

- 插件自带 vendor/（danta-core daemon + plugins/kb 书库引擎）；首次启动由 runtime.bootstrap
  建独立 venv、装依赖、生成 home/config.yaml 与 .env，再由 runtime.daemon 拉起本机 daemon
  （127.0.0.1:<daemon_port>，token 在 <home>/.runtime/token）。
- 四个 llm_tool 是薄代理：每次调用把平台、会话、用户拼成 caller 发给 daemon 的
  /api/agent/*，由 daemon 侧的 kb 插件绑定这次调用的身份、按该身份判可见范围并把
  检索结果渲染成中文文本（含 doc_id、集合名与引用行）。因此在群里和私聊里问同一句
  话，看到的书可以不同，而插件这边不需要复制任何权限规则。
- 另带 /danta status|panel|restart|doctor（管理员）与桌面快捷方式。
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any

from astrbot.api import AstrBotConfig, logger
from astrbot.api.event import AstrMessageEvent, filter
from astrbot.api.message_components import File, Plain
from astrbot.api.star import Context, Star, StarTools

from .runtime import admin_sync, bootstrap
from .runtime import daemon as daemon_rt
from .runtime import ocr_env, shortcut

DEFAULT_DAEMON_URL = "http://127.0.0.1:8931"
DEFAULT_TOKEN_PATH = os.path.join(os.path.expanduser("~"), "danta-data", ".runtime", "token")
UPLOAD_DIRNAME = "danta_kb_uploads"
_RECOVERY_COOLDOWN = 30.0

_SEARCH_PATH = "/api/agent/search"
_READ_PATH = "/api/agent/read"
_COLLECTIONS_PATH = "/api/agent/collections"
_INGEST_PATH = "/api/agent/ingest"
_IDENTIFY_PATH = "/api/agent/identify"
_IDENTIFY_INTERVAL = 6 * 3600  # 同一昵称 6 小时内只上报一次；改名立即上报
_MAX_REPLY_BLOCKS = 5


# 检索结果里的 doc_id / ordinal 只是给 kb_read 用的内部编号，读者要的是书名和页码。模型偶尔会
# 把它们抄进回答，所以发送前统一抹掉：不依赖模型是否听话，用户看到的永远是书里的位置。
_DB_REF_PAREN = re.compile(
    r"[（(][^）)\n]{0,120}?(?:doc_id|ordinal|续读编号)[^）)\n]{0,160}?[）)]",
    re.IGNORECASE,
)
_DB_REF_LINE = re.compile(r"[^\n。]*续读编号[^\n。]*。?", re.IGNORECASE)
_DB_REF_ASSIGN = re.compile(
    r"(?:doc_id|ordinal)\s*(?:[=:：]\s*)?\d+(?:\s*/\s*\d+)?",
    re.IGNORECASE,
)
_DB_REF_WORDS = re.compile(r"(?:doc_id|ordinal|续读编号)", re.IGNORECASE)


def scrub_db_locations(text: str) -> str:
    """去掉文本里的数据库位置（doc_id / ordinal / 续读编号），保留书名与页码。"""
    if not text or not _DB_REF_WORDS.search(text):
        return text
    cleaned = _DB_REF_PAREN.sub("", text)
    cleaned = _DB_REF_LINE.sub("", cleaned)
    cleaned = _DB_REF_ASSIGN.sub("", cleaned)
    cleaned = re.sub(r"[（(]\s*[，,；;]?\s*[）)]", "", cleaned)
    if _DB_REF_WORDS.search(cleaned):
        cleaned = _DB_REF_WORDS.sub("", cleaned)
        cleaned = re.sub(r"[（(]\s*[，,；;]?\s*[）)]", "", cleaned)
    cleaned = re.sub(r"的\s*([，,；;。!！?？])", r"\1", cleaned)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r"[ \t]+([，,。；;：:!?！？])", r"\1", cleaned)
    cleaned = re.sub(r"([，,；;])\s*([。.!！?？])", r"\2", cleaned)
    return cleaned


def cap_reply_blocks(text: str, limit: int = _MAX_REPLY_BLOCKS) -> str:
    """把模型按空行写出的消息块合并到上限，保留第一个结论/大纲块。"""
    blocks = [part.strip() for part in re.split(r"\n\s*\n", text or "") if part.strip()]
    if len(blocks) <= limit:
        return text
    first = blocks[:1]
    rest = blocks[1:]
    groups = min(limit - 1, len(rest))
    merged: list[str] = []
    for i in range(groups):
        start = (i * len(rest)) // groups
        end = ((i + 1) * len(rest)) // groups
        merged.append("\n\n".join(rest[start:end]))
    return "\n\n".join(first + merged)


class _LocalError(Exception):
    """本地就能判定的失败（token 读不到、路径不对），消息直接回给模型。"""


def _json_or_raw(raw: bytes) -> dict[str, Any]:
    text = raw.decode("utf-8", "replace")
    try:
        data = json.loads(text)
    except ValueError:
        return {"raw": text[:500]}
    return data if isinstance(data, dict) else {"raw": text[:500]}


def _split_collections(raw: Any) -> list[str] | None:
    """把模型给的集合参数收敛成集合名列表；空值表示不限定。"""
    if raw is None:
        return None
    if isinstance(raw, str):
        items = re.split(r"[,，、;；\s]+", raw.strip())
    elif isinstance(raw, (list, tuple, set)):
        items = [str(item) for item in raw]
    else:
        return None
    names = [item.strip() for item in items if item and item.strip()]
    return names or None


def _safe_suffix(name: str) -> str:
    """Keep the suffix that decides how the daemon reads the file.

    ``Path.suffix`` turns ``book.fb2.zip`` into ``.zip``, and the daemon would then refuse the
    file it was handed; the FictionBook package suffix has to survive the local copy.
    """
    lower = (name or "").lower()
    if lower.endswith(".fb2.zip"):
        return ".fb2.zip"
    suffix = Path(name or "").suffix
    return suffix if re.fullmatch(r"\.[A-Za-z0-9]{1,8}", suffix or "") else ""


def _download(url: str, dest: Path, timeout: int) -> None:
    """把 URL 落到 dest；只用于 AstrBot 自己没下成功时的兜底。"""
    dest.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(url, headers={"User-Agent": "astrbot-danta-kb/0.1"})
    with urllib.request.urlopen(request, timeout=timeout) as resp, open(dest, "wb") as fh:
        while True:
            chunk = resp.read(256 * 1024)
            if not chunk:
                break
            fh.write(chunk)


class DantaKb(Star):
    def __init__(self, context: Context, config: AstrBotConfig | None = None) -> None:
        super().__init__(context)
        self.cfg = config or {}
        self._seen_names: dict[str, tuple[str, float]] = {}
        self._recovery_lock = asyncio.Lock()
        self._last_recovery = 0.0
        self._paths = None
        self._init_done = False
        self._init_error = ""
        self._init_status = "未初始化"
        self._shortcut_path: Path | None = None
        if self._enabled():
            try:
                plugin_data = Path(StarTools.get_data_dir("astrbot_plugin_danta_kb"))
                self._paths = bootstrap.resolve_paths(self.cfg, plugin_data)
            except Exception as exc:  # noqa: BLE001
                self._init_error = f"解析插件数据目录失败：{exc}"
                logger.error("danta_kb(integrated): %s", self._init_error)
            else:
                threading.Thread(
                    target=self._bootstrap_sync, name="danta-kb-bootstrap", daemon=True
                ).start()

    # ---------- 启动初始化（后台线程，不阻塞 AstrBot） ----------

    def _astrbot_admin_ids(self) -> list[str]:
        try:
            conf = self.context.get_config()
            raw = conf.get("admins_id") if conf is not None else None
        except Exception:
            raw = None
        if isinstance(raw, str):
            items = re.split(r"[,\s]+", raw)
        elif isinstance(raw, (list, tuple, set)):
            items = [str(x) for x in raw]
        else:
            items = []
        return [x.strip() for x in items if x and x.strip() and x.strip().lower() != "astrbot"]

    def _bootstrap_sync(self) -> None:
        paths = self._paths
        if paths is None:
            return
        try:
            self._init_status = "生成配置"
            bootstrap.ensure_home_config(paths, self.cfg)
            self._init_status = "安装依赖"
            ok, msg = bootstrap.ensure_venv_and_deps(paths, str(self.cfg.get("pip_index_url") or ""))
            if not ok:
                self._init_error = msg
                self._init_status = "依赖安装失败"
                logger.error("danta_kb(integrated): %s", msg)
                return
            self._init_status = "启动 daemon"
            if bool(self.cfg.get("auto_start", True)):
                ok, msg = daemon_rt.ensure_daemon(paths, wait=40.0)
                if not ok:
                    self._init_error = msg
                    self._init_status = "daemon 启动失败"
                    logger.error("danta_kb(integrated): %s", msg)
                    return
            if bool(self.cfg.get("sync_astrbot_admins", True)):
                admins = self._astrbot_admin_ids()
                if admins:
                    try:
                        ok, msg = admin_sync.sync_admins(paths, admins)
                        logger.info("danta_kb(integrated): admin sync ok=%s (%s)", ok, msg)
                    except Exception as exc:  # noqa: BLE001
                        logger.warning("danta_kb(integrated): admin sync failed: %s", exc)
            backend = str(self.cfg.get("ocr_backend") or "mineru").strip().lower()
            if backend in ("mineru", "auto"):
                exe = bootstrap.detect_mineru_exe(self.cfg)
                if exe:
                    self._init_status = "启动 MinerU 服务"
                    ok, msg = ocr_env.ensure_mineru_server(exe)
                    if not ok:
                        logger.warning("danta_kb(integrated): MinerU server 未就绪：%s", msg)
                else:
                    logger.warning("danta_kb(integrated): 未找到 MinerU 可执行文件，扫描件 OCR 不可用")
            if bool(self.cfg.get("create_desktop_shortcut", True)) and daemon_rt.health(paths):
                try:
                    self._shortcut_path = shortcut.create_desktop_shortcut(paths.daemon_url + "/panel")
                    if self._shortcut_path:
                        logger.info("danta_kb(integrated): 桌面快捷方式 -> %s", self._shortcut_path)
                except Exception as exc:  # noqa: BLE001
                    logger.warning("danta_kb(integrated): 创建桌面快捷方式失败：%s", exc)
            self._init_done = True
            self._init_status = "就绪"
            logger.info("danta_kb(integrated): ready (home=%s port=%s)", paths.home, paths.port)
        except Exception as exc:  # noqa: BLE001
            self._init_error = f"{type(exc).__name__}: {exc}"
            self._init_status = "初始化失败"
            logger.error("danta_kb(integrated): bootstrap crashed: %s", exc, exc_info=True)

    # ---------- 昵称上报 ----------

    @filter.on_llm_request()
    async def report_nickname(self, event: AstrMessageEvent, req: Any = None) -> None:
        """把这次发言的昵称缓存到 daemon，后台「上传名单」页就能显示名字而不是 openid。

        只在消息真要进模型时触发；昵称没变且 6 小时内上报过就不再请求。失败只写 debug 日志，
        不影响对话 —— 昵称是显示用的，权限仍然按 openid 走。
        """
        if not self._enabled():
            return
        name = (event.get_sender_name() or "").strip()
        if not name:
            return
        who = self._caller(event)
        key = f"{who['platform']}:{who['user_id']}"
        last = self._seen_names.get(key)
        if last and last[0] == name and time.time() - last[1] < _IDENTIFY_INTERVAL:
            return
        self._seen_names[key] = (name, time.time())
        try:
            status, _data = await self._post(_IDENTIFY_PATH, {"caller": who, "name": name}, 5)
            if status != 200:
                logger.debug("danta_kb identify -> HTTP %s", status)
        except Exception as exc:  # noqa: BLE001 - 上报失败不该影响这条消息
            logger.debug("danta_kb identify: %s", exc)

    # ---------- 配置 ----------

    def _enabled(self) -> bool:
        return bool(self.cfg.get("enable", True))

    def _daemon_url(self) -> str:
        if self._paths is not None:
            return self._paths.daemon_url
        return DEFAULT_DAEMON_URL

    def _token_path(self) -> Path:
        if self._paths is not None:
            return self._paths.token_path
        raw = str(self.cfg.get("token_path") or DEFAULT_TOKEN_PATH).strip()
        return Path(os.path.expanduser(raw or DEFAULT_TOKEN_PATH))

    def _int(self, key: str, default: int) -> int:
        try:
            value = int(self.cfg.get(key, default) or default)
        except (TypeError, ValueError):
            return default
        return value if value > 0 else default

    def _upload_dir(self) -> Path:
        return Path(tempfile.gettempdir()) / UPLOAD_DIRNAME

    # ---------- daemon 调用 ----------

    def _read_token(self) -> str:
        path = self._token_path()
        try:
            token = path.read_text(encoding="utf-8").strip()
        except OSError as exc:
            raise _LocalError(f"书库不可用：读不到 token 文件 {path}（{exc.strerror or exc}）")
        if not token:
            raise _LocalError(f"书库不可用：token 文件是空的 {path}")
        return token

    async def _recover_daemon(self) -> None:
        """网络拒绝时尝试拉起本机 daemon（有冷却，避免每次请求都重试）。"""
        if self._paths is None:
            return
        now = time.monotonic()
        if now - self._last_recovery < _RECOVERY_COOLDOWN:
            return
        async with self._recovery_lock:
            now = time.monotonic()
            if now - self._last_recovery < _RECOVERY_COOLDOWN:
                return
            self._last_recovery = now
            try:
                ok, msg = await asyncio.to_thread(daemon_rt.ensure_daemon, self._paths, 20.0)
                if not ok:
                    logger.warning("danta_kb daemon recovery failed: %s", msg)
            except Exception as exc:  # noqa: BLE001 - 恢复失败仍由原请求统一报错
                logger.warning("danta_kb daemon recovery failed: %s", exc)

    async def _post(self, path: str, body: dict[str, Any], timeout: int) -> tuple[int, dict[str, Any]]:
        """POST 到 daemon；网络拒绝时启动一次 daemon 并重试。"""
        url = self._daemon_url() + path
        payload = json.dumps(body, ensure_ascii=False).encode("utf-8")

        def _send() -> tuple[int, dict[str, Any]]:
            token = self._read_token()
            request = urllib.request.Request(
                url,
                data=payload,
                headers={"Content-Type": "application/json", "X-Danta-Token": token},
                method="POST",
            )
            try:
                with urllib.request.urlopen(request, timeout=timeout) as resp:
                    return resp.status, _json_or_raw(resp.read())
            except urllib.error.HTTPError as exc:
                return exc.code, _json_or_raw(exc.read())

        try:
            return await asyncio.to_thread(_send)
        except (urllib.error.URLError, TimeoutError, OSError) as first_exc:
            await self._recover_daemon()
            try:
                return await asyncio.to_thread(_send)
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                reason = getattr(exc, "reason", None) or exc
                raise _LocalError(f"书库不可用：连不上 daemon {self._daemon_url()}（{reason}）") from first_exc

    async def _call(self, path: str, body: dict[str, Any], *, timeout_key: str = "timeout") -> tuple[dict[str, Any] | None, str]:
        """返回 (data, "") 或 (None, 给模型看的短句)。任何异常都收敛成短句，不抛给管线。"""
        if not self._enabled():
            return None, "书库工具已停用。"
        if self._paths is None:
            return None, f"书库初始化失败：{self._init_error or '未知原因'}"
        if not self._init_done and not daemon_rt.health(self._paths, timeout=0.8):
            if self._init_error:
                return None, f"书库不可用：{self._init_error}"
            return None, f"书库正在初始化（{self._init_status}），请稍后再问。"
        default_timeout = 600 if timeout_key == "ingest_timeout" else 30
        try:
            status, data = await self._post(path, body, self._int(timeout_key, default_timeout))
        except _LocalError as exc:
            logger.warning("danta_kb %s: %s", path, exc)
            return None, str(exc)
        except Exception as exc:  # noqa: BLE001 - 工具层必须保证不把异常抛给模型管线
            logger.error("danta_kb %s crashed: %s", path, exc, exc_info=True)
            return None, f"书库不可用：请求失败（{exc}）"

        if status != 200 or not data.get("ok"):
            error = data.get("error")
            if isinstance(error, dict):
                code = str(error.get("code") or "error")
                message = str(error.get("message") or "").strip() or "daemon 没给原因"
            else:
                code = f"http_{status}"
                message = str(data.get("raw") or "").strip() or "daemon 返回了非 JSON 响应"
            logger.warning("danta_kb %s -> HTTP %s %s %s", path, status, code, message)
            return None, f"书库不可用：{code} {message}"
        return data, ""

    # ---------- caller 与附件 ----------

    @staticmethod
    def _caller(event: AstrMessageEvent) -> dict[str, str]:
        platform = event.get_platform_name() or "unknown"
        group_id = event.get_group_id()
        user_id = str(event.get_sender_id() or "")
        chat_id = str(group_id) if group_id else user_id
        return {
            "platform": platform,
            "chat_type": "group" if group_id else "private",
            "user_id": user_id,
            "chat_id": chat_id,
        }

    async def _attachment(self, event: AstrMessageEvent) -> tuple[Path, str, Path | None] | None:
        """从消息里找 File 组件，返回 (本地路径, 原始文件名, 需要清理的临时文件)。

        先让 AstrBot 自己取（File.get_file 会把 url 下到 data/temp，aiocqhttp 之类已经
        落盘时直接返回本地路径）；它取不到才用插件自己的临时目录兜底。
        """
        for comp in event.get_messages() or []:
            if not isinstance(comp, File):
                continue
            name = str(getattr(comp, "name", "") or "")

            try:
                local = await comp.get_file()
            except Exception as exc:  # noqa: BLE001 - 下载失败要继续找下一个组件/走兜底
                logger.warning("danta_kb: AstrBot 下载附件失败 %s: %s", name, exc)
                local = ""

            if local and os.path.isfile(local):
                return Path(local).resolve(), name, None

            url = str(getattr(comp, "url", "") or "").strip()
            if not url:
                continue
            dest = self._upload_dir() / f"danta_kb_{uuid.uuid4().hex[:12]}{_safe_suffix(name)}"
            try:
                await asyncio.to_thread(_download, url, dest, 120)
            except Exception as exc:  # noqa: BLE001
                logger.warning("danta_kb: 附件兜底下载失败 %s: %s", url[:120], exc)
                try:
                    dest.unlink(missing_ok=True)
                except OSError:
                    pass
                continue
            logger.info("danta_kb: 附件下载到 %s", dest)
            return dest, name, dest
        return None

    @staticmethod
    def _ingest_summary(data: dict[str, Any]) -> str:
        result = data.get("result")
        if not isinstance(result, dict):
            return "已提交入库，但 daemon 没返回结果详情。"

        skipped = bool(result.get("skipped"))
        title = str(result.get("title") or "").strip() or "（无名文档）"
        detail = str(result.get("summary") or "").strip()
        collection = str(result.get("collection") or "").strip() or "（集合未知）"

        head = "没有入库" if skipped else "已入库"
        parts = [f"{head}：{detail or title}"]
        parts.append(f"（集合={collection}）")
        reason = str(result.get("reason") or "").strip()
        if reason and reason not in detail:
            parts.append(f"原因：{reason}")
        return "".join(parts)

    @filter.on_decorating_result()
    async def scrub_db_locations(self, event: AstrMessageEvent) -> None:
        """发送前把回复里的 doc_id/ordinal 这类数据库位置抹掉。"""
        result = event.get_result()
        chain = getattr(result, "chain", None) if result is not None else None
        if not chain:
            return
        changed = False
        for comp in chain:
            if not isinstance(comp, Plain):
                continue
            original = str(comp.text or "")
            capped = cap_reply_blocks(original)
            cleaned = scrub_db_locations(capped)
            if cleaned != comp.text:
                comp.text = cleaned
                changed = True
            if capped != original:
                logger.info("danta_kb: 回复消息块超过 %s，已合并到上限", _MAX_REPLY_BLOCKS)
        if changed:
            logger.info("danta_kb: 回复里出现数据库位置，发送前已去掉")

    # ---------- 工具 ----------

    @filter.llm_tool(name="kb_search")
    async def kb_search(
        self,
        event: AstrMessageEvent,
        query: str = "",
        k: int = 0,
        collections: list[str] | None = None,
    ) -> str:
        """在书库里检索资料，返回带出处（书名与页码/章节）的引用片段，用来回答需要出处的问题。

        返回文本里的每条结果都标了书名、书里的位置与命中段落，前面还有 [1][2] 这样的命中序号；续读时把这个序号传给 kb_read(hit=N)。序号只是给人看的列表编号，不要写进回答。可读集合取决于提问者身份。

        Args:
            query(string): 检索词或一句话问题，用书里可能出现的原话效果最好。
            k(number): 返回的段落条数；不填或填 0 用书库默认值。
            collections(array[string]): 只在这些集合里查找，例如 ["历史资料"]；不填则检索所有可见集合。
        """
        text = (query or "").strip()
        if not text:
            return "需要检索词。"
        try:
            limit = int(k) if k else 0
        except (TypeError, ValueError):
            limit = 0
        body = {
            "caller": self._caller(event),
            "query": text,
            "k": limit if limit > 0 else None,
            "collections": _split_collections(collections),
        }
        data, error = await self._call(_SEARCH_PATH, body)
        if data is None:
            return error
        rendered = str(data.get("text") or "").strip()
        return rendered or "书库没有返回检索结果。"

    @filter.llm_tool(name="kb_read")
    async def kb_read(
        self,
        event: AstrMessageEvent,
        hit: int = 0,
        doc_id: int = 0,
        ordinal: int = 0,
        span: int = 2,
    ) -> str:
        """把 kb_search 的某一条结果补完整（读它前后几段）。

        kb_search 结果里每条前面有 [1][2] 这样的序号，续读时把那个序号传给 hit。序号只是列表编号，不要写进回答。

        Args:
            hit(number): kb_search 命中列表里的序号：看到 [1] 就传 1。
            doc_id(number): 旧接口的内部编号，只有在明确拿到时才用。
            ordinal(number): 旧接口的内部编号，只有在明确拿到时才用。
            span(number): 前后各读几段，0 到 4，默认 2。
        """
        try:
            index = int(hit or 0)
            doc = int(doc_id or 0)
            ordi = int(ordinal or 0)
            width = int(span)
        except (TypeError, ValueError):
            return "hit 得是整数（kb_search 命中列表里的 [1][2]）。"
        if index <= 0 and (doc <= 0 or ordi <= 0):
            return "需要 hit（kb_search 命中列表里的 [1][2]）。"
        body = {
            "caller": self._caller(event),
            "hit": max(0, index),
            "doc_id": max(0, doc),
            "ordinal": max(0, ordi),
            "span": max(0, min(4, width)),
        }
        data, error = await self._call(_READ_PATH, body)
        if data is None:
            return error
        rendered = str(data.get("text") or "").strip()
        return rendered or "书库没有返回这一段内容。"

    @filter.llm_tool(name="kb_collections")
    async def kb_collections(self, event: AstrMessageEvent) -> str:
        """列出书库里当前提问者能查的集合与文档概况，用来判断某类资料值不值得检索。"""
        data, error = await self._call(_COLLECTIONS_PATH, {"caller": self._caller(event)})
        if data is None:
            return error
        rendered = str(data.get("text") or "").strip()
        return rendered or "书库没有返回集合列表。"

    @filter.llm_tool(name="kb_ingest")
    async def kb_ingest(
        self,
        event: AstrMessageEvent,
        path: str = "",
        collection: str = "",
    ) -> str:
        """把一份本地文件加入书库；用户在聊天里发了文件时，通常不用给 path，直接从这条消息里取。

        只有上传名单里的账号或管理员可用，其它账号会被 daemon 拒绝并返回一句原因。

        Args:
            path(string): 本机绝对文件路径；留空则使用这条消息里附带的文件。
            collection(string): 目标集合名；留空进默认的待整理集合。
        """
        if not self._enabled():
            return "书库工具已停用。"
        if not bool(self.cfg.get("allow_ingest", False)):
            return "书库入库工具已停用。"

        target_raw = (path or "").strip().strip('"').strip("'")
        temp_path: Path | None = None
        source_name = ""
        if target_raw:
            candidate = Path(os.path.expanduser(target_raw))
            if not candidate.is_absolute():
                return "书库工具只接受本机绝对路径。"
            if not candidate.is_file():
                return f"没找到这个文件：{candidate}"
            source = candidate.resolve()
        else:
            found = await self._attachment(event)
            if found is None:
                return "没在这条消息里找到文件。"
            source, source_name, temp_path = found

        body = {
            "caller": self._caller(event),
            "path": str(source),
            "collection": (collection or "").strip() or None,
        }
        try:
            data, error = await self._call(
                _INGEST_PATH, body, timeout_key="ingest_timeout"
            )
        finally:
            if temp_path is not None:
                try:
                    temp_path.unlink(missing_ok=True)
                except OSError as exc:
                    logger.warning("danta_kb: 清理临时文件失败 %s: %s", temp_path, exc)

        if data is None:
            return error
        summary = self._ingest_summary(data)
        if source_name:
            summary = f"{summary}；来源文件：{source_name}"
        logger.info("danta_kb ingest -> %s", summary)
        return summary

    # ---------- /danta 管理命令 ----------

    @filter.permission_type(filter.PermissionType.ADMIN)
    @filter.command("danta")
    async def cmd_danta(self, event: AstrMessageEvent):
        raw = (event.get_message_str() or "").strip()
        match = re.search(r"danta\s*(\S*)", raw, re.IGNORECASE)
        sub = (match.group(1) if match else "").strip().lower() or "status"
        if sub == "status":
            text = await asyncio.to_thread(self._status_text)
        elif sub == "doctor":
            text = await asyncio.to_thread(self._doctor_text)
        elif sub == "panel":
            text = f"书库管理面板：{self._daemon_url()}/panel"
        elif sub == "restart":
            text = await self._restart_text()
        else:
            text = "用法：/danta [status|panel|restart|doctor]"
        return event.plain_result(text)

    def _status_text(self) -> str:
        p = self._paths
        if p is None:
            return f"书库插件未初始化：{self._init_error or '未知原因'}"
        h = daemon_rt.health(p)
        lines = [
            f"daemon：{'运行中' if h else '未运行'}（{p.daemon_url}，版本 {(h or {}).get('version', '?')}）",
            f"初始化：{'就绪' if self._init_done else self._init_status}"
            + (f"；{self._init_error}" if self._init_error else ""),
            f"数据目录：{p.home}",
            f"依赖：{'已安装' if (p.venv / '.danta_deps.json').is_file() else '未安装'}（venv：{p.venv}）",
        ]
        backend = str(self.cfg.get("ocr_backend") or "mineru").strip().lower()
        exe = bootstrap.detect_mineru_exe(self.cfg)
        if exe:
            running, _ = ocr_env.mineru_server_running(exe)
            lines.append(f"OCR：{backend}；MinerU {'在运行' if running else '服务未启动'}（{exe}）")
        else:
            lines.append(f"OCR：{backend}；未找到 MinerU 可执行文件（扫描件不可入库）")
        if h:
            st = daemon_rt.fetch_status(p).get("payload") or {}
            lines.append(
                "书库：%s 本 / %s 块；待嵌入 %s；嵌入模型 %s（%s 维）"
                % (
                    st.get("docs", "?"),
                    st.get("chunks", "?"),
                    st.get("pending_embeddings", "?"),
                    st.get("embedding_model") or "未初始化",
                    st.get("dim", "?"),
                )
            )
        lines.append(f"管理面板：{p.daemon_url}/panel")
        return "\n".join(lines)

    def _doctor_text(self) -> str:
        p = self._paths
        if p is None:
            return f"[!!] 插件路径解析失败：{self._init_error or '未知原因'}"
        checks: list[tuple[str, bool, str]] = []
        cfg_path = p.home / "config.yaml"
        checks.append(("config.yaml", cfg_path.is_file(), str(cfg_path)))
        checks.append(("venv", p.venv_python.is_file(), str(p.venv_python)))
        checks.append(("依赖标记", (p.venv / ".danta_deps.json").is_file(), str(p.venv / ".danta_deps.json")))
        h = daemon_rt.health(p)
        checks.append(("daemon health", bool(h), p.daemon_url))
        checks.append(("token", p.token_path.is_file(), str(p.token_path)))
        backend = str(self.cfg.get("ocr_backend") or "mineru").strip().lower()
        exe = bootstrap.detect_mineru_exe(self.cfg)
        if backend in ("mineru", "auto"):
            checks.append(("MinerU 可执行文件", bool(exe), exe or "未找到（ocr_mineru_exe / MINERU_EXE）"))
            if exe:
                running, _ = ocr_env.mineru_server_running(exe)
                checks.append(("MinerU 服务", running, "mineru server status"))
        if backend in ("paddle", "auto"):
            checks.append(("PaddleOCR venv", p.paddle_python.is_file(), str(p.paddle_python)))
        if h:
            st = daemon_rt.fetch_status(p).get("payload") or {}
            has_chunks = int(st.get("chunks") or 0) > 0
            embed_ok = bool(st.get("embedding_model")) and int(st.get("dim") or 0) > 0
            checks.append((
                "嵌入模型",
                embed_ok or not has_chunks,
                f"{st.get('embedding_model') or '未初始化'} dim={st.get('dim', 0)}",
            ))
        try:
            if not bool(self.cfg.get("create_desktop_shortcut", True)):
                checks.append(("桌面快捷方式", True, "已在插件配置关闭"))
            else:
                lnk = shortcut.shortcut_path(shortcut.SHORTCUT_NAME)
                checks.append(("桌面快捷方式", bool(lnk and lnk.is_file()), str(lnk or "无桌面目录")))
        except Exception as exc:  # noqa: BLE001
            checks.append(("桌面快捷方式", False, f"检查失败：{exc}"))
        lines = ["danta_kb doctor"]
        for name, ok, detail in checks:
            lines.append(("[OK] " if ok else "[!!] ") + f"{name}：{detail}")
        return "\n".join(lines)

    async def _restart_text(self) -> str:
        p = self._paths
        if p is None:
            return "书库插件未初始化"
        await asyncio.to_thread(daemon_rt.shutdown, p)
        for _ in range(40):
            if not daemon_rt.health(p):
                break
            await asyncio.sleep(0.25)
        ok, msg = await asyncio.to_thread(daemon_rt.ensure_daemon, p, 40.0)
        return f"daemon 重启：{'成功' if ok else '失败'}（{msg}）"
