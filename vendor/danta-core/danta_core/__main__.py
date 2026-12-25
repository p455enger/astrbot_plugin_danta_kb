"""Command line for danta-core.

    python -m danta_core --search "集体化时期富农经历了什么"
    python -m danta_core --status
    python -m danta_core --start / --stop / --daemon-status   # 本机常驻服务
    python -m danta_core --serve          # HTTP JSON 前台（登录自启/调试）
    python -m danta_core --mcp            # MCP stdio（DSH 用；自动带起 daemon）
"""

from __future__ import annotations

import argparse
import http.cookiejar as cookiejar
import json
import os
import socket
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace

from . import __version__
from .engine import DantaEngine, resolve_home
from .http import DEFAULT_HOST, DEFAULT_PORT, serve
from .mcp import serve_stdio
from .runtime import sanitize_proxy_env


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="danta-core",
        allow_abbrev=False,
        description="Danta 共享核心：本地书库检索/入库之上的 MCP 与 HTTP 出口。",
    )
    parser.add_argument("--home", help="Danta 运行目录（默认 $DANTA_HOME 或 ~/danta-data）")
    parser.add_argument("--version", action="version", version=f"danta-core {__version__}")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--serve", action="store_true", help="前台启动 HTTP JSON 服务")
    mode.add_argument("--mcp", action="store_true",
                      help="MCP stdio 薄代理（daemon 没起会先拉起）")
    mode.add_argument("--mcp-direct", action="store_true",
                      help="MCP stdio 但直接在本进程加载书库（调试/离线用）")
    mode.add_argument("--start", action="store_true", help="后台启动 daemon 并等待就绪")
    mode.add_argument("--stop", action="store_true", help="停止 daemon")
    mode.add_argument("--daemon-status", action="store_true", help="daemon 是否在运行")
    mode.add_argument("--autostart-install", action="store_true",
                      help="注册登录自启（HKCU Run，不需要管理员）")
    mode.add_argument("--autostart-remove", action="store_true", help="移除登录自启")
    mode.add_argument("--search", metavar="QUERY", help="命令行检索并打印 JSON")
    mode.add_argument("--status", action="store_true", help="打印书库状态")
    mode.add_argument("--list", action="store_true", help="列出书目（--collection 过滤）")
    mode.add_argument("--trash", action="store_true", help="列出回收站里的书")
    mode.add_argument("--read", metavar="DOC_ID", type=int, help="读一本书某块附近的内容")
    mode.add_argument("--ingest", metavar="PATH", help="入库一个文件或网址")
    mode.add_argument("--ocr-pdf", metavar="PATH",
                      help="只把扫描件 OCR 成 markdown（不写书库；可在另一台机器上跑）")
    mode.add_argument("--ocr-worker", action="store_true",
                      help="从远端 daemon 认领 OCR 任务，在本机跑 tesseract 后把 markdown 传回")
    mode.add_argument("--route-build", action="store_true",
                      help="重建集合路由索引（knowledge/router.json）：每条集合的向量质心")
    mode.add_argument("--ann-build", action="store_true",
                      help="重建二值 ANN 索引（knowledge/kb.ann）：符号位 + fp16 行，稠密通道改读它")
    mode.add_argument("--fts-words-build", action="store_true",
                      help="重建按词 FTS 索引（chunks_fts_words）：拉丁/西里尔查询的 BM25 改走词表")
    mode.add_argument("--ocr-audit", action="store_true",
                      help="列出正文可能乱掉的文档：OCR 语言错、cp1251 文本层、字体乱码")
    mode.add_argument("--reocr-doc", action="extend", nargs="+", type=int, default=[],
                      metavar="DOC_ID",
                      help="用源 PDF 原地重 OCR（可给多个 id；配合 --ocr-lang、--reocr-workers）")
    mode.add_argument("--recode-doc", action="extend", nargs="+", type=int, default=[],
                      metavar="DOC_ID",
                      help="原地修复 cp1251 被当成 latin-1 的文本层（可给多个 id）")
    mode.add_argument("--collections-list", action="store_true", help="列出集合及其可见性")
    mode.add_argument("--rm", metavar="DOC_ID", type=int, help="把一本书移进回收站")
    mode.add_argument("--restore", metavar="DOC_ID", type=int, help="从回收站恢复一本书")
    mode.add_argument("--purge", metavar="DOC_ID", type=int, help="彻底删除一本书（回收站里的，或先入库再删）")
    mode.add_argument("--embed", action="store_true", help="补齐待嵌入的块（--doc 收窄范围）")
    mode.add_argument("--import", dest="import_path", metavar="PATH",
                      help="导入翻译稿件（epub/pdf/docx/txt/md/html，目录也行）")
    mode.add_argument("--export", metavar="BOOK_ID", type=int, help="导出翻译书（--format md/epub/pdf）")
    mode.add_argument("--restart-wait", action="store_true",
                      help="辅助进程：等旧 daemon 退出后拉起新 daemon（service.py 内部用）")
    mode.add_argument("--admin-passwd", action="store_true",
                      help="交互式设置管理员口令（首次运行即启用登录）")
    mode.add_argument("--onboard", action="store_true",
                      help="给朋友的机器生成邀请脚本（建号 + 一次性链接 + Tailscale 入网）")
    mode.add_argument("--onboard-key", metavar="APIKEY",
                      help="保存 Tailscale API key（Settings -> Keys 生成，tskey-api-...）")
    mode.add_argument("--onboard-revoke", metavar="NAME",
                      help="撤销朋友的账号、邀请链接和 Tailscale auth key")
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--token", default="",
                        help="HTTP 的 X-Danta-Token（默认读 DANTA_CORE_TOKEN 或 <home>/.runtime/token）")
    parser.add_argument("--name", default="admin", help="管理员用户名（--admin-passwd）")
    parser.add_argument("--k", type=int, default=6, help="检索条数（--search）")
    parser.add_argument("--collections", default="", help="逗号分隔的集合名（--search）")
    parser.add_argument("--collection", default="", help="集合名（--list / --ingest 用）")
    parser.add_argument("--ordinal", type=int, default=0, help="块号（--read）")
    parser.add_argument("--span", type=int, default=2, help="前后各读几块（--read）")
    parser.add_argument("--limit", type=int, default=50, help="最多几本（--list / --trash）")
    parser.add_argument("--on-duplicate", default="skip", choices=("skip", "replace", "keep"),
                        help="重复文件怎么处理（--ingest）")
    parser.add_argument("--out", default="",
                        help="输出目录或 .md 文件路径（--ocr-pdf，默认与源文件同目录）")
    parser.add_argument("--ocr-lang", default="",
                        help="OCR 语言，如 rus、deu+eng，或 auto 自动识别（--ocr-pdf；默认用配置里的 ocr_lang）")
    parser.add_argument("--ocr-dpi", type=int, default=0,
                        help="OCR 渲染 DPI（--ocr-pdf；默认用配置里的 ocr_dpi）")
    parser.add_argument("--reocr-workers", type=int, default=4,
                        help="重 OCR 时并行跑几页（--reocr-doc，默认 4）")
    parser.add_argument("--doc", action="append", type=int, default=[],
                        help="只处理这些 doc id（--embed，可重复）")
    parser.add_argument("--title", default="", help="书名（--import，默认用文件名）")
    parser.add_argument("--owner", default="", help="负责人 openid（--import，起试译前必须有）")
    parser.add_argument("--format", default="md", choices=("md", "epub", "pdf"),
                        help="导出格式（--export）")
    parser.add_argument("--server", default="",
                        help="daemon 地址（--ocr-worker，默认 http://127.0.0.1:8931）")
    parser.add_argument("--ocr-user", default="",
                        help="worker 登录账号（--ocr-worker，默认 DANTA_OCR_USER）")
    parser.add_argument("--ocr-password", default="",
                        help="worker 登录口令（--ocr-worker，默认 DANTA_OCR_PASSWORD）")
    parser.add_argument("--worker-name", default="",
                        help="这台 worker 的名字（--ocr-worker，默认主机名）")
    parser.add_argument("--once", action="store_true",
                        help="只处理一个任务就退出（--ocr-worker）")
    parser.add_argument("--interval", type=int, default=10,
                        help="队列空时多久再问一次，秒（--ocr-worker）")
    parser.add_argument("--role", default="admin", choices=("admin", "editor", "viewer"),
                        help="新账号的角色（--onboard，默认 admin）")
    parser.add_argument("--onboard-ttl", type=int, default=24,
                        help="邀请有效期，小时（--onboard，默认 24）")
    parser.add_argument("--session-days", type=int, default=30,
                        help="新账号的会话有效期，天（--onboard，默认 30）")
    parser.add_argument("--serve-base", default="",
                        help="朋友访问的服务地址（--onboard，默认 Tailscale HTTPS 域名）")
    parser.add_argument("--no-worker", action="store_true",
                        help="邀请脚本不安装 OCR worker（--onboard）")
    parser.add_argument("--no-tailscale", action="store_true",
                        help="不申请 Tailscale auth key（--onboard，调试用）")
    parser.add_argument("--force", action="store_true",
                        help="账号已存在时重置它的口令与角色（--onboard）")
    return parser


def _utf8_stdio() -> None:
    """Windows 控制台默认 GBK，书里的 \\u200e 之类字符会让 print 直接抛 UnicodeEncodeError。"""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass


def _token_for(home, explicit: str) -> str:
    from .runtime import ensure_token

    return (explicit or os.environ.get("DANTA_CORE_TOKEN", "")).strip() or ensure_token(home)


def _restart_wait(home, host: str, port: int) -> int:
    """Helper process for the 服务 page: wait for the old daemon to exit, then start a fresh one.

    Restart driven from inside the daemon would kill the process that is still writing the HTTP
    response, so the panel spawns this detached helper and answers immediately; the helper owns
    the stop → start handoff.
    """
    from . import launcher
    from .runtime import health, log_path

    deadline = time.time() + 45.0
    while time.time() < deadline and health(home, host=host, port=port) is not None:
        time.sleep(0.3)
    payload: dict | None = None
    error = ""
    for attempt in range(12):
        payload, error = launcher.ensure_daemon(home, host=host, port=port)
        if payload:
            break
        time.sleep(0.5 + attempt * 0.5)
    try:
        with open(log_path(home), "a", encoding="utf-8") as fh:
            fh.write(json.dumps({"ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
                                 "restart_wait": True, "ok": bool(payload), "error": error},
                                ensure_ascii=False) + "\n")
    except OSError:
        pass
    return 0 if payload else 1


def _admin_passwd(home, name: str) -> int:
    """Set the admin password from a terminal. The web UI can only log in, never set it."""
    import getpass

    from . import auth

    password = getpass.getpass("设置管理员口令（至少 8 位）：")
    if password != getpass.getpass("再输一次："):
        print("两次输入不一致", file=sys.stderr)
        return 1
    engine = SimpleNamespace(home=home)
    try:
        if auth.status(engine).get("enabled"):
            payload = auth.set_password(engine, {"name": name or "admin", "password": password})
        else:
            payload = auth.bootstrap(engine, {"name": name or "admin", "password": password})
    except Exception as exc:
        print(json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"},
                         ensure_ascii=False, indent=2))
        return 1
    print(json.dumps({"ok": True, **payload}, ensure_ascii=False, indent=2))
    return 0


def _ocr_pdf(engine, args) -> int:
    """OCR one scan to markdown without touching the library.

    The point is remote work: an editor with the scans on their own machine runs this and
    uploads the resulting .md, so the OCR cost (and the tesseract install) stays off the
    daemon host. Page headings keep the printed page numbers, so citations still resolve.
    """
    source = Path(str(args.ocr_pdf)).expanduser()
    if not source.is_file():
        print(json.dumps({"ok": False, "error": f"不是可读的文件：{source}"}, ensure_ascii=False))
        return 1
    if args.ocr_dpi < 0:
        print(json.dumps({"ok": False, "error": "DPI 不能是负数"}, ensure_ascii=False))
        return 1
    out_arg = str(args.out or "").strip()
    out_path = Path(out_arg).expanduser() if out_arg else None
    target_file = None
    out_dir = source.parent
    if out_path is not None:
        if out_path.suffix.lower() == ".md":
            target_file = out_path
            out_dir = out_path.parent
        else:
            out_dir = out_path
    options, lang_info = engine.ocr_options_for(source, args.ocr_lang, args.ocr_dpi)
    # engine.ocr_options_for() touches engine.kb, which registers danta_plugin_kb; importing the
    # converter before that is what made a bare CLI process fail with ModuleNotFoundError.
    from danta_plugin_kb import ocr as ocr_mod
    try:
        written = ocr_mod.convert(source, out_dir=out_dir, tesseract=options.tesseract,
                                  lang=options.lang, dpi=options.dpi, backend=options.backend)
    except Exception as exc:  # noqa: BLE001 - the CLI reports failures as JSON, not tracebacks
        print(json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"},
                         ensure_ascii=False))
        return 1
    written = Path(written)
    if target_file is not None and written != target_file:
        target_file.parent.mkdir(parents=True, exist_ok=True)
        written.replace(target_file)
        written = target_file
    out = {"ok": True, "output": str(written), "lang": options.lang,
           "dpi": options.dpi, "backend": options.backend}
    if lang_info:
        out["detected"] = lang_info
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


class _WorkerSession:
    """Cookie-holding HTTP client for one daemon: the worker logs in once and keeps the session."""

    def __init__(self, base: str):
        self.base = base.rstrip("/")
        self.jar = cookiejar.CookieJar()
        self.opener = urllib.request.build_opener(
            urllib.request.HTTPCookieProcessor(self.jar))

    def call(self, path: str, *, data: dict | None = None, raw: bytes | None = None,
             content_type: str = "", timeout: float = 60.0) -> tuple[int, bytes]:
        request = urllib.request.Request(self.base + path)
        if raw is not None:
            request.data = raw
            request.add_header("Content-Type", content_type or "application/octet-stream")
        elif data is not None:
            request.data = json.dumps(data, ensure_ascii=False).encode("utf-8")
            request.add_header("Content-Type", "application/json")
        try:
            with self.opener.open(request, timeout=timeout) as response:
                return int(response.status), response.read()
        except urllib.error.HTTPError as exc:
            return int(exc.code), exc.read()


def _ocr_audit(engine, args) -> int:
    from . import reocr as reocr_mod

    try:
        report = reocr_mod.audit(engine, limit=int(getattr(args, "limit", 0) or 0))
    except Exception as exc:  # noqa: BLE001
        print(json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"},
                         ensure_ascii=False))
        return 1
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


def _repair(engine, args) -> int:
    """--recode-doc / --reocr-doc: fix the text of existing documents without changing ids."""
    from . import reocr as reocr_mod

    def progress(text: str) -> None:
        print(text, file=sys.stderr, flush=True)

    failures = 0
    for doc_id in args.recode_doc:
        try:
            print(json.dumps(reocr_mod.recode_doc(engine, doc_id, progress=progress),
                             ensure_ascii=False))
        except Exception as exc:  # noqa: BLE001
            failures += 1
            print(json.dumps({"ok": False, "id": doc_id, "action": "recode",
                              "error": f"{type(exc).__name__}: {exc}"}, ensure_ascii=False))
    for doc_id in args.reocr_doc:
        try:
            lang = args.ocr_lang
            if not lang:
                info = reocr_mod.describe(engine, doc_id)
                lang = reocr_mod.suggest_lang(title=info["title"], current=info["ocr_lang"])
            print(json.dumps(reocr_mod.reocr_doc(
                engine, doc_id, lang=lang, dpi=args.ocr_dpi,
                workers=int(args.reocr_workers or 1), progress=progress), ensure_ascii=False))
        except Exception as exc:  # noqa: BLE001
            failures += 1
            print(json.dumps({"ok": False, "id": doc_id, "action": "reocr",
                              "error": f"{type(exc).__name__}: {exc}"}, ensure_ascii=False))
    return 1 if failures else 0


def _ann_build(engine, args) -> int:
    """Rebuild ``knowledge/kb.ann`` (sign bits + fp16 rows) from the stored vectors."""
    engine.kb
    from danta_plugin_kb import ann as ann_mod, store as store_mod

    dim = int(store_mod.meta_get(engine.conn, "embed_dim", "0") or 0)
    if dim <= 0:
        print(json.dumps({"ok": False, "error": "库里的 embed_dim 未知：先跑一次嵌入"},
                         ensure_ascii=False))
        return 1
    started = time.perf_counter()
    try:
        payload = ann_mod.build(engine.conn, engine.kb._db_path(engine.config), dim,
                                progress=(lambda text: print(text, flush=True)))
    except Exception as exc:
        print(json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"},
                         ensure_ascii=False))
        return 1
    payload["elapsed_seconds"] = round(time.perf_counter() - started, 1)
    print(json.dumps(payload, ensure_ascii=False, indent=1))
    return 0


def _fts_words_build(engine, args) -> int:
    """Rebuild the word index used by BM25 for Latin/Cyrillic queries (about a minute)."""
    engine.kb
    from danta_plugin_kb import store as store_mod

    try:
        payload = store_mod.rebuild_fts_words(
            engine.conn, progress=(lambda text: print(text, flush=True)))
    except Exception as exc:
        print(json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"},
                         ensure_ascii=False))
        return 1
    payload["ok"] = True
    print(json.dumps(payload, ensure_ascii=False, indent=1))
    return 0


def _route_build(engine, args) -> int:
    """Rebuild ``knowledge/router.json`` from vectors already in the library.

    Cheap to re-run after big ingests (the index is one centroid per collection).
    """
    engine.kb
    from danta_plugin_kb import router as router_mod, store as store_mod

    dim = int(store_mod.meta_get(engine.conn, "embed_dim", "0") or 0)
    if dim <= 0:
        print(json.dumps({"ok": False, "error": "库里的 embed_dim 未知：先跑一次嵌入"},
                         ensure_ascii=False))
        return 1
    try:
        payload = router_mod.build(engine.conn, engine.kb._db_path(engine.config), dim,
                                   precision="fp16")
    except Exception as exc:  # a partial index is worse than a loud failure
        print(json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"},
                         ensure_ascii=False))
        return 1
    print(json.dumps(payload, ensure_ascii=False, indent=1))
    return 0


def _worker_report(session: _WorkerSession, task_id: str, error: str) -> bool:
    status, payload = session.call(f"/api/ocr/tasks/{task_id}/fail", data={"error": error})
    if status != 200:
        print(f"danta-core: 任务 {task_id} 失败，回报也失败：HTTP {status} {payload[:200]!r}",
              file=sys.stderr)
    return False


def _ocr_worker_one(engine, session: _WorkerSession, task: dict) -> bool:
    """Claim -> download -> OCR here -> upload markdown. Returns True when the daemon took it."""
    task_id = str(task.get("id") or "")
    name = Path(str(task.get("name") or "scan.pdf")).name or "scan.pdf"
    status, payload = session.call(f"/api/ocr/tasks/{task_id}/source", timeout=300)
    if status != 200 or not payload:
        return _worker_report(session, task_id, f"下载源文件失败：HTTP {status}")
    with tempfile.TemporaryDirectory(prefix="danta-ocr-") as tmp:
        source = Path(tmp) / name
        source.write_bytes(payload)
        try:
            options, _detected = engine.ocr_options_for(
                source, str(task.get("lang") or ""), int(task.get("dpi") or 0))
            from danta_plugin_kb import ocr as ocr_mod  # noqa: PLC0415
            written = ocr_mod.convert(source, out_dir=Path(tmp), tesseract=options.tesseract,
                                      lang=options.lang, dpi=options.dpi,
                                      title=str(task.get("title") or "") or None,
                                      backend=options.backend)
            text = Path(written).read_bytes()
        except Exception as exc:  # noqa: BLE001 - reported to the daemon, not to a traceback
            return _worker_report(session, task_id, f"{type(exc).__name__}: {exc}")
    status, payload = session.call(f"/api/ocr/tasks/{task_id}/result", raw=text,
                                   content_type="text/markdown; charset=utf-8", timeout=600)
    if status != 200:
        print(f"danta-core: 任务 {task_id} 回传失败：HTTP {status} {payload[:300]!r}",
              file=sys.stderr)
        return False
    print(json.dumps({"ok": True, "task": task_id, "name": name, "lang": options.lang},
                     ensure_ascii=False), flush=True)
    return True


def _ocr_worker(engine, args) -> int:
    """Run one OCR worker against a daemon until interrupted (or one task with --once)."""
    base = str(args.server or "").strip() or f"http://{args.host}:{args.port}"
    user = str(args.ocr_user or os.environ.get("DANTA_OCR_USER") or "")
    password = str(args.ocr_password or os.environ.get("DANTA_OCR_PASSWORD") or "")
    worker = str(args.worker_name or "").strip() or socket.gethostname() or "worker"
    if not user or not password:
        print(json.dumps({"ok": False, "error": "需要 --ocr-user 与 --ocr-password"
                          "（或环境变量 DANTA_OCR_USER / DANTA_OCR_PASSWORD）"},
                         ensure_ascii=False))
        return 1
    session = _WorkerSession(base)
    status, payload = session.call("/api/auth/login", data={"name": user, "password": password})
    try:
        login = json.loads(payload.decode("utf-8"))
    except ValueError:
        login = {}
    if status != 200:
        message = (login.get("error") or {}).get("message") or f"登录失败：HTTP {status}"
        print(json.dumps({"ok": False, "error": message}, ensure_ascii=False))
        return 1
    if login.get("must_change"):
        print(json.dumps({"ok": False, "error": "这个账号还在用临时口令：先在 /login 自助改密，"
                          "再用新口令跑 worker"}, ensure_ascii=False))
        return 1
    print(json.dumps({"ok": True, "worker": worker, "server": base,
                      "account": login.get("user")}, ensure_ascii=False), flush=True)
    processed = 0
    while True:
        status, payload = session.call("/api/ocr/tasks/claim", data={})
        if status != 200:
            print(json.dumps({"ok": False, "error": f"认领任务失败：HTTP {status}"},
                             ensure_ascii=False))
            return 1
        try:
            task = (json.loads(payload.decode("utf-8")) or {}).get("task")
        except ValueError:
            task = None
        if not task:
            if args.once:
                break
            time.sleep(max(1, int(args.interval)))
            continue
        _ocr_worker_one(engine, session, task)
        processed += 1
        if args.once:
            break
    print(json.dumps({"ok": True, "worker": worker, "processed": processed},
                     ensure_ascii=False), flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    _utf8_stdio()
    sanitize_proxy_env()
    args = build_parser().parse_args(argv)
    if args.start or args.stop or args.daemon_status or args.autostart_install or args.autostart_remove:
        from . import launcher

        home = resolve_home(args.home)
        if args.autostart_install:
            cmd = launcher.install_autostart(home)
            print(json.dumps({"ok": True, "run_key": "HKCU\\...\\Run",
                              "value": "danta-core-daemon", "cmd": str(cmd)},
                             ensure_ascii=False, indent=2))
            return 0
        if args.autostart_remove:
            removed = launcher.uninstall_autostart()
            print(json.dumps({"ok": True, "removed": removed}, ensure_ascii=False, indent=2))
            return 0
        if args.start:
            payload, error = launcher.ensure_daemon(home, host=args.host, port=args.port)
            if not payload:
                print(json.dumps({"ok": False, "error": error}, ensure_ascii=False, indent=2))
                return 1
            print(json.dumps({"ok": True, **launcher.daemon_info(home, host=args.host,
                                                                 port=args.port)},
                             ensure_ascii=False, indent=2))
            return 0
        if args.stop:
            ok, message = launcher.stop_daemon(home, host=args.host, port=args.port)
            print(json.dumps({"ok": ok, "message": message}, ensure_ascii=False, indent=2))
            return 0 if ok else 1
        print(json.dumps(launcher.daemon_info(home, host=args.host, port=args.port),
                         ensure_ascii=False, indent=2))
        return 0
    if args.restart_wait or args.admin_passwd:
        home = resolve_home(args.home)
        if args.restart_wait:
            return _restart_wait(home, args.host, args.port)
        return _admin_passwd(home, args.name)
    if args.mcp:
        from .proxy import serve_proxy

        serve_proxy(resolve_home(args.home), host=args.host, port=args.port)
        return 0
    engine = DantaEngine(args.home)
    if args.onboard_key:
        from . import onboard

        try:
            onboard.save_ts_key(engine, args.onboard_key)
        except Exception as exc:  # noqa: BLE001 - CLI reports the reason as JSON
            print(json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"},
                             ensure_ascii=False))
            return 1
        print(json.dumps({"ok": True, "path": str(onboard._ts_key_path(engine))},
                         ensure_ascii=False, indent=2))
        return 0
    if args.onboard_revoke:
        from . import onboard

        try:
            payload = onboard.revoke_account(engine, args.onboard_revoke)
        except Exception as exc:  # noqa: BLE001
            print(json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"},
                             ensure_ascii=False))
            return 1
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0
    if args.onboard:
        from . import onboard

        try:
            payload = onboard.make_invite(
                engine, name=args.name, role=args.role, worker=not args.no_worker,
                ttl_hours=args.onboard_ttl, out_dir=args.out or None,
                serve_base=args.serve_base, tailscale=not args.no_tailscale,
                force=bool(args.force), session_days=args.session_days)
        except Exception as exc:  # noqa: BLE001
            print(json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"},
                             ensure_ascii=False))
            return 1
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0
    if args.ocr_pdf:
        return _ocr_pdf(engine, args)
    if args.ocr_worker:
        return _ocr_worker(engine, args)
    if args.route_build:
        return _route_build(engine, args)
    if args.ann_build:
        return _ann_build(engine, args)
    if args.fts_words_build:
        return _fts_words_build(engine, args)
    if args.ocr_audit:
        return _ocr_audit(engine, args)
    if args.recode_doc or args.reocr_doc:
        return _repair(engine, args)
    if args.mcp_direct:
        serve_stdio(engine)
        return 0
    if args.serve:
        from .runtime import health

        current = health(engine.home, host=args.host, port=args.port)
        if current:
            print(f"danta-core: 已有 daemon 在 {args.host}:{args.port}，本进程退出", flush=True)
            return 0
        serve(engine, host=args.host, port=args.port, token=_token_for(engine.home, args.token))
        return 0
    if getattr(args, "import_path", None):
        from . import trans_files

        payload = trans_files.import_book(engine, args.import_path,
                                          title=args.title, owner=args.owner)
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0
    if args.export is not None:
        from . import trans_files

        try:
            payload = trans_files.export_book(engine, args.export, args.format)
        except Exception as exc:  # noqa: BLE001 - CLI reports the reason and exits non-zero
            print(json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"},
                             ensure_ascii=False, indent=2))
            return 1
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0
    if args.status:
        print(json.dumps(engine.status(), ensure_ascii=False, indent=2))
        return 0
    if args.collections_list:
        print(json.dumps(engine.collections(), ensure_ascii=False, indent=2))
        return 0
    if args.list or args.trash:
        engine.kb  # registers danta_plugin_kb in sys.modules before submodule imports
        from danta_plugin_kb import library

        rows = library.list_library(
            engine.conn,
            collections=[args.collection] if args.collection else [],
            trash=bool(args.trash),
            limit=max(1, int(args.limit)),
        )
        print(json.dumps(rows, ensure_ascii=False, indent=2))
        return 0
    if args.read is not None:
        print(json.dumps(engine.read(args.read, args.ordinal, span=args.span),
                         ensure_ascii=False, indent=2))
        return 0
    if args.ingest:
        print(json.dumps(engine.ingest(args.ingest, collection=args.collection,
                                       on_duplicate=args.on_duplicate),
                         ensure_ascii=False, indent=2))
        return 0
    if args.rm is not None or args.restore is not None or args.purge is not None or args.embed:
        engine.kb  # registers danta_plugin_kb in sys.modules before submodule imports
        from danta_plugin_kb import ingest as ingest_mod
        from danta_plugin_kb import library

        payload: dict
        conn = engine.conn
        with engine._write_lock:
            if args.rm is not None:
                payload = library.trash_docs(conn, [args.rm], who="命令行")
                payload["message"] = ("已移入回收站：" + "、".join(item.get("title", "")
                                                                for item in payload.get("ok", []))
                                      if payload["ok"] else
                                      "没删掉：" + "；".join(f"{item['id']} {item['reason']}"
                                                            for item in payload.get("failed", [])))
            elif args.restore is not None:
                payload = library.restore_docs(conn, [args.restore])
                payload["message"] = ("已恢复：" + "、".join(item.get("title", "")
                                                           for item in payload.get("ok", []))
                                      if payload["ok"] else
                                      "没恢复：" + "；".join(f"{item['id']} {item['reason']}"
                                                            for item in payload.get("failed", [])))
            elif args.purge is not None:
                from danta_plugin_kb import store

                if store.doc_row(conn, args.purge) is not None:
                    library.trash_docs(conn, [args.purge], who="命令行")
                payload = library.purge_docs(conn, [args.purge])
                payload["message"] = ("已彻底删除：" + "、".join(item.get("title", "")
                                                               for item in payload.get("ok", []))
                                      if payload["ok"] else
                                      "没删掉：" + "；".join(f"{item['id']} {item['reason']}"
                                                            for item in payload.get("failed", [])))
            else:
                embedded, failed, remaining = ingest_mod.embed_pending(
                    conn, engine.embedder, doc_ids=[int(i) for i in args.doc],
                    collections=[args.collection] if args.collection else None,
                )
                payload = {"ok": True, "message": f"嵌入完成：embed {embedded} 块，失败 {failed} 块，"
                                                  f"剩余 {remaining} 块",
                           "embedded": embedded, "failed": failed, "remaining": remaining}
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0 if payload.get("ok") else 1
    collections = [c for c in args.collections.split(",") if c.strip()]
    result = engine.search(args.search, k=args.k, collections=collections)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
