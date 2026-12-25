"""后台补齐 float16 向量副本。

每条写入路径都会故意作废 slab 的 float16 副本（原因写在 ``plugins/kb/store.py`` 的 ``_pack``：
重嵌入过的块不能拿旧的一半宽度向量回答检索）。后果是一个范围里只要有一块 slab 缺副本，整个
范围就按 fp32 读回来——2.58 GB 而不是 1.29 GB，于是它不再和别的范围一起装进矩阵缓存预算，
每次切范围都要整读重建，一次 15-38 s。这正是 AstrBot 插件把检索报成「连不上 daemon」的链路。

这个循环是那条作废路径的修补：每 ``fp16_autofill_seconds`` 秒把一批等副本的 slab 补上，副本
在入库/删文档之后自己长回来，不用等人跑 ``kb.py quantize``。``0`` 关闭后台补齐；``vector_precision``
不是 fp16 时也跳过——那一半内存本来就不用。
"""

from __future__ import annotations

import threading
import time

DEFAULT_SECONDS = 600.0
FIRST_DELAY_SECONDS = 60.0
TICK_SECONDS = 30.0


def _interval(engine) -> float:
    """当前配置的间隔秒数；配置读不到时按默认值来，修补任务不能因此停摆。"""
    try:
        config = engine.kb._load_config()
        return float(config.get("fp16_autofill_seconds") or 0.0)
    except Exception:  # noqa: BLE001 - 配置坏了也要让 daemon 继续跑
        return DEFAULT_SECONDS


def _wanted(engine) -> bool:
    try:
        return str(engine.kb._load_config().get("vector_precision") or "fp32") == "fp16"
    except Exception:  # noqa: BLE001
        return False


def start(engine) -> threading.Thread | None:
    """起修补线程；配置里关掉了就什么都不做（返回 None）。"""
    seconds = _interval(engine)
    if seconds <= 0:
        return None
    thread = threading.Thread(target=_loop, args=(engine,), name="danta-fp16-autofill",
                              daemon=True)
    thread.start()
    print(f"danta-core: fp16 副本补齐已启动（每 {seconds:g} 秒检查一次）", flush=True)
    return thread


def _loop(engine) -> None:
    deadline = time.monotonic() + FIRST_DELAY_SECONDS
    while True:
        seconds = _interval(engine)
        if seconds <= 0:
            # 关掉了：不退出线程，配置改回来还能继续。
            time.sleep(TICK_SECONDS)
            deadline = time.monotonic() + TICK_SECONDS
            continue
        time.sleep(min(TICK_SECONDS, max(deadline - time.monotonic(), 0.5)))
        if time.monotonic() < deadline:
            continue
        deadline = time.monotonic() + seconds
        if not _wanted(engine):
            continue
        try:
            done = engine.autofill_fp16()
        except Exception as exc:  # noqa: BLE001 - 修补任务失败不能带走 daemon
            print(f"danta-core: fp16 副本补齐失败（{type(exc).__name__}: {exc}）", flush=True)
            continue
        if done.get("slabs"):
            print(f"danta-core: fp16 副本补齐 {done['slabs']} 块 slab / {done['rows']} 条向量",
                  flush=True)
