"""When does the library stop being usable, as arithmetic instead of opinion.

Three measured rates decide it, and they do not scale together:

* **substring channel** — a full text scan at ~530 MB/s on this machine, repeated once per query
  pattern (the whole query when it is long enough to be an exact quote, plus one pass per token).
  Cost is proportional to the corpus *text bytes*, independent of how many chunks it is cut into.
  It is the dominant term, and the only one that cannot be reduced by parallelism beyond the core
  count.
* **dense channel** — floats per chunk: 4 KB at float32, 2 KB at float16. float32 scans through
  BLAS (31 ms at 225k x 1024); float16 has no BLAS path, so it is converted a slab at a time
  (~620 ms at the same size). Memory falls by half, latency rises by 20x — which is why float32
  stays the default and float16 is the lever to pull when the matrix stops fitting in RAM.
* **matrix rebuild** — reading and parsing every vector, measured straight out of the packed slab
  tables: 881 MB at float32 in 1.84 s (479 MB/s), 441 MB at float16 in 1.14 s (387 MB/s). Paid once
  per process, on the first query after start-up.
* **the write path** — what a deletion or a re-ingest costs *after* the matrix exists: the changed
  collection's id list (4 bytes per row, from the slab id blobs) is compared against the ids the
  matrix holds, and the rows that disappeared are marked dead; new rows are read from the slabs
  that hold them. Nothing proportional to the whole library is read, so this is the one term that
  does not scale with the corpus — measured at 0.12-0.25 s on 271k chunks, against the 1.0 s
  rebuild it replaces.

The point of this module is that "how much text can this handle" has one answer per rate, and the
smallest of them wins. Which of them bites first depends on the precision switch, so the
projection takes both.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Limits:
    """The thresholds the operator agreed to. They are policy, not measurements."""

    query_seconds: float = 3.0
    first_query_after_write_seconds: float = 3.0
    memory_budget_bytes: float = 5.0e9


def like_passes(token_count: int, query_len: int) -> int:
    """How many full text scans one query costs. Mirrors ``retrieve.like_patterns``; if that
    changes, this must change with it.

    ``token_count`` counts the tokens the trigram index cannot serve (fewer than three
    characters after cleaning) — those are the ones that get a scan of their own. The +1 is the
    whole query, which is scanned only when it is long enough to be a quote.
    """
    return (1 if query_len >= 4 else 0) + max(int(token_count), 0)


def project(*, rows: int, text_bytes: int, tokens: int = 3, query_len: int = 12,
            like_rate: float, dense_ms_fp32: float, dense_ms_fp16: float,
            vec_bytes_per_row: float, rebuild_rate: float,
            limits: Limits, precision: str = "fp32", like_rate_hot: float = 0.0,
            like_s_burst: float = 0.0, write_s: float = 0.0) -> dict:
    """Everything the operator needs to decide, in one dict.

    Rates are measured on the live library; the projection is only arithmetic on top of them, so
    the numbers can be checked by hand against the report. ``rows`` and ``text_bytes`` describe
    the library as it is now, and their ratio (text bytes per row) is what the projection scales.
    ``like_rate`` is the conservative (cold) substring rate and the one projections use;
    ``like_rate_hot`` is reported alongside it because the gap between them is itself a finding
    (once the text no longer fits in the page cache, queries are disk-bound, not scan-bound).
    ``like_s_burst`` is the measured wall time of one full query shape (all passes, issued
    concurrently as the retriever does), which is what a query actually pays: adding the passes up
    instead overstates the query by roughly the worker count. The projection still scales with
    text bytes, so the burst is divided back into a per-pass figure used for growth.
    ``write_s`` is the measured cost of bringing the matrix up to date after a write; when it is
    not measured (0) the older arithmetic stands in, treating every write as a rebuild.
    """
    rows = max(int(rows), 1)
    passes = like_passes(tokens, query_len)
    if like_s_burst > 0 and passes:
        like_s_per_pass = like_s_burst / passes
    else:
        like_s_per_pass = (text_bytes / like_rate) if like_rate > 0 else 0.0
    like_s = like_s_per_pass * passes
    # 增长项用"并发口径"的速率：同一批扫描是并发发出去的，串行相加会高估。
    like_rate_effective = ((passes * text_bytes / like_s) if like_s > 0 else like_rate)
    dense_ms = dense_ms_fp16 if precision == "fp16" else dense_ms_fp32
    query_s = like_s + dense_ms / 1000.0
    rebuild_s = rows * vec_bytes_per_row / rebuild_rate if rebuild_rate > 0 else 0.0
    first_s = query_s + rebuild_s

    text_per_row = text_bytes / rows
    dense_s_per_row = dense_ms / 1000.0 / rows

    # The substring channel alone: the text size at which a query would take the whole budget.
    text_limit = (limits.query_seconds * like_rate_effective / passes if passes
                  else float("inf"))

    # Latency with a growing corpus, where text and vectors both grow with the row count.
    per_row_s = passes * text_per_row / like_rate_effective + dense_s_per_row
    rows_at_latency = limits.query_seconds / per_row_s if per_row_s > 0 else float("inf")

    # Memory: the resident matrix, which is only the vectors.
    rows_at_memory = limits.memory_budget_bytes / vec_bytes_per_row if vec_bytes_per_row > 0 else float("inf")

    # Both write paths have to fit into what is left of the budget after the query itself. The
    # one that happens on every write is the incremental update; the full rebuild happens once per
    # process, on the first query after start-up, which is a different promise. When the query
    # alone already exceeds the budget there is nothing left to spend, and that is a different
    # finding from "the budget is small" — cells of 0 would read as a broken calculation.
    update_s = write_s if write_s > 0 else rebuild_s
    after_write_s = query_s + update_s
    remaining = limits.first_query_after_write_seconds - query_s
    exhausted = remaining <= 0
    rows_at_rebuild = (rebuild_rate * remaining / vec_bytes_per_row
                       if (rebuild_rate > 0 and vec_bytes_per_row > 0 and not exhausted)
                       else float("inf"))
    # The incremental update grows with the changed collection's id list, i.e. with the rows.
    write_per_row = (update_s / rows) if write_s > 0 else 0.0
    rows_at_write = (remaining / write_per_row if (write_per_row > 0 and not exhausted)
                     else float("inf"))

    return {
        "rows": rows,
        "text_bytes": text_bytes,
        "passes": passes,
        "precision": precision,
        "like_rate": like_rate,
        "like_rate_hot": like_rate_hot,
        "like_rate_effective": like_rate_effective,
        "like_s_burst": like_s,
        "like_s_per_pass": like_s_per_pass,
        "like_s": like_s,
        "dense_ms": dense_ms,
        "query_s": query_s,
        "rebuild_s": rebuild_s,
        "first_query_s": first_s,
        "write_s": update_s,
        "after_write_s": after_write_s,
        "rebuild_budget_exhausted": exhausted,
        "text_limit_bytes": text_limit,
        "rows_at_latency": rows_at_latency,
        "rows_at_memory": rows_at_memory,
        "rows_at_rebuild": rows_at_rebuild,
        "rows_at_write": rows_at_write,
        "rows_limit": min(rows_at_latency, rows_at_memory,
                          rows_at_write if write_s > 0 else rows_at_rebuild),
    }


def verdict(report: dict, limits: Limits, *, fp16_ready: bool = False) -> list[str]:
    """Plain-language findings, each naming the change that would fix it. The substring channel is
    not allowed to degrade into candidate validation (operator decision): two-character Chinese
    terms fall below the trigram floor, so that channel is their only independent recall path."""
    out: list[str] = []
    if report["query_s"] > limits.query_seconds:
        out.append(f"查询 {report['query_s']:.2f} s 超过 {limits.query_seconds:.0f} s 上限"
                   "：先看 LIKE 并行是否生效，其次上 bigram 索引或按集合分库")
    budget = "" if not report.get("rebuild_budget_exhausted") else "（查询本身已占满预算）"
    if report["after_write_s"] > limits.first_query_after_write_seconds:
        out.append(
            f"写后首查 {report['after_write_s']:.2f} s 超过 "
            f"{limits.first_query_after_write_seconds:.0f} s 上限"
            f"（其中增量更新 {report['write_s']:.2f} s）{budget}；这一项由删除/重入库触发")
    elif report["first_query_s"] > limits.first_query_after_write_seconds:
        out.append(
            f"冷启动首查 {report['first_query_s']:.2f} s 超过 "
            f"{limits.first_query_after_write_seconds:.0f} s 上限"
            f"（其中整读 {report['rebuild_s']:.2f} s）：进程起来后的第一次查询要读全部向量，"
            "写入本身只走增量路径；要压这一项只能 fp16 或换存储形态")
    cold, hot = report.get("like_rate"), report.get("like_rate_hot")
    if cold and hot and cold * 1.5 < hot:
        out.append(f"冷扫 {cold / 1e6:.0f} MB/s vs 热扫 {hot / 1e6:.0f} MB/s：文本已大于页面缓存，"
                   "重复查询会暖起来，但久未访问的集合要付磁盘代价（上面的估算按冷扫算）")
    if not fp16_ready and report["precision"] == "fp16":
        out.append("配置要求 fp16，但副本未补齐，本轮实际用 fp32（kb.py quantize --to fp16）")
    limit_rows = report["rows_limit"]
    if limit_rows == float("inf"):
        return out
    if limit_rows <= report["rows"]:
        out.append(f"块数 {report['rows']:,} 已达当前机制的估算上限 {limit_rows:,.0f}"
                   "，下一本书入库前要先换机制")
    else:
        worst_value, worst_name = min(
            (report["rows_at_latency"], "延迟"),
            (report["rows_at_memory"], "内存"),
            (report["rows_at_write"], "写后更新"),
        )
        out.append(f"余量 {limit_rows / report['rows']:.1f}x，最先到线的是{worst_name}"
                   f"（{worst_value:,.0f} 块）；文本到 "
                   f"{report['text_limit_bytes'] / 1e6:,.0f} MB 时延迟项到线")
    return out
