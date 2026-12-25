"""Reranking client (OpenAI-compatible ``/v1/rerank``, e.g. SiliconFlow's bge-reranker-v2-m3).

Why a second model after RRF: RRF fuses channel *ranks*, so it can tell that two chunks were
both found, but not that one answers the question and the other merely shares a word. A
cross-encoder reads query and passage together, which is exactly the signal the fused ranking
lacks — this is why a 12-character Chinese title query against Russian text can sit behind an
irrelevant chunk that happens to match a token.

The client stays optional and fail-soft: any error at this layer must leave the fused order
intact and add a note, never turn a working search into an error. It is synchronous for the
same reason as ``embed.py`` — it runs on the caller's worker thread, never on the gateway loop.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Sequence

from .embed import resolve_secret

DEFAULT_BASE_URL = "https://api.siliconflow.cn/v1"
DEFAULT_MODEL = "BAAI/bge-reranker-v2-m3"
DEFAULT_TIMEOUT = 10.0
DEFAULT_CANDIDATES = 40


class RerankError(RuntimeError):
    pass


@dataclass
class Reranker:
    base_url: str = DEFAULT_BASE_URL
    model: str = DEFAULT_MODEL
    api_key: str = ""
    timeout: float = DEFAULT_TIMEOUT
    retries: int = 1

    def __post_init__(self) -> None:
        self.base_url = str(self.base_url or DEFAULT_BASE_URL).rstrip("/")
        self.model = str(self.model or DEFAULT_MODEL)
        self.api_key = str(self.api_key or "")
        self.timeout = float(self.timeout or DEFAULT_TIMEOUT)
        self.retries = max(1, int(self.retries or 1))
        self._client = None

    def _headers(self) -> dict:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _http(self):
        if self._client is None:
            try:
                import httpx
            except ImportError as exc:  # pragma: no cover - environment guard
                raise RerankError("httpx is required for the rerank client") from exc
            self._client = httpx.Client(timeout=self.timeout)
        return self._client

    def close(self) -> None:
        if self._client is not None:
            try:
                self._client.close()
            finally:
                self._client = None

    def rerank(self, query: str, documents: Sequence[str]) -> list[float]:
        """Relevance score per document, aligned with the input order.

        The input order is what callers fuse; a provider that returns ``results`` sorted by
        score must still be reassembled by ``index`` here, or every caller silently pairs a
        score with the wrong text.
        """
        docs = [str(d or "") for d in documents]
        if not docs:
            return []
        payload = {"model": self.model, "query": str(query or ""), "documents": docs,
                   "top_n": len(docs), "return_documents": False}
        last_error = ""
        for attempt in range(1, self.retries + 1):
            try:
                response = self._http().post(f"{self.base_url}/rerank",
                                             headers=self._headers(), json=payload)
                if response.status_code >= 400:
                    last_error = f"HTTP {response.status_code}: {response.text[:200]}"
                else:
                    data = response.json()
                    rows = data.get("results") or data.get("data") or []
                    scores = [0.0] * len(docs)
                    seen = 0
                    for row in rows:
                        index = int(row.get("index", -1))
                        if 0 <= index < len(docs):
                            scores[index] = float(row.get("relevance_score",
                                                         row.get("score", 0.0)) or 0.0)
                            seen += 1
                    if seen == len(docs):
                        return scores
                    last_error = f"返回 {seen} 条分数，期望 {len(docs)} 条"
            except Exception as exc:
                last_error = f"{type(exc).__name__}: {exc}"
            if attempt < self.retries:
                pause = 1.0 if "429" in last_error else 0.4 * attempt
                time.sleep(min(4.0, pause))
        raise RerankError(f"重排失败（{self.model} @ {self.base_url}）：{last_error}")


def build_reranker(config: dict, *, home=None):
    """The configured reranker, or None when disabled.

    ``rerank_api_key`` falls back to ``embed_api_key``: on SiliconFlow both models sit behind
    the same key, and asking operators to duplicate the reference is a config error waiting to
    happen. A literal key (not a ``${VAR}`` reference) is resolved unchanged, same as embed.py.
    """
    if not config.get("rerank_enabled"):
        return None
    key = config.get("rerank_api_key") or config.get("embed_api_key")
    return Reranker(
        base_url=str(config.get("rerank_base_url") or DEFAULT_BASE_URL),
        model=str(config.get("rerank_model") or DEFAULT_MODEL),
        api_key=resolve_secret(key, home=home) if key else "",
        timeout=float(config.get("rerank_timeout") or DEFAULT_TIMEOUT),
        retries=int(config.get("rerank_retries") or 1),
    )
