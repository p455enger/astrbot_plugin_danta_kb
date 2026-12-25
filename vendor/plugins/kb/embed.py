"""Embedding client (OpenAI-compatible ``/v1/embeddings``).

Default target is a local Ollama serving ``bge-m3``: 1024 dimensions, strong on Chinese and
German, no per-token cost, nothing leaving the machine. Any OpenAI-compatible endpoint
works by changing base_url/model/api_key, which is what makes a later switch to a cloud
provider a config edit rather than a code change.

Vectors are L2-normalised here, once, so every consumer can treat cosine as a dot product.
The client is synchronous on purpose: it is called from worker threads (the gateway must
never block its event loop on a CPU-bound embedding call).
"""

from __future__ import annotations

import json
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

DEFAULT_BASE_URL = "http://127.0.0.1:11434/v1"
DEFAULT_MODEL = "bge-m3"
DEFAULT_BATCH = 16


class EmbeddingError(RuntimeError):
    pass


class STEmbedder:
    """In-process batch encoder (sentence-transformers + torch CPU).

    Measured on this machine (Ryzen 5 5625U): ~1.9 chunks/s against Ollama's ~1.2, because
    torch batches properly while the Ollama embedding endpoint pays a fixed cost per input.
    It is used for bulk ingestion (``kb.py embed --backend st``); the gateway keeps using the
    Ollama endpoint so no torch model sits in the bot's RSS.
    """

    def __init__(self, *, model: str = DEFAULT_MODEL, model_id: str = "", batch: int = 32,
                 cache_dir: str = "", max_length: int = 512) -> None:
        self.model = str(model or DEFAULT_MODEL)
        self.model_id = str(model_id or "").strip() or canonical_model(self.model)
        self.batch = max(1, int(batch or 32))
        self.cache_dir = str(cache_dir or "")
        self.max_length = int(max_length or 512)
        self.base_url = "st:local"
        self.api_key = ""
        self._model = None
        self._dim = 0

    def _load(self):
        if self._model is not None:
            return self._model
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover - environment guard
            raise EmbeddingError(
                "sentence-transformers 未安装（uv pip install torch sentence-transformers）"
            ) from exc
        kwargs = {"device": "cpu"}
        if self.cache_dir:
            kwargs["cache_folder"] = self.cache_dir
        name = self.model
        if "/" not in name:
            # Ollama-style short names are not HF repo ids; the weights are BAAI/bge-m3.
            name = {"bge-m3": "BAAI/bge-m3"}.get(name.lower(), name)
        self._model = SentenceTransformer(name, **kwargs)
        try:
            self._model.max_seq_length = self.max_length
        except Exception:
            pass
        return self._model

    def close(self) -> None:
        self._model = None

    def available(self) -> tuple[bool, str]:
        try:
            self._load()
        except Exception as exc:
            return False, str(exc)
        return True, "ok"

    def dim(self) -> int:
        if not self._dim:
            vectors = self.embed(["维度探测 probe"])
            self._dim = len(vectors[0]) if vectors else 0
        return self._dim

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        cleaned = [str(t if t is not None else "") for t in texts]
        if not cleaned:
            return []
        model = self._load()
        matrix = model.encode(cleaned, batch_size=self.batch, normalize_embeddings=True,
                              show_progress_bar=False)
        return [[float(x) for x in row] for row in matrix]


@dataclass
class Embedder:
    base_url: str = DEFAULT_BASE_URL
    model: str = DEFAULT_MODEL
    api_key: str = ""
    timeout: float = 180.0
    # Separately bounded TCP connect time for the interactive path, so an unreachable endpoint
    # (blackholed packets, no RST) spends this long instead of the full read timeout before the
    # spare is tried. 0 = one timeout for the whole request, which is what batch embedding wants.
    connect_timeout: float = 0.0
    batch: int = DEFAULT_BATCH
    retries: int = 5
    # Identity recorded in the store as the vector signature. Two providers can serve the
    # SAME model under different names (Ollama's "bge-m3" vs SiliconFlow's "BAAI/bge-m3");
    # the vectors stay compatible, so the signature must follow the weights, not the label.
    model_id: str = ""

    def __post_init__(self) -> None:
        self.base_url = str(self.base_url or DEFAULT_BASE_URL).rstrip("/")
        self.model = str(self.model or DEFAULT_MODEL)
        self.api_key = str(self.api_key or "")
        self.batch = max(1, int(self.batch or DEFAULT_BATCH))
        self.model_id = str(self.model_id or "").strip() or canonical_model(self.model)
        self._dim = 0
        self._client = None

    # ------------------------------------------------------------------ plumbing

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
                raise EmbeddingError("httpx is required for the embedding client") from exc
            timeout = self.timeout
            if self.connect_timeout and self.connect_timeout > 0:
                timeout = httpx.Timeout(self.timeout, connect=min(self.connect_timeout, self.timeout))
            self._client = httpx.Client(timeout=timeout)
        return self._client

    def close(self) -> None:
        if self._client is not None:
            try:
                self._client.close()
            finally:
                self._client = None

    # -------------------------------------------------------------------- basics

    def available(self) -> tuple[bool, str]:
        """(ok, reason). Cheap check used by /kb status and the ingestion entry points.

        Two shapes are supported: a local Ollama (has ``/api/tags``, so a missing model can be named)
        and any OpenAI-compatible embedding service (no ``/api/tags``: probing asks for one embedding
        instead, which is also what catches a bad key).
        """
        try:
            response = self._http().get(self.base_url.replace("/v1", "") + "/api/tags",
                                       timeout=min(10.0, self.timeout))
        except Exception:
            response = None
        if response is not None and response.status_code < 400:
            try:
                names = [str(m.get("name", "")) for m in (response.json().get("models") or [])]
            except Exception:
                names = []
            if self.model not in names and f"{self.model}:latest" not in names:
                return False, f"Ollama 在跑，但没有 {self.model} 模型（ollama pull {self.model}）"
            return True, "ok"
        try:
            self.embed(["ping"])
        except EmbeddingError as exc:
            return False, str(exc)[:200]
        except Exception as exc:
            return False, f"无法使用 {self.base_url}（{type(exc).__name__}: {exc}）"[:200]
        return True, "ok（探测成功）"

    def dim(self) -> int:
        if not self._dim:
            vectors = self.embed(["维度探测 probe"])
            self._dim = len(vectors[0]) if vectors else 0
        return self._dim

    # ------------------------------------------------------------------- embed

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed every text; order preserved. Empty input returns []."""
        cleaned = [str(t if t is not None else "") for t in texts]
        if not cleaned:
            return []
        out: list[list[float]] = []
        for start in range(0, len(cleaned), self.batch):
            out.extend(self._embed_batch(cleaned[start:start + self.batch]))
        return out

    def _embed_batch(self, batch: list[str]) -> list[list[float]]:
        payload = {"model": self.model, "input": batch, "encoding_format": "float"}
        last_error = ""
        for attempt in range(1, max(1, self.retries) + 1):
            try:
                response = self._http().post(f"{self.base_url}/embeddings",
                                             headers=self._headers(), json=payload)
                if response.status_code >= 400:
                    last_error = f"HTTP {response.status_code}: {response.text[:200]}"
                else:
                    data = response.json()
                    rows = data.get("data") or []
                    if len(rows) != len(batch):
                        last_error = f"返回 {len(rows)} 条向量，期望 {len(batch)} 条"
                    else:
                        ordered = sorted(rows, key=lambda r: int(r.get("index", 0)))
                        return [_normalise([float(x) for x in row.get("embedding") or []])
                                for row in ordered]
            except Exception as exc:
                last_error = f"{type(exc).__name__}: {exc}"
            if attempt < self.retries:
                # Rate limits (HTTP 429) need real patience; a batch that gives up early would
                # stall a 100k-chunk job for one transient hiccup.
                pause = 2.0 ** attempt if "429" in last_error else 0.6 * attempt * attempt
                time.sleep(min(30.0, pause))
        raise EmbeddingError(f"嵌入失败（{self.model} @ {self.base_url}）：{last_error}")


def resolve_secret(value: str, *, home=None) -> str:
    """Resolve ``${VAR}`` / ``env:VAR`` from the environment, then from ``$DANTA_HOME/.env``.

    config.yaml is a file people read, copy and back up, so a literal API key does not belong
    in it. The .env fallback is needed because the daemon/plugin process does not necessarily
    inherit the operator's shell environment, so the key may only live in $DANTA_HOME/.env.
    A value that is not a reference is returned unchanged (a literal key).
    """
    text = str(value or "").strip()
    if text.startswith("${") and text.endswith("}"):
        name = text[2:-1].strip()
    elif text.startswith("env:"):
        name = text[4:].strip()
    else:
        return text
    if not name:
        return ""
    found = os.environ.get(name, "").strip()
    if found:
        return found
    if home is None:
        from .config import home as _danta_home
        home = _danta_home()
    env_file = Path(str(home)) / ".env"
    try:
        if env_file.is_file():
            for line in env_file.read_text(encoding="utf-8", errors="replace").splitlines():
                line = line.strip()
                if line.startswith("#") or "=" not in line:
                    continue
                key, _, val = line.partition("=")
                if key.strip() == name:
                    return val.strip().strip('"').strip("'")
    except OSError:
        pass
    return ""


class FallbackEmbedder:
    """Query-time embedder that keeps a spare endpoint in reserve.

    Retrieval has three channels, and dense is the only one that answers a Chinese question
    with a German source — on a probe query of exactly that kind, BM25 returned 0 hits. When
    the embedder fails, ``retrieve.search`` degrades to keyword-only and records that only in
    a note, so the loss is silent precisely where it costs most. The interactive path therefore
    gets a spare rather than a smaller retry budget.
    """

    def __init__(self, primary, fallback=None) -> None:
        self.primary = primary
        self.fallback = fallback
        # Mirror the primary so callers that introspect the embedder keep working (the plugin's
        # cache compares base_url/model/api_key to decide whether to rebuild).
        self.base_url = primary.base_url
        self.model = primary.model
        self.api_key = getattr(primary, "api_key", "")
        self.model_id = getattr(primary, "model_id", "")
        self.batch = getattr(primary, "batch", DEFAULT_BATCH)
        self.used_fallback = False
        self.last_error = ""

    def close(self) -> None:
        for one in (self.primary, self.fallback):
            if one is not None:
                try:
                    one.close()
                except Exception:
                    pass

    def available(self) -> tuple[bool, str]:
        ok, why = self.primary.available()
        if ok:
            return True, why
        if self.fallback is None:
            return False, why
        ok2, why2 = self.fallback.available()
        if ok2:
            return True, f"主端点不可用（{why}），回退 {self.fallback.base_url} 可用"
        return False, f"主端点：{why}；回退：{why2}"

    def dim(self) -> int:
        try:
            return self.primary.dim()
        except Exception:
            if self.fallback is None:
                raise
            return self.fallback.dim()

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        self.used_fallback = False
        try:
            return self.primary.embed(texts)
        except Exception as exc:
            if self.fallback is None:
                raise
            self.used_fallback = True
            self.last_error = f"{type(exc).__name__}: {exc}"
            return self.fallback.embed(texts)


def _normalise(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in vector))
    if not norm:
        return vector
    return [x / norm for x in vector]


def canonical_model(model: str) -> str:
    """Provider-independent identity of an embedding model: 'BAAI/bge-m3', 'bge-m3' and
    'bge-m3:latest' are one model, and vectors from either provider may be mixed."""
    name = str(model or "").strip().split(":")[0].lower()
    return name.rsplit("/", 1)[-1]


def to_blob(vector: Sequence[float]) -> bytes:
    """float32 little-endian, the layout the store and numpy assume."""
    import struct

    return struct.pack(f"<{len(vector)}f", *[float(x) for x in vector])


def from_blob(blob: bytes, dim: int) -> list[float]:
    import struct

    return list(struct.unpack(f"<{dim}f", blob))


def probe_payload(model: str = DEFAULT_MODEL) -> str:
    return json.dumps({"model": model}, ensure_ascii=False)


def build_embedder(config: dict, *, home=None):
    """Pick the backend from config: ``embed_backend`` = 'ollama' (HTTP, default) or 'st'
    (in-process torch). Both produce vectors for the same weights, so the two can be mixed
    freely — the store records the canonical model identity, not the provider label."""
    backend = str(config.get("embed_backend") or "ollama").strip().lower()
    model = str(config.get("embed_model") or DEFAULT_MODEL)
    model_id = str(config.get("embed_model_id") or "")
    batch = int(config.get("embed_batch") or DEFAULT_BATCH)
    if backend in ("st", "sentence-transformers", "torch", "onnx"):
        cache = str(config.get("model_cache_dir") or "")
        if not cache and home is not None:
            cache = str(Path(str(home)) / "models")
        return STEmbedder(model=model, model_id=model_id, batch=max(batch, 32), cache_dir=cache)
    return Embedder(
        base_url=str(config.get("embed_base_url") or DEFAULT_BASE_URL),
        model=model,
        api_key=resolve_secret(config.get("embed_api_key"), home=home),
        timeout=float(config.get("embed_timeout") or 180.0),
        batch=batch,
        model_id=model_id,
    )


# The interactive path must fail fast, because a search someone is waiting on cannot spend the
# batch embedder's ~18-30 s of backoff plus a 180 s timeout before the spare endpoint is tried.
QUERY_RETRIES = 1
QUERY_TIMEOUT = 15.0
# Connect only: once bytes are flowing a slow embedding may legitimately take seconds, but a
# dead endpoint should be given up on quickly so the spare answers while the user is still waiting.
QUERY_CONNECT_TIMEOUT = 2.0


def build_query_embedder(config: dict, *, home=None):
    """The embedder for searches: primary endpoint, with ``embed_fallback_base_url`` behind it.

    Deliberately a second instance rather than the batch embedder with its retries lowered —
    the same object also serves ingestion, where real patience with rate limits matters.

    The spare is not assumed to be the cloud: ``embed_fallback_model`` defaults to 'bge-m3'
    (what a local Ollama answers to) instead of inheriting ``embed_model``, because a provider's
    label is not part of the model's identity. Both sides keep ``embed_model_id`` so the vector
    signature stays canonical.
    """
    backend = str(config.get("embed_backend") or "ollama").strip().lower()
    batch = int(config.get("embed_batch") or DEFAULT_BATCH)
    model_id = str(config.get("embed_model_id") or "")
    if backend in ("st", "sentence-transformers", "torch", "onnx"):
        return build_embedder(config, home=home)
    primary = Embedder(
        base_url=str(config.get("embed_base_url") or DEFAULT_BASE_URL),
        model=str(config.get("embed_model") or DEFAULT_MODEL),
        api_key=resolve_secret(config.get("embed_api_key"), home=home),
        timeout=QUERY_TIMEOUT,
        connect_timeout=QUERY_CONNECT_TIMEOUT,
        batch=batch,
        retries=QUERY_RETRIES,
        model_id=model_id,
    )
    spare_url = str(config.get("embed_fallback_base_url") or "").strip().rstrip("/")
    if not spare_url or spare_url == primary.base_url:
        return primary
    spare = Embedder(
        base_url=spare_url,
        model=str(config.get("embed_fallback_model") or DEFAULT_MODEL),
        api_key=resolve_secret(config.get("embed_fallback_api_key"), home=home),
        timeout=QUERY_TIMEOUT,
        connect_timeout=QUERY_CONNECT_TIMEOUT,
        batch=batch,
        retries=QUERY_RETRIES,
        model_id=model_id,
    )
    return FallbackEmbedder(primary, spare)
