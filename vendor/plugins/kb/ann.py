"""Binary-quantised approximate-nearest-neighbour index for the dense channel.

Why this exists: the float16 matrix is 1.9 GB for the current library and is assembled per
scope on demand, so the first query of an unwarmed scope spends seconds in I/O (measured 26 s
cold, ~1.5 s warm at 940k chunks). This module keeps the same vectors on disk in two forms and
memory-maps both:

* ``vecs.f16`` — the vectors themselves, used to rescore a few thousand candidates exactly;
* ``bits.bin`` — one sign bit per dimension per chunk, used as a Hamming-distance prefilter over
  every chunk. 1024 dims is 128 bytes a row, so 940k chunks are ~120 MB instead of 1.9 GB.

Hamming distance on sign bits is a coarse approximation of cosine similarity but keeps the right
neighbourhood: the top ``ann_candidates`` by Hamming contain the answer far more often than not,
and the exact float16 dot product decides the final order. The sidecar is rewritten by
``--ann-build``; a missing, stale or dimension-mismatched index just means retrieval falls back
to the matrix path in ``retrieve.py``.

Layout (``<db dir>/kb.ann``)::

    manifest.json   {"version": 1, "dim": 1024, "count": 939589, "collections": [...]}
    ids.i64         int64 chunk ids, in index order
    cols.u16        uint16 index into manifest["collections"], per row
    vecs.f16        (count, dim) float16
    bits.bin        (count, row_bytes) uint8 sign bits, row_bytes padded to a multiple of 8
"""

from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path
from typing import Iterable

logger = logging.getLogger(__name__)

INDEX_DIR = "kb.ann"
VERSION = 1
DEFAULT_CANDIDATES = 1200
_BUILD_BATCH = 50_000

_CACHE: dict[str, tuple[float, "Index"]] = {}


def index_dir(db_path: str | os.PathLike[str]) -> Path:
    return Path(db_path).resolve().parent / INDEX_DIR


def manifest_path(db_path: str | os.PathLike[str]) -> Path:
    return index_dir(db_path) / "manifest.json"


def _read_manifest(db_path: str | os.PathLike[str]) -> dict | None:
    path = manifest_path(db_path)
    try:
        with path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except (OSError, ValueError):
        return None
    if not isinstance(payload, dict) or int(payload.get("version", 0)) != VERSION:
        return None
    return payload


class Index:
    """Memory-mapped view of the sidecar. Nothing is read until a query touches a page."""

    def __init__(self, base: Path, manifest: dict):
        # Files live under a generation directory, not directly in ``base``: Windows cannot
        # replace a file that a running daemon has memory-mapped, so a rebuild writes a new
        # generation and only the manifest pointer is swapped atomically.
        self.base = base
        generation = str(manifest.get("generation") or "")
        self.root = base / generation if generation else base
        self.dim = int(manifest["dim"])
        self.count = int(manifest["count"])
        self.collections = [str(name) for name in manifest.get("collections") or []]
        self.row_bytes = int(manifest["row_bytes"])
        self.ids = self._map("ids.i64", dtype="<i8", shape=(self.count,))
        self.cols = self._map("cols.u16", dtype="<u2", shape=(self.count,))
        self.vecs = self._map("vecs.f16", dtype="<f2", shape=(self.count, self.dim))
        self.bits = self._map("bits.bin", dtype="u1", shape=(self.count, self.row_bytes))
        # A uint64 view lets one XOR+popcount cover 64 bits at a time; the row length is padded
        # to a multiple of 8 bytes when the index is built, so this is always valid.
        self.words = self.row_bytes // 8

    def _map(self, name: str, *, dtype: str, shape: tuple[int, ...]):
        import numpy as np

        path = self.root / name
        return np.memmap(path, dtype=dtype, mode="r", shape=shape)

    @property
    def built_at(self) -> float:
        try:
            return manifest_path(self.base.parent / "kb.db").stat().st_mtime
        except OSError:
            return 0.0


def load(db_path: str | os.PathLike[str], dim: int) -> Index | None:
    """Load (and cache by mtime) the index for this library; None when it is missing/stale."""
    manifest = _read_manifest(db_path)
    if not manifest or int(manifest.get("dim", 0)) != int(dim):
        return None
    base = index_dir(db_path)
    try:
        stamp = (base / "manifest.json").stat().st_mtime
    except OSError:
        return None
    key = str(base)
    cached = _CACHE.get(key)
    if cached and cached[0] == stamp:
        return cached[1]
    try:
        index = Index(base, manifest)
    except (OSError, ValueError, KeyError) as exc:
        logger.warning("kb: ANN 索引读不出来，本轮退回矩阵路径（%s）", exc)
        return None
    _CACHE[key] = (stamp, index)
    return index


def clear_cache() -> None:
    _CACHE.clear()


def _sign_bits(matrix, dim: int, row_bytes: int = 0):
    import numpy as np

    bits = np.packbits(matrix > 0, axis=1)
    if row_bytes and bits.shape[1] < row_bytes:
        pad = np.zeros((bits.shape[0], row_bytes - bits.shape[1]), dtype="u1")
        bits = np.concatenate([bits, pad], axis=1)
    return bits


def build(conn, db_path: str | os.PathLike[str], dim: int, *, precision: str = "fp16",
          collections: Iterable[str] | None = None, progress=None) -> dict:
    """Rewrite the sidecar from the vectors already in the library.

    Collections are written one at a time so peak memory is one collection's matrix (the largest
    is 620 MB at fp16), not the whole 1.9 GB.
    """
    from . import store

    if dim <= 0:
        raise ValueError("embed_dim 未知：先跑一次嵌入")
    names = list(collections) if collections is not None else [
        str(row["name"]) for row in conn.execute("SELECT name FROM collections ORDER BY name")]
    base = index_dir(db_path)
    base.mkdir(parents=True, exist_ok=True)
    generation = f"gen-{int(time.time())}"
    tmp = base / generation
    tmp.mkdir(parents=True, exist_ok=True)
    row_bytes = (dim + 7) // 8
    row_bytes += (-row_bytes) % 8

    ids_file = (tmp / "ids.i64").open("wb")
    cols_file = (tmp / "cols.u16").open("wb")
    vecs_file = (tmp / "vecs.f16").open("wb")
    bits_file = (tmp / "bits.bin").open("wb")
    total = 0
    try:
        for position, name in enumerate(names):
            ids, matrix, used = store.vectors_for(conn, [name], dim, precision=precision)
            if not ids:
                continue
            import numpy as np

            if used != "fp16":
                matrix = np.asarray(matrix, dtype="<f2")
            ids_file.write(np.asarray(ids, dtype="<i8").tobytes())
            cols_file.write(np.full(len(ids), position, dtype="<u2").tobytes())
            vecs_file.write(np.ascontiguousarray(matrix, dtype="<f2").tobytes())
            bits_file.write(np.ascontiguousarray(_sign_bits(matrix, dim, row_bytes)).tobytes())
            total += len(ids)
            if progress:
                progress(f"{name}：{len(ids)} 块（累计 {total}）")
    finally:
        for handle in (ids_file, cols_file, vecs_file, bits_file):
            handle.close()

    manifest = {
        "version": VERSION,
        "dim": int(dim),
        "count": int(total),
        "row_bytes": int(row_bytes),
        "collections": names,
        "precision": "fp16",
        "generation": generation,
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    (base / "manifest.json.tmp").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(base / "manifest.json.tmp", base / "manifest.json")
    # Old generations are deleted after the pointer moves: a daemon that still has them mapped
    # keeps its pages (Windows refuses the delete), which is fine — the next build retries.
    for stale in base.glob("gen-*"):
        if stale.name == generation:
            continue
        try:
            for item in stale.iterdir():
                item.unlink()
            stale.rmdir()
        except OSError:
            pass
    clear_cache()
    manifest["path"] = str(tmp)
    manifest["bytes"] = int(total * (8 + 2 + dim * 2 + row_bytes))
    return manifest


def _query_bits(vector, row_bytes: int) -> "object":
    import numpy as np

    values = np.asarray(vector, dtype="<f4").reshape(1, -1)
    packed = _sign_bits(values, int(values.shape[1]), row_bytes)[0]
    return np.ascontiguousarray(packed, dtype="u1").view("<u8")


def search_rows(index: Index, vector, *, allowed: Iterable[str] | None = None,
                k: int = DEFAULT_CANDIDATES, block: int = _BUILD_BATCH) -> list[int]:
    """Row positions of the ``k`` nearest rows by Hamming distance, best first.

    Callers that need to rescore should use these positions with :func:`rescore_rows`: the
    fp16 rows sit in the same memory map, so rescoring never goes back to the database (a
    gather of 1,200 scattered chunk ids would read whole slabs).
    """
    import numpy as np

    if index.count <= 0:
        return []
    query = _query_bits(vector, index.row_bytes)
    words = index.bits.view("<u8")
    limit = max(1, min(int(k), index.count))
    names = index.collections
    if allowed is not None:
        allowed_set = {str(name) for name in allowed}
        positions = np.array([i for i, name in enumerate(names) if name in allowed_set],
                             dtype="<u2")
        if not len(positions):
            return []
        mask = np.isin(index.cols, positions)
        rows = np.nonzero(mask)[0]
    else:
        rows = np.arange(index.count)
    if not len(rows):
        return []
    keep: list[tuple[int, int]] = []  # (distance, row)
    for start in range(0, len(rows), block):
        part = rows[start:start + block]
        distances = np.bitwise_count(words[part] ^ query).sum(axis=1)
        inside = np.argpartition(distances, min(limit, len(part)) - 1)[:limit]
        keep.extend((int(distances[pos]), int(part[pos])) for pos in inside)
    keep.sort()
    return [row for _distance, row in keep[:limit]]


def search(index: Index, vector, *, allowed: Iterable[str] | None = None,
           k: int = DEFAULT_CANDIDATES, block: int = _BUILD_BATCH) -> list[int]:
    """Chunk ids of the ``k`` nearest rows by Hamming distance, best first."""
    return [int(index.ids[row]) for row in search_rows(index, vector, allowed=allowed, k=k,
                                                       block=block)]


def rescore_rows(index: Index, rows: Iterable[int], vector) -> list[tuple[int, float]]:
    """Exact dot-product order for these row positions of the sidecar."""
    import numpy as np

    positions = [int(row) for row in rows]
    if not positions:
        return []
    exact = np.asarray(index.vecs[positions], dtype="<f4")
    values = np.asarray(vector, dtype="<f4").reshape(-1)
    scored = exact @ values
    order = np.argsort(-scored)
    return [(int(index.ids[positions[int(pos)]]), float(scored[int(pos)]))
            for pos in order]


def rescore(conn, candidates: Iterable[int], vector, dim: int, *, precision: str = "fp16",
            collections: Iterable[str] = ()) -> list[tuple[int, float]]:
    """Exact cosine order for these chunk ids (they come back from ``search`` unranked)."""
    from . import store

    ids = [int(cid) for cid in candidates]
    if not ids:
        return []
    found, matrix = store.vectors_for_ids(conn, ids, dim, precision=precision,
                                          collections=list(collections))
    if not found:
        return []
    import numpy as np

    values = np.asarray(vector, dtype="<f4").reshape(-1)
    exact = np.asarray(matrix, dtype="<f4")
    scored = exact @ values
    order = np.argsort(-scored)
    return [(int(found[int(pos)]), float(scored[int(pos)])) for pos in order]


def summary(db_path: str | os.PathLike[str], dim: int) -> dict:
    manifest = _read_manifest(db_path)
    if not manifest:
        return {"ready": False, "reason": "没有 ANN 索引（先跑 --ann-build）"}
    if int(manifest.get("dim", 0)) != int(dim):
        return {"ready": False,
                "reason": f"索引维度 {manifest.get('dim')} 与库 {dim} 不一致，需要重建"}
    base = index_dir(db_path)
    return {"ready": True, "dim": manifest["dim"], "count": manifest["count"],
            "collections": len(manifest.get("collections") or []),
            "built_at": manifest.get("built_at", ""), "path": str(base)}
