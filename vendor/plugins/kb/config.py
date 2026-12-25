"""config.yaml access for the danta kb plugin.

The Danta home is ``$DANTA_HOME`` (default ``~/danta-data``). ``config.yaml`` there is the only
settings source — the MCP server, the CLI and the panel all read this module, so no part of the
plugin needs a host application's configuration layer.

Writers round-trip through ruamel.yaml: comments, key order and quoting survive a save made from a
QQ command or the panel. A save is atomic (temp file + os.replace) and a no-op save leaves mtime
alone, because plugins/kb reloads its config cache on the file's content hash and a needless touch
would otherwise drop a live embedder.
"""

from __future__ import annotations

import hashlib
import io
import os
import threading
from pathlib import Path
from typing import Any

CONFIG_FILENAME = "config.yaml"
DEFAULT_HOME = "danta-data"

_LOCK = threading.RLock()
# Parsed documents keyed by the sha256 of the file bytes. A hash is what makes this safe where an
# (mtime, size) stamp is not: a save that changes ``quota: 5`` to ``quota: 0`` keeps both, but never
# the bytes. Re-reading a 23 KB file and hashing it costs ~0.1 ms, parsing it with ruamel ~70 ms.
_CACHE: dict[str, Any] = {"key": None, "doc": {}}


def home() -> Path:
    """Danta home: ``$DANTA_HOME`` when set, otherwise ``~/danta-data``."""
    raw = os.environ.get("DANTA_HOME", "").strip()
    return Path(raw).expanduser() if raw else Path.home() / DEFAULT_HOME


def config_path() -> Path:
    return home() / CONFIG_FILENAME


def cfg_get(config: Any, *keys: str, default: Any = None) -> Any:
    """Walk ``keys`` through nested mappings; a missing or non-mapping level gives ``default``."""
    node = config
    for key in keys:
        if not isinstance(node, dict):
            return default
        node = node.get(key)
        if node is None:
            return default
    return node


def _yaml():
    from ruamel.yaml import YAML

    yaml = YAML(typ="rt")
    yaml.allow_duplicate_keys = True
    yaml.preserve_quotes = True
    yaml.width = 4096
    yaml.indent(mapping=2, sequence=4, offset=2)
    return yaml


def roundtrip_load(path: Path | str) -> tuple[Any, Any]:
    """Parse ``path`` into (yaml handle, round-trip document); an empty file becomes ``{}``."""
    path = Path(path)
    yaml = _yaml()
    with path.open("r", encoding="utf-8") as fh:
        doc = yaml.load(fh)
    if doc is None:
        doc = yaml.load("{}")
    return yaml, doc


def _dump_text(yaml, doc: Any) -> str:
    buf = io.StringIO()
    yaml.dump(doc, buf)
    return buf.getvalue()


def _newline(path: Path) -> str:
    try:
        raw = path.read_bytes()
    except OSError:
        return "\n"
    return "\r\n" if b"\r\n" in raw else "\n"


def _write_doc(path: Path, yaml, doc: Any) -> bool:
    """Write ``doc`` atomically; False when the bytes are already identical."""
    text = _dump_text(yaml, doc)
    if _newline(path) == "\r\n":
        text = text.replace("\n", "\r\n")
    try:
        current = path.read_bytes().decode("utf-8")
    except OSError:
        current = None
    if current == text:
        return False
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8", newline="")
    os.replace(tmp, path)
    return True


def roundtrip_dump(path: Path | str, yaml, doc: Any) -> None:
    """Write ``doc`` atomically, keeping the file's existing newline style."""
    _write_doc(Path(path), yaml, doc)


def _file_key(path: Path) -> tuple[str, int] | None:
    """The cache key for a config file: sha256 of its bytes plus their length."""
    try:
        raw = path.read_bytes()
    except OSError:
        return None
    return hashlib.sha256(raw).hexdigest(), len(raw)


def load_config_readonly() -> Any:
    """The config document, re-parsed only when the file's bytes changed; ``{}`` when missing.

    Cached by sha256 of the file, not by (mtime, size): a length-neutral save (``quota: 5`` →
    ``quota: 0``) keeps both of those on Windows, but it cannot keep the bytes. Readers get the
    same parsed document until the file actually changes, which is what makes a search stop
    paying ~70 ms of ruamel parsing per config read (search reads it several times per query).
    Callers must treat the result as read-only; ``read_raw_config`` is the fresh copy for writes.
    """
    path = config_path()
    key = _file_key(path)
    if key is None:
        return {}
    with _LOCK:
        if _CACHE.get("key") == key:
            return _CACHE.get("doc") or {}
    try:
        _yaml_obj, doc = roundtrip_load(path)
    except Exception:
        return {}
    if not isinstance(doc, dict):
        return {}
    with _LOCK:
        _CACHE["key"] = key
        _CACHE["doc"] = doc
    return doc


def read_raw_config() -> Any:
    """A fresh round-trip document for writing back; does not touch the read cache."""
    _yaml_obj, doc = roundtrip_load(config_path())
    return doc


def require_readable_config_before_write(path: Path | str | None = None) -> None:
    """Raise before a write that would replace a file we cannot parse or read."""
    path = Path(path) if path is not None else config_path()
    if not path.is_file():
        raise FileNotFoundError(f"配置文件不存在：{path}")
    roundtrip_load(path)


def save_config(config: Any) -> None:
    """Write the round-trip document atomically, invalidating the read cache."""
    path = config_path()
    require_readable_config_before_write(path)
    yaml = _yaml()
    _write_doc(path, yaml, config)
    with _LOCK:
        _CACHE["key"] = None
