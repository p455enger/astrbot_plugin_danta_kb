"""Danta core: the knowledge-base engine behind the AstrBot and DSH plugins.

One service, two shapes:

* ``python -m danta_core --serve`` — HTTP JSON on 127.0.0.1:8931 for the plugins and panels.
* ``python -m danta_core --mcp`` — MCP stdio tools for DSH (and any MCP client).

The engine is the existing ``plugins/kb`` package: this package only owns the process boundary,
the request/response shapes and the locks. That is deliberate — retrieval, dedup, OCR and the
collection rules stay in one place and keep improving there.
"""

from __future__ import annotations

__version__ = "0.1.0"

from .engine import DantaEngine  # noqa: E402  (public facade)

__all__ = ["DantaEngine", "__version__"]
