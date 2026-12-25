"""Field-level redaction for operators who are not the machine owner.

The ``privacy`` capability is granted to the owner account only, so ``http.py`` checks the
caller first and then runs these helpers before a response leaves the process. Everything
here is a pure function over plain dicts; nothing reads the filesystem.
"""

from __future__ import annotations

from typing import Any

REDACTED = "<已隐藏>"

#: ``service.info`` fields that name paths, executables or log files on this machine.
SERVICE_PATH_FIELDS = ("home", "db", "python", "executable", "log", "autostart", "daemon_cmd")

#: ``service.mcp_policy`` fields that point at the tool-switch file and the call audit log.
MCP_PATH_FIELDS = ("path", "audit_path")

#: Config keys whose values are QQ openids: the uploader list and the group → category map.
CONFIG_HIDDEN_KEYS = ("uploaders", "group_categories")


def is_owner(ident: dict[str, Any] | None) -> bool:
    """True when the caller owns this machine (the daemon token, or the owner account)."""
    return bool((ident or {}).get("owner"))


def redact_service(info: dict[str, Any]) -> dict[str, Any]:
    """Drop local paths from a service-info payload; keep what an operator needs."""
    out = dict(info or {})
    for key in SERVICE_PATH_FIELDS:
        out.pop(key, None)
    token = out.get("token")
    if isinstance(token, dict):
        out["token"] = {key: value for key, value in token.items() if key != "path"}
    return out


def redact_mcp(policy: dict[str, Any]) -> dict[str, Any]:
    """Drop the tool-switch and audit file paths from an MCP policy payload."""
    out = dict(policy or {})
    for key in MCP_PATH_FIELDS:
        out.pop(key, None)
    return out


def redact_config(values: dict[str, Any]) -> dict[str, Any]:
    """Replace openid-bearing config values; the keys stay so the form layout is unchanged."""
    out = dict(values or {})
    for key in CONFIG_HIDDEN_KEYS:
        if key in out:
            out[key] = REDACTED
    return out


def hidden_config_keys() -> tuple[str, ...]:
    """Config keys a non-owner must not read or write."""
    return CONFIG_HIDDEN_KEYS
