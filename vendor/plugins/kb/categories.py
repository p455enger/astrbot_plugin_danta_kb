"""类别 ↔ 集合 ↔ 群：一个关系层，两个真源。

真源没有迁移：

* ``config.yaml`` 的 ``plugins.kb.group_categories`` 记「群属于哪些类别」（谁在哪个房间）；
* ``kb.db`` 的 ``collections.access`` 与 ``collection_groups`` 记「集合对谁可见、属于哪些类别」
  （哪批书能在哪个房间被查到）。

两处各写各的，缺一半时不会报错，只会静默查不到。本模块把两处读成一张关系图
（:func:`overview`）、把不一致逐条说出来（``problems``），并以「类别」「集合」为单位提供
写入（:func:`create_category` / :func:`update_category` / :func:`delete_category` /
:func:`delete_collection`）。写前重读，写完返回影响清单；面板只是调用方。

写配置仍走本插件的 ``config`` 模块（保留注释的 ruamel 往返写）。只有
类别改名例外：``save_config`` 的合并会把改名后的键当成新键、丢掉它原有的注释并挪到末尾，
所以改名直接用同一个 ruamel 文档搬键（``_rename_config_key``）。
"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from typing import Iterable

from . import store

CATEGORY_NAME_RE = re.compile(r"^[\w\u4e00-\u9fff.-]+$")
MAX_CATEGORY_NAME = 32

ACCESS_LABELS = {
    store.ACCESS_ADMIN: "仅管理员",
    store.ACCESS_ALLOWLIST: "白名单可查",
    store.ACCESS_GROUPS: "类别可查",
}


class StaleRelations(ValueError):
    """面板手里的关系快照已经过期（别处改过 config 或 collection_groups），要刷新再改。"""


# ------------------------------------------------------------------ 规范化


def clean_category(name) -> str:
    """校验类别名，返回去空白后的名字。规则必须与旧接口 POST /api/groups/category 一致。"""
    text = str(name or "").strip()
    if not text:
        raise ValueError("类别名不能是空的")
    if len(text) > MAX_CATEGORY_NAME:
        raise ValueError(f"类别名最长 {MAX_CATEGORY_NAME} 字")
    if not CATEGORY_NAME_RE.match(text):
        raise ValueError("类别名只能是中英文、数字、下划线、点、连字符")
    return text


def _entries(raw) -> list[str]:
    """``group_categories`` 的一个值 → 条目列表。兼容有人把它写成逗号分隔的字符串。"""
    if isinstance(raw, str):
        raw = re.split(r"[,\s]+", raw)
    if not isinstance(raw, (list, tuple, set)):
        return []
    return [str(item).strip() for item in raw if str(item).strip()]


def _kb_section(config, *, create: bool = False) -> dict:
    """从整份 config.yaml 文档里取 ``plugins.kb``；写时按需补出这两层。"""
    plugins = config.get("plugins")
    if not isinstance(plugins, dict):
        if not create:
            return {}
        plugins = {}
        config["plugins"] = plugins
    section = plugins.get("kb")
    if not isinstance(section, dict):
        if not create:
            return {}
        section = {}
        plugins["kb"] = section
    return section


def _as_section(config) -> dict:
    """调用方可能交整份文档，也可能只交 ``plugins.kb`` 这一段：两种都认。"""
    if not isinstance(config, dict):
        return {}
    if isinstance(config.get("plugins"), dict):
        return _kb_section(config)
    return config


def _mapping(config) -> dict[str, list[str]]:
    """``group_categories`` 的只读副本（类别 → 条目，顺序保留）。"""
    section = _as_section(config)
    raw = section.get("group_categories") if section else None
    if not isinstance(raw, dict):
        return {}
    return {str(key).strip(): _entries(value) for key, value in raw.items() if str(key).strip()}


def _usage(conn: sqlite3.Connection) -> dict[str, list[str]]:
    """类别 → 引用了它的集合（来自 ``collection_groups``，排序稳定）。"""
    out: dict[str, list[str]] = {}
    for row in conn.execute(
            "SELECT collection, category FROM collection_groups ORDER BY category, collection"):
        out.setdefault(str(row["category"]), []).append(str(row["collection"]))
    return out


def _collection_names(conn: sqlite3.Connection) -> set[str]:
    """库里有名字的集合，加上只在 chunks 里出现过的历史遗留名。"""
    names = {str(row["name"]) for row in conn.execute("SELECT name FROM collections")}
    names |= {str(row["collection"]) for row in conn.execute("SELECT DISTINCT collection FROM chunks")}
    return names


def _doc_stats(conn: sqlite3.Connection) -> dict[str, dict]:
    stats = {str(row["name"]): {"docs": int(row["docs"] or 0), "chars": int(row["chars"] or 0)}
             for row in conn.execute(
                 "SELECT c.name AS name, COUNT(d.id) AS docs, COALESCE(SUM(d.chars), 0) AS chars "
                 "FROM collections c LEFT JOIN docs d ON d.collection = c.name GROUP BY c.name")}
    for row in conn.execute(
            "SELECT collection AS name, COUNT(*) AS chunks, COALESCE(SUM(embedded = 0), 0) AS pending "
            "FROM chunks GROUP BY collection"):
        item = stats.setdefault(str(row["name"]), {"docs": 0, "chars": 0})
        item["chunks"] = int(row["chunks"] or 0)
        item["pending"] = int(row["pending"] or 0)
    return stats


def _trash_counts(conn: sqlite3.Connection) -> dict[str, int]:
    out: dict[str, int] = {}
    try:
        for row in conn.execute("SELECT collection, COUNT(*) AS n FROM doc_trash GROUP BY collection"):
            out[str(row["collection"])] = int(row["n"] or 0)
    except sqlite3.Error:
        pass
    return out


# ------------------------------------------------------------------ 签名 / 读取


def relation_signature(config, conn: sqlite3.Connection) -> str:
    """两处真源的合并指纹。面板带着它来改，别处先改过就 409，避免拿旧快照覆盖新数据。"""
    payload = {
        "categories": {name: sorted({item.lower() for item in items})
                       for name, items in _mapping(config).items()},
        "collections": sorted([str(row["collection"]), str(row["category"])]
                              for row in conn.execute(
                                  "SELECT collection, category FROM collection_groups")),
    }
    return hashlib.sha1(json.dumps(payload, ensure_ascii=False, sort_keys=True)
                        .encode("utf-8")).hexdigest()[:16]


def _raw_config() -> dict:
    """config.yaml 的原样读取（不带默认值），用于写回。"""
    from .config import read_raw_config
    return read_raw_config()


def _save_raw(config) -> None:
    from .config import save_config
    save_config(config)


def _writable_mapping(config) -> dict:
    """取出可写的 ``plugins.kb.group_categories``，缺哪层补哪层。"""
    section = _kb_section(config, create=True)
    mapping = section.get("group_categories")
    if not isinstance(mapping, dict):
        mapping = {}
        section["group_categories"] = mapping
    return mapping


def _rename_config_key(old: str, new: str) -> None:
    """在 ruamel 文档里搬动类别键（保留位置与注释）；``save_config`` 的合并做不到这一点。"""
    from .config import require_readable_config_before_write
    from .config import roundtrip_dump as _roundtrip_dump, roundtrip_load as _roundtrip_load

    from . import _config_path

    path = _config_path()
    yaml_rt, doc = _roundtrip_load(path)
    plugins = doc.get("plugins")
    section = plugins.get("kb") if isinstance(plugins, dict) else None
    mapping = section.get("group_categories") if isinstance(section, dict) else None
    if not isinstance(mapping, dict):
        raise ValueError("config.yaml 里没有 plugins.kb.group_categories")
    if old not in mapping:
        raise ValueError(f"config.yaml 里没有类别「{old}」")
    index = list(mapping.keys()).index(old)
    value = mapping[old]
    comments = getattr(mapping, "ca", None)
    slot = comments.items.get(old) if comments is not None else None
    del mapping[old]
    mapping.insert(index, new, value)
    if slot is not None and comments is not None:
        comments.items[new] = slot
    require_readable_config_before_write(path)
    _roundtrip_dump(path, yaml_rt, doc)


def _replace_rows(conn: sqlite3.Connection, category: str, collections: Iterable[str]) -> None:
    """只替换这个类别的行：集合的其它类别不受影响。"""
    names = [str(name) for name in collections]

    def action() -> None:
        with conn:
            conn.execute("DELETE FROM collection_groups WHERE category = ?", (category,))
            conn.executemany(
                "INSERT OR IGNORE INTO collection_groups(collection, category) VALUES (?, ?)",
                [(name, category) for name in names])

    store._retry_locked(action)


def _rename_rows(conn: sqlite3.Connection, old: str, new: str) -> None:
    store.write_locked(conn, "UPDATE collection_groups SET category = ? WHERE category = ?",
                       (new, old))


def _resolve_tokens(tokens: Iterable[str]) -> list[str]:
    """群名/openid → openid。认不出或有歧义就拒绝，不静默丢条目（静默丢等于悄悄收权）。"""
    from . import _resolve_groups

    wanted = [str(token).strip() for token in tokens if str(token).strip()]
    if not wanted:
        return []
    openids, _resolved, unknown, ambiguous = _resolve_groups(wanted)
    if ambiguous:
        raise ValueError("这些名字有歧义，请直接写 openid：" + "、".join(ambiguous))
    if unknown:
        raise ValueError("认不出这些群（机器人还没在那些群收到过消息，或名字写错了）："
                         + "、".join(unknown))
    return list(dict.fromkeys(openids))


def _access_label(access: str) -> str:
    return ACCESS_LABELS.get(access, access)


# ------------------------------------------------------------------ 关系图


def overview(config: dict, conn: sqlite3.Connection) -> dict:
    """把两处真源读成一张图：类别、集合、群，以及它们之间所有不一致的地方。"""
    from . import GROUP_OPENID_RE, _config_path, _group_names

    names = _group_names()
    mapping = _mapping(config)
    usage = _usage(conn)
    access = store.collection_access(conn)
    policies = store.collection_policies(conn)
    stats = _doc_stats(conn)
    trash = _trash_counts(conn)
    known_collections = _collection_names(conn)
    configured_categories = set(mapping)
    used_categories = set(usage)
    category_names = sorted(configured_categories | used_categories)
    notes_collection = str(config.get("chat_notes_collection") or "")
    uploads_collection = str(config.get("uploads_collection") or "")

    def collection_view(name: str) -> dict:
        state = stats.get(name, {})
        pol = policies.get(name, store.CITE_NONE)
        from . import policy
        return {
            "name": name,
            "access": access.get(name, store.ACCESS_ALLOWLIST),
            "access_label": _access_label(access.get(name, store.ACCESS_ALLOWLIST)),
            "categories": sorted(store.collection_categories(conn).get(name, [])),
            "docs": int(state.get("docs", 0)),
            "chars": int(state.get("chars", 0)),
            "chunks": int(state.get("chunks", 0)),
            "pending": int(state.get("pending", 0)),
            "trash": int(trash.get(name, 0)),
            "cite_policy": pol,
            "cite_label": policy.label(pol),
            "notes_collection": name == notes_collection,
            "uploads_collection": name == uploads_collection,
            "deletable": bool(name in known_collections
                              and not state.get("docs") and not trash.get(name)
                              and not state.get("chunks")
                              and name not in (notes_collection, uploads_collection)),
        }

    visible_cache: dict[tuple[str, ...], list[str]] = {}

    def visible_collections(categories: Iterable[str]) -> list[str]:
        cats = tuple(sorted({str(c).lower() for c in categories if str(c).strip()}))
        if cats not in visible_cache:
            visible_cache[cats] = store.collections_visible_to(
                conn, admin=False, categories=list(cats))
        return visible_cache[cats]

    categories: list[dict] = []
    problems: list[dict] = []
    for name in category_names:
        entries = mapping.get(name, [])
        groups = []
        valid_openids = []
        for entry in entries:
            is_openid = bool(GROUP_OPENID_RE.match(entry))
            openid = entry.lower() if is_openid else entry
            if is_openid:
                valid_openids.append(openid)
            groups.append({"openid": openid, "raw": entry, "name": names.get(openid, ""),
                           "known": openid in names, "valid": is_openid})
        collections = [collection_view(item) for item in usage.get(name, [])]
        item_problems: list[str] = []
        if not valid_openids:
            item_problems.append("类别里没有可用的群 openid —— 属于它的 groups 集合谁都查不到")
            problems.append({"level": "error", "scope": "category", "name": name,
                             "text": f"类别「{name}」里没有可用的群 openid，"
                                     "它下面的 groups 集合现在谁都查不到"})
        for entry in entries:
            if not GROUP_OPENID_RE.match(entry):
                item_problems.append(f"「{entry}」不是 openid，查询时会被忽略")
                problems.append({"level": "error", "scope": "category", "name": name,
                                 "text": f"类别「{name}」里的「{entry}」不是 openid，"
                                         "授权不生效（写群名只用于输入，保存时会换成 openid）"})
        for group in groups:
            if group["valid"] and not group["known"]:
                item_problems.append(f"{group['openid']} 机器人还没记到名字"
                                     "（openid 写错，或它还没在这个群收到过消息）")
                problems.append({"level": "warn", "scope": "category", "name": name,
                                 "text": f"类别「{name}」引用了 {group['openid']}，"
                                         "但群名缓存里没有它"})
        if not collections:
            item_problems.append("还没有集合属于这个类别")
            problems.append({"level": "warn", "scope": "category", "name": name,
                             "text": f"类别「{name}」没有任何集合：加群也不会让它多查到书"})
        for item in collections:
            if item["access"] != store.ACCESS_GROUPS:
                item_problems.append(
                    f"集合「{item['name']}」可见性不是 groups，这个类别对它不生效")
                problems.append({"level": "warn", "scope": "collection",
                                 "name": item["name"],
                                 "text": f"集合「{item['name']}」挂在类别「{name}」上，"
                                         f"但可见性是「{item['access_label']}」——类别规则不生效"})
        categories.append({
            "name": name,
            "in_config": name in configured_categories,
            "groups": groups,
            "collections": collections,
            "valid_groups": valid_openids,
            "problems": item_problems,
        })

    collections_out: list[dict] = []
    for name in sorted(known_collections):
        item = collection_view(name)
        item_problems: list[str] = []
        if name not in access:
            item_problems.append("collections 表里没有这一行（历史遗留），按 allowlist 处理")
            problems.append({"level": "warn", "scope": "collection", "name": name,
                             "text": f"集合「{name}」只在 chunks 里出现，collections 表里没有它"})
        if item["access"] == store.ACCESS_GROUPS:
            if not item["categories"]:
                item_problems.append("可见性 groups 但没挂任何类别 —— 谁都查不到")
                problems.append({"level": "error", "scope": "collection", "name": name,
                                 "text": f"集合「{name}」是 groups 可见性但没挂类别，"
                                         "现在只有管理员能查"})
            elif not any(openid for cat in item["categories"]
                         for openid in mapping.get(cat, []) if GROUP_OPENID_RE.match(openid)):
                item_problems.append("类别里没有可用的群 —— 谁都查不到")
                problems.append({"level": "error", "scope": "collection", "name": name,
                                 "text": f"集合「{name}」的类别里没有群，现在谁都查不到"})
        elif item["categories"]:
            item_problems.append("挂了类别，但可见性不是 groups —— 类别不生效")
        if item["notes_collection"] and item["access"] != store.ACCESS_ADMIN:
            item_problems.append("群聊记录不该放开：每个群只能看到自己聊的那部分，"
                                 "建库时按来源过滤，但可见性越宽风险越大")
            problems.append({"level": "warn", "scope": "collection", "name": name,
                             "text": f"群聊记录「{name}」不是 admin 可见性"})
        if name == notes_collection:
            item["visible_to"] = "每个群只能看到自己的聊天记录（按来源过滤）"
        elif item["access"] == store.ACCESS_ALLOWLIST:
            item["visible_to"] = "所有能调用机器人的人（群里调用也算）"
        elif item["access"] == store.ACCESS_GROUPS:
            groups_here = sorted({openid for cat in item["categories"]
                                  for openid in mapping.get(cat, [])
                                  if GROUP_OPENID_RE.match(openid)})
            item["visible_to"] = [{"openid": openid, "name": names.get(openid, "")}
                                  for openid in groups_here]
        elif name in (notes_collection,):
            item["visible_to"] = []
        else:
            item["visible_to"] = []
        item["problems"] = item_problems
        collections_out.append(item)

    groups_out: list[dict] = []
    for openid, group_name in sorted(names.items(), key=lambda pair: pair[1]):
        cats = sorted({name for name, entries in mapping.items()
                       if any(entry.lower() == openid for entry in entries)})
        visible = visible_collections(cats)
        groups_out.append({
            "openid": openid,
            "name": group_name,
            "categories": cats,
            "visible_collections": visible,
            "problems": [] if cats else ["不在任何类别：查不到任何书"],
        })
        if not cats:
            problems.append({"level": "info", "scope": "group", "name": openid,
                             "text": f"群「{group_name}」不在任何类别里，查不到任何书"})

    summary = {
        "categories": len(categories),
        "collections": len(collections_out),
        "groups": len(groups_out),
        "categories_without_groups": sum(1 for item in categories if not item["valid_groups"]),
        "unreachable_collections": sum(
            1 for item in collections_out
            if item["access"] == store.ACCESS_GROUPS
            and not any(mapping.get(cat) for cat in item["categories"])),
        "groups_without_categories": sum(1 for item in groups_out if not item["categories"]),
        "errors": sum(1 for item in problems if item["level"] == "error"),
        "warnings": sum(1 for item in problems if item["level"] == "warn"),
    }
    return {
        "revision": relation_signature(config, conn),
        "categories": categories,
        "collections": collections_out,
        "groups": groups_out,
        "known_groups": [{"openid": openid, "name": group_name}
                         for openid, group_name in sorted(names.items(),
                                                          key=lambda pair: pair[1])],
        "problems": problems,
        "summary": summary,
        "paths": {"config": str(_config_path()), "db": str(_db_path(config))},
    }


def _db_path(config: dict) -> str:
    from . import _db_path as resolve_db_path
    return str(resolve_db_path(config))


# ------------------------------------------------------------------ 写：类别


def _assert_revision(config, conn, revision: str) -> None:
    if not revision:
        return
    current = relation_signature(config, conn)
    if revision != current:
        raise StaleRelations("关系在别处改过了（或者页面开了太久），刷新一下再改"
                             f"（页面 {revision}，当前 {current}）")


def _warnings_for_binding(conn: sqlite3.Connection, category: str,
                          collections: Iterable[str], groups: list[str]) -> list[str]:
    warnings: list[str] = []
    if not groups:
        warnings.append(f"类别「{category}」还没有群：属于它的 groups 集合谁都查不到")
    if not list(collections):
        warnings.append(f"类别「{category}」还没有集合：加群也不会多查到书")
    access = store.collection_access(conn)
    for name in collections:
        if access.get(name) != store.ACCESS_GROUPS:
            warnings.append(f"集合「{name}」可见性不是 groups（{_access_label(access.get(name, ''))}），"
                            "这个类别对它不生效")
    return warnings


def create_category(conn: sqlite3.Connection, name: str, *, groups: Iterable[str] = (),
                    collections: Iterable[str] = (), revision: str = "") -> dict:
    """新建一个类别：写 config 的群列表，可选地把集合挂上来。"""
    raw = _raw_config()
    _assert_revision(raw, conn, revision)
    clean = clean_category(name)
    mapping = _mapping(raw)
    usage = _usage(conn)
    if clean in mapping:
        raise ValueError(f"已经有类别「{clean}」")
    if clean in usage:
        raise ValueError(f"库里的集合已经用了类别「{clean}」，改用「保存修改」给它加群")
    wanted_collections = [str(item) for item in collections if str(item)]
    known = _collection_names(conn)
    missing = [item for item in wanted_collections if item not in known]
    if missing:
        raise ValueError("没有这些集合：" + "、".join(missing))
    openids = _resolve_tokens(groups)
    _writable_mapping(raw)[clean] = openids
    _save_raw(raw)
    if wanted_collections:
        _replace_rows(conn, clean, wanted_collections)
    warnings = _warnings_for_binding(conn, clean, wanted_collections, openids)
    return {
        "ok": True,
        "category": clean,
        "groups": openids,
        "collections": wanted_collections,
        "warnings": warnings,
        "message": f"已新建类别「{clean}」（{len(openids)} 个群、"
                   f"{len(wanted_collections)} 个集合）",
    }


def update_category(conn: sqlite3.Connection, name: str, *, new_name: str = "",
                    groups: Iterable[str] | None = None,
                    collections: Iterable[str] | None = None,
                    revision: str = "") -> dict:
    """改一个类别：改名、替换群列表、替换集合列表（三者可同时做）。"""
    raw = _raw_config()
    _assert_revision(raw, conn, revision)
    clean = clean_category(name)
    mapping = _mapping(raw)
    usage = _usage(conn)
    if clean not in mapping and clean not in usage:
        raise ValueError(f"没有类别「{clean}」")
    target = clean_category(new_name) if str(new_name or "").strip() else clean
    renamed_from = ""
    if target != clean:
        if target in mapping or target in usage:
            raise ValueError(f"已经有类别「{target}」")
        _rename_rows(conn, clean, target)
        try:
            _rename_config_key(clean, target)
        except Exception:
            _rename_rows(conn, target, clean)
            raise
        renamed_from = clean
        clean = target
        mapping = _mapping(_raw_config())

    warnings: list[str] = []
    changed: list[str] = []
    if renamed_from:
        changed.append(f"从「{renamed_from}」改名")
    if groups is not None:
        openids = _resolve_tokens(groups)
        raw = _raw_config()
        _writable_mapping(raw)[clean] = openids
        _save_raw(raw)
        changed.append(f"{len(openids)} 个群")
    if collections is not None:
        wanted = [str(item) for item in collections if str(item)]
        known = _collection_names(conn)
        missing = [item for item in wanted if item not in known]
        if missing:
            raise ValueError("没有这些集合：" + "、".join(missing))
        _replace_rows(conn, clean, wanted)
        changed.append(f"{len(wanted)} 个集合")
    effective_groups = _resolve_tokens(_mapping(_raw_config()).get(clean, []))
    current_collections = _usage(conn).get(clean, [])
    warnings += _warnings_for_binding(conn, clean, current_collections, effective_groups)
    return {
        "ok": True,
        "category": clean,
        "changed": changed,
        "warnings": warnings,
        "message": (f"已更新类别「{clean}」：" + "、".join(changed)) if changed
                   else f"类别「{clean}」没有变化",
    }


def delete_category(conn: sqlite3.Connection, name: str, *, detach: bool = False,
                    revision: str = "") -> dict:
    """删一个类别。还有集合引用它时必须显式 detach，否则拒绝。"""
    raw = _raw_config()
    _assert_revision(raw, conn, revision)
    clean = clean_category(name)
    mapping = _mapping(raw)
    usage = _usage(conn)
    if clean not in mapping and clean not in usage:
        raise ValueError(f"没有类别「{clean}」")
    refs = sorted(usage.get(clean, []))
    if refs and not detach:
        raise ValueError(f"还有 {len(refs)} 个集合用类别「{clean}」："
                         f"{'、'.join(refs)}。确认一起解除绑定就勾选「同时解除集合绑定」")
    if refs:
        _replace_rows(conn, clean, [])
    raw = _raw_config()
    mapping = _writable_mapping(raw)
    if clean in mapping:
        del mapping[clean]
        _save_raw(raw)
    access = store.collection_access(conn)
    warnings = [f"集合「{item}」还留着 groups 可见性但已经没有类别，现在谁都查不到"
                for item in refs if access.get(item) == store.ACCESS_GROUPS]
    return {
        "ok": True,
        "category": clean,
        "collections": refs,
        "warnings": warnings,
        "message": (f"已删除类别「{clean}」，同时解除 {len(refs)} 个集合的绑定"
                    if refs else f"已删除类别「{clean}」"),
    }


# ------------------------------------------------------------------ 写：集合


def delete_collection(conn: sqlite3.Connection, name: str, *, revision: str = "") -> dict:
    """删一个空集合（没有任何文档、回收站存档或正文块）。有书就拒绝，先清空。"""
    raw = _raw_config()
    _assert_revision(raw, conn, revision)
    clean = str(name or "").strip()
    if not clean:
        raise ValueError("集合名不能是空的")
    if clean not in _collection_names(conn):
        raise ValueError(f"没有集合「{clean}」")
    from . import _load_config
    config = _load_config()
    protected = {"chat_notes_collection": "群聊记录",
                 "uploads_collection": "上传目标集合"}
    for key, label in protected.items():
        if str(config.get(key) or "") == clean:
            raise ValueError(f"「{clean}」是{label}（plugins.kb.{key}），不能删；"
                             "先把配置里的这个键指向别的集合")
    docs = int(conn.execute("SELECT COUNT(*) AS n FROM docs WHERE collection = ?",
                            (clean,)).fetchone()["n"])
    trash = _trash_counts(conn).get(clean, 0)
    chunks = int(conn.execute("SELECT COUNT(*) AS n FROM chunks WHERE collection = ?",
                              (clean,)).fetchone()["n"])
    if docs or trash or chunks:
        raise ValueError(f"集合「{clean}」里还有 {docs} 本书"
                         + (f"、回收站 {trash} 本" if trash else "")
                         + (f"、{chunks} 块正文" if chunks else "")
                         + "；先清空再删集合")
    usage = _usage(conn)
    freed = sorted(str(row["category"]) for row in conn.execute(
        "SELECT category FROM collection_groups WHERE collection = ?", (clean,)))

    def action() -> None:
        with conn:
            conn.execute("DELETE FROM collection_groups WHERE collection = ?", (clean,))
            conn.execute("DELETE FROM collections WHERE name = ?", (clean,))

    store._retry_locked(action)
    warnings = [f"类别「{cat}」现在没有集合了：加群也不会多查到书"
                for cat in freed if not [name for name in usage.get(cat, []) if name != clean]]
    return {
        "ok": True,
        "collection": clean,
        "categories": freed,
        "warnings": warnings,
        "message": f"已删除空集合「{clean}」",
    }
