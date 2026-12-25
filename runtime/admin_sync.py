"""把 AstrBot 的 admins_id 同步为 daemon 的书库管理员名单。

daemon 的 `caller_scope` 认管理员只看 `config.yaml` 里的
`platforms.qqbot.extra.allow_admin_from`（本地 CLI/面板 token 不受影响）。
这里把 AstrBot 全局配置 `admins_id` 里的账号并入该名单（保留名单里已有的条目，不删人），
用书库 venv 的 ruamel.yaml 做往返写，注释/顺序/引号不丢；内容没变化时不写文件。
"""

from __future__ import annotations

import json
import os
import subprocess

from .bootstrap import Paths

_HELPER = r'''
import json, os, sys
from ruamel.yaml import YAML

path = sys.argv[1]
raw = os.environ.get("DANTA_ADMINS_JSON", "[]")
new_ids = [str(x).strip() for x in json.loads(raw) if str(x).strip()]

yaml = YAML(typ="rt")
yaml.allow_duplicate_keys = True
yaml.preserve_quotes = True
yaml.width = 4096
yaml.indent(mapping=2, sequence=4, offset=2)
with open(path, "r", encoding="utf-8") as fh:
    doc = yaml.load(fh)
if doc is None:
    doc = yaml.load("{}")
if not isinstance(doc, dict):
    print("config.yaml 不是映射，跳过")
    sys.exit(2)

platforms = doc.get("platforms")
if not isinstance(platforms, dict):
    platforms = {}
    doc["platforms"] = platforms
qq = platforms.get("qqbot")
if not isinstance(qq, dict):
    qq = {}
    platforms["qqbot"] = qq
extra = qq.get("extra")
if not isinstance(extra, dict):
    extra = {}
    qq["extra"] = extra

cur = extra.get("allow_admin_from")
if isinstance(cur, str):
    cur_list = [x.strip() for x in cur.replace("\n", ",").split(",") if x.strip()]
elif isinstance(cur, (list, tuple)):
    cur_list = [str(x).strip() for x in cur if str(x).strip()]
else:
    cur_list = []

merged = list(cur_list)
seen = {x.lower() for x in merged}
added = 0
for item in new_ids:
    if item.lower() not in seen:
        merged.append(item)
        seen.add(item.lower())
        added += 1

if added == 0 and isinstance(cur, list):
    print("unchanged (%d)" % len(merged))
    sys.exit(0)
if added == 0 and cur_list == merged:
    print("unchanged (%d)" % len(merged))
    sys.exit(0)

extra["allow_admin_from"] = merged
tmp = path + ".tmp-sync"
with open(tmp, "w", encoding="utf-8") as fh:
    yaml.dump(doc, fh)
os.replace(tmp, path)
print("updated (%d, +%d)" % (len(merged), added))
'''


def sync_admins(paths: Paths, admin_ids: list[str]) -> tuple[bool, str]:
    """把 admin_ids 并入 home/config.yaml 的 allow_admin_from。"""
    cfg_path = paths.home / "config.yaml"
    if not cfg_path.is_file():
        return False, f"config.yaml 不存在：{cfg_path}"
    if not paths.venv_python.is_file():
        return False, f"venv 未就绪：{paths.venv_python}"
    ids = [str(x).strip() for x in admin_ids if str(x).strip()]
    if not ids:
        return True, "没有需要同步的 AstrBot 管理员"
    env = dict(os.environ)
    env["DANTA_ADMINS_JSON"] = json.dumps(ids, ensure_ascii=False)
    env["PYTHONIOENCODING"] = "utf-8"
    try:
        proc = subprocess.run(
            [str(paths.venv_python), "-c", _HELPER, str(cfg_path)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=60,
            env=env,
        )
    except Exception as exc:
        return False, f"调用同步脚本失败：{exc}"
    out = ((proc.stdout or "") + (proc.stderr or "")).strip()
    if proc.returncode != 0:
        return False, out[-300:] or f"code={proc.returncode}"
    return True, out.splitlines()[-1] if out else "ok"
