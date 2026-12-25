"""正文指纹：判断「同一本书、换了个文件」——查重的 L1 那一层。

库里已有的查重（``store.find_doc_by_hash``）只认 ``sha256``：同一本书另一个人重扫一遍、
另存一次 PDF、或者换成 TXT，哈希就变了，于是同一本书会在库里躺成两份。这一层要回答的是
「正文像不像」，不是「字节一样不一样」。

做法是 **MinHash（bottom-k）**：把正文切成**单位对**（shingle），每个 shingle 稳定哈希成
一个 64 位数，取最小的 K 个当正文的「草稿」；两份草稿的 **Jaccard** 高就是同一本。

v4 用的是 64 位 SimHash + 汉明距离，在真库上**量出来不可用**（`scratch/fp-probe6.out.txt`）：
同一本丢 10% 行 + 2% 错字后位距 10-26，而不同书最低只有 9-13 —— 两者的区间完全重叠，
任何门槛不是漏真重复就是误报。同一批书上 MinHash 分得开（`fp-probe7.out.txt`）：同书
Jaccard 0.28-0.84，不同书最高 0.26。SimHash 字段仍然算、仍然存（老记录要能被解释），
但**判重看的是草稿**。

抽样必须**内容寻址**，不能按位置（`fp-probe8/9.out.txt` 两个反例）：步长取样在两份拷贝里
抽到的位置不一样（噪声挪了行号），同一本的 Jaccard 掉到 0.12-0.52 而不同书能到 0.29；
按「整行内容的哈希」抽行也不行，2% 的错字几乎改到每一行，两行哈希再也对不上。现在按
**每个 shingle 第一个单位的哈希**决定留不留（``SKETCH_KEEP_BITS``）：同一个 shingle 在两份
拷贝里留不留由它的开头决定，错字只影响它自己那一小段。代价是每个 shingle 都要看一眼
（``_shingle_stream``），但只有留下的那 1/32 才做 ``blake2b``。

什么叫一个「单位」（2026-10-11 真机标定，见 scratch\\fp-probe5.out.txt）：

- **汉字/假名/谚文一个字**是一个单位，shingle 取相邻两字（中文书一本书就有 2 万个不同
  的两字组，足够把两本书分开）。
- **西文一个词**是一个单位，shingle 取词本身，外加相邻两词组成的词组。
- **没有空格、长到不像词的一串**（抽坏的 EPUB，德文/俄文整本连写）按 5 字符滑动窗口切。

前两版（v2/v3）只取**字符 bigram**，在字母文字上是结构性失效：29 个西里尔字母只有
841 种可能的两字组，一本 206 万字的俄文书算出来的不同 shingle 只有 581 个，任何两本
俄文书都挤在一起。真机实测（v3）：《斯大林：通往革命的路途》同一本、丢 10% 的行 + 2% 错字
后与自身的位距 **13**，而两本不同的书只有 26-31 —— 分是分得开，但余量薄得没有工程意义；
869 本里有 92 本大书（全是字母文字）落到「不可比」。改成按词取单位后，字母文字的单位空间
不再有上界（词表几万），同一个门槛两边都宽。

其它刻意的选择：

- **不能只看开头**。早先的实现取正文前 20 万字符，结果《哲学历史辞典》与《康德哲学辞典》
  的位距是 0/64：这几本德语 EPUB 抽出来的正文没有空格（"diesedateiwurdeausdendaten…"），
  每页还重复同一句版权水印（"…mit der Software der Digitalen Bibliothek 5 erstellt"），
  开头 20 万字符里**不同 bigram 只有约 1000 个**（中文书是 4-5 万个），水印重复几万遍就把
  64 位压成了同一个模式。所以现在按**全文均匀取样**（``MAX_SHINGLES``），而不是截前缀。
- **重复出现的 shingle 不能按次数计权重**（``SHINGLE_CAP``）。SimHash 标准做法里同一句话
  出现一千遍就等于投一千票，水印于是压过正文。封顶以后正文才说话。
- 规范化只丢「同一本书的两份拷贝会不同、不同书不会相同」的东西：页眉页码、空白、标点、
  全半角。标点与换行是**边界**：换行是硬边界（两边的单位绝不成对），同一行里的词与词
  之间是软边界（只允许「词对」这一种跨边界 shingle）。否则「…实践。革命…」会造出一个
  两份拷贝之间并不稳定的 shingle。
- **字母按 Unicode 判**（见 ``_KEEP``）。只认 CJK + a-z 会把西里尔/希腊/带变音符号的正文
  整本丢掉，俄文书于是只剩页码和零散拉丁词（869 本里 92 本大书中招）。
- shingle 用 ``blake2b`` 而不是内置 ``hash()``：``hash()`` 对字符串按进程随机加盐，
  同一个文件今天算一个值、明天算另一个值，指纹一旦入库就再也比不上，而且是静默比不上。
- 取样的步长写进指纹里没用，但 ``n``（实际用了多少 shingle）与 ``sh``（其中多少个不同）要记，
  这样「这本书的正文太单调/太短，指纹不可信」在数据里看得见，调用方也能据此拒绝比。
"""

from __future__ import annotations

import hashlib
import heapq
import json
import re
import unicodedata
from collections import Counter

FP_VERSION = 5
BITS = 64
MAX_SHINGLES = 60_000
SHINGLE_CAP = 4
# 少于这么多 shingle 的文档不比指纹：一页纸的文本凑不出有意义的 64 位摘要。
MIN_SHINGLES = 400
# 不同的 shingle 少于这个数就不比：正文太单调（水印、同一句话重复整本），任何两本都能撞到一起。
MIN_DISTINCT_SHINGLES = 3000
# 草稿（MinHash bottom-k）：判重真正看的东西。
SKETCH_KEEP_BITS = 5          # 每个 shingle 按「第一个单位的哈希」留 1/2^5
SKETCH_K = 1024               # 草稿大小；真机标定见 scratch/fp-probe10.out.txt
MIN_SKETCH = 64               # 草稿比这还短，Jaccard 就是噪声，不比

# 只留「字母与数字」：标点、空白、全半角差异都不该影响「是不是同一本」。
# 必须按 Unicode 判字母，不能只写 CJK + a-z —— 早先写成
# ``[^\u3400-\u4dbf\u4e00-\u9fffa-z0-9]+`` 时，**西里尔字母（俄文书）、希腊文、
# 带变音符号的其它拉丁字母全被当成标点丢掉**：一本 206 万字的俄文书规范化后只剩数字和
# 零散拉丁词，`sh` 只有 570，与任何其它俄文书都撞在一起（实测 869 本里 92 本大书如此，
# 见 scratch\fp-probe4-analyze.out.txt）。``\W`` 在 str 模式里就是「非字母数字下划线」，
# 与其补集等价于 Unicode 的字母+数字。``_`` 单独排除（PDF 的水印里常出现）。
_KEEP = re.compile(r"[\W_]+")
# 汉字 / 假名 / 谚文：这些文字的字数上千，按「字」取单位才有足够的分辨力。
_CJK = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\u3040-\u30ff\u31f0-\u31ff\uac00-\ud7af]")
# 超过这么多字符的一串字母数字多半不是词，而是抽坏了的连写正文（无空格），按窗口切。
_MAX_WORD_CHARS = 24
_WINDOW_CHARS = 5
# 词组 shingle 的拼接符：正规正文里不会出现控制字符，不会与任何单位串混淆。
_UNIT_SEP = "\x1f"
# 页码行 / 页眉：`12`、`- 12 -`、`第 12 页`、`Page 12`。整行只有这些就丢掉。
_PAGE_NOISE = re.compile(
    r"^(?:[-\u2013\u2014\u00b7\s]*\d{1,4}[-\u2013\u2014\u00b7\s]*|"
    r"第\s*\d{1,4}\s*页|page\s*\d{1,4}|p\.?\s*\d{1,4})$",
    re.IGNORECASE)


def normalize(text: str) -> str:
    """正文 → 参与指纹的形式（去页眉页码、空白、标点、全半角，标点处断开）。

    返回的字符串里：``\\n`` 是**硬边界**（换行，两边的单位绝不成对），同一个行内的
    `` ``（空格）是**软边界**（原来是标点或空格；只允许「词对」跨过去）。
    ``_shingle_counts`` 就按这两种边界切单位。
    """
    if not text:
        return ""
    # 代理字符（坏编码留下的半个字）会让 encode 炸；库里其它地方也是先清再算（ingest.py:172）。
    text = text.encode("utf-8", "ignore").decode("utf-8", "ignore")
    text = unicodedata.normalize("NFKC", text).lower()
    lines: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or _PAGE_NOISE.match(stripped):
            continue
        parts = [part for part in _KEEP.split(stripped) if part]
        if parts:
            lines.append(" ".join(parts))
    return "\n".join(lines)


def _shingle_hash(token: str) -> int:
    """Stable 64-bit hash of one shingle (never ``hash()``: it is salted per process)."""
    return int.from_bytes(hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest(), "big")


def _part_units(part: str) -> int:
    """How many units one part (a run of letters/digits) contributes."""
    if _CJK.search(part):
        return len(part)
    if len(part) > _MAX_WORD_CHARS:
        return max(1, len(part) - _WINDOW_CHARS + 1)
    return 1


def _unit_total(body: str) -> int:
    """Total unit count of a normalized body — the first pass, so the sampling has a stride."""
    total = 0
    for line in body.split("\n"):
        for part in line.split(" "):
            if part:
                total += _part_units(part)
    return total


def _sampled_local(offset: int, count: int, stride: int) -> list[int]:
    """Local unit indices to sample inside a part that starts at global unit ``offset``.

    Keeps the cost proportional to ``MAX_SHINGLES`` instead of the document length: a 6500 万字的
    词典 with ``stride`` in the thousands touches ~60k positions, not 65M.
    """
    if count <= 0:
        return []
    first = 0 if offset % stride == 0 else stride - (offset % stride)
    return list(range(first, count, stride))


def _shingle_counts(body: str, max_shingles: int) -> Counter:
    """Evenly-spaced shingles over the whole body, boundaries respected."""
    total = _unit_total(body)
    if total < 2:
        return Counter()
    stride = max(1, total // max_shingles)
    counts: Counter = Counter()
    index = 0
    for line in body.split("\n"):
        parts = [part for part in line.split(" ") if part]
        for position, part in enumerate(parts):
            if _CJK.search(part):
                # 相邻两个字：中文书一本就有两万个不同的两字组。
                length = len(part)
                for local in _sampled_local(index, length, stride):
                    if local + 1 < length:
                        counts[part[local:local + 2]] += 1
                index += length
            elif len(part) > _MAX_WORD_CHARS:
                # 没有空格的连写正文（抽坏的 EPUB）：5 字符窗口，重叠着切。
                windows = max(1, len(part) - _WINDOW_CHARS + 1)
                for local in _sampled_local(index, windows, stride):
                    counts[part[local:local + _WINDOW_CHARS]] += 1
                index += windows
            else:
                # 一个词。词表没有上界，这正是字母文字能分辨的原因。
                for _ in _sampled_local(index, 1, stride):
                    counts[part] += 1
                    following = parts[position + 1] if position + 1 < len(parts) else ""
                    if following and not _CJK.search(following) and len(following) <= _MAX_WORD_CHARS:
                        counts[part + _UNIT_SEP + following] += 1
                index += 1
    return counts


def _shingle_stream(body: str):
    """Every shingle as ``(head_unit, token)``, boundaries respected.

    ``head_unit`` is what the content-addressed sampling keys on: the first unit of the
    shingle — the part two copies of one book still share after a typo changed the tail.
    """
    for line in body.split("\n"):
        parts = [part for part in line.split(" ") if part]
        for position, part in enumerate(parts):
            if _CJK.search(part):
                length = len(part)
                for local in range(length - 1):
                    yield part[local], part[local:local + 2]
            elif len(part) > _MAX_WORD_CHARS:
                windows = max(1, len(part) - _WINDOW_CHARS + 1)
                for local in range(windows):
                    yield part[local], part[local:local + _WINDOW_CHARS]
            else:
                yield part, part
                following = parts[position + 1] if position + 1 < len(parts) else ""
                if following and not _CJK.search(following) and len(following) <= _MAX_WORD_CHARS:
                    yield part, part + _UNIT_SEP + following


def sampled_shingles(body: str, *, keep_bits: int = SKETCH_KEEP_BITS) -> set[str]:
    """Distinct tokens whose **first unit** hashes into the kept bucket (1 / 2^keep_bits).

    Two copies of one book keep the same shingles here even after a re-scan: the decision
    depends on a shingle's own opening unit, not on its position in the file (see the
    probe 8/9 counter-examples in the module docstring).
    """
    mask = (1 << keep_bits) - 1
    unit_hashes: dict[str, int] = {}
    kept: set[str] = set()
    for head, token in _shingle_stream(body):
        hashed = unit_hashes.get(head)
        if hashed is None:
            hashed = unit_hashes[head] = _shingle_hash(head)
        if not hashed & mask:
            kept.add(token)
    return kept


def sketch_of(text: str, *, keep_bits: int = SKETCH_KEEP_BITS, k: int = SKETCH_K) -> list[int]:
    """The MinHash bottom-k sketch of a body — what duplicate detection compares."""
    kept = sampled_shingles(text, keep_bits=keep_bits)
    if not kept:
        return []
    return heapq.nsmallest(k, {_shingle_hash(token) for token in kept})


def jaccard(a: list[int], b: list[int]) -> float:
    """Estimated Jaccard of two bottom-k sketches, 0.0-1.0.

    The standard bottom-k estimate: take the smallest hashes of the union and count how
    many of them the two sides share.
    """
    if not a or not b:
        return 0.0
    size = min(len(a), len(b))
    set_a, set_b = set(a), set(b)
    union = heapq.nsmallest(size, set_a | set_b)
    if not union:
        return 0.0
    return len([value for value in union if value in set_a and value in set_b]) / float(len(union))


def encode_sketch(values: list[int]) -> str:
    """Sketch → one hex string, so it survives ``json.dumps`` in ``docs.meta``."""
    return "".join(f"{value:016x}" for value in values)


def parse_sketch(meta) -> list[int] | None:
    """Read the sketch out of a ``docs.meta`` value — or a bare fingerprint dict. ``None`` when
    absent or unreadable."""
    stored = info(meta)
    if not stored and isinstance(meta, dict) and meta.get("mh"):
        stored = meta                      # a fingerprint dict, not a docs.meta wrapper
    if not stored:
        return None
    raw = str(stored.get("mh") or "")
    if not raw or len(raw) % 16:
        return None
    try:
        return [int(raw[index:index + 16], 16) for index in range(0, len(raw), 16)]
    except (ValueError, TypeError):
        return None


def simhash64(text: str, *, max_shingles: int = MAX_SHINGLES,
              cap: int = SHINGLE_CAP) -> tuple[int, int, int]:
    """``(simhash, shingles_used, distinct_shingles)``; ``(0, 0, 0)`` when there is nothing."""
    counts = _shingle_counts(text, max_shingles)
    if not counts:
        return 0, 0, 0
    weights = [0] * BITS
    used = 0
    for token, count in counts.items():
        digest = _shingle_hash(token)
        weight = count if count < cap else cap
        used += weight
        for bit in range(BITS):
            if digest >> bit & 1:
                weights[bit] += weight
            else:
                weights[bit] -= weight
    value = 0
    for bit in range(BITS):
        if weights[bit] > 0:
            value |= 1 << bit
    return value, used, len(counts)


def hamming(a: int, b: int) -> int:
    """How many of the 64 bits differ."""
    return int(a ^ b).bit_count()


def similarity(a: int, b: int) -> float:
    """0.0–1.0, from the hamming distance (``1 - d/64``)."""
    return 1.0 - hamming(a, b) / float(BITS)


def fingerprint_of(text: str, *, chars: int = 0, max_shingles: int = MAX_SHINGLES) -> dict:
    """The object stored under ``docs.meta["fp"]``.

    Carries both signals: ``mh`` (the MinHash sketch) is what duplicate detection uses, and
    ``simhash`` is kept so a record written by v4 can still be explained and compared.
    """
    value, used, distinct = simhash64(text, max_shingles=max_shingles)
    return {"simhash": f"{value:016x}", "mh": encode_sketch(sketch_of(text)),
            "len": int(chars or len(text)), "n": used, "sh": distinct, "ver": FP_VERSION}


def usable(fp: dict | int | None) -> bool:
    """Whether a fingerprint carries enough text to be compared at all.

    Two gates: enough shingles sampled at all (``MIN_SHINGLES``) and enough *distinct* ones
    (``MIN_DISTINCT_SHINGLES``). The second is the one that matters in practice: a document whose
    every page repeats the same watermark has a stable-looking hash that every similar document
    matches, so it must not be compared.
    """
    if fp is None:
        return False
    if isinstance(fp, dict):
        if int(fp.get("n") or 0) < MIN_SHINGLES:
            return False
        return int(fp.get("sh") or 0) >= MIN_DISTINCT_SHINGLES
    return True


def info(meta) -> dict | None:
    """The fingerprint dict stored in a ``docs.meta`` value (dict or JSON text)."""
    if not meta:
        return None
    if isinstance(meta, (bytes, bytearray)):
        meta = meta.decode("utf-8", "ignore")
    if isinstance(meta, str):
        try:
            meta = json.loads(meta)
        except (ValueError, TypeError):
            return None
    if not isinstance(meta, dict):
        return None
    stored = meta.get("fp")
    if isinstance(stored, dict):
        return stored or None
    if isinstance(stored, str) and stored:      # tolerate a bare hex string
        return {"simhash": stored}
    return None


def parse(meta) -> int | None:
    """Read the simhash out of a ``docs.meta`` value — or a bare fingerprint dict. ``None`` if
    absent or unreadable."""
    stored = info(meta)
    if not stored and isinstance(meta, dict) and meta.get("simhash"):
        stored = meta                      # a fingerprint dict, not a docs.meta wrapper
    if not stored:
        return None
    raw = stored.get("simhash")
    if not raw:
        return None
    try:
        return int(str(raw), 16)
    except (ValueError, TypeError):
        return None


def describe(a: int, b: int) -> str:
    """One line for the operator: distance and percentage."""
    distance = hamming(a, b)
    return f"相似度 {similarity(a, b) * 100:.1f}%（位距 {distance}/64）"
