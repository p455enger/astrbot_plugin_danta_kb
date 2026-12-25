"""Term rewriting for cross-lingual retrieval: Chinese terms and names -> Russian equivalents.

Why a table rather than a translation model: the corpus is mostly Russian, the questions are
mostly Chinese, and the words that decide the answer are a closed set of historical terms,
institutions and surnames. A model call per query would cost latency and could translate a
proper name into the wrong person; a table is auditable, offline, and instant.

``rewrite`` returns whole variant queries, not a list of words: each variant replaces one matched
term in place, so the rest of the question still anchors the variant ("民族行动 1937" ->
"национальные операции 1937"). ``retrieve.search`` runs BM25 and dense for every variant and
fuses the lists with RRF; the original query still decides the literal-substring channel and the
reranker input.

Add a term here only when the corpus uses the Russian form: a translation nobody wrote in the
books only adds candidates the reranker has to throw away.
"""

from __future__ import annotations

# Chinese term -> the Russian form(s) that appear in the library. Order matters only until the
# caller's variant limit: the first translation is the one that costs one query.
TERMS: dict[str, tuple[str, ...]] = {
    "大恐怖": ("Большой террор",),
    "大清洗": ("Большой террор", "чистки"),
    "清洗": ("чистки",),
    "镇压": ("репрессии",),
    "政治镇压": ("политические репрессии",),
    "集体化": ("коллективизация",),
    "农业集体化": ("коллективизация",),
    "工业化": ("индустриализация",),
    "五年计划": ("пятилетка",),
    "新经济政策": ("нэп",),
    "富农": ("кулаки",),
    "劳改营": ("лагеря", "ГУЛАГ"),
    "古拉格": ("ГУЛАГ",),
    "民族行动": ("национальные операции",),
    "民族政策": ("национальная политика",),
    "民族问题": ("национальный вопрос",),
    "货币改革": ("денежная реформа",),
    "十月革命": ("Октябрьская революция",),
    "卫国战争": ("Великая Отечественная война",),
    "内战": ("Гражданская война",),
    "沙皇": ("царь",),
    "东正教": ("православие",),
    "教会": ("церковь",),
    "民粹派": ("народники",),
    "地方自治": ("земство",),
    "书刊检查": ("цензура",),
    "个人崇拜": ("культ личности",),
    "权力斗争": ("борьба за власть",),
    "党内斗争": ("внутрипартийная борьба",),
    "流放": ("ссылка",),
    "饥荒": ("голод",),
    "苏联": ("СССР",),
    "俄国": ("Россия",),
    "俄罗斯": ("Россия",),
    "布尔什维克": ("большевики",),
    "孟什维克": ("меньшевики",),
    "政治局": ("Политбюро",),
    "中央委员会": ("ЦК",),
    "内务人民委员部": ("НКВД",),
    "克格勃": ("КГБ",),
    "红军": ("Красная армия",),
    "白军": ("Белая армия",),
    "斯大林": ("Сталин",),
    "赫鲁晓夫": ("Хрущёв",),
    "勃列日涅夫": ("Брежнев",),
    "戈尔巴乔夫": ("Горбачёв",),
    "列宁": ("Ленин",),
    "托洛茨基": ("Троцкий",),
    "布哈林": ("Бухарин",),
    "加米涅夫": ("Каменев",),
    "季诺维也夫": ("Зиновьев",),
    "贝利亚": ("Берия",),
    "莫洛托夫": ("Молотов",),
    "丘耶夫": ("Чуев",),
    "卡冈诺维奇": ("Каганович",),
    "米高扬": ("Микоян",),
    "朱可夫": ("Жуков",),
    "回忆录": ("воспоминания",),
    "雅科夫列夫": ("Яковлев",),
    "索尔仁尼琴": ("Солженицын",),
    "契卡": ("ЧК",),
    "公审": ("показательный процесс",),
    "档案": ("архив",),
}


def _spans(query: str) -> list[tuple[int, int, str]]:
    """Non-overlapping occurrences of table terms, longest term first so 大清洗 beats 清洗."""
    taken: list[tuple[int, int]] = []
    found: list[tuple[int, int, str]] = []
    for term in sorted(TERMS, key=len, reverse=True):
        start = query.find(term)
        while start != -1:
            end = start + len(term)
            if not any(start < other_end and other_start < end for other_start, other_end in taken):
                taken.append((start, end))
                found.append((start, end, term))
            start = query.find(term, start + 1)
    return sorted(found)


def rewrite(query: str, limit: int = 3) -> list[str]:
    """Whole-query variants with one matched term translated in place (at most ``limit``).

    Terms that overlap are matched longest-first, so 大清洗 is translated as a whole and 清洗
    does not fire inside it. A query with no known term returns an empty list, which keeps the
    retrieval cost unchanged for ordinary questions.
    """
    if not query or limit <= 0:
        return []
    variants: list[str] = []
    for start, end, term in _spans(query):
        for translated in TERMS[term]:
            variant = (query[:start] + translated + query[end:]).strip()
            if variant and variant != query and variant not in variants:
                variants.append(variant)
            if len(variants) >= limit:
                return variants
    return variants
