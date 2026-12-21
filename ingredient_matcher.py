"""Разбирает OCR-текст состава и сопоставляет ингредиенты с каталогом."""

import re
from bisect import bisect_left, bisect_right

import Levenshtein
import jellyfish


FUNCTIONAL_CATEGORIES = frozenset({
    "консервант", "консерванты", "консерванта",
    "разрыхлитель", "разрыхлители", "разрыхлителя",
    "краситель", "красители", "красителя",
    "антиокислитель", "антиокислители", "антиоксидант", "антиоксиданты",
    "эмульгатор", "эмульгаторы", "стабилизатор", "стабилизаторы",
    "загуститель", "загустители", "подсластитель", "подсластители",
    "регулятор кислотности", "регуляторы кислотности",
    "усилитель вкуса", "усилители вкуса", "ароматизатор", "ароматизаторы",
    "желирующий агент", "желирующие агенты", "влагоудерживающий агент",
    "агент против слёживания", "агент против слеживания",
})
_CATEGORY_PREFIX = re.compile(
    r"^(?:" + "|".join(re.escape(s) for s in sorted(FUNCTIONAL_CATEGORIES, key=len, reverse=True))
    + r")(?:\s*[:–—-]\s*|\s+)(.+)$", re.IGNORECASE,
)


def strip_functional_category(token: str) -> str:
    """Отделяет функциональную категорию в начале названия ингредиента."""
    match = _CATEGORY_PREFIX.match(token.strip())
    return match.group(1).strip() if match else token


def split_top_level(text: str, separators=(",", ";")) -> list:
    """Разбивает текст по разделителям верхнего уровня, учитывая скобки."""
    tokens = []
    current = []
    depth = 0
    openers = set("([«")
    closers = set(")]»}")
    for ch in text:
        if ch in openers:
            depth += 1
            current.append(ch)
        elif ch in closers:
            depth = max(0, depth - 1)
            current.append(ch)
        elif ch in separators and depth == 0:
            tokens.append("".join(current).strip())
            current = []
        else:
            current.append(ch)

    if current:
        tail = "".join(current).strip()
        if depth > 0:


            tokens.extend(t.strip() for t in tail.split(",") if t.strip())
        else:
            tokens.append(tail)

    return [t for t in tokens if t]


def extract_bracketed_segments(token: str) -> tuple:
    """Отделяет внешний текст токена от сегментов в скобках."""
    outer_chars = []
    inner_segments = []
    inner_buffer = []
    depth = 0
    openers = set("([«")
    closers = set(")]»}")
    for ch in token:
        if ch in openers:
            if depth == 0:
                inner_buffer = []
            else:
                inner_buffer.append(ch)
            depth += 1
        elif ch in closers:
            depth = max(0, depth - 1)
            if depth == 0:
                inner_segments.append("".join(inner_buffer).strip())
            else:
                inner_buffer.append(ch)
        elif depth == 0:
            outer_chars.append(ch)
        else:
            inner_buffer.append(ch)
    if depth > 0 and inner_buffer:
        inner_segments.append("".join(inner_buffer).strip())
    return "".join(outer_chars), inner_segments


def expand_token_with_brackets(token: str) -> list:
    """Разворачивает составной токен и перечисления в скобках."""
    outer_text, inner_segments = extract_bracketed_segments(token)
    results = []

    outer_clean = outer_text.strip(" .,:;\"'«»—-*")
    if outer_clean and not (inner_segments and outer_clean.lower() in FUNCTIONAL_CATEGORIES):
        results.append(outer_clean)

    for segment in inner_segments:
        if not segment:
            continue
        for group in split_top_level(segment, separators=(";",)):
            group = group.strip()
            if not group:
                continue


            for piece in split_top_level(group, separators=(",",)):
                piece = piece.strip()
                if not piece:
                    continue
                if ":" in piece:
                    _label, _, item = piece.partition(":")
                    items = [item]
                else:
                    items = [piece]
                for item in items:
                    item = item.strip(" .,:;\"'«»—-*")
                    if not item:
                        continue
                    if any(b in item for b in "([«"):
                        results.extend(expand_token_with_brackets(item))
                    else:
                        results.append(item)

    return results


def normalize_token(token: str) -> str:
    token = token.strip(" .,:;\"'«»()[]—-")
    token = re.sub(r"\s+", " ", token)
    return token.lower()


def levenshtein_distance(a: str, b: str) -> int:
    return Levenshtein.distance(a, b)


def damerau_levenshtein_distance(a: str, b: str) -> int:
    return jellyfish.damerau_levenshtein_distance(a, b)


def char_bigrams(s: str) -> set:
    if len(s) < 2:
        return {s} if s else set()
    return {s[i:i + 2] for i in range(len(s) - 1)}


def jaccard_bigram(a: str, b: str) -> float:
    ba, bb = char_bigrams(a), char_bigrams(b)
    if not ba and not bb:
        return 1.0
    if not ba or not bb:
        return 0.0
    return len(ba & bb) / len(ba | bb)


E_CODE_PATTERN = re.compile(
    r"(?<![a-zа-я])[еe][\s\-.,:;?!'\"«»]{0,2}"
    r"(\d{1,2}[\s\-.,:;?!'\"«»Ээ]?\d{1,3})\s?([a-zа-я]?)\b", re.IGNORECASE
)


def extract_e_code(token: str):
    match = E_CODE_PATTERN.search(token.strip())
    if not match:
        return None
    digits = re.sub(r"\D", "", match.group(1))
    if len(digits) not in (3, 4):
        return None
    return f"e{digits}{match.group(2).lower()}"


def match_score(token: str, candidate: str) -> float:
    token_ecode = extract_e_code(token)
    candidate_ecode = extract_e_code(candidate)
    if token_ecode and candidate_ecode:
        return 1.0 if token_ecode == candidate_ecode else 0.0
    if not token or not candidate:
        return 0.0
    max_len = max(len(token), len(candidate))
    lev_sim = 1 - levenshtein_distance(token, candidate) / max_len
    dam_sim = 1 - damerau_levenshtein_distance(token, candidate) / max_len
    jaccard = jaccard_bigram(token, candidate)
    len_diff_penalty = 1 - min(abs(len(token) - len(candidate)) / max_len, 1.0)
    first_char_bonus = 0.05 if token[:1] == candidate[:1] else 0.0
    score = 0.35 * lev_sim + 0.30 * dam_sim + 0.25 * jaccard + 0.10 * len_diff_penalty + first_char_bonus
    return min(score, 1.0)


MATCH_THRESHOLD = 0.55  # минимальная оценка для принятия совпадения


UNCERTAIN_LOW = 0.40
UNCERTAIN_HIGH = 0.70


def is_uncertain(score: float) -> bool:
    return UNCERTAIN_LOW <= score <= UNCERTAIN_HIGH


def _is_canonical_entry(candidate: str, alias_lookup: dict) -> bool:
    """Проверяет, является ли кандидат каноническим названием."""
    entry = alias_lookup.get(candidate)
    if not entry:
        return False
    canonical = entry.get("canonical_name_ru")
    return bool(canonical) and canonical.strip().lower() == candidate


def _resolve_match(best_candidate: str, alias_lookup: dict) -> dict:
    """Преобразует совпавшее название или алиас в каноническую запись."""
    entry = alias_lookup.get(best_candidate)
    if entry is None:


        return {
            "canonical_name": best_candidate,
            "matched_surface": best_candidate,
            "ingredient_id": None,
            "e_code": None,
            "category": None,
        }
    canonical_name_ru = entry.get("canonical_name_ru") or best_candidate
    return {
        "canonical_name": canonical_name_ru.strip().lower(),
        "matched_surface": best_candidate,
        "ingredient_id": entry.get("ingredient_id"),
        "e_code": entry.get("e_code"),
        "category": entry.get("category"),
    }


def find_best_match(token: str, dictionary: list, threshold: float = MATCH_THRESHOLD,
                     alias_lookup: dict = None):
    """Находит лучший словарный кандидат и возвращает его оценку."""
    buckets, lengths = _index_candidates(dictionary)
    normalized = _index_functional_candidates(dictionary)
    candidate, score = _match_with_categories(token, buckets, lengths, normalized, alias_lookup)
    return (candidate, score) if candidate is not None and score >= threshold else (None, score)


def _index_candidates(dictionary: list) -> tuple[dict, list[int]]:
    """Группирует словарь по длине для отбора fuzzy-кандидатов."""
    buckets = {}
    for candidate in dictionary:
        buckets.setdefault(len(candidate), []).append(candidate)
    return buckets, sorted(buckets)


def _index_functional_candidates(dictionary: list) -> dict[str, list[str]]:
    """Связывает названия без категории с исходными поверхностями каталога."""
    index = {}
    for candidate in dictionary:
        key = strip_functional_category(candidate)
        index.setdefault(key, []).append(candidate)
    return index


def _match_with_categories(token: str, buckets: dict, lengths: list[int],
                           normalized: dict, alias_lookup: dict = None):
    """Сохраняет исходное название при точном или нормализованном совпадении."""
    if token in buckets.get(len(token), ()):
        return token, 1.0
    key = strip_functional_category(token)
    candidates = normalized.get(key, [])
    if candidates:
        identities = {
            (alias_lookup or {}).get(candidate, {}).get("ingredient_id") or
            (alias_lookup or {}).get(candidate, {}).get("canonical_name_ru") or candidate
            for candidate in candidates
        }
        if len(identities) == 1:
            return candidates[0], 1.0
        return None, 0.0
    return _best_match(key, buckets, lengths, alias_lookup)


def _best_match(token: str, buckets: dict, lengths: list[int], alias_lookup: dict = None):
    """Возвращает лучший кандидат без применения порога принятия."""
    exact = buckets.get(len(token), ())
    if token in exact:
        return token, 1.0

    best_candidate = None
    best_score = 0.0
    length_delta = max(15, len(token) * 0.6)
    lower = bisect_left(lengths, max(0, len(token) - length_delta))
    upper = bisect_right(lengths, len(token) + length_delta)
    for candidate_length in lengths[lower:upper]:
        for candidate in buckets[candidate_length]:
            score = match_score(token, candidate)
            if score > best_score or (
                alias_lookup is not None
                and score == best_score
                and best_candidate is not None
                and _is_canonical_entry(candidate, alias_lookup)
                and not _is_canonical_entry(best_candidate, alias_lookup)
            ):
                best_score = score
                best_candidate = candidate
    return best_candidate, best_score


def match_composition(composition_text: str, dictionary: list, alias_lookup: dict = None) -> dict:
    """Разбирает состав и сопоставляет каждый ингредиент с каталогом."""
    top_level_tokens = split_top_level(composition_text)
    expanded_tokens = []
    for t in top_level_tokens:
        expanded_tokens.extend(expand_token_with_brackets(t))

    raw_tokens = [normalize_token(t) for t in expanded_tokens]
    raw_tokens = [t for t in raw_tokens if len(t) > 1]

    matched = []
    unmatched = []
    review_candidates = []
    candidate_buckets, candidate_lengths = _index_candidates(dictionary)
    normalized_candidates = _index_functional_candidates(dictionary)
    match_cache = {}

    for token in raw_tokens:
        if token not in match_cache:
            match_cache[token] = _match_with_categories(
                token, candidate_buckets, candidate_lengths, normalized_candidates, alias_lookup
            )
        best_candidate, best_score = match_cache[token]

        accepted = best_score >= MATCH_THRESHOLD and best_candidate is not None

        if accepted:
            resolved = (
                _resolve_match(best_candidate, alias_lookup)
                if alias_lookup is not None
                else {"canonical_name": best_candidate, "matched_surface": best_candidate,
                      "ingredient_id": None, "e_code": None, "category": None}
            )
            matched.append({
                "token_raw": token,
                "canonical_name": resolved["canonical_name"],
                "matched_surface": resolved["matched_surface"],
                "ingredient_id": resolved["ingredient_id"],
                "e_code": resolved["e_code"],
                "category": resolved["category"],
                "match_score": round(best_score, 3),
                "is_e_code": extract_e_code(token) is not None,
            })
        else:
            unmatched.append(token)

        if best_candidate is not None and is_uncertain(best_score):
            review_candidates.append({
                "token_raw": token,
                "candidate_canonical_name": best_candidate,
                "match_score": round(best_score, 3),
                "was_accepted": accepted,
            })


    best_by_canonical: dict = {}
    for item in matched:
        existing = best_by_canonical.get(item["canonical_name"])
        if existing is None or item["match_score"] > existing["match_score"]:
            best_by_canonical[item["canonical_name"]] = item
    matched = list(best_by_canonical.values())

    return {
        "ingredients": matched,
        "unmatched_tokens": unmatched,
        "review_candidates": review_candidates,
    }
