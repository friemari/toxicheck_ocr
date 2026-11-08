"""
Фаза 4 (эвристическая версия) — сопоставление токенов из OCR-текста с
каноническим словарём ингредиентов.

Почему эвристика, а не обученное дерево: пробовали обучить
DecisionTreeClassifier на синтетически зашумлённых данных (реальных
размеченных пар пока нет) — на своей же синтетической проверке дерево
показало отличные метрики (precision 0.966, recall 0.980), но проиграло
этой самой эвристике на всех реальных шумных фото из Фазы 1. Причина:
синтетический генератор шума не отражает реальные ошибки Tesseract
достаточно точно.

Возвращаться к обучению стоит, когда накопятся РЕАЛЬНЫЕ данные — отсюда
"зона неуверенности" ниже: вместо того чтобы размечать случайные слова,
на ревью отправляются только токены, где эвристика сама не уверена
(оценка совпадения где-то посередине между "явно да" и "явно нет").
На 50 таких примеров пользы для будущего обучения больше, чем на 500
случайных, потому что именно эти случаи и определяют, где проходит
реальная граница решения.

Словарь ingredient_dictionary.json собран из 100 вручную размеченных
составов (наш ground truth для тестов OCR) — это отправная точка для MVP,
не полноценная база ингредиентов из Фазы 5.
"""

import re


# ---------------------------------------------------------------------
# Токенизация состава на отдельные ингредиенты
# ---------------------------------------------------------------------

def split_top_level(text: str, separators=(",", ";")) -> list:
    """Разбивает состав на токены по запятым/точкам с запятой, но не внутри
    скобок. Любой закрывающий символ ()]»}) уменьшает глубину вложенности
    независимо от того, каким символом скобка была открыта — OCR регулярно
    путает похожие скобки, и без этого один такой сбой молча склеивает
    всё до конца строки в один токен."""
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
            # OCR не просто перепутала скобку — она её вообще не
            # распознала, и до конца строки глубина вложенности так и не
            # вернулась к нулю. Живой пример: "...сахар молочный (лактоза),
            # какао-порошок, ароматизатор." без закрывающей скобки у
            # внешних "(молоко нормализованное..." — из-за этого два
            # самостоятельных ингредиента (какао-порошок, ароматизатор)
            # тихо склеивались в один нечитаемый блок с молоком сгущённым.
            # Разбиваем "зависший" хвост ещё раз по запятым уже без учёта
            # вложенности — рискуем разрезать и легитимный вложенный список
            # внутри составного ингредиента, но потерять пару реальных
            # ингредиентов из-за пропавшей скобки хуже, чем ошибиться в
            # границах одного сложного.
            tokens.extend(t.strip() for t in tail.split(",") if t.strip())
        else:
            tokens.append(tail)

    return [t for t in tokens if t]


def extract_bracketed_segments(token: str) -> tuple:
    """Отделяет текст токена вне скобок верхнего уровня от содержимого
    самих скобок (каждая скобка верхнего уровня — отдельный элемент
    списка). Вложенные скобки внутри скобок НЕ разбираются здесь — их
    текст остаётся частью своего сегмента и будет раскрыт дальше,
    рекурсивно, в expand_token_with_brackets.

    Пример: "ароматизатор (стабилизаторы: Е414, Е445)" ->
        ("ароматизатор ", ["стабилизаторы: Е414, Е445"])
    """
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
    return "".join(outer_chars), inner_segments


def expand_token_with_brackets(token: str) -> list:
    """Разворачивает один токен состава в список самостоятельных текстов
    для сопоставления: сам родитель (без текста в скобках) + КАЖДЫЙ
    отдельный пункт, найденный внутри скобок — а не один общий блок,
    как было раньше.

    Почему это важно: раньше токен вида
        "ароматизатор пищевой (стабилизаторы: Е414, Е445; антиокислитель
        Е330, консервант Е211)"
    уходил в сопоставление ЦЕЛИКОМ одной строкой. У extract_e_code —
    .search(), он находит только первый E-код в строке, так что из 3
    кодов внутри скобок дальше участвовал в сопоставлении только один,
    а остальные 2 реальные добавки состава пропадали из
    extracted_composition (хотя hazard_detector их всё равно ловит —
    он сканирует сырой текст целиком, независимо от токенизации).

    Правила разбора содержимого скобок:
    - группы разделяются ";" (для случаев "категория1: коды; категория2:
      коды" на одной этикетке);
    - если в группе есть ":" — это метка категории ("стабилизаторы:",
      "подсластители:") перед списком через запятую: саму метку не
      сохраняем как отдельный "ингредиент" (это не вещество, а название
      категории), сохраняем только то, что после ":";
    - элементы после ":" (или вся группа, если ":" нет) разбиваются по
      "," на отдельные пункты — каждый становится своим токеном для
      сопоставления;
    - если внутри такого пункта снова есть скобка (бывает редко,
      composite-ингредиенты вложены на 2+ уровня) — разворачиваем и его,
      рекурсивно; бесконечной рекурсии тут быть не может, т.к. глубина
      строго ограничена реальной вложенностью скобок в тексте.
    """
    outer_text, inner_segments = extract_bracketed_segments(token)
    results = []

    outer_clean = outer_text.strip(" .,:;\"'«»—-*")
    if outer_clean:
        results.append(outer_clean)

    for segment in inner_segments:
        if not segment:
            continue
        for group in split_top_level(segment, separators=(";",)):
            group = group.strip()
            if not group:
                continue
            # ВАЖНО: ":" разбираем на уровне каждого пункта ПОСЛЕ разбиения
            # по запятой, а не на уровне всей группы целиком. Если сначала
            # искать ":" во всей группе ("фруктоза, подсластители: Е950,
            # Е954, Е955"), то всё до первого ":" ("фруктоза, подсластители")
            # целиком уходит в отбрасываемую "метку" — и реальный
            # ингредиент "фруктоза" перед запятой молча пропадает. Разбивая
            # сначала по запятой, каждый кусок разбирается независимо:
            # "фруктоза" (без ":") остаётся обычным пунктом, а метка
            # "подсластители" отбрасывается только у своего куска
            # "подсластители: Е950".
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


# ---------------------------------------------------------------------
# Метрики похожести строк (без внешних библиотек)
# ---------------------------------------------------------------------

def levenshtein_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev_row = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr_row = [i] + [0] * len(b)
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr_row[j] = min(prev_row[j] + 1, curr_row[j - 1] + 1, prev_row[j - 1] + cost)
        prev_row = curr_row
    return prev_row[-1]


def damerau_levenshtein_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    len_a, len_b = len(a), len(b)
    d = [[0] * (len_b + 2) for _ in range(len_a + 2)]
    max_dist = len_a + len_b
    d[0][0] = max_dist
    for i in range(len_a + 1):
        d[i + 1][0] = max_dist
        d[i + 1][1] = i
    for j in range(len_b + 1):
        d[0][j + 1] = max_dist
        d[1][j + 1] = j
    last_row = {}
    for i in range(1, len_a + 1):
        last_col = 0
        for j in range(1, len_b + 1):
            i1 = last_row.get(b[j - 1], 0)
            j1 = last_col
            cost = 0 if a[i - 1] == b[j - 1] else 1
            if cost == 0:
                last_col = j
            d[i + 1][j + 1] = min(
                d[i][j] + cost,
                d[i + 1][j] + 1,
                d[i][j + 1] + 1,
                d[i1][j1] + (i - i1 - 1) + 1 + (j - j1 - 1),
            )
        last_row[a[i - 1]] = i
    return d[len_a + 1][len_b + 1]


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
# ВАЖНО, изменено трижды по следам реальных находок на живых и
# синтетических тестах:
# 1) раньше паттерн требовал, чтобы ВЕСЬ токен был E-кодом (^...$) — но на
#    реальных этикетках E-код почти всегда идёт с сопровождающим словом
#    ("консервант Е211", "краситель Е102"), а не голым кодом. Из-за этого
#    is_e_code практически никогда не срабатывал на реальном тексте, и
#    защита "E-коды сравнивать только точно" в match_score() ниже тоже не
#    включалась — отсюда и утечка (2): разные коды (Е216 и Е211)
#    нечётко "похожи" по буквам и подменяли друг друга с высоким score.
#    Теперь ищем код КАК ПОДСТРОКУ (.search, без привязки к границам всего
#    токена) — (?<![a-zа-я]) слева не даёт зацепиться за букву E внутри
#    другого слова.
# 2) класс символов между E и цифрами расширен с "\s?-?\s?" до
#    "[\s\-.,:;?!'\"«»]{0,2}" — на синтетическом тесте OCR вставила "?"
#    между E и цифрами (Е?216), что раньше вообще срывало распознавание.
# 3) добавлена терпимость к мусорному символу ВНУТРИ самого блока цифр
#    (не только между E и первой цифрой) — на синтетическом тесте кодов
#    924a/924b OCR стабильно читала "924" как "9Э24" (лишняя кириллическая
#    "Э" между "9" и "24"), и прежний непрерывный \d{3,4} вообще не
#    находил совпадения. extract_e_code ниже чистит найденную группу от
#    нецифровых символов и проверяет длину после очистки.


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


# --- Пороги решения ---
MATCH_THRESHOLD = 0.55  # см. demo_normalization.py в Фазе 4 — при этом пороге
# эвристика восстанавливала 75-100% ингредиентов даже на шумных составах

# "Зона неуверенности" — сюда попадают токены, чей лучший score оказался
# рядом с MATCH_THRESHOLD в любую сторону: и принятые с низкой уверенностью
# (0.55-0.70), и отклонённые почти-совпадения (0.40-0.55). Именно эти
# случаи стоит показывать человеку на разметку — не случайные примеры.
UNCERTAIN_LOW = 0.40
UNCERTAIN_HIGH = 0.70


def is_uncertain(score: float) -> bool:
    return UNCERTAIN_LOW <= score <= UNCERTAIN_HIGH


def _is_canonical_entry(candidate: str, alias_lookup: dict) -> bool:
    """True, если candidate — само каноническое название (а не алиас),
    согласно alias_lookup. Используется только для тай-брейка между
    кандидатами с одинаковым score — никогда для принятия/отклонения
    совпадения, чтобы не менять порог MATCH_THRESHOLD задним числом."""
    entry = alias_lookup.get(candidate)
    if not entry:
        return False
    canonical = entry.get("canonical_name_ru")
    return bool(canonical) and canonical.strip().lower() == candidate


def _resolve_match(best_candidate: str, alias_lookup: dict) -> dict:
    """Превращает строку-кандидат (алиас ИЛИ каноническое имя — по самой
    строке не отличить) в её РЕАЛЬНОЕ каноническое имя + метаданные.

    Без этого шага сравнение "по строке" ложно считает семантически верное
    совпадение ошибкой, если нашёлся не канонический вариант, а один из
    алиасов того же ингредиента (а при словаре из БД, где алиасов в разы
    больше канонических имён, это норма, а не редкость). ingredient_db.py
    уже содержал готовую функцию resolve_canonical() именно для этого —
    здесь она просто наконец используется."""
    entry = alias_lookup.get(best_candidate)
    if entry is None:
        # Для JSON-словаря или если по какой-то причине строки не нашлось —
        # ведём себя как раньше: сама строка и есть каноническое имя.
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
    """Возвращает (best_candidate_or_None, best_score) — как раньше.

    alias_lookup — опционально (словарь из ingredient_db.load_ingredient_catalog()).
    Если передан, при равном score предпочитаем каноническое имя над
    алиасом — чище и детерминированнее, но accept/reject по threshold
    не меняется."""
    best_candidate = None
    best_score = 0.0
    for candidate in dictionary:
        if abs(len(candidate) - len(token)) > max(15, len(token) * 0.6):
            continue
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
    if best_score >= threshold:
        return best_candidate, best_score
    return None, best_score


def match_composition(composition_text: str, dictionary: list, alias_lookup: dict = None) -> dict:
    """Разбивает состав на токены и сопоставляет каждый со словарём.

    alias_lookup — опционально (из ingredient_db.load_ingredient_catalog()).
    Без него (например, со старым ingredient_dictionary.json) поведение
    полностью прежнее. С ним — две вещи дополнительно:
      1) при равном score между алиасом и каноническим именем побеждает
         каноническое (тай-брейк, threshold не трогаем);
      2) "canonical_name" в ответе — это РЕАЛЬНОЕ каноническое имя
         (через resolve_canonical), а не случайно совпавшая строка-алиас;
         исходная совпавшая строка сохраняется отдельно как
         "matched_surface", плюс добавляются ingredient_id/e_code/category.

    Возвращает:
      ingredients — принятые совпадения (score >= MATCH_THRESHOLD)
      unmatched_tokens — токены без совпадения
      review_candidates — токены в "зоне неуверенности" (принятые или нет —
        не важно), с лучшим найденным кандидатом и его score. Это и есть
        материал для активного обучения: не все токены подряд, а именно
        те, где эвристика сама колеблется.
    """
    top_level_tokens = split_top_level(composition_text)
    expanded_tokens = []
    for t in top_level_tokens:
        expanded_tokens.extend(expand_token_with_brackets(t))

    raw_tokens = [normalize_token(t) for t in expanded_tokens]
    raw_tokens = [t for t in raw_tokens if len(t) > 1]

    matched = []
    unmatched = []
    review_candidates = []

    for token in raw_tokens:
        best_candidate = None
        best_score = 0.0
        for candidate in dictionary:
            if abs(len(candidate) - len(token)) > max(15, len(token) * 0.6):
                continue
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

    # Дедупликация: агрессивное разбиение "зависшего" хвоста (см. split_top_level)
    # иногда находит один и тот же ингредиент несколько раз с разным score
    # (например, "сахар" отдельно и как часть распавшегося составного
    # описания). Это не разные факты, а дубли одного — оставляем запись с
    # максимальным score, остальные не показываем пользователю, хотя сами
    # по себе они не были ошибочными.
    # Теперь, когда canonical_name — это РЕАЛЬНОЕ каноническое имя (а не
    # случайная строка-алиас), дедупликация ловит и те дубли, которые
    # раньше проходили как "разные" только потому, что совпали с разными
    # алиасами одного и того же ингредиента.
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