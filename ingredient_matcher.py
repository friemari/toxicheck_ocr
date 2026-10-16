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


def find_best_match(token: str, dictionary: list, threshold: float = MATCH_THRESHOLD):
    """Возвращает (best_candidate_or_None, best_score) — как раньше."""
    best_candidate = None
    best_score = 0.0
    for candidate in dictionary:
        if abs(len(candidate) - len(token)) > max(15, len(token) * 0.6):
            continue
        score = match_score(token, candidate)
        if score > best_score:
            best_score = score
            best_candidate = candidate
    if best_score >= threshold:
        return best_candidate, best_score
    return None, best_score


def match_composition(composition_text: str, dictionary: list) -> dict:
    """Разбивает состав на токены и сопоставляет каждый со словарём.

    Возвращает:
      ingredients — принятые совпадения (score >= MATCH_THRESHOLD)
      unmatched_tokens — токены без совпадения
      review_candidates — токены в "зоне неуверенности" (принятые или нет —
        не важно), с лучшим найденным кандидатом и его score. Это и есть
        материал для активного обучения: не все токены подряд, а именно
        те, где эвристика сама колеблется.
    """
    raw_tokens = [normalize_token(t) for t in split_top_level(composition_text)]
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
            if score > best_score:
                best_score = score
                best_candidate = candidate

        accepted = best_score >= MATCH_THRESHOLD and best_candidate is not None

        if accepted:
            matched.append({
                "token_raw": token,
                "canonical_name": best_candidate,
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