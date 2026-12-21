"""Выделяет блоки состава и аллергенов в тексте пищевой этикетки."""

import re

from Levenshtein import distance


COMPOSITION_START_CANDIDATES = [
    "состав продукта", "состав изделия", "состав пищевого продукта",
    "перечень ингредиентов", "список ингредиентов", "в состав входит",
    "в состав входят", "состав", "ингредиенты",
]

ALLERGEN_START_CANDIDATES = [
    "может содержать следы", "может содержать", "могут содержаться следы",
    "могут содержаться", "возможны следы", "возможное присутствие",
    "содержит следы", "содержит аллергены", "информация об аллергенах",
    "содержит", "содержат", "содержать", "аллергены", "аллерген",
]

FACILITY_WARNING_START_CANDIDATES = [
    "изготовлено на предприятии", "произведено на предприятии",
    "произведено на оборудовании", "изготовлено на оборудовании",
    "произведено на", "изготовлено на", "упаковано на",
    "выработано на", "производится на", "на производстве",
    "на предприятии", "произведено", "изготовлено", "упаковано",
]

COMPOSITION_END_MARKERS = [
    "пищевая и энергетическая ценность", "пищевая ценность",
    "энергетическая ценность", "пищевые ценности", "энергетическая ценность продукта",
    "условия хранения", "срок хранения", "срок годности", "годен до",
    "годен в течение", "хранить при", "хранить в", "после вскрытия",
    "масса нетто", "масса продукта", "объем нетто", "объём нетто",
    "дата изготовления", "дата производства", "дата выпуска",
    "наименование изготовителя", "адрес изготовителя", "адрес производителя",
    "информация об изготовителе", "сведения об изготовителе",
    "способ приготовления", "способ употребления", "способ применения",
    "рекомендации по приготовлению", "рекомендации по употреблению",
    "пищевая ценность на", "калорийность", "изготовитель", "производитель",
    "импортер", "импортёр",
]

_HOMOGLYPHS = str.maketrans({
    "A": "А", "B": "В", "C": "С", "E": "Е", "H": "Н", "K": "К",
    "M": "М", "O": "О", "P": "Р", "T": "Т", "X": "Х", "Y": "У",
    "a": "а", "c": "с", "e": "е", "o": "о", "p": "р", "x": "х", "y": "у",
})
_WORDS = re.compile(r"[а-яё]+")
_GAP = re.compile(r"[\s:;,./\-–—()«»]*\Z")
_NUTRITION_TABLE = re.compile(r"\b(белки|жиры|углеводы)\b\s*[:\-—]?\s*\d", re.IGNORECASE)
_CONTEXTUAL = {
    "состав", "ингредиенты", "содержит", "содержат", "содержать", "аллергены", "аллерген", "произведено",
    "изготовлено", "упаковано", "калорийность", "изготовитель", "производитель",
    "импортер", "импортёр",
}


def _normalize(text: str) -> str:
    return text.translate(_HOMOGLYPHS).lower()


def _word_matches(word: str, candidate: str) -> bool:
    if word == candidate:
        return True
    limit = 0 if len(candidate) <= 4 else 1 if len(candidate) <= 8 else 2
    return abs(len(word) - len(candidate)) <= limit and distance(word, candidate) <= limit


def _section_boundary(text: str, position: int) -> bool:
    before = text[:position]
    if not before.strip():
        return True
    trailing_space = before[len(before.rstrip()):]
    return "\n" in trailing_space or before.rstrip()[-1] in ".,;:!?([{«)]»"


def _line_or_sentence_start(text: str, position: int) -> bool:
    before = text[:position]
    if not before.strip():
        return True
    return "\n" in before[len(before.rstrip()):] or before.rstrip()[-1] in ".!?"


def _bracket_depths(text: str) -> list[int]:
    depths = [0]
    depth = 0
    for char in text:
        if char in "([«{":
            depth += 1
        elif char in ")]»}":
            depth = max(0, depth - 1)
        depths.append(depth)
    return depths


def find_marker(text: str, candidates: list[str], search_from: int = 0,
                outside_brackets: bool = False) -> tuple[int, int] | None:
    """Возвращает границы первого подходящего маркера с учётом фраз и OCR-ошибок."""
    normalized = _normalize(text)
    words = list(_WORDS.finditer(normalized))
    phrases = [tuple(_normalize(candidate).split()) for candidate in candidates]
    depths = _bracket_depths(text) if outside_brackets else None
    for index, word in enumerate(words):
        if word.start() < search_from:
            continue
        if depths and depths[word.start()] > 0 and not _line_or_sentence_start(text, word.start()):
            continue
        matches = []
        for phrase in phrases:
            if not phrase or index + len(phrase) > len(words):
                continue
            if not _word_matches(word.group(), phrase[0]):
                continue
            if len(phrase) == 1 and phrase[0] in _CONTEXTUAL:
                heading_separator = re.match(r"\s*[:–—-]", text[word.end():])
                if not _section_boundary(text, word.start()) and not heading_separator:
                    continue
            parts = words[index:index + len(phrase)]
            if any(not _GAP.fullmatch(normalized[a.end():b.start()]) for a, b in zip(parts, parts[1:])):
                continue
            if all(_word_matches(part.group(), target) for part, target in zip(parts, phrase)):
                matches.append(parts[-1].end())
        if matches:
            return word.start(), max(matches)
    return None


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip(" :–—-.,;\"'«»_—|\\")


def _end_boundary(text: str, start: int) -> int | None:
    candidates = ALLERGEN_START_CANDIDATES + FACILITY_WARNING_START_CANDIDATES + COMPOSITION_END_MARKERS
    marker = find_marker(text, candidates, start, outside_brackets=True)
    table = _NUTRITION_TABLE.search(_normalize(text), start)
    ends = [position for position in (marker[0] if marker else None, table.start() if table else None)
            if position is not None]
    return min(ends) if ends else None


def extract_composition_block(raw_text: str) -> str:
    start = find_marker(raw_text, COMPOSITION_START_CANDIDATES, outside_brackets=True)
    if start is None:
        return _clean(raw_text)
    end = _end_boundary(raw_text, start[1])
    return _clean(raw_text[start[1]:end])


def extract_allergens_block(raw_text: str) -> str:
    composition = find_marker(raw_text, COMPOSITION_START_CANDIDATES, outside_brackets=True)
    candidates = ALLERGEN_START_CANDIDATES + FACILITY_WARNING_START_CANDIDATES
    search_from = composition[1] if composition else 0
    start = find_marker(raw_text, candidates, search_from, outside_brackets=True)
    if start is None:
        start = find_marker(raw_text, candidates, search_from)
    if start is None:
        return ""
    marker = find_marker(raw_text, COMPOSITION_END_MARKERS, start[1], outside_brackets=True)
    table = _NUTRITION_TABLE.search(_normalize(raw_text), start[1])
    ends = [position for position in (marker[0] if marker else None, table.start() if table else None)
            if position is not None]
    depths = _bracket_depths(raw_text)
    initial_depth = depths[start[0]]
    if initial_depth:
        closing = next((i for i in range(start[1], len(raw_text)) if depths[i + 1] < initial_depth), None)
        if closing is not None:
            ends.append(closing)
    return _clean(raw_text[start[1]:min(ends) if ends else None])
