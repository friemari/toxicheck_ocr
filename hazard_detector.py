"""Ищет опасные E-коды в OCR-тексте и помечает нечёткие совпадения для проверки."""

import re

from ingredient_matcher import levenshtein_distance


DANGEROUS_E_CODES = {
    "e121": "Цитрусовый красный 2",
    "e123": "Амарант",
    "e128": "Красный 2G",
    "e216": "Пропилпарабен",
    "e217": "Натриевая соль пропилпарабена",
    "e240": "Формальдегид",
    "e924a": "Бромат калия",
    "e924b": "Бромат кальция",
}


FUZZY_DISTANCE_THRESHOLD = 1


_E_TO_LATIN = str.maketrans({"Е": "E", "е": "e"})


_DIGIT_JUNK = r"[\s\-.,:;?!'\"«»Ээ]"
_E_CODE_SCAN_PATTERN = re.compile(
    r"(?<![a-zа-яA-ZА-Я])[Ee][\s\-.,:;?!'\"«»]{0,2}"
    r"(\d{1,2}" + _DIGIT_JUNK + r"?\d{1,3})\s?([a-zA-Zа-яА-Я]?)\b"
)


def _normalize_for_scan(text: str) -> str:
    return text.translate(_E_TO_LATIN)


def detect_hazards(raw_text: str) -> list:
    """Находит точные и нечёткие совпадения опасных E-кодов в OCR-тексте."""
    normalized = _normalize_for_scan(raw_text)
    hazards = []

    for match in _E_CODE_SCAN_PATTERN.finditer(normalized):
        digits = re.sub(r"\D", "", match.group(1))  # вычищаем мусор,


        if len(digits) not in (3, 4):
            continue  # после очистки не набралось 3-4 цифры — не E-код
        suffix = (match.group(2) or "").lower()


        candidate_code = f"e{digits}"
        candidate_with_suffix = f"e{digits}{suffix}" if suffix else candidate_code

        exact = DANGEROUS_E_CODES.get(candidate_with_suffix) or DANGEROUS_E_CODES.get(candidate_code)
        if exact:
            code_matched = candidate_with_suffix if candidate_with_suffix in DANGEROUS_E_CODES else candidate_code
            hazards.append({
                "token_raw": match.group(0).strip(),
                "e_code": code_matched,
                "canonical_name": DANGEROUS_E_CODES[code_matched],
                "certainty": "high",
            })
            continue


        best_code = None
        best_dist = None
        candidate_str = digits + suffix
        for dcode in DANGEROUS_E_CODES:
            dcode_body = dcode[1:]  # без 'e'
            dist = levenshtein_distance(candidate_str, dcode_body)
            if dist <= FUZZY_DISTANCE_THRESHOLD and (best_dist is None or dist < best_dist):
                best_dist = dist
                best_code = dcode

        if best_code:
            hazards.append({
                "token_raw": match.group(0).strip(),
                "e_code": best_code,
                "canonical_name": DANGEROUS_E_CODES[best_code],
                "certainty": "needs_verification",
            })

    return hazards
