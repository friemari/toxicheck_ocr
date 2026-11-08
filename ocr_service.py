"""
OCR-сервис ToxiCheck — HTTP API для распознавания состава с фото этикетки.

Собирает вместе всё, что было проверено по отдельности:
  - Фаза 1: OCR (Tesseract v5) + извлечение блоков состава/аллергенов
  - Фаза 3: адаптивный препроцессинг (adaptive_preprocessing.py) — на 100
    фото дал +12% к точности в среднем, без урона на хороших фото
  - Фаза 4: сопоставление токенов состава со словарём ингредиентов —
    эвристика (обученное дерево решений проиграло ей на реальных данных,
    см. ingredient_matcher.py)
  - Confidence-гейт: совсем плохие фото не пытаемся героически распознать,
    сразу просим переснять
  - Активное обучение: токены из "зоны неуверенности" эвристики уходят в
    очередь на ревью (/review/pending, /review/label), плюс отдельный
    эндпоинт для прямых ручных правок (/correct) — оба потока пишут в
    decision_tree.training_data (Postgres) для будущего переобучения
    дерева на реальных данных

Запуск:
    uvicorn ocr_service:app --host 0.0.0.0 --port 8000

Пример запроса — см. ocr_cv_api_contract.md и send_test_request.py.
"""

import base64
import re
import time
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np
import pytesseract
import Levenshtein
from fastapi import FastAPI
from pydantic import BaseModel

from adaptive_preprocessing import adaptive_enhance
import ingredient_matcher as im
import review_store as rs
import hazard_detector as hz
import ingredient_db as idb

app = FastAPI(title="ToxiCheck OCR + Matching Service")

# --- Настройки OCR ---
TESSERACT_LANG = "rus"
TESSERACT_CONFIG = "--oem 3 --psm 6"

# --- Confidence-гейт ---
# В Фазе 1 на реальных фото confidence < 0.5 стабильно коррелировал с
# char_accuracy < 0.3 — то есть ниже этого порога результат в среднем
# настолько плохой, что лучше сразу попросить переснять, чем тратить время
# на сопоставление заведомо мусорного текста. 0.45 — чуть ниже той границы,
# с небольшим запасом, чтобы не заворачивать пограничные случаи, которые
# ещё могут быть спасены сопоставлением (в Фазе 4 видели реальный пример:
# char_accuracy=0.0, но 75% ингредиентов всё равно нашлись после
# сопоставления).
CONFIDENCE_RETAKE_THRESHOLD = 0.45

# --- Словарь ингредиентов — раньше грузился из ingredient_dictionary.json,
# теперь из БД на Railway (схема catalog, см. ingredient_db.py). Требует
# переменную окружения DATABASE_URL при старте сервиса.
#
# ALIAS_LOOKUP нужен, чтобы после сопоставления понять, какому РЕАЛЬНОМУ
# каноническому ингредиенту соответствует найденная строка (в словаре
# теперь вперемешку канонические названия и алиасы — по самой строке не
# отличить). Передаётся в im.match_composition() ниже: canonical_name в
# ответе теперь всегда настоящее каноническое имя (resolve_canonical),
# а не случайно совпавший алиас, плюс ответ обогащается e_code/category/
# ingredient_id из БД.
INGREDIENT_DICTIONARY, ALIAS_LOOKUP = idb.load_ingredient_catalog()

# Список опасных кодов теперь целиком из БД — все 8 кодов добавлены в
# catalog.ingredient_rules с подтверждённым статусом BANNED и реальной
# ссылкой на источник, гибрид со статическим списком (который раньше
# подстраховывал недостающие E240/E924a/E924b) больше не нужен. Падает с
# понятной ошибкой при старте, если список вдруг окажется пустым — см.
# защиту в load_banned_additives().
hz.DANGEROUS_E_CODES = idb.load_banned_additives()


# ---------------------------------------------------------------------
# Pydantic-модели
# ---------------------------------------------------------------------

class RecognizeContext(BaseModel):
    product_id: Optional[str] = None
    source: Optional[str] = None


class RecognizeRequest(BaseModel):
    request_id: str
    image: str  # base64-encoded JPEG/PNG
    image_format: str = "jpeg"
    locale: str = "ru"
    context: Optional[RecognizeContext] = None


class OcrBlock(BaseModel):
    raw_text: str
    ocr_confidence: float


class MatchedIngredient(BaseModel):
    token_raw: str
    canonical_name: str
    match_score: float
    is_e_code: bool
    # Заполняются, когда словарь пришёл из БД (ALIAS_LOOKUP не пуст) — см.
    # ingredient_matcher.match_composition(). canonical_name при этом —
    # РЕАЛЬНОЕ каноническое имя (через resolve_canonical), а не случайно
    # совпавшая строка-алиас; matched_surface — та самая совпавшая строка,
    # для отладки/прозрачности. Для старого JSON-словаря остаются None.
    matched_surface: Optional[str] = None
    ingredient_id: Optional[str] = None
    e_code: Optional[str] = None
    category: Optional[str] = None


class HazardFlag(BaseModel):
    """Находка из списка критичных E-кодов (см. hazard_detector.py).
    certainty='high' — точное совпадение, доверяем полностью.
    certainty='needs_verification' — похоже на опасный E-код, но не
    дословно (OCR могла исказить цифру) — ушло на обязательную ручную
    проверку, но уже сейчас лучше показать пользователю как предупреждение,
    чем молчать."""
    token_raw: str
    e_code: str
    canonical_name: str
    certainty: str  # "high" | "needs_verification"


class ErrorBlock(BaseModel):
    code: str
    message: str


class RecognizeResponse(BaseModel):
    request_id: str
    status: str  # "success" | "needs_retake" | "error"
    processing_time_ms: int
    ocr: Optional[OcrBlock] = None
    extracted_composition: Optional[str] = None
    extracted_allergens: Optional[str] = None
    ingredients: Optional[List[MatchedIngredient]] = None
    unmatched_tokens: Optional[List[str]] = None
    flagged_hazards: List[HazardFlag] = []  # ВСЕГДА заполняется, если есть
    # находки — даже при status="needs_retake". Пропустить опасную добавку
    # из-за общего низкого confidence фото недопустимо: если хоть какой-то
    # сигнал по критичному E-коду есть в сыром тексте, он должен дойти до
    # ответа, а не потеряться вместе с остальным неуверенным результатом.
    queued_for_review: int = 0  # сколько токенов из этого запроса ушло в очередь на ревью
    retake_reason: Optional[str] = None
    error: Optional[ErrorBlock] = None


class ReviewItem(BaseModel):
    review_id: str
    request_id: str
    token_raw: str
    candidate_canonical_name: str
    match_score: float
    was_accepted: bool
    is_hazard: bool = False


class LabelReviewRequest(BaseModel):
    review_id: str
    is_correct: bool
    corrected_canonical_name: Optional[str] = None  # если is_correct=False, можно сразу указать правильный вариант


class LabelReviewResponse(BaseModel):
    review_id: str
    status: str
    message: str


class ManualCorrectionRequest(BaseModel):
    request_id: str
    token_raw: str
    corrected_canonical_name: str


class ManualCorrectionResponse(BaseModel):
    status: str
    message: str


# ---------------------------------------------------------------------
# Декодирование изображения и OCR
# ---------------------------------------------------------------------

def decode_base64_image(base64_string: str) -> Optional[np.ndarray]:
    try:
        image_bytes = base64.b64decode(base64_string)
        image_array = np.frombuffer(image_bytes, dtype=np.uint8)
        return cv2.imdecode(image_array, cv2.IMREAD_COLOR)
    except Exception:
        return None


def reconstruct_text_from_data(data: dict) -> str:
    lines: dict = {}
    for i, word in enumerate(data["text"]):
        if not word.strip():
            continue
        key = (data["block_num"][i], data["par_num"][i], data["line_num"][i])
        lines.setdefault(key, []).append(word)
    return "\n".join(" ".join(words) for words in lines.values())


def run_ocr(gray_image: np.ndarray) -> tuple:
    data = pytesseract.image_to_data(
        gray_image, lang=TESSERACT_LANG, config=TESSERACT_CONFIG,
        output_type=pytesseract.Output.DICT,
    )
    raw_text = reconstruct_text_from_data(data)
    confidences = [int(c) for c in data["conf"] if c not in ("-1", -1)]
    mean_confidence = round(sum(confidences) / len(confidences) / 100, 3) if confidences else 0.0
    return raw_text, mean_confidence


# ---------------------------------------------------------------------
# Извлечение блока состава и блока аллергенов (Фаза 1, без изменений)
# ---------------------------------------------------------------------

COMPOSITION_START_CANDIDATES = ["состав", "ингредиенты"]

# "следы" и "аллерген" добавлены отдельно от "может"/"содержит": реальные
# этикетки нередко оформляют этот блок без слов "может содержать" вообще —
# либо отдельным заголовком ("Аллергены:", "Пищевые аллергены:"), либо
# короткой формулировкой без глагола ("Следы арахиса возможны.").
ALLERGEN_START_CANDIDATES = ["содержит", "содержать", "может", "аллерген", "следы"]

# Отдельная формулировка предупреждения о перекрёстном загрязнении:
# "Произведено на предприятии, где используются [аллергены]" — не содержит
# слов "может"/"содержит" вообще, поэтому старая граница её не ловила, и
# такой текст утекал в extracted_composition, а перечисленные там аллергены
# (например, арахис, горчица) матчились как настоящие ингредиенты состава
# с уверенностью 1.0 — хотя по смыслу это предупреждение о возможных следах
# из-за общего производства, а не гарантированный ингредиент ЭТОГО продукта.
# Разница критична для продукта, отвечающего за безопасность состава.
# "упаковано"/"вырабатывается" — те же варианты формулировки с другим
# глаголом ("Упаковано на производстве, где также используются...",
# "Продукт вырабатывается на линии, где применяются...").
#
# НЕ добавляем сюда "линии"/"линия" — несмотря на то что реальная
# формулировка "на одной линии, где используются..." встречается на
# практике. При допуске Левенштейна 2 для коротких слов "линии" слишком
# похоже на "малины" (частый реальный ингредиент в составах соков — см.
# ground truth этого проекта), и живой сок с малиновым соком рисковал бы
# обрезать состав посередине предложения. Эта формулировка жертвуется ради
# безопасности остальных случаев.
FACILITY_WARNING_START_CANDIDATES = [
    "произведено", "производстве", "предприятии", "упаковано", "вырабатывается",
]

# Раньше проверялись буквальным text.lower().find() — без учёта гомоглифов
# и опечаток OCR. То есть граница по аллергенам/перекрёстному загрязнению
# была устойчива к шуму (через find_fuzzy_boundary), а граница конца
# состава — нет: любая OCR-опечатка в "пищевая ценность" (частое явление,
# это всегда мелкий шрифт в самом низу этикетки) просто не находилась, и
# весь "хвост" этикетки (хранение, срок годности, адрес производителя)
# утекал в extracted_composition как единый нераспознанный токен.
# Переведено на тот же механизм нечёткого поиска, что и остальные границы,
# — поэтому здесь не фразы, а их самые характерные ОДНИМ словом части:
# "пищевая"/"энергетическая" не взяты отдельно, потому что слово "пищевая"
# само по себе сплошь и рядом встречается ВНУТРИ состава ("ароматизатор
# пищевой", "добавка пищевая") — это обрезало бы состав на первом же таком
# ингредиенте.
COMPOSITION_END_MARKERS = [
    "ценность",       # "пищевая ценность", "энергетическая ценность"
    "хранения",        # "условия хранения", "срок хранения"
    "хранить",         # "хранить при..."
    "годности",        # "срок годности"
    "нетто",           # "масса нетто"
    "калорийность",
    "изготовитель",
    "производитель",
    "наименование",    # "наименование и адрес изготовителя"
    "импортер", "импортёр",
    "изготовления",    # "дата изготовления" — отдельно от "изготовитель":
    # слова похожи, но различаются суффиксом сильнее, чем допускает
    # Левенштейн-порог для "изготовитель", так что без отдельного слова
    # "дата изготовления" не ловилась бы вообще.
]

# Слово-довесок типичных двусловных маркеров ("срок годности", "масса
# нетто", "условия хранения", "пищевая/энергетическая ценность", "дата
# изготовления"). Сам маркер выше матчится по второму слову — если первое
# слово стоит прямо перед найденной границей без знака пунктуации между
# ними, оно прилипает к последнему токену состава/аллергенов и портит его
# сопоставление со словарём ("...сахар Срок" вместо "...сахар"). Проверяем
# это ТОЛЬКО для слова, которое оказалось непосредственно перед уже
# найденной границей — поэтому "пищевая" тут не опаснее обычного: внутри
# самого состава ("ароматизатор пищевой") оно не встречается вплотную перед
# этими маркерами.
_BOUNDARY_PREFIX_WORDS = ["срок", "масса", "условия", "энергетическая", "пищевая", "дата"]

# Таблица пищевой ценности иногда идёт БЕЗ слова "пищевая ценность" вообще —
# сразу строкой "Белки: 5,2 г Жиры: 3,1 г Углеводы: 12 г". Добавить
# "белки"/"жиры"/"углеводы" в COMPOSITION_END_MARKERS как обычные fuzzy-слова
# нельзя — у них слишком много похожих по буквам настоящих ингредиентов
# ("жир кондитерский", "белок яичный"), и нечёткое совпадение резало бы
# состав не там. Поэтому ищем не слово само по себе, а характерный для
# таблицы паттерн "слово сразу перед числом" — обычная формулировка состава
# так не выглядит.
NUTRITION_TABLE_PATTERN = re.compile(
    r"\b(белки|жиры|углеводы)\b\s*[:\-—]?\s*\d", re.IGNORECASE
)

_HOMOGLYPH_TABLE = str.maketrans({
    "A": "А", "B": "В", "C": "С", "E": "Е", "H": "Н", "K": "К",
    "M": "М", "O": "О", "P": "Р", "T": "Т", "X": "Х", "Y": "У",
    "a": "а", "c": "с", "e": "е", "o": "о", "p": "р", "x": "х", "y": "у",
})


def _normalize_homoglyphs(text: str) -> str:
    return text.translate(_HOMOGLYPH_TABLE)


def _find_fuzzy_match(text: str, candidates: list, search_from: int = 0):
    normalized = _normalize_homoglyphs(text).lower()
    best_match = None
    for m in re.finditer(r"[а-яё]+", normalized):
        if m.start() < search_from:
            continue
        word = m.group()
        for candidate in candidates:
            max_dist = 2 if len(candidate) <= 7 else 3
            if abs(len(word) - len(candidate)) > max_dist:
                continue
            if Levenshtein.distance(word, candidate) <= max_dist:
                if best_match is None or m.start() < best_match[0]:
                    best_match = (m.start(), m.end())
    return best_match


def find_section_start(text: str, candidates: list, search_from: int = 0):
    match = _find_fuzzy_match(text, candidates, search_from)
    return match[1] if match else None


def find_fuzzy_boundary(text: str, candidates: list, search_from: int = 0):
    match = _find_fuzzy_match(text, candidates, search_from)
    return match[0] if match else None


def find_nutrition_table_boundary(text: str, search_from: int = 0):
    """Ищет паттерн "Белки/Жиры/Углеводы + число" — см. комментарий у
    NUTRITION_TABLE_PATTERN. В отличие от остальных границ, это не
    fuzzy-поиск по словам: нужна именно связка слова с числом, иначе
    ложные срабатывания на реальных ингредиентах ("жир кондитерский")."""
    normalized = _normalize_homoglyphs(text)
    match = NUTRITION_TABLE_PATTERN.search(normalized, search_from)
    return match.start() if match else None


def _trim_boundary_prefix(text: str, end_idx: Optional[int]) -> Optional[int]:
    """См. комментарий у _BOUNDARY_PREFIX_WORDS: если прямо перед найденной
    границей стоит слово-довесок устойчивого двусловного маркера без
    пунктуации между ними, сдвигает границу назад, чтобы оно не прилипло к
    последнему токену."""
    if end_idx is None:
        return end_idx
    before = text[:end_idx]
    m = re.search(r"([а-яёА-ЯЁ]+)\s*$", before)
    if not m:
        return end_idx
    word = _normalize_homoglyphs(m.group(1)).lower()
    for prefix in _BOUNDARY_PREFIX_WORDS:
        max_dist = 2 if len(prefix) <= 7 else 3
        if abs(len(word) - len(prefix)) <= max_dist and Levenshtein.distance(word, prefix) <= max_dist:
            return m.start(1)
    return end_idx


def _earliest_end_boundary(text: str, start_idx: int, *extra_boundaries) -> Optional[int]:
    """Общая логика для конца блока (состава или аллергенов): берёт
    самую раннюю из всех найденных границ-кандидатов после start_idx."""
    candidates = [
        find_fuzzy_boundary(text, ALLERGEN_START_CANDIDATES, search_from=start_idx),
        find_fuzzy_boundary(text, FACILITY_WARNING_START_CANDIDATES, search_from=start_idx),
        find_fuzzy_boundary(text, COMPOSITION_END_MARKERS, search_from=start_idx),
        find_nutrition_table_boundary(text, search_from=start_idx),
        *extra_boundaries,
    ]
    found = [c for c in candidates if c is not None]
    return min(found) if found else None


def extract_composition_block(raw_text: str) -> str:
    text = raw_text.replace("\n", " ")
    start_idx = find_section_start(text, COMPOSITION_START_CANDIDATES)
    if start_idx is None:
        return text
    end_idx = _trim_boundary_prefix(text, _earliest_end_boundary(text, start_idx))
    segment = text[start_idx:end_idx] if end_idx is not None else text[start_idx:]
    return segment.strip(" :–—-.,;\"'«»_—|\\")


def extract_allergens_block(raw_text: str) -> str:
    text = raw_text.replace("\n", " ")
    composition_start = find_section_start(text, COMPOSITION_START_CANDIDATES)
    search_from = composition_start if composition_start is not None else 0
    start_idx = find_section_start(text, ALLERGEN_START_CANDIDATES, search_from=search_from)
    if start_idx is None:
        # Формулировка "может/содержит/аллерген/следы" не нашлась — пробуем
        # формулировку про перекрёстное загрязнение ("произведено на
        # предприятии, где используются..."), чтобы это предупреждение
        # попало в allergens, а не потерялось и не утекло в состав как
        # настоящие ингредиенты.
        start_idx = find_section_start(text, FACILITY_WARNING_START_CANDIDATES, search_from=search_from)
        if start_idx is None:
            return ""
    # Конец блока аллергенов ищем теми же маркерами конца, что и у состава
    # (пищевая ценность/срок хранения/изготовитель/...), но НЕ ограничиваем
    # его границами ALLERGEN_START_CANDIDATES/FACILITY_WARNING_START_CANDIDATES
    # самих по себе — иначе в длинном предложении вида "может содержать
    # следы..." слово "следы" само себя же обрежет.
    end_idx_candidates = [
        find_fuzzy_boundary(text, COMPOSITION_END_MARKERS, search_from=start_idx),
        find_nutrition_table_boundary(text, search_from=start_idx),
    ]
    end_idx_found = [c for c in end_idx_candidates if c is not None]
    end_idx = _trim_boundary_prefix(text, min(end_idx_found) if end_idx_found else None)
    tail = text[start_idx:end_idx] if end_idx is not None else text[start_idx:]
    return tail.lstrip(" :–—-.").strip(" .,:;\"'«»_—|\\")


# ---------------------------------------------------------------------
# HTTP-эндпоинты — распознавание
# ---------------------------------------------------------------------

@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "dictionary_size": len(INGREDIENT_DICTIONARY),
        "pending_reviews": rs.count_pending_reviews(),
    }


@app.post("/recognize", response_model=RecognizeResponse)
def recognize(request: RecognizeRequest) -> RecognizeResponse:
    start_time = time.time()

    image = decode_base64_image(request.image)
    if image is None:
        return RecognizeResponse(
            request_id=request.request_id,
            status="error",
            processing_time_ms=round((time.time() - start_time) * 1000),
            error=ErrorBlock(code="IMAGE_UNREADABLE", message="Не удалось декодировать изображение"),
        )

    try:
        # Фаза 3: адаптивный препроцессинг вместо простого ресайза —
        # апскейл по измеренной высоте слова + компенсирующая резкость,
        # CLAHE отключена (дважды подтверждённый вред, см. adaptive_preprocessing.py)
        processed_gray, _metrics = adaptive_enhance(image)
        raw_text, confidence = run_ocr(processed_gray)
    except Exception as exc:
        return RecognizeResponse(
            request_id=request.request_id,
            status="error",
            processing_time_ms=round((time.time() - start_time) * 1000),
            error=ErrorBlock(code="INTERNAL_ERROR", message=str(exc)),
        )

    # Детектор опасных E-кодов запускается ВСЕГДА, независимо от того, что
    # будет дальше (гейт по confidence, извлечение состава и т.д.) — см.
    # обоснование в docstring HazardFlag. Сканирует сырой текст целиком, а
    # не extracted_composition, чтобы не зависеть от того, правильно ли
    # нашлись границы блока состава.
    hazard_findings = hz.detect_hazards(raw_text)
    flagged_hazards = [HazardFlag(**h) for h in hazard_findings]

    # Находки с certainty="needs_verification" — на обязательную ручную
    # проверку, с приоритетом в очереди (is_hazard=True, см. review_store).
    needs_verification = [h for h in hazard_findings if h["certainty"] == "needs_verification"]
    if needs_verification:
        review_candidates_from_hazards = [
            {
                "token_raw": h["token_raw"],
                "candidate_canonical_name": h["canonical_name"],
                "match_score": 0.5,  # синтетическое значение — здесь не по общей шкале score,
                # а по факту "нечёткое совпадение с опасным кодом, нужна проверка человеком"
                "was_accepted": False,
            }
            for h in needs_verification
        ]
        rs.add_review_candidates(request.request_id, review_candidates_from_hazards, is_hazard=True)

    if confidence < CONFIDENCE_RETAKE_THRESHOLD:
        return RecognizeResponse(
            request_id=request.request_id,
            status="needs_retake",
            processing_time_ms=round((time.time() - start_time) * 1000),
            ocr=OcrBlock(raw_text=raw_text, ocr_confidence=confidence),
            flagged_hazards=flagged_hazards,  # не теряем даже при плохом фото
            retake_reason=f"Низкая уверенность распознавания ({confidence:.2f} < {CONFIDENCE_RETAKE_THRESHOLD}). "
                          f"Попросите пользователя переснять фото при лучшем освещении, ближе к тексту состава.",
        )

    composition = extract_composition_block(raw_text)
    allergens = extract_allergens_block(raw_text)

    match_result = im.match_composition(composition, INGREDIENT_DICTIONARY, alias_lookup=ALIAS_LOOKUP)
    matched_ingredients = [MatchedIngredient(**m) for m in match_result["ingredients"]]

    # Активное обучение: не логируем всё подряд, а кладём в очередь на
    # ревью только "неуверенные" случаи — их и стоит проверять вручную.
    review_ids = rs.add_review_candidates(request.request_id, match_result["review_candidates"])

    return RecognizeResponse(
        request_id=request.request_id,
        status="success",
        processing_time_ms=round((time.time() - start_time) * 1000),
        ocr=OcrBlock(raw_text=raw_text, ocr_confidence=confidence),
        extracted_composition=composition,
        extracted_allergens=allergens,
        ingredients=matched_ingredients,
        unmatched_tokens=match_result["unmatched_tokens"],
        flagged_hazards=flagged_hazards,
        queued_for_review=len(review_ids) + len(needs_verification),
    )


# ---------------------------------------------------------------------
# HTTP-эндпоинты — активное обучение и ручные правки
# ---------------------------------------------------------------------

@app.get("/review/pending", response_model=List[ReviewItem])
def get_pending_reviews(limit: int = 20):
    """Отдаёт очередь токенов, где эвристика сама не уверена (score в
    середине диапазона) — быстро посмотреть и сказать да/нет через
    /review/label. Не общий лог всех токенов, а именно спорные случаи."""
    return rs.get_pending_reviews(limit=limit)


@app.post("/review/label", response_model=LabelReviewResponse)
def label_review(request: LabelReviewRequest) -> LabelReviewResponse:
    """Разметка одного элемента очереди. Если is_correct=False, можно сразу
    указать corrected_canonical_name — тогда получится не один обучающий
    пример, а два: 'это сопоставление неверное' + 'а вот это верное'."""
    result = rs.label_review(
        request.review_id, request.is_correct, request.corrected_canonical_name
    )
    if result is None:
        return LabelReviewResponse(
            review_id=request.review_id, status="not_found",
            message="Элемент очереди не найден — возможно, уже размечен или review_id неверный.",
        )
    return LabelReviewResponse(
        review_id=request.review_id, status="labeled",
        message="Записано в decision_tree.training_data.",
    )


@app.post("/correct", response_model=ManualCorrectionResponse)
def correct_ingredient(request: ManualCorrectionRequest) -> ManualCorrectionResponse:
    """Прямая ручная правка в обход очереди на ревью — например, когда
    пользователь в приложении поправил неправильно распознанный ингредиент.
    Сразу даёт готовый обучающий пример более высокого доверия, чем
    внутреннее ревью (source='manual_correction' в decision_tree.training_data)."""
    rs.add_manual_correction(request.request_id, request.token_raw, request.corrected_canonical_name)
    return ManualCorrectionResponse(
        status="ok", message="Правка сохранена в decision_tree.training_data.",
    )