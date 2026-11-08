"""
Мини-отчёт для научрука — прогон 4 конфигураций (A0/A1 x B0/B1) на
пилотном наборе фото.

ВАЖНО (честно фиксируем ограничение из фидбэка научрука): если фото из
data/photos/ участвовали в отладке (подбор словаря, порогов, параметров
adaptive_preprocessing.py) — это ПИЛОТ, а не независимая оценка. Результат
предварительный. Для итоговой оценки нужны фото новых продуктов, на
которых алгоритм не настраивался, и разбиение на tune/test.

Конфигурации:
  A0 = OCR без препроцессинга (только ресайз до 2000px, как в baseline Фазы 1)
  A1 = OCR с адаптивным препроцессингом (adaptive_preprocessing.py)
  B0 = точное совпадение нормализованного токена со словарём
  B1 = эвристический матчер (ingredient_matcher.py, текущий прод)

Метрики:
  - CER/WER блока состава относительно ground truth (посимвольно/пословно,
    расстояние редактирования; НЕ обрезано снизу нулём — если предсказание
    сильно отличается по длине, CER/WER может быть > 1.0, это нормально и
    информативно, в отличие от старой "char_accuracy" из Фазы 1)
  - Ingredient-level precision/recall/F1/F2 (micro, агрегировано по всем
    фото сразу, не усреднение per-photo метрик)
  - Разбивка по категориям (good/blur/glare/small — по префиксу имени файла)

ОГРАНИЧЕНИЕ ingredient-level метрик (важно понимать, что именно
измеряется): у нас нет отдельно размеченного эталонного списка канонических
ингредиентов на фото — ground_truth.json хранит только текст состава.
Поэтому эталонное множество ингредиентов получается тем же токенизатором
(split_top_level + normalize_token из ingredient_matcher.py), что и разбор
OCR-текста. Это значит: мы измеряем "нашли ли мы те же токены, что и в
тексте эталона", а не сверяем с независимо составленным списком
канонических названий. Полноценная ingredient-level разметка — отдельная
работа, выходящая за рамки этого пилота.

Использование:
    python3 pilot_eval.py
Ожидает: data/photos/*.jpg|png, data/ground_truth.json (как во всех
предыдущих тестовых скриптах проекта), ingredient_dictionary.json рядом.
Результат — results/pilot_eval_results.json + сводная таблица в консоли.
"""

import argparse
import json
import re
import time
from pathlib import Path

import cv2
import numpy as np
import pytesseract

from adaptive_preprocessing import adaptive_enhance
import ingredient_matcher as im

# ingredient_db — опциональная зависимость (нужен psycopg2 + DATABASE_URL),
# импортируем лениво внутри load_dictionary(), чтобы --dictionary-source json
# (поведение по умолчанию, как и раньше) продолжал работать даже без БД под рукой.

# Значения по умолчанию — прогон на исходных 100 фото (пилот, участвовавших
# в отладке). Для независимой проверки на новых фото передай --photos_dir /
# --ground_truth / --results явно (см. блок argparse в main) — и, что
# важнее, НЕ трогай --dictionary: он должен остаться тем же файлом, что
# собран из исходных 100, иначе тест снова "подсматривает ответы", ради
# чего вообще заводилось разделение (см. фидбэк научрука).
# --dictionary-source db эту логику не нарушает: он не подменяет словарь
# на "подсмотренный из фото", а просто берёт текущий каталог БД вместо
# статического json — это отдельная, новая конфигурация для сравнения,
# а не замена старого пилота.
PHOTOS_DIR = Path("data/photos")
GROUND_TRUTH_PATH = Path("data/ground_truth.json")
DICTIONARY_PATH = Path("ingredient_dictionary.json")


def load_dictionary(source: str, dictionary_path: Path):
    """Возвращает (dictionary: list[str], label: str, alias_lookup: dict|None).

    alias_lookup — нормализованная строка -> {ingredient_id, canonical_name_ru,
    e_code, category}. Для source == "json" всегда None (там dictionary и
    так состоит из канонических имён — разрешать через alias_lookup нечего).
    Для source == "db" — реальный alias_lookup из БД: без него и
    predicted_set_heuristic/predicted_set_exact, и сам ingredient_matcher
    сравнивают СЛУЧАЙНО СОВПАВШУЮ СТРОКУ (алиас ИЛИ каноническое имя — по
    строке не отличить) с эталоном напрямую, а при словаре, где алиасов
    (5911) в разы больше канонических имён (1490), это систематически
    завышает число "ложных" fp/fn на семантически верных совпадениях.

    source == "json" — как раньше, плоский список из dictionary_path.
    source == "db"   — текущий каталог ингредиентов из БД (catalog.ingredients
    + catalog.ingredient_aliases), через ingredient_db.load_ingredient_catalog().
    Требует переменную окружения DATABASE_URL (её задаёт сама Катя, скрипт
    её не просит и никуда не логирует)."""
    if source == "json":
        if not dictionary_path.exists():
            print(f"Не найден {dictionary_path}.")
            return None, None, None
        dictionary = json.loads(dictionary_path.read_text(encoding="utf-8"))
        return dictionary, f"{dictionary_path} ({len(dictionary)} записей)", None

    if source == "db":
        import ingredient_db as idb  # лениво — чтобы json-режим не требовал psycopg2
        dictionary, alias_lookup = idb.load_ingredient_catalog()
        label = f"БД catalog (ingredients+aliases), {len(dictionary)} строк сопоставления"
        return dictionary, label, alias_lookup

    raise ValueError(f"Неизвестный --dictionary-source: {source!r} (ожидается 'json' или 'db')")
RESULTS_PATH = Path("results/pilot_eval_results.json")

TESSERACT_LANG = "rus"
TESSERACT_CONFIG = "--oem 3 --psm 6"
MAX_IMAGE_DIMENSION = 2000

# --- Извлечение состава/аллергенов — копия текущей (исправленной) логики
# из ocr_service.py, без импорта самого ocr_service.py, чтобы этому
# аналитическому скрипту не требовался FastAPI/pydantic как зависимость.
# Если в ocr_service.py эта логика ещё раз поменяется — не забыть
# синхронизировать здесь же (см. эту же проблему во всех остальных
# test-скриптах проекта: копия логики в 5+ местах — известный технический
# долг, не блокер для пилота).

COMPOSITION_START_CANDIDATES = ["состав", "ингредиенты"]
ALLERGEN_START_CANDIDATES = ["содержит", "содержать", "может"]
FACILITY_WARNING_START_CANDIDATES = ["произведено", "производстве", "предприятии"]
COMPOSITION_END_MARKERS = [
    "пищевая ценность", "энергетическая ценность", "условия хранения",
    "срок годности", "масса нетто", "хранить при", "калорийность",
]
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
            if im.levenshtein_distance(word, candidate) <= max_dist:
                if best_match is None or m.start() < best_match[0]:
                    best_match = (m.start(), m.end())
    return best_match


def find_section_start(text, candidates, search_from=0):
    match = _find_fuzzy_match(text, candidates, search_from)
    return match[1] if match else None


def find_fuzzy_boundary(text, candidates, search_from=0):
    match = _find_fuzzy_match(text, candidates, search_from)
    return match[0] if match else None


def extract_composition_block(raw_text: str) -> str:
    text = raw_text.replace("\n", " ")
    start_idx = find_section_start(text, COMPOSITION_START_CANDIDATES)
    if start_idx is None:
        return text
    end_idx = find_fuzzy_boundary(text, ALLERGEN_START_CANDIDATES, search_from=start_idx)
    facility_boundary = find_fuzzy_boundary(text, FACILITY_WARNING_START_CANDIDATES, search_from=start_idx)
    if facility_boundary is not None and (end_idx is None or facility_boundary < end_idx):
        end_idx = facility_boundary
    lowered = text.lower()
    for marker in COMPOSITION_END_MARKERS:
        pos = lowered.find(marker, start_idx)
        if pos != -1 and (end_idx is None or pos < end_idx):
            end_idx = pos
    segment = text[start_idx:end_idx] if end_idx is not None else text[start_idx:]
    return segment.strip(" :–—-.,;\"'«»_—|\\")


def resize_if_needed(image):
    height, width = image.shape[:2]
    longest_side = max(height, width)
    if longest_side <= MAX_IMAGE_DIMENSION:
        return image
    scale = MAX_IMAGE_DIMENSION / longest_side
    return cv2.resize(image, (int(width * scale), int(height * scale)), interpolation=cv2.INTER_AREA)


def reconstruct_text_from_data(data: dict) -> str:
    lines: dict = {}
    for i, word in enumerate(data["text"]):
        if not word.strip():
            continue
        key = (data["block_num"][i], data["par_num"][i], data["line_num"][i])
        lines.setdefault(key, []).append(word)
    return "\n".join(" ".join(words) for words in lines.values())


def run_ocr(gray_image: np.ndarray) -> str:
    data = pytesseract.image_to_data(
        gray_image, lang=TESSERACT_LANG, config=TESSERACT_CONFIG,
        output_type=pytesseract.Output.DICT,
    )
    return reconstruct_text_from_data(data)


# ---------------------------------------------------------------------
# Метрики: CER/WER (расстояние редактирования на посл-ти символов/слов)
# ---------------------------------------------------------------------

def sequence_edit_distance(a: list, b: list) -> int:
    """Обычный Левенштейн, но обобщённый на любую последовательность
    хэшируемых элементов — используется и для символов (CER), и для слов
    (WER), одна и та же функция."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev_row = list(range(len(b) + 1))
    for i, ea in enumerate(a, start=1):
        curr_row = [i] + [0] * len(b)
        for j, eb in enumerate(b, start=1):
            cost = 0 if ea == eb else 1
            curr_row[j] = min(prev_row[j] + 1, curr_row[j - 1] + 1, prev_row[j - 1] + cost)
        prev_row = curr_row
    return prev_row[-1]


def compute_cer(predicted: str, reference: str) -> float:
    """Character Error Rate = расстояние редактирования / длина эталона.
    НЕ обрезано нулём сверху/снизу — если predicted намного длиннее или
    короче reference, CER может быть > 1.0, это ожидаемо и информативно."""
    if not reference:
        return 0.0 if not predicted else 1.0
    dist = sequence_edit_distance(list(predicted.lower()), list(reference.lower()))
    return round(dist / len(reference), 4)


def compute_wer(predicted: str, reference: str) -> float:
    ref_words = re.findall(r"\S+", reference.lower())
    pred_words = re.findall(r"\S+", predicted.lower())
    if not ref_words:
        return 0.0 if not pred_words else 1.0
    dist = sequence_edit_distance(pred_words, ref_words)
    return round(dist / len(ref_words), 4)


# ---------------------------------------------------------------------
# Ingredient-level множества для B0 (точное совпадение) и B1 (эвристика)
# ---------------------------------------------------------------------

def _resolve_token(token: str, alias_lookup: dict) -> str:
    """Если token сам по себе — известный алиас/каноническое имя в БД,
    приводит его к каноническому имени. Нужно, чтобы эталон и предсказание
    сравнивались на одном языке: иначе, например, эталонный токен
    "сахар белый кристаллический" (один из алиасов) никогда не совпадёт
    с предсказанием "сахар" (канонический вариант), хотя это один и тот
    же ингредиент — и наоборот."""
    if not alias_lookup:
        return token
    entry = alias_lookup.get(token)
    if not entry:
        return token
    canonical = entry.get("canonical_name_ru")
    return canonical.strip().lower() if canonical else token


def reference_ingredient_set(ground_truth_text: str, alias_lookup: dict = None) -> set:
    tokens = [im.normalize_token(t) for t in im.split_top_level(ground_truth_text)]
    return {_resolve_token(t, alias_lookup) for t in tokens if len(t) > 1}


def predicted_set_exact(composition_text: str, dictionary_set: set, alias_lookup: dict = None) -> set:
    tokens = [im.normalize_token(t) for t in im.split_top_level(composition_text)]
    return {_resolve_token(t, alias_lookup) for t in tokens if t in dictionary_set}


def predicted_set_heuristic(composition_text: str, dictionary: list, alias_lookup: dict = None) -> set:
    result = im.match_composition(composition_text, dictionary, alias_lookup=alias_lookup)
    return {item["canonical_name"] for item in result["ingredients"]}


def prf(tp: int, fp: int, fn: int, beta: float = 1.0) -> dict:
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    beta2 = beta * beta
    f = (1 + beta2) * precision * recall / (beta2 * precision + recall) if (precision + recall) else 0.0
    return {"precision": round(precision, 4), "recall": round(recall, 4), "f_beta": round(f, 4)}


# ---------------------------------------------------------------------
# Основной прогон
# ---------------------------------------------------------------------

def main(photos_dir: Path = PHOTOS_DIR, ground_truth_path: Path = GROUND_TRUTH_PATH,
         dictionary_path: Path = DICTIONARY_PATH, results_path: Path = RESULTS_PATH,
         dictionary_source: str = "json"):
    if not photos_dir.exists():
        print(f"Папка {photos_dir} не найдена.")
        return
    if not ground_truth_path.exists():
        print(f"Не найден {ground_truth_path} — без эталона метрики не посчитать.")
        return

    dictionary, dictionary_label, alias_lookup = load_dictionary(dictionary_source, dictionary_path)
    if dictionary is None:
        return
    dictionary_set = set(dictionary)

    ground_truth = json.loads(ground_truth_path.read_text(encoding="utf-8"))

    print(f"Фото:      {photos_dir}")
    print(f"Эталон:    {ground_truth_path}")
    print(f"Словарь:   {dictionary_label}")
    print(f"Результат: {results_path}\n")

    photos = sorted([p for p in photos_dir.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")])
    photos = [p for p in photos if p.name in ground_truth]
    if not photos:
        print("Нет фото с эталоном — нечего считать.")
        return

    configs = ["A0_B0", "A0_B1", "A1_B0", "A1_B1"]
    # aggregated[config] = {"tp": int, "fp": int, "fn": int, "cer_sum": float,
    #                        "wer_sum": float, "n": int, "time_ms_sum": int}
    aggregated = {c: {"tp": 0, "fp": 0, "fn": 0, "cer_sum": 0.0, "wer_sum": 0.0, "n": 0, "time_ms_sum": 0} for c in configs}
    by_category = {c: {} for c in configs}  # config -> category -> same dict shape
    per_photo_results = []

    for photo in photos:
        expected = ground_truth[photo.name]
        reference_set = reference_ingredient_set(expected, alias_lookup=alias_lookup)
        category = photo.name.split("_")[0]

        image = cv2.imread(str(photo))
        if image is None:
            print(f"Не удалось прочитать {photo.name}, пропускаю.")
            continue

        print(f"Обрабатываю {photo.name}...")

        # --- A0: baseline, без препроцессинга ---
        t0 = time.time()
        a0_gray = cv2.cvtColor(resize_if_needed(image), cv2.COLOR_BGR2GRAY)
        a0_raw = run_ocr(a0_gray)
        a0_time_ms = round((time.time() - t0) * 1000)
        a0_composition = extract_composition_block(a0_raw)

        # --- A1: адаптивный препроцессинг ---
        t0 = time.time()
        a1_gray, _metrics = adaptive_enhance(image)
        a1_raw = run_ocr(a1_gray)
        a1_time_ms = round((time.time() - t0) * 1000)
        a1_composition = extract_composition_block(a1_raw)

        variants = {
            "A0_B0": (a0_composition, predicted_set_exact(a0_composition, dictionary_set, alias_lookup), a0_time_ms),
            "A0_B1": (a0_composition, predicted_set_heuristic(a0_composition, dictionary, alias_lookup), a0_time_ms),
            "A1_B0": (a1_composition, predicted_set_exact(a1_composition, dictionary_set, alias_lookup), a1_time_ms),
            "A1_B1": (a1_composition, predicted_set_heuristic(a1_composition, dictionary, alias_lookup), a1_time_ms),
        }

        photo_entry = {"filename": photo.name, "category": category}

        for config_name, (composition_text, predicted_set, time_ms) in variants.items():
            tp = len(predicted_set & reference_set)
            fp = len(predicted_set - reference_set)
            fn = len(reference_set - predicted_set)
            cer = compute_cer(composition_text, expected)
            wer = compute_wer(composition_text, expected)

            agg = aggregated[config_name]
            agg["tp"] += tp
            agg["fp"] += fp
            agg["fn"] += fn
            agg["cer_sum"] += cer
            agg["wer_sum"] += wer
            agg["n"] += 1
            agg["time_ms_sum"] += time_ms

            cat_bucket = by_category[config_name].setdefault(
                category, {"tp": 0, "fp": 0, "fn": 0, "cer_sum": 0.0, "wer_sum": 0.0, "n": 0}
            )
            cat_bucket["tp"] += tp
            cat_bucket["fp"] += fp
            cat_bucket["fn"] += fn
            cat_bucket["cer_sum"] += cer
            cat_bucket["wer_sum"] += wer
            cat_bucket["n"] += 1

            photo_entry[config_name] = {
                "cer": cer, "wer": wer, "tp": tp, "fp": fp, "fn": fn,
                "predicted": sorted(predicted_set), "reference": sorted(reference_set),
            }

        per_photo_results.append(photo_entry)

    results_path.parent.mkdir(exist_ok=True)
    results_path.write_text(json.dumps(per_photo_results, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n{'=' * 70}")
    print(f"ИТОГ ПИЛОТА (n={len(per_photo_results)} фото, 4 конфигурации)")
    print("ВНИМАНИЕ: если эти фото участвовали в отладке словаря/порогов —")
    print("это ПИЛОТНАЯ, а не независимая оценка (см. фидбэк научрука).")
    print(f"{'=' * 70}")

    print(f"\n{'Конфигурация':12s} {'Precision':>10s} {'Recall':>8s} {'F1':>8s} {'F2':>8s} {'CER':>8s} {'WER':>8s} {'t, мс':>8s}")
    for config_name in configs:
        agg = aggregated[config_name]
        metrics_f1 = prf(agg["tp"], agg["fp"], agg["fn"], beta=1.0)
        metrics_f2 = prf(agg["tp"], agg["fp"], agg["fn"], beta=2.0)
        avg_cer = round(agg["cer_sum"] / agg["n"], 4) if agg["n"] else 0.0
        avg_wer = round(agg["wer_sum"] / agg["n"], 4) if agg["n"] else 0.0
        avg_time = round(agg["time_ms_sum"] / agg["n"]) if agg["n"] else 0
        print(f"{config_name:12s} {metrics_f1['precision']:>10.4f} {metrics_f1['recall']:>8.4f} "
              f"{metrics_f1['f_beta']:>8.4f} {metrics_f2['f_beta']:>8.4f} {avg_cer:>8.4f} {avg_wer:>8.4f} {avg_time:>8d}")

    print(f"\n{'=' * 70}")
    print("РАЗБИВКА ПО КАТЕГОРИЯМ (F2 и CER на каждую конфигурацию)")
    print(f"{'=' * 70}")
    all_categories = sorted({cat for cd in by_category.values() for cat in cd})
    for category in all_categories:
        print(f"\n  Категория: {category}")
        for config_name in configs:
            cat_bucket = by_category[config_name].get(category)
            if not cat_bucket:
                continue
            metrics_f2 = prf(cat_bucket["tp"], cat_bucket["fp"], cat_bucket["fn"], beta=2.0)
            avg_cer = round(cat_bucket["cer_sum"] / cat_bucket["n"], 4) if cat_bucket["n"] else 0.0
            print(f"    {config_name:10s} n={cat_bucket['n']:3d}  F2={metrics_f2['f_beta']:.4f}  CER={avg_cer:.4f}")

    print(f"\nПодробности по каждому фото и конфигурации — в {results_path}")
    print("\nНапоминание для отчёта: расшифровать, что именно измеряет")
    print("ingredient-level recall/precision здесь (см. docstring скрипта) —")
    print("эталонное множество ингредиентов получено тем же токенизатором,")
    print("что и разбор OCR, а не независимой ручной разметкой.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Прогон 4 конфигураций (A0/A1 x B0/B1) на фото с эталоном. "
                     "По умолчанию — пилот на исходных 100 фото. Для независимой "
                     "проверки на новых фото передай --photos-dir и --ground-truth, "
                     "но НЕ трогай --dictionary (должен остаться тем же файлом, что "
                     "собран из исходных 100 — иначе тест снова подсматривает ответы)."
    )
    parser.add_argument("--photos-dir", type=Path, default=PHOTOS_DIR,
                         help=f"Папка с фото (по умолчанию {PHOTOS_DIR})")
    parser.add_argument("--ground-truth", type=Path, default=GROUND_TRUTH_PATH,
                         help=f"JSON с эталонными составами (по умолчанию {GROUND_TRUTH_PATH})")
    parser.add_argument("--dictionary", type=Path, default=DICTIONARY_PATH,
                         help=f"Словарь ингредиентов, если --dictionary-source=json "
                              f"(по умолчанию {DICTIONARY_PATH}) — для независимой "
                              f"проверки на том же словаре НЕ менять на пересобранный")
    parser.add_argument("--dictionary-source", choices=["json", "db"], default="json",
                         help="json (по умолчанию) — словарь из --dictionary, как раньше. "
                              "db — текущий каталог из БД (catalog.ingredients + "
                              "catalog.ingredient_aliases) через ingredient_db.py; "
                              "требует переменную окружения DATABASE_URL (задай её сама, "
                              "скрипт её не просит и никуда не пишет), и psycopg2 в окружении.")
    parser.add_argument("--results", type=Path, default=RESULTS_PATH,
                         help=f"Куда сохранить подробный JSON (по умолчанию {RESULTS_PATH}) — "
                              f"укажи отдельное имя, чтобы не перезаписать предыдущий прогон "
                              f"(например results/pilot_eval_results_db.json для прогона на БД)")
    args = parser.parse_args()
    main(photos_dir=args.photos_dir, ground_truth_path=args.ground_truth,
         dictionary_path=args.dictionary, results_path=args.results,
         dictionary_source=args.dictionary_source)