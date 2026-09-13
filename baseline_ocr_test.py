"""
Фаза 1 — baseline-тест OCR-модели (Tesseract v5).

Использование:
    1. Положи тестовые фото этикеток в data/photos/ (jpg/png, любые имена).
    2. (Опционально, но желательно) Заполни data/ground_truth.json —
       эталонный текст состава для каждого фото. Без этого скрипт покажет
       только сырой результат и confidence, без метрик точности.
    3. Запусти: python baseline_ocr_test.py

Структура ground_truth.json:
    {
      "photo1.jpg": "сахар, мука пшеничная, консервант е211",
      "photo2.jpg": "..."
    }
"""

import json
import re
import time
from pathlib import Path

import cv2
import pytesseract
import Levenshtein

# Ключевые слова, которыми обычно заканчивается блок состава на этикетке —
# после них начинается пищевая ценность/условия хранения/срок годности и т.д.
COMPOSITION_END_MARKERS = [
    "пищевая ценность", "энергетическая ценность", "условия хранения",
    "срок годности", "масса нетто", "хранить при", "калорийность",
]


# Заголовки блока состава, которые встречаются на этикетках.
COMPOSITION_START_CANDIDATES = ["состав", "ингредиенты"]

# Маркер начала блока аллергенов — идёт сразу после состава.
# Включает варианты формулировки ("может содержать", "содержит") — OCR
# на капсе часто путает окончания слов.
ALLERGEN_START_CANDIDATES = ["содержит", "содержать", "может"]

# Частые пары "похожих" букв: заглавные капсом на этикетках OCR иногда
# распознаёт как латиницу вместо кириллицы (visually identical glyphs).
# Замена посимвольная — длина и позиции в строке не меняются.
_HOMOGLYPH_TABLE = str.maketrans({
    "A": "А", "B": "В", "C": "С", "E": "Е", "H": "Н", "K": "К",
    "M": "М", "O": "О", "P": "Р", "T": "Т", "X": "Х", "Y": "У",
    "a": "а", "c": "с", "e": "е", "o": "о", "p": "р", "x": "х", "y": "у",
})


def _normalize_homoglyphs(text: str) -> str:
    return text.translate(_HOMOGLYPH_TABLE)


def find_section_start(text: str, candidates: list, search_from: int = 0):
    """Нечёткий поиск заголовка секции (состав/аллергены и т.д.) по словам,
    начиная с позиции search_from. Возвращает индекс КОНЦА найденного слова
    в исходной строке (для текста, который идёт ПОСЛЕ заголовка), либо None."""
    match = _find_fuzzy_match(text, candidates, search_from)
    return match[1] if match else None


def find_fuzzy_boundary(text: str, candidates: list, search_from: int = 0):
    """То же самое, но возвращает индекс НАЧАЛА найденного слова —
    используется, чтобы обрезать текст ПЕРЕД этим словом (а не после)."""
    match = _find_fuzzy_match(text, candidates, search_from)
    return match[0] if match else None


def _find_fuzzy_match(text: str, candidates: list, search_from: int = 0):
    """Общая логика нечёткого посимвольного поиска слова из списка candidates,
    начиная с позиции search_from. Возвращает (start, end) самого левого
    совпадения в исходной строке, либо None."""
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
            dist = Levenshtein.distance(word, candidate)
            if dist <= max_dist:
                if best_match is None or m.start() < best_match[0]:
                    best_match = (m.start(), m.end())

    return best_match


def _cut_to_nearest_marker(tail: str, markers: list) -> str:
    positions = [pos for pos in (tail.lower().find(m) for m in markers) if pos != -1]
    return tail[:min(positions)] if positions else tail


def extract_composition_block(raw_text: str) -> str:
    """Извлекает блок состава из полного текста этикетки: от заголовка
    'Состав'/'Ингредиенты' до ближайшей границы — либо явного маркера конца
    (пищевая ценность и т.д.), либо начала блока аллергенов ('может
    содержать'/'содержит'), которую ищем тем же нечётким поиском, что и
    сам заголовок аллергенов — иначе обрезка не сработает, если фраза
    распозналась не дословно ('содержать' вместо 'содержит' и т.п.)."""
    text = raw_text.replace("\n", " ")

    start_idx = find_section_start(text, COMPOSITION_START_CANDIDATES)
    if start_idx is None:
        return text  # не нашли заголовок — возвращаем всё как есть

    end_idx = find_fuzzy_boundary(text, ALLERGEN_START_CANDIDATES, search_from=start_idx)

    lowered = text.lower()
    for marker in COMPOSITION_END_MARKERS:
        pos = lowered.find(marker, start_idx)
        if pos != -1 and (end_idx is None or pos < end_idx):
            end_idx = pos

    segment = text[start_idx:end_idx] if end_idx is not None else text[start_idx:]
    return segment.strip(" :–—-.,;\"'«»_—|\\")


def extract_allergens_block(raw_text: str) -> str:
    """Извлекает блок аллергенов ('Содержит глютен...') отдельно от состава.
    Возвращает пустую строку, если на этикетке такого блока нет.
    Поиск ограничен текстом после заголовка состава — иначе на шумном OCR
    случайное совпадение в тексте до 'Состав:' (например, в адресе
    производителя) даёт ложное срабатывание."""
    text = raw_text.replace("\n", " ")

    composition_start = find_section_start(text, COMPOSITION_START_CANDIDATES)
    search_from = composition_start if composition_start is not None else 0

    start_idx = find_section_start(text, ALLERGEN_START_CANDIDATES, search_from=search_from)
    if start_idx is None:
        return ""

    tail = text[start_idx:].lstrip(" :–—-.")
    tail = _cut_to_nearest_marker(tail, COMPOSITION_END_MARKERS)

    return tail.strip(" .,:;\"'«»_—|\\")

PHOTOS_DIR = Path("data/photos")
GROUND_TRUTH_PATH = Path("data/ground_truth.json")
RESULTS_PATH = Path("results/baseline_ocr_results.json")

TESSERACT_LANG = "rus"
TESSERACT_CONFIG = "--oem 3 --psm 6"  # oem 3 = LSTM, psm 6 = единый блок текста
MAX_IMAGE_DIMENSION = 2000  # px по большей стороне — снижает время OCR без ощутимой потери точности


def resize_if_needed(image):
    height, width = image.shape[:2]
    longest_side = max(height, width)
    if longest_side <= MAX_IMAGE_DIMENSION:
        return image
    scale = MAX_IMAGE_DIMENSION / longest_side
    return cv2.resize(image, (int(width * scale), int(height * scale)), interpolation=cv2.INTER_AREA)


def reconstruct_text_from_data(data: dict) -> str:
    """Собирает текст из результата image_to_data, группируя слова по строкам,
    чтобы не делать отдельный вызов image_to_string (экономит ~половину времени)."""
    lines: dict[tuple, list[str]] = {}
    for i, word in enumerate(data["text"]):
        if not word.strip():
            continue
        key = (data["block_num"][i], data["par_num"][i], data["line_num"][i])
        lines.setdefault(key, []).append(word)
    return "\n".join(" ".join(words) for words in lines.values())


def load_ground_truth() -> dict:
    if GROUND_TRUTH_PATH.exists():
        return json.loads(GROUND_TRUTH_PATH.read_text(encoding="utf-8"))
    return {}


def run_ocr(image_path: Path) -> dict:
    image = cv2.imread(str(image_path))
    if image is None:
        return {"error": f"Не удалось прочитать файл {image_path.name}"}

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = resize_if_needed(gray)

    start = time.time()

    # Один проход image_to_data вместо image_to_string + image_to_data —
    # текст восстанавливаем из тех же данных, вдвое быстрее.
    data = pytesseract.image_to_data(
        gray, lang=TESSERACT_LANG, config=TESSERACT_CONFIG,
        output_type=pytesseract.Output.DICT,
    )
    raw_text = reconstruct_text_from_data(data)

    confidences = [int(c) for c in data["conf"] if c not in ("-1", -1)]
    mean_confidence = round(sum(confidences) / len(confidences) / 100, 3) if confidences else 0.0

    elapsed_ms = round((time.time() - start) * 1000)

    return {
        "raw_text": raw_text,
        "ocr_confidence": mean_confidence,
        "processing_time_ms": elapsed_ms,
    }


def char_accuracy(predicted: str, expected: str) -> float:
    """Точность на уровне символов через расстояние Левенштейна.
    1.0 = полное совпадение, 0.0 = ничего общего.
    Чувствительна к длине и порядку — используй только когда predicted
    уже обрезан до блока состава, а не сырой текст всей этикетки."""
    if not expected:
        return 0.0
    dist = Levenshtein.distance(predicted.lower(), expected.lower())
    return round(max(0.0, 1 - dist / max(len(expected), 1)), 3)


def word_recall(predicted: str, expected: str) -> float:
    """Доля слов ground truth, которые нашлись в распознанном тексте
    (не важно, целиком ли этикетка или только состав, не важен порядок).
    Устойчива к лишнему тексту вокруг состава — полезна как sanity-check
    отдельно от char_accuracy."""
    def normalize_words(text: str) -> set:
        words = re.findall(r"[а-яёa-z0-9]+", text.lower())
        return {w for w in words if len(w) > 2}  # отсекаем предлоги/союзы

    expected_words = normalize_words(expected)
    predicted_words = normalize_words(predicted)
    if not expected_words:
        return 0.0
    found = expected_words & predicted_words
    return round(len(found) / len(expected_words), 3)


def main():
    if not PHOTOS_DIR.exists():
        print(f"Папка {PHOTOS_DIR} не найдена. Создай её и положи туда тестовые фото.")
        return

    photos = sorted([p for p in PHOTOS_DIR.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")])
    if not photos:
        print(f"В {PHOTOS_DIR} нет фото (jpg/jpeg/png).")
        return

    ground_truth = load_ground_truth()
    results = []

    for photo in photos:
        print(f"Обрабатываю {photo.name}...")
        result = run_ocr(photo)
        result["filename"] = photo.name

        composition_block = extract_composition_block(result.get("raw_text", ""))
        result["extracted_composition"] = composition_block
        result["extracted_allergens"] = extract_allergens_block(result.get("raw_text", ""))

        expected = ground_truth.get(photo.name)
        if expected:
            result["expected_text"] = expected
            result["char_accuracy"] = char_accuracy(composition_block, expected)
            result["word_recall"] = word_recall(result.get("raw_text", ""), expected)

        results.append(result)

    RESULTS_PATH.parent.mkdir(exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\nГотово. Результаты сохранены в {RESULTS_PATH}")
    print(f"Обработано фото: {len(results)}")

    with_gt = [r for r in results if "char_accuracy" in r]
    if with_gt:
        avg_char_accuracy = round(sum(r["char_accuracy"] for r in with_gt) / len(with_gt), 3)
        avg_word_recall = round(sum(r["word_recall"] for r in with_gt) / len(with_gt), 3)
        avg_confidence = round(sum(r["ocr_confidence"] for r in with_gt) / len(with_gt), 3)
        print(f"Точность по символам (извлечённый блок состава vs ground truth): {avg_char_accuracy}")
        print(f"Word recall (доля слов ground truth, найденных в сыром тексте): {avg_word_recall}")
        print(f"Средний OCR confidence: {avg_confidence}")

        print("\nПо категориям (по префиксу имени файла до первого '_'):")
        categories: dict[str, list] = {}
        for r in with_gt:
            category = r["filename"].split("_")[0]
            categories.setdefault(category, []).append(r)

        for category, items in sorted(categories.items()):
            cat_char_acc = round(sum(i["char_accuracy"] for i in items) / len(items), 3)
            cat_word_recall = round(sum(i["word_recall"] for i in items) / len(items), 3)
            cat_confidence = round(sum(i["ocr_confidence"] for i in items) / len(items), 3)
            print(f"  {category:12s} (n={len(items)}): char_accuracy={cat_char_acc}, "
                  f"word_recall={cat_word_recall}, confidence={cat_confidence}")
    else:
        print("Ground truth не заполнен — метрики точности не посчитаны, только сырой результат.")


if __name__ == "__main__":
    main()