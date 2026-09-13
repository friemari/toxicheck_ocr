"""
Фаза 3, направление 3 — сравнение движков: Tesseract v5 vs EasyOCR.

Специально БЕЗ CV-препроцессинга с обеих сторон — сравниваем движки
"из коробки", чтобы не путать эффект от движка с эффектом от обработки
изображения. Если EasyOCR даст ощутимый выигрыш здесь, тогда уже можно
пробовать комбинировать его с адаптивным препроцессингом отдельно.

ВАЖНО:
- Первый запуск скачает модели EasyOCR (несколько сотен МБ), нужен интернет,
  может занять время.
- EasyOCR обычно заметно медленнее Tesseract на CPU — это ожидаемо,
  не баг. Если GPU нет, тест может идти долго на всех 29 фото.

Использование: как и раньше — фото в data/photos/, эталон в
data/ground_truth.json.
    python3 engine_comparison_test.py
"""

import json
import re
import time
from pathlib import Path

import cv2
import pytesseract
import easyocr
import Levenshtein

PHOTOS_DIR = Path("data/photos")
GROUND_TRUTH_PATH = Path("data/ground_truth.json")
RESULTS_PATH = Path("results/engine_comparison_results.json")

TESSERACT_LANG = "rus"
TESSERACT_CONFIG = "--oem 3 --psm 6"
MAX_IMAGE_DIMENSION = 2000

COMPOSITION_START_CANDIDATES = ["состав", "ингредиенты"]
ALLERGEN_START_CANDIDATES = ["содержит", "содержать", "может"]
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
            if Levenshtein.distance(word, candidate) <= max_dist:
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
    lines = {}
    for i, word in enumerate(data["text"]):
        if not word.strip():
            continue
        key = (data["block_num"][i], data["par_num"][i], data["line_num"][i])
        lines.setdefault(key, []).append(word)
    return "\n".join(" ".join(words) for words in lines.values())


def run_tesseract(gray_image) -> tuple:
    start = time.time()
    data = pytesseract.image_to_data(
        gray_image, lang=TESSERACT_LANG, config=TESSERACT_CONFIG,
        output_type=pytesseract.Output.DICT,
    )
    text = reconstruct_text_from_data(data)
    elapsed_ms = round((time.time() - start) * 1000)
    return text, elapsed_ms


def run_easyocr(reader, image_bgr) -> tuple:
    start = time.time()
    # detail=1 даёт (bbox, text, confidence) — берём только текст,
    # сортировка по вертикали+горизонтали для сохранения порядка строк
    results = reader.readtext(image_bgr, detail=1, paragraph=False)
    results_sorted = sorted(results, key=lambda r: (r[0][0][1], r[0][0][0]))
    text = "\n".join(r[1] for r in results_sorted)
    elapsed_ms = round((time.time() - start) * 1000)
    return text, elapsed_ms


def char_accuracy(predicted: str, expected: str) -> float:
    if not expected:
        return 0.0
    dist = Levenshtein.distance(predicted.lower(), expected.lower())
    return round(max(0.0, 1 - dist / max(len(expected), 1)), 3)


def main():
    if not PHOTOS_DIR.exists():
        print(f"Папка {PHOTOS_DIR} не найдена.")
        return

    photos = sorted([p for p in PHOTOS_DIR.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")])
    if not photos:
        print(f"В {PHOTOS_DIR} нет фото.")
        return

    ground_truth = json.loads(GROUND_TRUTH_PATH.read_text(encoding="utf-8")) if GROUND_TRUTH_PATH.exists() else {}

    print("Загружаю модель EasyOCR (при первом запуске скачает веса — может занять время)...")
    reader = easyocr.Reader(["ru"], gpu=False)
    print("Модель загружена.\n")

    results = []
    for photo in photos:
        expected = ground_truth.get(photo.name)
        if not expected:
            continue

        image = cv2.imread(str(photo))
        if image is None:
            continue

        print(f"Обрабатываю {photo.name}...")
        resized = resize_if_needed(image)

        tesseract_gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
        tesseract_text, tesseract_ms = run_tesseract(tesseract_gray)
        tesseract_acc = char_accuracy(extract_composition_block(tesseract_text), expected)

        easyocr_text, easyocr_ms = run_easyocr(reader, resized)
        easyocr_acc = char_accuracy(extract_composition_block(easyocr_text), expected)

        results.append({
            "filename": photo.name,
            "tesseract_accuracy": tesseract_acc,
            "tesseract_time_ms": tesseract_ms,
            "easyocr_accuracy": easyocr_acc,
            "easyocr_time_ms": easyocr_ms,
            "delta": round(easyocr_acc - tesseract_acc, 3),
        })

    RESULTS_PATH.parent.mkdir(exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    avg_tesseract = round(sum(r["tesseract_accuracy"] for r in results) / len(results), 3)
    avg_easyocr = round(sum(r["easyocr_accuracy"] for r in results) / len(results), 3)
    avg_tesseract_time = round(sum(r["tesseract_time_ms"] for r in results) / len(results))
    avg_easyocr_time = round(sum(r["easyocr_time_ms"] for r in results) / len(results))

    print(f"\n=== ИТОГ (n={len(results)}) ===")
    print(f"Tesseract: {avg_tesseract}  (среднее время {avg_tesseract_time} мс)")
    print(f"EasyOCR:   {avg_easyocr}  (среднее время {avg_easyocr_time} мс)")
    print(f"\nПодробности по каждому фото — в {RESULTS_PATH}")


if __name__ == "__main__":
    main()