"""
Фаза 3 — A/B тест препроцессинга: сравниваем OCR "как есть" vs "после
enhance_image()" на одних и тех же фото, чтобы доказать реальный эффект,
а не полагаться на визуальное впечатление.

Использование: то же самое, что и baseline_ocr_test.py — фото в
data/photos/, эталон в data/ground_truth.json.
    python phase3_preprocessing_test.py
"""

import json
import re
import time
from pathlib import Path

import cv2
import pytesseract
import Levenshtein

from cv_preprocessing import enhance_image

PHOTOS_DIR = Path("data/photos")
GROUND_TRUTH_PATH = Path("data/ground_truth.json")
RESULTS_PATH = Path("results/phase3_ab_results.json")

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


def run_ocr_on_array(gray_image) -> dict:
    start = time.time()
    data = pytesseract.image_to_data(
        gray_image, lang=TESSERACT_LANG, config=TESSERACT_CONFIG,
        output_type=pytesseract.Output.DICT,
    )
    raw_text = reconstruct_text_from_data(data)
    confidences = [int(c) for c in data["conf"] if c not in ("-1", -1)]
    mean_confidence = round(sum(confidences) / len(confidences) / 100, 3) if confidences else 0.0
    elapsed_ms = round((time.time() - start) * 1000)
    return {"raw_text": raw_text, "ocr_confidence": mean_confidence, "processing_time_ms": elapsed_ms}


def char_accuracy(predicted: str, expected: str) -> float:
    if not expected:
        return 0.0
    dist = Levenshtein.distance(predicted.lower(), expected.lower())
    return round(max(0.0, 1 - dist / max(len(expected), 1)), 3)


def word_recall(predicted: str, expected: str) -> float:
    def normalize_words(text):
        words = re.findall(r"[а-яёa-z0-9]+", text.lower())
        return {w for w in words if len(w) > 2}
    expected_words = normalize_words(expected)
    predicted_words = normalize_words(predicted)
    if not expected_words:
        return 0.0
    return round(len(expected_words & predicted_words) / len(expected_words), 3)


def process_photo(photo_path: Path, ground_truth: dict) -> dict:
    image = cv2.imread(str(photo_path))
    if image is None:
        return {"filename": photo_path.name, "error": "unreadable"}

    expected = ground_truth.get(photo_path.name)

    # Вариант A: baseline (как в Фазе 1) — только ресайз, без CV-препроцессинга
    baseline_gray = cv2.cvtColor(resize_if_needed(image), cv2.COLOR_BGR2GRAY)
    baseline_result = run_ocr_on_array(baseline_gray)
    baseline_composition = extract_composition_block(baseline_result["raw_text"])

    # Вариант B: с препроцессингом Фазы 3 (апскейл + контраст + резкость)
    enhanced_gray = enhance_image(image)
    enhanced_result = run_ocr_on_array(enhanced_gray)
    enhanced_composition = extract_composition_block(enhanced_result["raw_text"])

    entry = {
        "filename": photo_path.name,
        "baseline": {
            "ocr_confidence": baseline_result["ocr_confidence"],
            "processing_time_ms": baseline_result["processing_time_ms"],
            "extracted_composition": baseline_composition,
        },
        "enhanced": {
            "ocr_confidence": enhanced_result["ocr_confidence"],
            "processing_time_ms": enhanced_result["processing_time_ms"],
            "extracted_composition": enhanced_composition,
        },
    }

    if expected:
        entry["expected_text"] = expected
        entry["baseline"]["char_accuracy"] = char_accuracy(baseline_composition, expected)
        entry["baseline"]["word_recall"] = word_recall(baseline_result["raw_text"], expected)
        entry["enhanced"]["char_accuracy"] = char_accuracy(enhanced_composition, expected)
        entry["enhanced"]["word_recall"] = word_recall(enhanced_result["raw_text"], expected)
        entry["char_accuracy_delta"] = round(
            entry["enhanced"]["char_accuracy"] - entry["baseline"]["char_accuracy"], 3
        )

    return entry


def main():
    if not PHOTOS_DIR.exists():
        print(f"Папка {PHOTOS_DIR} не найдена.")
        return

    photos = sorted([p for p in PHOTOS_DIR.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")])
    if not photos:
        print(f"В {PHOTOS_DIR} нет фото.")
        return

    ground_truth = json.loads(GROUND_TRUTH_PATH.read_text(encoding="utf-8")) if GROUND_TRUTH_PATH.exists() else {}

    results = []
    for photo in photos:
        print(f"Обрабатываю {photo.name}...")
        results.append(process_photo(photo, ground_truth))

    RESULTS_PATH.parent.mkdir(exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nГотово. Результаты сохранены в {RESULTS_PATH}")

    with_gt = [r for r in results if "char_accuracy_delta" in r]
    if with_gt:
        avg_baseline = round(sum(r["baseline"]["char_accuracy"] for r in with_gt) / len(with_gt), 3)
        avg_enhanced = round(sum(r["enhanced"]["char_accuracy"] for r in with_gt) / len(with_gt), 3)
        avg_delta = round(sum(r["char_accuracy_delta"] for r in with_gt) / len(with_gt), 3)
        improved = sum(1 for r in with_gt if r["char_accuracy_delta"] > 0)
        worsened = sum(1 for r in with_gt if r["char_accuracy_delta"] < 0)
        unchanged = len(with_gt) - improved - worsened

        print(f"\n=== ОБЩИЙ ИТОГ (n={len(with_gt)}) ===")
        print(f"Baseline char_accuracy:  {avg_baseline}")
        print(f"Enhanced char_accuracy:  {avg_enhanced}")
        print(f"Средняя разница:         {avg_delta:+}")
        print(f"Улучшилось: {improved} | Ухудшилось: {worsened} | Без изменений: {unchanged}")

        print("\nПо категориям (по префиксу имени файла до первого '_'):")
        categories = {}
        for r in with_gt:
            category = r["filename"].split("_")[0]
            categories.setdefault(category, []).append(r)

        for category, items in sorted(categories.items()):
            cat_baseline = round(sum(i["baseline"]["char_accuracy"] for i in items) / len(items), 3)
            cat_enhanced = round(sum(i["enhanced"]["char_accuracy"] for i in items) / len(items), 3)
            print(f"  {category:8s} (n={len(items)}): baseline={cat_baseline} -> enhanced={cat_enhanced} "
                  f"({cat_enhanced - cat_baseline:+.3f})")


if __name__ == "__main__":
    main()
