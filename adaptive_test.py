"""
Фаза 3, шаг 3 — тест адаптивного препроцессинга vs baseline.

Печатает не только точность, но и измеренные метрики каждого фото
(blur_score, contrast_score, была ли применена resкость/CLAHE, во сколько
раз апскейлили) — чтобы можно было откалибровать пороги в
adaptive_preprocessing.py по реальным данным, если результат не устроит.

Использование: как и раньше — фото в data/photos/, эталон в
data/ground_truth.json.
    python3 adaptive_test.py
"""

import json
import re
import time
from pathlib import Path

import cv2
import pytesseract
import Levenshtein

from adaptive_preprocessing import adaptive_enhance

PHOTOS_DIR = Path("data/photos")
GROUND_TRUTH_PATH = Path("data/ground_truth.json")
RESULTS_PATH = Path("results/adaptive_test_results.json")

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


def run_ocr_on_array(gray_image) -> tuple:
    start = time.time()
    data = pytesseract.image_to_data(
        gray_image, lang=TESSERACT_LANG, config=TESSERACT_CONFIG,
        output_type=pytesseract.Output.DICT,
    )
    text = reconstruct_text_from_data(data)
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

    results = []
    for photo in photos:
        expected = ground_truth.get(photo.name)
        if not expected:
            continue

        image = cv2.imread(str(photo))
        if image is None:
            continue

        print(f"Обрабатываю {photo.name}...")

        baseline_gray = cv2.cvtColor(resize_if_needed(image), cv2.COLOR_BGR2GRAY)
        baseline_text, baseline_ms = run_ocr_on_array(baseline_gray)
        baseline_acc = char_accuracy(extract_composition_block(baseline_text), expected)

        adaptive_gray, metrics = adaptive_enhance(image)
        adaptive_text, adaptive_ms = run_ocr_on_array(adaptive_gray)
        adaptive_acc = char_accuracy(extract_composition_block(adaptive_text), expected)

        results.append({
            "filename": photo.name,
            "baseline_accuracy": baseline_acc,
            "adaptive_accuracy": adaptive_acc,
            "delta": round(adaptive_acc - baseline_acc, 3),
            "metrics": metrics,
            "baseline_time_ms": baseline_ms,
            "adaptive_time_ms": adaptive_ms,
        })

    RESULTS_PATH.parent.mkdir(exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    avg_baseline = round(sum(r["baseline_accuracy"] for r in results) / len(results), 3)
    avg_adaptive = round(sum(r["adaptive_accuracy"] for r in results) / len(results), 3)
    improved = sum(1 for r in results if r["delta"] > 0)
    worsened = sum(1 for r in results if r["delta"] < 0)
    unchanged = len(results) - improved - worsened

    print(f"\n=== ИТОГ (n={len(results)}) ===")
    print(f"Baseline: {avg_baseline}  |  Adaptive: {avg_adaptive}")
    print(f"Улучшилось: {improved} | Ухудшилось: {worsened} | Без изменений: {unchanged}")
    print(f"\nПодробности (включая метрики blur/contrast/upscale по каждому фото) — в {RESULTS_PATH}")


if __name__ == "__main__":
    main()