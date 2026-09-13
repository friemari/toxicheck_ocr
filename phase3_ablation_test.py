"""
Фаза 3, шаг 2 — абляционный тест: сравниваем несколько вариантов
препроцессинга по отдельности, чтобы понять, какой шаг реально помогает,
а какой портит результат (полный пайплайн в прошлом тесте дал средний
результат хуже baseline — нужно разобраться, из-за чего именно).

Использование: то же самое, фото в data/photos/, эталон в
data/ground_truth.json.
    python phase3_ablation_test.py

Внимание: гоняет OCR (варианты + baseline) на каждом фото, это медленнее
предыдущих скриптов. На полном наборе фото может занять ощутимое время.
"""

import json
import re
import time
from pathlib import Path

import cv2
import pytesseract
import Levenshtein

from cv_preprocessing import PIPELINE_VARIANTS

PHOTOS_DIR = Path("data/photos")
GROUND_TRUTH_PATH = Path("data/ground_truth.json")
RESULTS_PATH = Path("results/phase3_ablation_results.json")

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


def run_ocr_on_array(gray_image) -> str:
    data = pytesseract.image_to_data(
        gray_image, lang=TESSERACT_LANG, config=TESSERACT_CONFIG,
        output_type=pytesseract.Output.DICT,
    )
    return reconstruct_text_from_data(data)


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

    variant_names = ["baseline"] + list(PIPELINE_VARIANTS.keys())
    scores = {name: [] for name in variant_names}
    per_photo_results = []

    for photo in photos:
        expected = ground_truth.get(photo.name)
        if not expected:
            continue  # без эталона абляцию не посчитать — пропускаем

        image = cv2.imread(str(photo))
        if image is None:
            continue

        print(f"Обрабатываю {photo.name}...")
        photo_result = {"filename": photo.name}

        baseline_gray = cv2.cvtColor(resize_if_needed(image), cv2.COLOR_BGR2GRAY)
        baseline_text = extract_composition_block(run_ocr_on_array(baseline_gray))
        baseline_acc = char_accuracy(baseline_text, expected)
        scores["baseline"].append(baseline_acc)
        photo_result["baseline"] = baseline_acc

        for variant_name, variant_fn in PIPELINE_VARIANTS.items():
            processed = variant_fn(image)
            text = extract_composition_block(run_ocr_on_array(processed))
            acc = char_accuracy(text, expected)
            scores[variant_name].append(acc)
            photo_result[variant_name] = acc

        per_photo_results.append(photo_result)

    RESULTS_PATH.parent.mkdir(exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(per_photo_results, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n=== СРЕДНЯЯ ТОЧНОСТЬ ПО ВАРИАНТАМ (n={len(per_photo_results)}) ===")
    for name in variant_names:
        values = scores[name]
        avg = round(sum(values) / len(values), 3) if values else 0.0
        marker = " <- baseline" if name == "baseline" else ""
        print(f"  {name:24s}: {avg}{marker}")

    print(f"\nПодробности по каждому фото — в {RESULTS_PATH}")


if __name__ == "__main__":
    main()
