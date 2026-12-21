"""Считает CER/WER и ingredient-level метрики для четырёх конфигураций эксперимента."""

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
from label_boundaries import extract_composition_block


PHOTOS_DIR = Path("data/photos")
GROUND_TRUTH_PATH = Path("data/ground_truth.json")


def load_dictionary():
    """Загружает канонические названия и алиасы из каталога БД."""
    import ingredient_db as idb
    dictionary, alias_lookup = idb.load_ingredient_catalog()
    return dictionary, f"БД catalog (ingredients+aliases), {len(dictionary)} строк сопоставления", alias_lookup
RESULTS_PATH = Path("results/pilot_eval_results.json")

TESSERACT_LANG = "rus"
TESSERACT_CONFIG = "--oem 3 --psm 6"
MAX_IMAGE_DIMENSION = 2000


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


def _resolve_token(token: str, alias_lookup: dict) -> str:
    """Преобразует известное название или алиас в канонический токен."""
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


def main(photos_dir: Path = PHOTOS_DIR, ground_truth_path: Path = GROUND_TRUTH_PATH,
         results_path: Path = RESULTS_PATH):
    if not photos_dir.exists():
        print(f"Папка {photos_dir} не найдена.")
        return
    if not ground_truth_path.exists():
        print(f"Не найден {ground_truth_path} — без эталона метрики не посчитать.")
        return

    dictionary, dictionary_label, alias_lookup = load_dictionary()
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


        t0 = time.time()
        a0_gray = cv2.cvtColor(resize_if_needed(image), cv2.COLOR_BGR2GRAY)
        a0_raw = run_ocr(a0_gray)
        a0_time_ms = round((time.time() - t0) * 1000)
        a0_composition = extract_composition_block(a0_raw)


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
    parser = argparse.ArgumentParser(description="Прогон четырёх конфигураций с каталогом БД.")
    parser.add_argument("--photos-dir", type=Path, default=PHOTOS_DIR)
    parser.add_argument("--ground-truth", type=Path, default=GROUND_TRUTH_PATH)
    parser.add_argument("--results", type=Path, default=RESULTS_PATH)
    args = parser.parse_args()
    main(photos_dir=args.photos_dir, ground_truth_path=args.ground_truth, results_path=args.results)
