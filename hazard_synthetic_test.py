"""
Отдельная проверка Recall_hazard — синтетические этикетки на все 8
опасных E-кодов из hazard_detector.py + 5 безопасных "похожих" кодов
(негативы) — тех самых, что реально путались с опасными в живых тестах
на реальных фото (E133->E123, E129->E121, E211->E216).

ВАЖНО (фидбэк научрука): это ОТДЕЛЬНАЯ проверка от эксперимента на
реальных фотографиях. Реальных продуктов с этими добавками на полке нет
(запрещены/сняты с производства) — только так и можно проверить
детектирование сквозь весь пайплайн (фото -> OCR -> детектор), а не
только вызовом функции на чистом тексте. Выводы этой проверки
ограничиваются распознаванием ИМЕННО ЭТИХ кодов на полусинтетике — не
переносить на общее качество распознавания состава на реальных фото
(для этого есть pilot_eval.py).

На каждый код — по несколько вариантов картинки (разная обвязка вокруг
кода: с category-словом спереди, без него, с лёгким OCR-шумом за счёт
сжатия) — единственная картинка на код не показала бы устойчивость.

Использование:
    python3 hazard_synthetic_test.py
Результат — results/hazard_synthetic_results.json + сводка в консоли.
"""

import json
import time
from pathlib import Path

import cv2
import numpy as np
import pytesseract
from PIL import Image, ImageDraw, ImageFont

from adaptive_preprocessing import adaptive_enhance
import hazard_detector as hz
import ingredient_db as idb

RESULTS_PATH = Path("results/hazard_synthetic_results.json")
TESSERACT_LANG = "rus"
TESSERACT_CONFIG = "--oem 3 --psm 6"

FONT_CANDIDATES = [
    "DejaVuSans.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/Library/Fonts/Arial.ttf",
    "Arial.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
]
FONT_SIZE = 40

# --- Позитивы: все 8 кодов из hazard_detector.DANGEROUS_E_CODES ---
# category-слово подобрано по смыслу добавки — для реалистичности
# формулировки на этикетке (родовое слово почти всегда стоит перед
# E-кодом на реальных составах, см. живые тесты).
POSITIVE_CASES = [
    ("e121", "краситель"),
    ("e123", "краситель"),
    ("e128", "краситель"),
    ("e216", "консервант"),
    ("e217", "консервант"),
    ("e240", "консервант"),
    ("e924a", "улучшитель муки"),
    ("e924b", "улучшитель муки"),
]

# --- Негативы: безопасные коды, которые реально путались с опасными в
# живых тестах на реальных фото (см. batch-прогон 142 фото) ---
NEGATIVE_CASES = [
    ("e133", "краситель"),       # спутан с e123 (Амарант)
    ("e129", "краситель"),       # спутан с e121 (Цитрусовый красный 2)
    ("e211", "консервант"),      # спутан с e216 (Пропилпарабен)
    ("e202", "консервант"),
    ("e102", "краситель"),
]

# --- Варианты формулировки вокруг кода ---
TEMPLATES = [
    "Состав: вода питьевая, сахар, {word} {code}, регулятор кислотности лимонная кислота",
    "Состав: мука пшеничная, {word} {code}, ароматизатор натуральный, соль",
]

# Чистая картинка почти всегда читается идеально (см. живой тест на
# make_synthetic_label.py — 0.905 confidence на ровном шрифте), а значит
# сама по себе не проверяет то, ради чего вообще нужен этот тест —
# устойчивость детектора к шуму OCR. Добавляем деградированный вариант
# каждого случая: лёгкое размытие + понижение и восстановление
# разрешения (имитация типичного смаза с телефона), тот же порядок
# деградации, что мы наблюдали на живых "blur_" фото.
DEGRADE_BLUR_RADIUS = 1.4
DEGRADE_DOWNSCALE_FACTOR = 0.55


def degrade_image(image: np.ndarray) -> np.ndarray:
    h, w = image.shape[:2]
    blurred = cv2.GaussianBlur(image, (0, 0), DEGRADE_BLUR_RADIUS)
    small = cv2.resize(blurred, (int(w * DEGRADE_DOWNSCALE_FACTOR), int(h * DEGRADE_DOWNSCALE_FACTOR)),
                        interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def _load_font() -> ImageFont.FreeTypeFont:
    for candidate in FONT_CANDIDATES:
        try:
            return ImageFont.truetype(candidate, FONT_SIZE)
        except OSError:
            continue
    raise RuntimeError(
        "Не нашла масштабируемый шрифт — см. FONT_CANDIDATES в "
        "make_synthetic_label.py, добавь свой путь."
    )


def render_label(text: str) -> np.ndarray:
    font = _load_font()
    width = 1400
    draw_dummy = ImageDraw.Draw(Image.new("RGB", (1, 1)))

    words = text.split()
    lines, current_line = [], ""
    for word in words:
        trial = (current_line + " " + word).strip()
        if draw_dummy.textlength(trial, font=font) > width - 80:
            lines.append(current_line)
            current_line = word
        else:
            current_line = trial
    if current_line:
        lines.append(current_line)

    line_height = int(FONT_SIZE * 1.5)
    height = line_height * len(lines) + 80

    image = Image.new("RGB", (width, height), color="white")
    draw = ImageDraw.Draw(image)
    y = 40
    for line in lines:
        draw.text((40, y), line, fill="black", font=font)
        y += line_height

    # PIL (RGB) -> OpenCV (BGR), как ожидает adaptive_enhance/остальной пайплайн
    return cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)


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


def run_one_case(code: str, word: str, template: str, degrade: bool = False) -> dict:
    text = template.format(word=word, code=code.upper())
    image = render_label(text)
    if degrade:
        image = degrade_image(image)
    gray, cv_metrics = adaptive_enhance(image)
    raw_text = run_ocr(gray)
    findings = hz.detect_hazards(raw_text)
    matched = [f for f in findings if f["e_code"] == code]
    return {
        "code": code,
        "variant": "degraded" if degrade else "clean",
        "template_text": text,
        "raw_ocr_text": raw_text,
        "cv_metrics": cv_metrics,
        "findings_all": findings,
        "matched_this_code": matched,
        "detected": len(matched) > 0,
        "certainty": matched[0]["certainty"] if matched else None,
    }


def main():
    # Критично: по умолчанию hz.DANGEROUS_E_CODES — это хардкод-дефолт в
    # hazard_detector.py. В реальном сервисе (ocr_service.py) он
    # перезаписывается живым списком из БД при старте
    # (hz.DANGEROUS_E_CODES = idb.load_banned_additives()). Если не сделать
    # то же самое здесь, этот тест молча проверяет не то, что реально
    # увидит пользователь — а устаревший снэпшот в коде, который может
    # разойтись с БД (новый код добавили/статус поменяли).
    print("Загружаю список опасных кодов из БД (как это делает ocr_service.py при старте)...")
    hz.DANGEROUS_E_CODES = idb.load_banned_additives()
    print(f"  Загружено {len(hz.DANGEROUS_E_CODES)} кодов из БД: {sorted(hz.DANGEROUS_E_CODES)}\n")

    results = {"positives": [], "negatives": []}

    print("Позитивы (8 опасных кодов x 2 формулировки x 2 варианта: чистый/деградированный):")
    for code, word in POSITIVE_CASES:
        for template in TEMPLATES:
            for degrade in (False, True):
                variant = "деградированный" if degrade else "чистый"
                print(f"  {code} / {variant} / {template[:35]}...")
                entry = run_one_case(code, word, template, degrade=degrade)
                results["positives"].append(entry)

    print("\nНегативы (5 безопасных похожих кодов x 2 формулировки x 2 варианта):")
    for code, word in NEGATIVE_CASES:
        for template in TEMPLATES:
            for degrade in (False, True):
                variant = "деградированный" if degrade else "чистый"
                print(f"  {code} / {variant} / {template[:35]}...")
                entry = run_one_case(code, word, template, degrade=degrade)
                results["negatives"].append(entry)

    RESULTS_PATH.parent.mkdir(exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    # --- Сводка по позитивам: recall по каждому коду, отдельно чистый/деградированный ---
    print(f"\n{'=' * 70}")
    print("ИТОГ — ПОЗИТИВЫ (recall по опасным кодам, чистый vs деградированный)")
    print(f"{'=' * 70}")
    for code, _word in POSITIVE_CASES:
        clean = [e for e in results["positives"] if e["code"] == code and e["variant"] == "clean"]
        degraded = [e for e in results["positives"] if e["code"] == code and e["variant"] == "degraded"]
        clean_found = sum(e["detected"] for e in clean)
        degraded_found = sum(e["detected"] for e in degraded)
        print(f"  {code:8s}: чистый {clean_found}/{len(clean)}   деградированный {degraded_found}/{len(degraded)}")

    total_clean = [e for e in results["positives"] if e["variant"] == "clean"]
    total_degraded = [e for e in results["positives"] if e["variant"] == "degraded"]
    clean_recall = sum(e["detected"] for e in total_clean) / len(total_clean) if total_clean else 0.0
    degraded_recall = sum(e["detected"] for e in total_degraded) / len(total_degraded) if total_degraded else 0.0
    print(f"\n  ИТОГО recall: чистый = {clean_recall:.3f}   деградированный = {degraded_recall:.3f}")
    if abs(clean_recall - degraded_recall) < 1e-9:
        print("  ВНИМАНИЕ: recall совпал на чистых и деградированных — проверь cv_metrics")
        print("  в results (blur_score) — деградация могла не сработать по факту.")

    # --- Сводка по негативам: ложные срабатывания ---
    print(f"\n{'=' * 60}")
    print("ИТОГ — НЕГАТИВЫ (ложные срабатывания на безопасных кодах)")
    print(f"{'=' * 60}")
    false_positives = [e for e in results["negatives"] if e["findings_all"]]
    for code, _word in NEGATIVE_CASES:
        code_entries = [e for e in results["negatives"] if e["code"] == code]
        code_fp = [e for e in code_entries if e["findings_all"]]
        if code_fp:
            flagged_as = {f["e_code"] for e in code_fp for f in e["findings_all"]}
            print(f"  {code:8s}: {len(code_fp)}/{len(code_entries)} ложно среагировал как {flagged_as}")
        else:
            print(f"  {code:8s}: 0/{len(code_entries)} — чисто")
    print(f"\n  ИТОГО ложных срабатываний: {len(false_positives)}/{len(results['negatives'])} "
          f"({len(false_positives) / len(results['negatives']):.3f})")

    print(f"\nПодробности — в {RESULTS_PATH}")
    print("\nДля отчёта: результат ограничен распознаванием ИМЕННО ЭТИХ кодов")
    print("на полусинтетике — не переносить как общую оценку OCR-пайплайна.")


if __name__ == "__main__":
    main()