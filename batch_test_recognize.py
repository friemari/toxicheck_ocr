"""
Пакетный прогон нескольких фото через /recognize — вместо того чтобы
гонять send_test_request.py по одному. Печатает сводку по всей пачке сразу
и сохраняет полные ответы в results/batch_recognize_results.json — чтобы
не потерять детали конкретных случаев, если что-то в сводке насторожит.

Использование:
    python3 batch_test_recognize.py data/photos
    python3 batch_test_recognize.py data/photos --limit 20
"""

import argparse
import base64
import json
import time
from pathlib import Path

import requests

SERVICE_URL = "http://localhost:8000/recognize"
RESULTS_PATH = Path("results/batch_recognize_results.json")


def encode_image(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("utf-8")


def send_photo(path: Path) -> dict:
    image_format = "png" if path.suffix.lower() == ".png" else "jpeg"
    payload = {
        "request_id": f"batch-{path.stem}",
        "image": encode_image(path),
        "image_format": image_format,
    }
    start = time.time()
    try:
        response = requests.post(SERVICE_URL, json=payload, timeout=30)
        elapsed_ms = round((time.time() - start) * 1000)
        if response.status_code != 200:
            return {"filename": path.name, "status": None, "error": f"HTTP {response.status_code}",
                     "_request_elapsed_ms": elapsed_ms}
        data = response.json()
        data["filename"] = path.name
        data["_request_elapsed_ms"] = elapsed_ms
        return data
    except requests.exceptions.RequestException as exc:
        return {"filename": path.name, "status": None, "error": str(exc)}


def print_summary(results: list, results_path: Path) -> None:
    print("\n" + "=" * 60)
    print(f"ИТОГ (n={len(results)})")
    print("=" * 60)

    by_status = {}
    for r in results:
        key = r.get("status") or f"error: {r.get('error', 'unknown')}"
        by_status[key] = by_status.get(key, 0) + 1

    print("\nПо статусам:")
    for status, count in sorted(by_status.items(), key=lambda x: -x[1]):
        print(f"  {status:30s} {count}")

    successful = [r for r in results if r.get("status") == "success"]
    if successful:
        avg_review = sum(r.get("queued_for_review", 0) for r in successful) / len(successful)
        avg_ingredients = sum(len(r.get("ingredients") or []) for r in successful) / len(successful)
        avg_unmatched = sum(len(r.get("unmatched_tokens") or []) for r in successful) / len(successful)
        avg_confidence = sum(r["ocr"]["ocr_confidence"] for r in successful) / len(successful)
        avg_time = sum(r.get("processing_time_ms", 0) for r in successful) / len(successful)
        print(f"\nПо успешным ({len(successful)}):")
        print(f"  средний OCR confidence:      {avg_confidence:.3f}")
        print(f"  среднее число ингредиентов:  {avg_ingredients:.1f}")
        print(f"  среднее число unmatched:     {avg_unmatched:.1f}")
        print(f"  среднее queued_for_review:   {avg_review:.1f}")
        print(f"  среднее время обработки:     {avg_time:.0f} мс")

    all_hazards = []
    for r in results:
        for h in (r.get("flagged_hazards") or []):
            all_hazards.append({**h, "filename": r["filename"]})

    print(f"\nОпасные находки (flagged_hazards) по всей пачке: {len(all_hazards)}")
    for h in all_hazards:
        print(f"  {h['filename']:20s} {h['e_code']:8s} {h['canonical_name']:25s} ({h['certainty']})")

    retakes = [r for r in results if r.get("status") == "needs_retake"]
    if retakes:
        print(f"\nФото с needs_retake ({len(retakes)}):")
        for r in retakes:
            conf = (r.get("ocr") or {}).get("ocr_confidence", "?")
            print(f"  {r['filename']:20s} confidence={conf}")

    errors = [r for r in results if r.get("status") is None]
    if errors:
        print(f"\nОшибки запроса/сервиса ({len(errors)}):")
        for r in errors:
            print(f"  {r['filename']:20s} {r.get('error', 'неизвестная ошибка')}")

    print(f"\nПолные ответы сохранены в {results_path}")


def main():
    parser = argparse.ArgumentParser(description="Пакетный прогон фото через /recognize")
    parser.add_argument("photos_dir", type=str, help="Папка с фото")
    parser.add_argument("--limit", type=int, default=None, help="Ограничить количество фото (по умолчанию — все)")
    parser.add_argument(
        "--results", type=Path, default=RESULTS_PATH,
        help=f"Файл для полных ответов (по умолчанию {RESULTS_PATH})",
    )
    args = parser.parse_args()

    photos_dir = Path(args.photos_dir)
    if not photos_dir.exists():
        print(f"Папка {photos_dir} не найдена.")
        return

    photos = sorted([p for p in photos_dir.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")])
    if args.limit:
        photos = photos[:args.limit]

    if not photos:
        print(f"В {photos_dir} нет фото (jpg/jpeg/png).")
        return

    print(f"Прогоняю {len(photos)} фото через {SERVICE_URL}...\n")

    results = []
    for i, photo in enumerate(photos, 1):
        print(f"[{i}/{len(photos)}] {photo.name}...", end=" ", flush=True)
        result = send_photo(photo)
        results.append(result)
        print(result.get("status") or f"ошибка: {result.get('error')}")

    args.results.parent.mkdir(parents=True, exist_ok=True)
    args.results.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    print_summary(results, args.results)


if __name__ == "__main__":
    main()
