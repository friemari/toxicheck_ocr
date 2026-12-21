"""Сравнивает сопоставление эталонного текста и OCR на одной выборке."""

import argparse
import json
from pathlib import Path

import cv2

import ingredient_matcher as matcher
import ingredient_db
import pilot_eval as pilot
from label_boundaries import extract_composition_block


def expanded_set(text: str) -> set[str]:
    tokens = (part for token in matcher.split_top_level(text)
              for part in matcher.expand_token_with_brackets(token))
    return {value for token in tokens if len(value := matcher.normalize_token(token)) > 1}


def counts(predicted: set[str], reference: set[str]) -> tuple[int, int, int]:
    return len(predicted & reference), len(predicted - reference), len(reference - predicted)


def metrics(values: list[int]) -> dict:
    tp, fp, fn = values
    return {"tp": tp, "fp": fp, "fn": fn,
            "precision": round(tp / (tp + fp), 4) if tp + fp else None,
            "recall": round(tp / (tp + fn), 4) if tp + fn else None}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-group", type=int, default=3)
    parser.add_argument("--output", type=Path, default=Path("results/matching_diagnostics.json"))
    args = parser.parse_args()
    truth = json.loads(Path("data/ground_truth.json").read_text(encoding="utf-8"))
    dictionary, aliases = ingredient_db.load_ingredient_catalog()
    dictionary_set = set(dictionary)
    def canonical(token: str) -> str:
        entry = aliases.get(token)
        return entry["canonical_name_ru"].strip().lower() if entry else token
    photos = []
    for prefix in ("good_", "blur_", "glare_", "small_", "small_blur_", "small_glare_"):
        photos.extend(sorted(p for p in Path("data/photos").iterdir()
                             if p.name.startswith(prefix) and p.name in truth)[:args.per_group])
    totals = {name: [0, 0, 0] for name in ("reference_exact", "reference_fuzzy", "ocr_exact", "ocr_fuzzy")}
    rows = []
    for photo in photos:
        image = cv2.imread(str(photo))
        if image is None:
            raise ValueError(f"Не удалось прочитать {photo}")
        raw = pilot.run_ocr(cv2.cvtColor(pilot.resize_if_needed(image), cv2.COLOR_BGR2GRAY))
        composition = extract_composition_block(raw)
        reference = {canonical(token) for token in expanded_set(truth[photo.name])}
        row = {"photo": photo.name, "reference_tokens": len(reference),
               "in_dictionary": len(reference & dictionary_set)}
        for label, text in (("reference", truth[photo.name]), ("ocr", composition)):
            exact = {canonical(token) for token in expanded_set(text) if token in dictionary_set}
            fuzzy = {item["canonical_name"].strip().lower() for item in
                     matcher.match_composition(text, dictionary, alias_lookup=aliases)["ingredients"]}
            for mode, predicted in (("exact", exact), ("fuzzy", fuzzy)):
                key = f"{label}_{mode}"
                result = counts(predicted, reference)
                totals[key] = [a + b for a, b in zip(totals[key], result)]
                row[key] = metrics(list(result))
        rows.append(row)
    report = {"photos": len(rows), "selection": "первые по имени в каждой группе",
              "reference": "уникальные раскрытые токены эталонного состава на фото",
              "catalog": "catalog.ingredients + catalog.ingredient_aliases",
              "catalog_surfaces": len(dictionary), "threshold": matcher.MATCH_THRESHOLD,
              "metrics": {key: metrics(value) for key, value in totals.items()}, "per_photo": rows}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["metrics"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
