"""Отправляет размеченную CSV-очередь в локальный OCR API."""

import argparse
import csv
import json
from pathlib import Path

import requests


def load_decisions(path: Path) -> list[dict]:
    decisions = []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"review_ids", "decision", "correct_canonical_name"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"В CSV должны быть колонки: {', '.join(sorted(required))}")
        for line_number, row in enumerate(reader, start=2):
            decision = (row.get("decision") or "").strip().casefold()
            if not decision:
                continue
            if decision not in {"correct", "incorrect"}:
                raise ValueError(f"Строка {line_number}: decision должен быть correct или incorrect.")
            correction = (row.get("correct_canonical_name") or "").strip() or None
            if decision == "correct" and correction:
                raise ValueError(f"Строка {line_number}: уберите correction для correct-решения.")
            review_ids = json.loads(row["review_ids"])
            if not isinstance(review_ids, list) or not review_ids:
                raise ValueError(f"Строка {line_number}: некорректный список review_ids.")
            decisions.append({
                "review_ids": review_ids,
                "is_correct": decision == "correct",
                "corrected_canonical_name": correction,
            })
    if not decisions:
        raise ValueError("В CSV нет заполненных решений.")
    return decisions


def apply_decisions(path: Path, service_url: str) -> dict:
    decisions = load_decisions(path)
    labeled = 0
    not_found = 0
    for decision in decisions:
        for review_id in decision["review_ids"]:
            response = requests.post(
                f"{service_url.rstrip('/')}/review/label",
                json={
                    "review_id": review_id,
                    "is_correct": decision["is_correct"],
                    "corrected_canonical_name": decision["corrected_canonical_name"],
                },
                timeout=30,
            )
            response.raise_for_status()
            result = response.json()
            if result.get("status") == "labeled":
                labeled += 1
            else:
                not_found += 1
    return {
        "decision_groups": len(decisions),
        "labeled_review_rows": labeled,
        "already_labeled_or_missing": not_found,
        "next_step": "Run train_decision_tree.py after enough non-hazard labels have accumulated.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_path", type=Path, nargs="?", default=Path("review_batch.csv"))
    parser.add_argument("--service-url", default="http://localhost:8000")
    args = parser.parse_args()
    print(json.dumps(apply_decisions(args.csv_path, args.service_url), indent=2))


if __name__ == "__main__":
    main()
