"""Считает сводные метрики времени из CSV попыток без экспорта содержимого этикеток."""

import argparse
import csv
import json
import math
import statistics
from collections import Counter
from pathlib import Path


def timing_summary(rows: list[dict], field: str) -> dict:
    values = sorted(float(row[field]) for row in rows if row.get(field, "").strip())
    if not values:
        return {"count": 0}
    return {
        "count": len(values),
        "min_ms": values[0],
        "median_ms": statistics.median(values),
        "mean_ms": round(statistics.mean(values), 1),
        "p95_ms": values[math.ceil(0.95 * len(values)) - 1],
        "max_ms": values[-1],
        "under_10000_ms": sum(value < 10_000 for value in values),
    }


def summarize(path: Path) -> dict:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    return {
        "attempts": len(rows),
        "unique_photos": len({row["photo_id"] for row in rows if row.get("photo_id")}),
        "statuses": dict(Counter(row.get("status", "") for row in rows)),
        "capture_sources": dict(Counter(row.get("capture_source", "") for row in rows)),
        "pipeline_versions": dict(Counter(row.get("pipeline_version", "") for row in rows)),
        "app_e2e_ms": timing_summary(rows, "app_e2e_ms"),
        "server_processing_ms": timing_summary(rows, "server_processing_ms"),
        "p95_method": "nearest rank",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_path", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = json.dumps(summarize(args.csv_path), ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(result, encoding="utf-8")
    print(result, end="")


if __name__ == "__main__":
    main()
