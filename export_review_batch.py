"""Экспортирует ожидающую очередь в таблицу для ручной разметки."""

import argparse
import csv
import json
from collections import OrderedDict
from pathlib import Path

from db_connection import get_connection


FIELDS = [
    "priority",
    "is_hazard",
    "occurrences",
    "review_ids",
    "token_raw",
    "candidate_surface",
    "match_score_min",
    "match_score_max",
    "was_accepted",
    "decision",
    "correct_canonical_name",
]


def fetch_pending() -> list[tuple]:
    conn = get_connection()
    try:
        cur = conn.cursor()
        cur.execute("""
            SELECT review_id, token_raw, candidate_canonical_name,
                   match_score, was_accepted, is_hazard, created_at
            FROM decision_tree.review_queue
            WHERE status = 'pending'
            ORDER BY is_hazard DESC, created_at ASC;
        """)
        return cur.fetchall()
    finally:
        conn.close()


def group_pending(rows: list[tuple]) -> list[dict]:
    groups = OrderedDict()
    for review_id, token, candidate, score, accepted, is_hazard, _created_at in rows:
        token_key = " ".join(token.casefold().split())
        candidate_key = " ".join(candidate.casefold().split())
        key = (token_key, candidate_key, bool(accepted), bool(is_hazard))
        item = groups.setdefault(key, {
            "review_ids": [],
            "token_raw": token,
            "candidate_surface": candidate,
            "scores": [],
            "was_accepted": bool(accepted),
            "is_hazard": bool(is_hazard),
        })
        item["review_ids"].append(str(review_id))
        item["scores"].append(float(score))

    result = []
    for item in groups.values():
        item["occurrences"] = len(item["review_ids"])
        scores = item.pop("scores")
        item["match_score_min"] = min(scores)
        item["match_score_max"] = max(scores)
        result.append(item)
    return result


def export_batch(output: Path, limit: int | None = None) -> dict:
    rows = fetch_pending()
    groups = group_pending(rows)
    if limit is not None:
        groups = groups[:limit]
    for item in groups:
        item["priority"] = "separate_hazard_review" if item["is_hazard"] else "ingredient_match_review"
        item["review_ids"] = json.dumps(item["review_ids"], ensure_ascii=False)
        item["decision"] = ""
        item["correct_canonical_name"] = ""

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        for item in groups:
            writer.writerow({key: item[key] for key in FIELDS})

    return {
        "pending_rows": len(rows),
        "unique_review_groups": len(group_pending(rows)),
        "exported_groups": len(groups),
        "hazard_groups": sum(item["is_hazard"] for item in groups),
        "rows_with_multiple_occurrences": sum(item["occurrences"] > 1 for item in groups),
        "output": str(output),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("review_batch.csv"))
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    print(json.dumps(export_batch(args.output, args.limit), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
