"""Обучает и оценивает дерево на проверенных парах из PostgreSQL."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import GroupShuffleSplit
from sklearn.tree import DecisionTreeClassifier

from db_connection import get_connection
from ingredient_matcher import (
    damerau_levenshtein_distance,
    extract_e_code,
    jaccard_bigram,
    levenshtein_distance,
    normalize_token,
)


FEATURE_NAMES = [
    "levenshtein_similarity",
    "damerau_similarity",
    "bigram_jaccard",
    "length_difference_ratio",
    "first_character_match",
    "exact_match",
    "token_is_e_code",
    "candidate_is_e_code",
    "e_code_match",
]
MIN_EXAMPLES = 50
MIN_PER_CLASS = 10


def load_examples() -> list[tuple[str, str, int]]:
    conn = get_connection()
    try:
        cur = conn.cursor()
        cur.execute("""
            SELECT token_raw, canonical_name, label
            FROM decision_tree.training_data
            WHERE source = 'review'
            ORDER BY created_at;
        """)
        return [(str(token), str(candidate), int(label)) for token, candidate, label in cur.fetchall()]
    finally:
        conn.close()


def pair_features(token: str, candidate: str) -> list[float]:
    token = normalize_token(token)
    candidate = normalize_token(candidate)
    max_length = max(len(token), len(candidate), 1)
    token_code = extract_e_code(token)
    candidate_code = extract_e_code(candidate)
    return [
        1 - levenshtein_distance(token, candidate) / max_length,
        1 - damerau_levenshtein_distance(token, candidate) / max_length,
        jaccard_bigram(token, candidate),
        abs(len(token) - len(candidate)) / max_length,
        float(token[:1] == candidate[:1]),
        float(token == candidate),
        float(token_code is not None),
        float(candidate_code is not None),
        float(token_code is not None and token_code == candidate_code),
    ]


def train(examples: list[tuple[str, str, int]], output: Path,
          report_path: Path, test_size: float = 0.25, seed: int = 42) -> dict:
    labels = np.asarray([label for _, _, label in examples], dtype=int)
    class_counts = {str(label): int((labels == label).sum()) for label in (0, 1)}
    groups = np.asarray([normalize_token(token) for token, _, _ in examples])
    group_count = len(set(groups))
    if len(examples) < MIN_EXAMPLES or min(class_counts.values()) < MIN_PER_CLASS:
        raise ValueError(
            f"Нужно не менее {MIN_EXAMPLES} размеченных пар и {MIN_PER_CLASS} примеров каждого класса; "
            f"сейчас всего {len(examples)}, классы {class_counts}."
        )
    if group_count < 10:
        raise ValueError(f"Недостаточно уникальных OCR-токенов для группового holdout: {group_count}.")

    features = np.asarray([pair_features(token, candidate) for token, candidate, _ in examples])
    splitter = GroupShuffleSplit(n_splits=20, test_size=test_size, random_state=seed)
    split = next((
        (train_idx, test_idx)
        for train_idx, test_idx in splitter.split(features, labels, groups)
        if len(set(labels[train_idx])) == 2 and len(set(labels[test_idx])) == 2
    ), None)
    if split is None:
        raise ValueError("Групповое разбиение не содержит оба класса в train и holdout; нужно больше меток.")
    train_idx, test_idx = split

    validation_model = DecisionTreeClassifier(
        max_depth=7,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=seed,
    )
    validation_model.fit(features[train_idx], labels[train_idx])
    predictions = validation_model.predict(features[test_idx])
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels[test_idx], predictions, average="binary", zero_division=0
    )
    report = {
        "n_examples": len(examples),
        "n_unique_tokens": group_count,
        "class_counts": class_counts,
        "train_examples": len(train_idx),
        "holdout_examples": len(test_idx),
        "holdout_unique_tokens": len(set(groups[test_idx])),
        "max_depth": 7,
        "actual_depth": validation_model.get_depth(),
        "features": FEATURE_NAMES,
        "holdout_metrics": {
            "precision": round(float(precision), 4),
            "recall": round(float(recall), 4),
            "f1": round(float(f1), 4),
            "confusion_matrix_labels_0_1": confusion_matrix(
                labels[test_idx], predictions, labels=[0, 1]
            ).tolist(),
        },
        "note": "Group split prevents the same OCR token from appearing in both partitions.",
        "seed": seed,
    }

    final_model = DecisionTreeClassifier(
        max_depth=7,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=seed,
    )
    final_model.fit(features, labels)
    output.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": final_model, "features": FEATURE_NAMES}, output)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("models/ingredient_decision_tree.joblib"))
    parser.add_argument("--report", type=Path, default=Path("results/decision_tree_evaluation.json"))
    parser.add_argument("--test-size", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    report = train(load_examples(), args.model, args.report, args.test_size, args.seed)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
