"""Парный бутстрэп сравнения конфигураций на уровне фотографий."""

import argparse
import json
import random
from pathlib import Path


def f_score(tp: int, fp: int, fn: int, beta: float) -> float:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    beta_squared = beta * beta
    denominator = beta_squared * precision + recall
    return (1 + beta_squared) * precision * recall / denominator if denominator else 0.0


def aggregate(rows: list, indices: list, config: str, beta: float) -> float:
    tp = sum(rows[index][config]["tp"] for index in indices)
    fp = sum(rows[index][config]["fp"] for index in indices)
    fn = sum(rows[index][config]["fn"] for index in indices)
    return f_score(tp, fp, fn, beta)


def interval(values: list[float], alpha: float = 0.05) -> list[float]:
    ordered = sorted(values)
    low = int((alpha / 2) * len(ordered))
    high = min(int((1 - alpha / 2) * len(ordered)), len(ordered) - 1)
    return [round(ordered[low], 4), round(ordered[high], 4)]


def paired_bootstrap(rows: list, config_a: str, config_b: str,
                     iterations: int = 20_000, seed: int = 42) -> dict:
    if not rows:
        raise ValueError("Набор результатов пуст.")
    if any(config_a not in row or config_b not in row for row in rows):
        raise ValueError("В результатах отсутствует одна из сравниваемых конфигураций.")

    rng = random.Random(seed)
    draws = {"f1_a": [], "f1_b": [], "f1_delta": [],
             "f2_a": [], "f2_b": [], "f2_delta": []}
    n = len(rows)
    for _ in range(iterations):
        sample = [rng.randrange(n) for _ in range(n)]
        for metric, beta in (("f1", 1.0), ("f2", 2.0)):
            score_a = aggregate(rows, sample, config_a, beta)
            score_b = aggregate(rows, sample, config_b, beta)
            draws[f"{metric}_a"].append(score_a)
            draws[f"{metric}_b"].append(score_b)
            draws[f"{metric}_delta"].append(score_a - score_b)

    point = {}
    all_indices = list(range(n))
    for metric, beta in (("f1", 1.0), ("f2", 2.0)):
        score_a = aggregate(rows, all_indices, config_a, beta)
        score_b = aggregate(rows, all_indices, config_b, beta)
        point[metric] = {
            config_a: round(score_a, 4),
            config_b: round(score_b, 4),
            "delta_a_minus_b": round(score_a - score_b, 4),
        }

    return {
        "method": "paired bootstrap over photos; micro-aggregated F-beta",
        "n_photos": n,
        "iterations": iterations,
        "seed": seed,
        "comparison": {"a": config_a, "b": config_b},
        "point_estimates": point,
        "confidence_intervals_95": {
            key: interval(values) for key, values in draws.items()
        },
        "interpretation": (
            "Intervals describe sampling variability across these photos. "
            "They do not correct limitations in the reference ingredient labels."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results/holdout_db_results_v2.json"))
    parser.add_argument("--config-a", default="A0_B1")
    parser.add_argument("--config-b", default="A1_B1")
    parser.add_argument("--iterations", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    rows = json.loads(args.results.read_text(encoding="utf-8"))
    report = paired_bootstrap(rows, args.config_a, args.config_b,
                              args.iterations, args.seed)
    output = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output, encoding="utf-8")
    print(output, end="")


if __name__ == "__main__":
    main()
