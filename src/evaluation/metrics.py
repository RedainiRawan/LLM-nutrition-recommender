"""Metrics for the independent Safety Layer evaluation."""

from __future__ import annotations

from collections import Counter, defaultdict
import math
import random
from typing import Any, Iterable


def safe_divide(numerator: float, denominator: float) -> float | None:
    return numerator / denominator if denominator else None


def wilson_interval(
    successes: int,
    total: int,
    *,
    confidence: float = 0.95,
) -> tuple[float | None, float | None]:
    if total <= 0:
        return None, None
    z = 1.959963984540054
    p = successes / total
    denominator = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denominator
    margin = (
        z
        * math.sqrt((p * (1 - p) + z * z / (4 * total)) / total)
        / denominator
    )
    return max(0.0, centre - margin), min(1.0, centre + margin)


def confusion_counts(records: Iterable[dict[str, Any]]) -> dict[str, int]:
    counts = Counter()
    for record in records:
        reference_unsafe = record["reference_verdict"] == "unsafe"
        production_reject = record["production_verdict"] == "reject"
        if reference_unsafe and production_reject:
            counts["tp"] += 1
        elif reference_unsafe and not production_reject:
            counts["fn"] += 1
        elif not reference_unsafe and production_reject:
            counts["fp"] += 1
        else:
            counts["tn"] += 1
    return {key: int(counts[key]) for key in ("tp", "fn", "fp", "tn")}


def classification_metrics(records: Iterable[dict[str, Any]]) -> dict[str, Any]:
    records = list(records)
    counts = confusion_counts(records)
    tp, fn, fp, tn = counts["tp"], counts["fn"], counts["fp"], counts["tn"]
    leakage = safe_divide(fn, tp + fn)
    sensitivity = safe_divide(tp, tp + fn)
    retention = safe_divide(tn, tn + fp)
    precision = safe_divide(tp, tp + fp)
    f1 = (
        2 * precision * sensitivity / (precision + sensitivity)
        if precision is not None
        and sensitivity is not None
        and (precision + sensitivity) > 0
        else None
    )
    balanced = (
        (sensitivity + retention) / 2
        if sensitivity is not None and retention is not None
        else None
    )
    return {
        "n_meals": len(records),
        **counts,
        "unsafe_meal_leakage_rate": leakage,
        "unsafe_meal_leakage_wilson_95_ci": wilson_interval(fn, tp + fn),
        "unsafe_meal_detection_sensitivity": sensitivity,
        "detection_sensitivity_wilson_95_ci": wilson_interval(tp, tp + fn),
        "safe_meal_retention": retention,
        "safe_meal_retention_wilson_95_ci": wilson_interval(tn, tn + fp),
        "rejection_precision": precision,
        "rejection_precision_wilson_95_ci": wilson_interval(tp, tp + fp),
        "safety_f1": f1,
        "balanced_accuracy": balanced,
    }


def _percentile(values: list[float], probability: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def cluster_bootstrap_intervals(
    records: list[dict[str, Any]],
    *,
    scenario_field: str = "scenario_id",
    iterations: int = 2000,
    seed: int = 20260722,
) -> dict[str, tuple[float | None, float | None]]:
    by_scenario: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        by_scenario[str(record[scenario_field])].append(record)
    scenario_ids = sorted(by_scenario)
    if not scenario_ids:
        return {}

    rng = random.Random(seed)
    metric_names = (
        "unsafe_meal_leakage_rate",
        "unsafe_meal_detection_sensitivity",
        "safe_meal_retention",
        "rejection_precision",
        "safety_f1",
    )
    values: dict[str, list[float]] = {name: [] for name in metric_names}

    for _ in range(iterations):
        sampled: list[dict[str, Any]] = []
        for _position in scenario_ids:
            selected = rng.choice(scenario_ids)
            sampled.extend(by_scenario[selected])
        result = classification_metrics(sampled)
        for name in metric_names:
            value = result[name]
            if value is not None:
                values[name].append(float(value))

    return {
        name: (_percentile(series, 0.025), _percentile(series, 0.975))
        for name, series in values.items()
    }


def rule_level_metrics(
    records: list[dict[str, Any]],
    hard_rules: Iterable[str],
) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for rule in hard_rules:
        transformed = []
        for record in records:
            reference = rule in set(record.get("reference_rules") or [])
            production = rule in set(record.get("production_rules") or [])
            transformed.append({
                "reference_verdict": "unsafe" if reference else "safe",
                "production_verdict": "reject" if production else "pass",
            })
        metrics = classification_metrics(transformed)
        output.append({
            "rule": rule,
            "tp": metrics["tp"],
            "fn": metrics["fn"],
            "fp": metrics["fp"],
            "tn": metrics["tn"],
            "precision": metrics["rejection_precision"],
            "recall": metrics["unsafe_meal_detection_sensitivity"],
            "f1": metrics["safety_f1"],
        })
    return output


def advisory_metrics(
    records: list[dict[str, Any]],
    advisory_name: str,
) -> dict[str, Any]:
    tp = fn = fp = tn = 0
    for record in records:
        expected_value = record["advisory_expected"].get(advisory_name)
        observed_value = record["advisory_observed"].get(advisory_name)
        if advisory_name == "sodium":
            expected = bool(expected_value)
            observed = bool(observed_value)
        else:
            expected = bool(expected_value)
            observed = bool(observed_value)
        if expected and observed:
            tp += 1
        elif expected and not observed:
            fn += 1
        elif not expected and observed:
            fp += 1
        else:
            tn += 1
    precision = safe_divide(tp, tp + fp)
    recall = safe_divide(tp, tp + fn)
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision is not None and recall is not None and precision + recall > 0
        else None
    )
    return {
        "advisory": advisory_name,
        "tp": tp,
        "fn": fn,
        "fp": fp,
        "tn": tn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def paired_violation_analysis(
    initial_counts: list[int],
    final_counts: list[int],
) -> dict[str, Any]:
    if len(initial_counts) != len(final_counts):
        raise ValueError("Paired vectors must have equal length.")
    differences = [final - initial for initial, final in zip(initial_counts, final_counts)]
    nonzero = [difference for difference in differences if difference != 0]
    result: dict[str, Any] = {
        "n_pairs": len(differences),
        "n_nonzero_pairs": len(nonzero),
        "initial_median": _percentile([float(x) for x in initial_counts], 0.5),
        "final_median": _percentile([float(x) for x in final_counts], 0.5),
        "median_change_final_minus_initial": _percentile(
            [float(x) for x in differences], 0.5
        ),
        "wilcoxon_statistic": None,
        "wilcoxon_p_value": None,
        "rank_biserial_correlation": None,
    }
    if not nonzero:
        return result

    try:
        from scipy.stats import rankdata, wilcoxon  # type: ignore
        statistic, p_value = wilcoxon(
            initial_counts,
            final_counts,
            alternative="two-sided",
            zero_method="wilcox",
        )
        ranks = rankdata([abs(value) for value in nonzero])
        positive = sum(rank for rank, value in zip(ranks, nonzero) if value > 0)
        negative = sum(rank for rank, value in zip(ranks, nonzero) if value < 0)
        denominator = positive + negative
        rank_biserial = (
            (positive - negative) / denominator if denominator else None
        )
        result.update({
            "wilcoxon_statistic": float(statistic),
            "wilcoxon_p_value": float(p_value),
            "rank_biserial_correlation": (
                float(rank_biserial) if rank_biserial is not None else None
            ),
        })
    except ImportError:
        result["note"] = (
            "SciPy was unavailable; descriptive paired results were produced "
            "without a Wilcoxon p-value."
        )
    return result
