from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from sklearn.metrics import roc_auc_score


_CLASS_ORDER = ("ACK", "BCC", "MEL", "NEV", "SCC", "SEK")
_EPSILON = 1e-15


def _validate_predictions(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    class_order: Sequence[str],
) -> tuple[np.ndarray, np.ndarray, tuple[str, ...]]:
    labels = np.asarray(y_true)
    values = np.asarray(probabilities, dtype=np.float64)
    classes = tuple(class_order)
    if not classes or len(set(classes)) != len(classes):
        raise ValueError("class_order must contain unique class names")
    if labels.ndim != 1 or values.shape != (len(labels), len(classes)) or not len(labels):
        raise ValueError("labels and probabilities must be non-empty and aligned")
    if not all(isinstance(label, (str, np.str_)) for label in labels.tolist()):
        raise ValueError("ground-truth labels must be strings")
    if not np.isfinite(values).all():
        raise ValueError("probabilities must be finite")
    if (
        np.any(values < 0)
        or np.any(values > 1)
        or not np.allclose(values.sum(axis=1), 1.0, atol=1e-6, rtol=0.0)
    ):
        raise ValueError("probabilities must be normalized values in [0, 1]")
    return labels.astype(str), values, classes


def _ece(probabilities: np.ndarray, correct: np.ndarray, bins: int) -> float:
    confidence = probabilities.max(axis=1)
    total = len(confidence)
    error = 0.0
    for bin_index in range(bins):
        lower = bin_index / bins
        upper = (bin_index + 1) / bins
        if bin_index == bins - 1:
            in_bin = (confidence >= lower) & (confidence <= upper)
        else:
            in_bin = (confidence >= lower) & (confidence < upper)
        if in_bin.any():
            error += in_bin.mean() * abs(
                float(confidence[in_bin].mean()) - float(correct[in_bin].mean())
            )
    return float(error)


def _class_metrics(
    labels: np.ndarray,
    values: np.ndarray,
    class_order: tuple[str, ...],
    mapped_classes: tuple[str, ...],
) -> tuple[dict[str, dict[str, Any]], np.ndarray]:
    predicted_indices = values.argmax(axis=1)
    mapped_indices = {name: index for index, name in enumerate(class_order)}
    true_indices = np.asarray([mapped_indices[label] for label in labels], dtype=np.int64)
    confusion = np.zeros((len(mapped_classes), len(class_order)), dtype=np.int64)
    per_class: dict[str, dict[str, Any]] = {}
    for row_index, label in enumerate(mapped_classes):
        for column_index in range(len(class_order)):
            confusion[row_index, column_index] = np.count_nonzero(
                (labels == label) & (predicted_indices == column_index)
            )

        class_index = mapped_indices[label]
        true_positive = int(confusion[row_index, class_index])
        support = int(np.count_nonzero(labels == label))
        false_negative = support - true_positive
        false_positive = int(np.count_nonzero(
            (labels != label) & (predicted_indices == class_index)
        ))
        negative_support = len(labels) - support
        true_negative = negative_support - false_positive

        precision = (
            true_positive / (true_positive + false_positive)
            if true_positive + false_positive
            else None
        )
        sensitivity = true_positive / support if support else None
        specificity = (
            true_negative / negative_support if negative_support else None
        )
        f1_denominator = 2 * true_positive + false_positive + false_negative
        f1 = 2 * true_positive / f1_denominator if support else None
        if support and negative_support:
            auroc = float(
                roc_auc_score(labels == label, values[:, class_index])
            )
            auroc_reason = ""
        else:
            auroc = None
            auroc_reason = "requires positive and negative examples"
        per_class[label] = {
            "support": support,
            "precision": precision,
            "precision_reason": "" if precision is not None else "no predictions for class",
            "sensitivity": sensitivity,
            "sensitivity_reason": "" if sensitivity is not None else "no positive examples",
            "specificity": specificity,
            "specificity_reason": "" if specificity is not None else "no negative examples",
            "f1": f1,
            "auroc": auroc,
            "auroc_reason": auroc_reason,
        }
    return per_class, confusion


def evaluate_predictions(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    class_order: Sequence[str],
    mapped_classes: Sequence[str],
    config: dict[str, Any],
) -> dict[str, Any]:
    labels, values, classes = _validate_predictions(y_true, probabilities, class_order)
    if classes != _CLASS_ORDER:
        raise ValueError("class_order differs from the frozen six-way model output order")
    mapped = tuple(mapped_classes)
    if not mapped or len(set(mapped)) != len(mapped):
        raise ValueError("mapped_classes must contain unique class names")
    if any(label not in classes for label in mapped):
        raise ValueError("mapped_classes must be a subset of class_order")
    unknown_labels = sorted(set(labels).difference(mapped))
    if unknown_labels:
        raise ValueError(f"labels not in mapped_classes: {unknown_labels}")
    bins = config.get("calibration_bins")
    if isinstance(bins, bool) or not isinstance(bins, int) or bins <= 0:
        raise ValueError("calibration_bins must be a positive integer")

    per_class, confusion = _class_metrics(labels, values, classes, mapped)
    supported = [per_class[name] for name in mapped if per_class[name]["support"] > 0]
    all_classes_supported = len(supported) == len(mapped)
    precisions = [item["precision"] for item in supported]
    macro_precision = (
        float(np.mean(precisions))
        if all_classes_supported and all(value is not None for value in precisions)
        else None
    )
    macro_recall = (
        float(np.mean([item["sensitivity"] for item in supported]))
        if all_classes_supported
        else None
    )
    macro_f1 = (
        float(np.mean([item["f1"] for item in supported]))
        if all_classes_supported
        else None
    )
    per_class_auc = [per_class[name]["auroc"] for name in mapped]
    macro_auroc = (
        float(np.mean(per_class_auc))
        if all(value is not None for value in per_class_auc)
        else None
    )
    class_indices = {name: index for index, name in enumerate(classes)}
    true_indices = np.asarray([class_indices[label] for label in labels])
    predictions = values.argmax(axis=1)
    correct = predictions == true_indices
    selected_probabilities = values[np.arange(len(labels)), true_indices]
    one_hot = np.zeros_like(values)
    one_hot[np.arange(len(labels)), true_indices] = 1.0
    return {
        "sample_count": int(len(labels)),
        "class_order": list(classes),
        "mapped_classes": list(mapped),
        "support": {
            name: int(per_class[name]["support"]) for name in mapped
        },
        "accuracy": float(correct.mean()),
        "macro_precision": macro_precision,
        "macro_precision_reason": (
            ""
            if macro_precision is not None
            else "at least one supported class has no predicted examples"
            if all_classes_supported
            else "one or more mapped classes are absent"
        ),
        "macro_recall": macro_recall,
        "macro_recall_reason": "" if macro_recall is not None else "one or more mapped classes are absent",
        "macro_f1": macro_f1,
        "macro_f1_reason": "" if macro_f1 is not None else "one or more mapped classes are absent",
        "confusion_matrix": {
            "rows": list(mapped),
            "columns": list(classes),
            "values": confusion.tolist(),
        },
        "per_class": per_class,
        "macro_auroc": macro_auroc,
        "macro_auroc_reason": (
            "" if macro_auroc is not None else "one or more mapped classes lack positive or negative examples"
        ),
        "negative_log_likelihood": float(
            -np.log(np.clip(selected_probabilities, _EPSILON, 1.0)).mean()
        ),
        "multiclass_brier_score": float(np.square(values - one_hot).sum(axis=1).mean()),
        "top_label_ece": _ece(values, correct, bins),
        "calibration_bins": bins,
    }


def _bootstrap_metric_value(
    labels: np.ndarray,
    probabilities: np.ndarray,
    metric: str,
    mapped_classes: tuple[str, ...],
) -> float | None:
    if metric.startswith("sensitivity:"):
        label = metric.partition(":")[2]
        predicted = probabilities.argmax(axis=1)
        class_index = _CLASS_ORDER.index(label)
        positives = labels == label
        if not positives.any():
            return None
        return float(np.mean(predicted[positives] == class_index))
    if metric.startswith("specificity:"):
        label = metric.partition(":")[2]
        class_index = _CLASS_ORDER.index(label)
        negatives = labels != label
        if not negatives.any():
            return None
        return float(np.mean(probabilities[negatives].argmax(axis=1) != class_index))
    if metric.startswith("auroc:"):
        label = metric.partition(":")[2]
        class_index = _CLASS_ORDER.index(label)
        positives = labels == label
        if not positives.any() or positives.all():
            return None
        return float(roc_auc_score(positives, probabilities[:, class_index]))

    values = evaluate_predictions(
        labels,
        probabilities,
        _CLASS_ORDER,
        mapped_classes,
        {"calibration_bins": 15},
    )
    metric_keys = {
        "accuracy": "accuracy",
        "macro_precision": "macro_precision",
        "macro_recall": "macro_recall",
        "macro_f1": "macro_f1",
        "negative_log_likelihood": "negative_log_likelihood",
        "multiclass_brier_score": "multiclass_brier_score",
        "top_label_ece": "top_label_ece",
    }
    key = metric_keys.get(metric)
    if key is None:
        raise ValueError(f"unsupported bootstrap metric: {metric}")
    result = values[key]
    return float(result) if result is not None else None


def cluster_bootstrap_ci(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    cluster_ids: Sequence[str],
    metric: str,
    *,
    n_resamples: int,
    seed: int,
) -> dict[str, Any]:
    labels, values, classes = _validate_predictions(y_true, probabilities, _CLASS_ORDER)
    if classes != _CLASS_ORDER:
        raise ValueError("bootstrap requires the frozen six-way model output order")
    clusters = np.asarray(cluster_ids, dtype=object)
    if clusters.ndim != 1 or len(clusters) != len(labels):
        raise ValueError("cluster_ids must align one-to-one with prediction rows")
    if any(
        not isinstance(cluster, (str, np.str_)) or not str(cluster).strip()
        for cluster in clusters.tolist()
    ):
        raise ValueError("cluster_ids must be non-empty strings")
    if isinstance(n_resamples, bool) or not isinstance(n_resamples, int) or n_resamples < 2:
        raise ValueError("n_resamples must be an integer of at least two")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")
    if metric.startswith(("sensitivity:", "specificity:", "auroc:")):
        class_name = metric.partition(":")[2]
        if class_name not in classes:
            raise ValueError(f"unsupported bootstrap metric class: {class_name}")
    elif metric not in {
        "accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1",
        "negative_log_likelihood",
        "multiclass_brier_score",
        "top_label_ece",
    }:
        raise ValueError(f"unsupported bootstrap metric: {metric}")

    mapped_classes = tuple(name for name in classes if name in set(labels))
    point_estimate = _bootstrap_metric_value(labels, values, metric, mapped_classes)
    if point_estimate is None:
        return {
            "metric": metric,
            "point_estimate": None,
            "lower": None,
            "upper": None,
            "valid_resamples": 0,
            "requested_resamples": n_resamples,
            "reason": "metric is unsupported for the observed class support",
        }

    cluster_to_indices: dict[str, list[int]] = {}
    for index, cluster in enumerate(clusters.tolist()):
        cluster_to_indices.setdefault(str(cluster), []).append(index)
    unique_clusters = np.asarray(sorted(cluster_to_indices), dtype=object)
    rng = np.random.default_rng(seed)
    estimates: list[float] = []
    for _ in range(n_resamples):
        sampled_clusters = rng.choice(unique_clusters, size=len(unique_clusters), replace=True)
        sampled_indices = np.concatenate(
            [cluster_to_indices[str(cluster)] for cluster in sampled_clusters]
        )
        estimate = _bootstrap_metric_value(
            labels[sampled_indices],
            values[sampled_indices],
            metric,
            mapped_classes,
        )
        if estimate is not None and np.isfinite(estimate):
            estimates.append(estimate)
    if len(estimates) < 2:
        return {
            "metric": metric,
            "point_estimate": point_estimate,
            "lower": None,
            "upper": None,
            "valid_resamples": len(estimates),
            "requested_resamples": n_resamples,
            "reason": "fewer than two valid bootstrap resamples",
        }
    return {
        "metric": metric,
        "point_estimate": point_estimate,
        "lower": float(np.quantile(estimates, 0.025)),
        "upper": float(np.quantile(estimates, 0.975)),
        "valid_resamples": len(estimates),
        "requested_resamples": n_resamples,
        "seed": seed,
        "confidence_level": 0.95,
        "bootstrap_unit": "cluster",
        "reason": "",
    }
