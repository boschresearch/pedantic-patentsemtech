import json
from typing import Mapping

import numpy as np
from sklearn.metrics import roc_auc_score

import pedantic

SAMPLES = dict[str, pedantic.ClaimExamination]
logger = pedantic.utils.get_logger()


def is_indefinite(sample: pedantic.ClaimExamination, confidence_threshold: float) -> bool:
    return sample.p_indefinite >= confidence_threshold


def get_balanced_threshold(pred_samples: SAMPLES) -> float:
    fractions_indefinite = {
        threshold: fraction_indefinite(pred_samples, confidence_threshold=threshold)
        for threshold in np.linspace(0, 1, 101)
    }
    print(json.dumps(fractions_indefinite, indent=4))
    most_balanced_fraction = min(fractions_indefinite.values(), key=lambda x: abs(x - 0.5))
    most_balanced_thresholds = [
        (threshold, fraction)
        for threshold, fraction in fractions_indefinite.items()
        if 0.99 * most_balanced_fraction <= fraction <= 1.01 * most_balanced_fraction
    ]
    middle_index = len(most_balanced_thresholds) // 2
    best_thresh = most_balanced_thresholds[middle_index][0]
    logger.info(
        f"BINARY: Balanced threshold {best_thresh} with indefinite fraction {most_balanced_fraction}"
    )
    return best_thresh


def compute_binary_classification_metrics(
    label_samples: SAMPLES, pred_samples: SAMPLES, best_threshold: float | None, split: str
) -> tuple[float, Mapping[str, dict | float]]:
    if split != "test":
        best_threshold = get_balanced_threshold(pred_samples)
    else:
        assert best_threshold is not None, "Threshold must be provided for test set"

    return best_threshold, {
        "original": {
            "fraction_indefinite": fraction_indefinite(pred_samples, confidence_threshold=0.5),
            "accuracy": accuracy(label_samples, pred_samples, confidence_threshold=0.5),
            "precision": precision(label_samples, pred_samples, confidence_threshold=0.5),
            "recall": recall(label_samples, pred_samples, confidence_threshold=0.5),
            "f1": f1(label_samples, pred_samples, confidence_threshold=0.5),
            "auroc": auroc(label_samples, pred_samples),
            "confusion_matrix": confusion_matrix(
                label_samples, pred_samples, confidence_threshold=0.5
            ),
        },
        "balanced": {
            "threshold": best_threshold,
            "fraction_indefinite": fraction_indefinite(
                pred_samples, confidence_threshold=best_threshold
            ),
            "accuracy": accuracy(label_samples, pred_samples, confidence_threshold=best_threshold),
            "precision": precision(
                label_samples, pred_samples, confidence_threshold=best_threshold
            ),
            "recall": recall(label_samples, pred_samples, confidence_threshold=best_threshold),
            "f1": f1(label_samples, pred_samples, confidence_threshold=best_threshold),
            "confusion_matrix": confusion_matrix(
                label_samples, pred_samples, confidence_threshold=best_threshold
            ),
        },
    }


def accuracy(labels: SAMPLES, preds: SAMPLES, confidence_threshold: float) -> float:
    correct = sum(
        bool(labels[sample_id].p_indefinite)  # labels always have p_indefinite 0.0 or 1.0
        == is_indefinite(preds[sample_id], confidence_threshold=confidence_threshold)
        for sample_id in labels
    )
    return correct / len(labels)


def precision(labels: SAMPLES, preds: SAMPLES, confidence_threshold: float) -> float:
    tp = sum(
        bool(labels[sample_id].p_indefinite)
        and is_indefinite(preds[sample_id], confidence_threshold=confidence_threshold)
        for sample_id in labels
    )
    fp = sum(
        not bool(labels[sample_id].p_indefinite)
        and is_indefinite(preds[sample_id], confidence_threshold=confidence_threshold)
        for sample_id in labels
    )
    return tp / (tp + fp) if (tp + fp) > 0 else 0


def confusion_matrix(
    labels: SAMPLES, preds: SAMPLES, confidence_threshold: float
) -> dict[str, float]:
    tp = sum(
        bool(labels[sample_id].p_indefinite)
        and is_indefinite(preds[sample_id], confidence_threshold=confidence_threshold)
        for sample_id in labels
    ) / len(labels)
    tn = sum(
        not bool(labels[sample_id].p_indefinite)
        and not is_indefinite(preds[sample_id], confidence_threshold=confidence_threshold)
        for sample_id in labels
    ) / len(labels)
    fp = sum(
        not bool(labels[sample_id].p_indefinite)
        and is_indefinite(preds[sample_id], confidence_threshold=confidence_threshold)
        for sample_id in labels
    ) / len(labels)
    fn = sum(
        bool(labels[sample_id].p_indefinite)
        and not is_indefinite(preds[sample_id], confidence_threshold=confidence_threshold)
        for sample_id in labels
    ) / len(labels)
    return {"tp": tp, "tn": tn, "fp": fp, "fn": fn}


def recall(labels: SAMPLES, preds: SAMPLES, confidence_threshold: float) -> float:
    tp = sum(
        bool(labels[sample_id].p_indefinite)
        and is_indefinite(preds[sample_id], confidence_threshold=confidence_threshold)
        for sample_id in labels
    )
    fn = sum(
        bool(labels[sample_id].p_indefinite)
        and not is_indefinite(preds[sample_id], confidence_threshold=confidence_threshold)
        for sample_id in labels
    )
    return tp / (tp + fn) if (tp + fn) > 0 else 0


def f1(labels: SAMPLES, preds: SAMPLES, confidence_threshold: float) -> float:
    p = precision(labels, preds, confidence_threshold=confidence_threshold)
    r = recall(labels, preds, confidence_threshold=confidence_threshold)
    return 2 * (p * r) / (p + r) if (p + r) > 0 else 0


def auroc(labels: SAMPLES, preds: SAMPLES) -> float:
    y_true = [sample.p_indefinite for sample in labels.values()]
    y_score = [sample.p_indefinite for sample in preds.values()]
    return float(roc_auc_score(y_true=y_true, y_score=y_score))


def fraction_indefinite(preds: SAMPLES, confidence_threshold: float) -> float:
    total_indefinite = sum(is_indefinite(sample, confidence_threshold) for sample in preds.values())
    return total_indefinite / len(preds)
