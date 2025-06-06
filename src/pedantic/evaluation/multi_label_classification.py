from typing import Mapping

import numpy as np
import pedantic

logger = pedantic.utils.get_logger()

SAMPLES = dict[str, pedantic.ClaimExamination]


def get_balanced_thresholds(
    pred_samples: SAMPLES, categories: set[str], train_label_dist: dict[str, float]
) -> dict:
    best_thresholds = {}
    for category in categories:
        fractions_indefinite = {
            threshold: sum(
                category in get_categories(sample, {category: threshold})
                for sample in pred_samples.values()
            )
            / len(pred_samples)
            for threshold in np.linspace(0, 1, 101)
        }
        # print(json.dumps(fractions_indefinite, indent=4))
        most_balanced_fraction = min(
            fractions_indefinite.values(), key=lambda x: abs(x - train_label_dist[category])
        )
        most_balanced_thresholds = [
            (threshold, fraction)
            for threshold, fraction in fractions_indefinite.items()
            if 0.99 * most_balanced_fraction <= fraction <= 1.01 * most_balanced_fraction
        ]
        middle_index = len(most_balanced_thresholds) // 2
        best_thresh = most_balanced_thresholds[middle_index][0]
        logger.info(
            f"category: Balanced threshold {best_thresh} with indefinite fraction {most_balanced_fraction} (target: {train_label_dist[category]})"
        )
        best_thresholds[category] = best_thresh
    return best_thresholds


def compute_multi_label_metrics(
    label_samples: SAMPLES,
    pred_samples: SAMPLES,
    best_thresholds: dict,
    split: str,
    train_label_dist: dict[str, float],
) -> tuple[dict[str, float], Mapping[str, dict | float]]:
    all_categories = {l for sample in label_samples.values() for l in get_categories(sample)}

    if split != "test":
        best_thresholds = get_balanced_thresholds(pred_samples, all_categories, train_label_dist)
    else:
        assert all(v is not None for v in best_thresholds.values()), "Not all thresholds are set!"

    metrics = {"per_category": {}, "macro": {}, "micro": {}}

    tp = {cat: 0 for cat in all_categories}
    fp = {cat: 0 for cat in all_categories}
    fn = {cat: 0 for cat in all_categories}

    for sample_id in label_samples.keys():
        true_categories = get_categories(
            label_samples[sample_id], confidence_thresholds=best_thresholds
        )
        pred_categories = get_categories(
            pred_samples[sample_id], confidence_thresholds=best_thresholds
        )

        for category in all_categories:
            if category in true_categories and category in pred_categories:
                tp[category] += 1
            elif category in pred_categories and category not in true_categories:
                fp[category] += 1
            elif category not in pred_categories and category in true_categories:
                fn[category] += 1

    for category in all_categories:
        precision, recall, f1 = compute_precision_recall_f1(
            tp[category], fp[category], fn[category]
        )
        metrics["per_category"][category] = {
            "fraction_predicted": (tp[category] + fp[category]) / len(label_samples),
            "accuracy": accuracy(
                label_samples, pred_samples, category, confidence_thresholds=best_thresholds
            ),
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }

    macro_precision, macro_recall, macro_f1 = compute_macro_metrics(tp, fp, fn, all_categories)
    micro_precision, micro_recall, micro_f1 = compute_micro_metrics(tp, fp, fn)

    metrics["macro"] = {
        "precision": macro_precision,
        "recall": macro_recall,
        "f1": macro_f1,
    }

    metrics["micro"] = {
        "precision": micro_precision,
        "recall": micro_recall,
        "f1": micro_f1,
    }

    return best_thresholds, metrics


def get_categories(
    sample: pedantic.ClaimExamination, confidence_thresholds: dict[str, float] | None = None
) -> set[str]:
    if confidence_thresholds is None:
        confidence_thresholds = {}
    return {
        reason.category
        for reason in sample.rejection_reasons
        if reason.p_indefinite >= confidence_thresholds.get(reason.category, 0.0)
    }


def accuracy(
    labels: SAMPLES, preds: SAMPLES, category: str, confidence_thresholds: dict[str, float]
) -> float:
    correct = sum(
        (category in get_categories(labels[sample_id], confidence_thresholds=confidence_thresholds))
        == (
            category
            in get_categories(preds[sample_id], confidence_thresholds=confidence_thresholds)
        )
        for sample_id in labels
    )
    return correct / len(labels)


def compute_precision_recall_f1(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    precision = tp / (tp + fp) if tp + fp > 0 else 0
    recall = tp / (tp + fn) if tp + fn > 0 else 0
    f1 = 2 * (precision * recall) / (precision + recall) if precision + recall > 0 else 0
    return precision, recall, f1


def compute_macro_metrics(
    tp: dict[str, int], fp: dict[str, int], fn: dict[str, int], categories: set[str]
) -> tuple[float, float, float]:
    precisions = [compute_precision_recall_f1(tp[cat], fp[cat], fn[cat])[0] for cat in categories]
    recalls = [compute_precision_recall_f1(tp[cat], fp[cat], fn[cat])[1] for cat in categories]
    f1_scores = [compute_precision_recall_f1(tp[cat], fp[cat], fn[cat])[2] for cat in categories]

    macro_precision = sum(precisions) / len(categories)
    macro_recall = sum(recalls) / len(categories)
    macro_f1 = sum(f1_scores) / len(categories)

    return macro_precision, macro_recall, macro_f1


def compute_micro_metrics(
    tp: dict[str, int], fp: dict[str, int], fn: dict[str, int]
) -> tuple[float, float, float]:
    total_tp = sum(tp.values())
    total_fp = sum(fp.values())
    total_fn = sum(fn.values())

    micro_precision, micro_recall, micro_f1 = compute_precision_recall_f1(
        total_tp, total_fp, total_fn
    )

    return micro_precision, micro_recall, micro_f1
