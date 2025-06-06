from typing import Mapping
import pedantic

SAMPLES = dict[str, pedantic.ClaimExamination]


def compute_highlights_metrics(
    label_samples: SAMPLES, pred_samples: SAMPLES
) -> Mapping[str, dict | float]:
    return {"IOU": IOU(label_samples, pred_samples)}


def get_highlighted_ranges(sample: pedantic.ClaimExamination) -> set[int]:
    indices = set()
    for reason in sample.rejection_reasons:
        for recitation in reason.claim_recitations:
            for occ in recitation.occurrences:
                for i in range(occ.start, occ.stop):
                    indices.add(i)
    return set(sorted(indices))


def IOU(labels: SAMPLES, preds: SAMPLES) -> float:
    intersections = [
        len(
            get_highlighted_ranges(labels[sample_id]).intersection(
                get_highlighted_ranges(preds[sample_id])
            )
        )
        for sample_id in labels
    ]
    unions = [
        len(
            get_highlighted_ranges(labels[sample_id]).union(
                get_highlighted_ranges(preds[sample_id])
            )
        )
        for sample_id in labels
    ]
    ious = [i / u if u > 0 else 0 for i, u in zip(intersections, unions)]
    return sum(ious) / len(ious)
