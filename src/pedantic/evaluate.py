from collections import Counter, defaultdict
import json
from hydralette import Config, Field
from pathlib import Path
from typing import Iterator

import pedantic

logger = pedantic.utils.get_logger()
cfg = Config(
    run_dirs=Field(convert=lambda s: [Path(p) for p in s.split(",") if p]),
    base_url="http://localhost:59535/v1",
    binary=True,
    multi=True,
    judge=True,
)


def load_predictions(run_dir: Path) -> Iterator[tuple[str, pedantic.ClaimExamination]]:
    for examination_path in run_dir.glob("predictions/*/*/examination.json"):
        cr = pedantic.ClaimExamination.model_validate_json(examination_path.read_text())
        yield (examination_path.parent.name, cr)


def get_train_label_distribution(
    dataset: pedantic.PEDANTICDataset,
) -> dict[str, float]:
    counts = Counter()
    for sample_id in dataset.splits["train"]:
        categories = {
            reason.category for reason in dataset.samples[sample_id].rejection.rejection_reasons
        }
        counts.update(categories)
    return {cat: count / len(dataset.splits["train"]) for cat, count in counts.most_common()}


def main(cfg: Config) -> None:
    dataset = pedantic.PEDANTICDataset()

    run_dirs: list[Path] = cfg.run_dirs
    for run_dir in run_dirs:
        try:
            logger.info(f"{'#'*20}\n\nLoading predictions from {run_dir}\n\n")
            predictions = dict(load_predictions(run_dir))

            best_thresholds: dict[str, float | None] = defaultdict(lambda: None)

            metrics = {}
            for split in ("val", "test"):
                split_ids = dataset.splits[split]
                metrics[split] = {}

                label_samples = {sid: dataset.samples[sid].rejection for sid in split_ids}
                pred_samples = {sid: predictions[sid] for sid in label_samples}

                logger.info(f"Evaluating {split} with {len(label_samples)} samples")
                if not label_samples:
                    continue

                if cfg.binary:
                    best_threshold, binary_metrics = (
                        pedantic.evaluation.compute_binary_classification_metrics(
                            label_samples,
                            pred_samples,
                            best_threshold=best_thresholds["binary"],
                            split=split,
                        )
                    )
                    if split != "test":
                        best_thresholds["binary"] = best_threshold
                    metrics[split]["binary_classification"] = binary_metrics

                if cfg.multi:
                    train_label_dist = get_train_label_distribution(dataset)
                    best_thresholds_, multi_metrics = (
                        pedantic.evaluation.compute_multi_label_metrics(
                            label_samples,
                            pred_samples,
                            best_thresholds=best_thresholds,
                            split=split,
                            train_label_dist=train_label_dist,
                        )
                    )
                    if split != "test":
                        for cat, thresh in best_thresholds_.items():
                            best_thresholds[cat] = thresh
                    metrics[split]["multi_label_classification"] = multi_metrics

                if cfg.judge:
                    metrics[split]["judge"] = pedantic.evaluation.compute_judge_metrics(
                        label_samples,
                        pred_samples,
                        base_url=cfg.base_url,
                        sample_scores_path=run_dir / f"sample_scores_{split}.pkl",
                    )

            metrics_path = run_dir / "metrics.json"
            metrics_disk: dict = (
                json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
            )
            # merge disk and newly computed metrics
            metrics = {
                split: {
                    metric_group: (
                        metrics.get(split, {}).get(metric_group, {})
                        or metrics_disk.get(split, {}).get(metric_group, {})
                    )
                    for metric_group in set(metrics.get(split, {}))
                    | set(metrics_disk.get(split, {}))
                }
                for split in set(metrics) | set(metrics_disk)
            }
            metrics_json = json.dumps(metrics, indent=4)
            metrics_path.write_text(metrics_json)
            # print(metrics_json)
        except:  # noqa
            raise
            logger.exception(f"Failed to evaluate {run_dir.name}")


if __name__ == "__main__":
    cfg.apply()
    print(cfg.to_yaml())
    main(cfg)
