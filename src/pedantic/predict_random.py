from typing import Callable
import pandas as pd
from pyrootutils import setup_root
import random

import pedantic


root = setup_root(__file__)
logger = pedantic.utils.get_logger()


def random_uniform(dataset: pedantic.PEDANTICDataset) -> None:
    create_run_dir(
        dataset,
        lambda sample: random.random(),
        lambda sample: [
            pedantic.RejectionReason(
                usc_code="112(b)",
                category=random.sample(pedantic.indefiniteness_categories, 1)[0].value,
                reason_text="",
                claim_recitations=[],
                p_indefinite=random.random(),
            )
        ],
        "baseline_random",
    )


def random_dist(
    dataset: pedantic.PEDANTICDataset, use_claim_length: bool = False
) -> None:
    if use_claim_length:
        claim_length_buckets = list(range(10, 300, 30)) + [999999]
    else:
        claim_length_buckets = [999999]

    def get_bucket(claim: pedantic.Claim) -> int:
        n_words = len(claim.text.split())
        for bucket in claim_length_buckets:
            if n_words <= bucket:
                return bucket
        raise ValueError

    def get_fraction_indefinite(independent, claim_words, total=False) -> float:
        samples = [
            sample.is_indefinite
            for sample_id in dataset.splits["train"]
            if (
                (sample := dataset.samples[sample_id]).claim.independent == independent
                and get_bucket(sample.claim) == claim_words
            )
        ]
        if total:
            return sum(samples)
        else:
            return sum(samples) / len(samples) if samples else 0.0

    def get_fraction_category(category, independent, claim_words, total=False) -> float:
        samples = [
            any(r.category == category for r in sample.rejection.rejection_reasons)
            for sample_id in dataset.splits["train"]
            if (
                (sample := dataset.samples[sample_id]).claim.independent == independent
                and get_bucket(sample.claim) == claim_words
            )
        ]
        if total:
            return sum(samples)
        else:
            return sum(samples) / len(samples) if samples else 0.0

    rejection_distribution = pd.DataFrame.from_records(
        {
            "independent": independent,
            "claim_words": claim_words,
            "total_indefinite": get_fraction_indefinite(independent, claim_words, total=True),
            "fraction_indefinite": get_fraction_indefinite(independent, claim_words),
        }
        for independent in (True, False)
        for claim_words in claim_length_buckets
    )
    rejection_distribution.set_index(["independent", "claim_words"], inplace=True)

    category_distribution = pd.DataFrame.from_records(
        {
            "category": category.value,
            "independent": independent,
            "claim_words": claim_words,
            "total_positive": get_fraction_category(
                category.value, independent, claim_words, total=True
            ),
            "fraction_positive": get_fraction_category(category.value, independent, claim_words),
        }
        for category in pedantic.indefiniteness_categories
        for independent in (True, False)
        for claim_words in claim_length_buckets
    )
    category_distribution.set_index(["category", "independent", "claim_words"], inplace=True)

    def sample_reasons(sample):
        reasons = []
        for category in pedantic.indefiniteness_categories:
            p = category_distribution.at[
                (category.value, sample.claim.independent, get_bucket(sample.claim)),
                "fraction_positive",
            ]
            reasons.append(
                pedantic.RejectionReason(
                    usc_code="112(b)",
                    category=category.value,
                    reason_text="",
                    claim_recitations=[],
                    p_indefinite=p,
                )
            )
        return reasons

    create_run_dir(
        dataset,
        lambda sample: rejection_distribution.at[
            (sample.claim.independent, get_bucket(sample.claim)), "fraction_indefinite"
        ],
        lambda sample: sample_reasons(sample),
        "baseline_random_dist" if not use_claim_length else "baseline_random_dist_length",
    )


def create_run_dir(
    dataset: pedantic.PEDANTICDataset,
    is_indefinite: Callable[[pedantic.Sample], float],
    get_reasons: Callable[[pedantic.Sample], list[pedantic.RejectionReason]],
    name: str,
) -> None:
    run_dir = root / "logs" / "runs" / name
    for sample_id, sample in dataset.samples.items():
        if sample.dataset_split == "train":
            continue

        sample_dir = run_dir / "predictions" / sample.dataset_split / sample_id
        sample_dir.mkdir(parents=True, exist_ok=True)

        reasons = get_reasons(sample)

        pred = pedantic.ClaimExamination(
            p_indefinite=is_indefinite(sample), claim=sample.claim_number, rejection_reasons=reasons
        )
        sample_dir.joinpath("examination.json").write_text(pred.model_dump_json(indent=4))


def main():
    dataset = pedantic.PEDANTICDataset()
    logger.info("random")
    random_uniform(dataset)
    logger.info("random distribution")
    random_dist(dataset)


if __name__ == "__main__":
    main()
