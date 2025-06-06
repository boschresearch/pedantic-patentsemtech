import datetime
import json
import pickle
import random
import re
from collections import defaultdict
from pathlib import Path

from pyrootutils import setup_root
from thefuzz import fuzz

from pedantic import datatypes
from pedantic.dataset.statistics import main_dataset_table
from pedantic.utils import RichTableProgress, get_logger

logger = get_logger()
root = setup_root(__file__)

random.seed(42)


class PEDANTICDataset:
    def __init__(
        self,
        raw_data_path: Path = root / "data" / "output",
        dataset_path: Path = root / "data" / "dataset.pkl",
        build_dataset: bool = False,
        split_fractions: dict = {"train": 0.6, "test": 0.3, "val": 0.1},
    ):
        self.raw_data_path = raw_data_path
        self.dataset_path = dataset_path
        self.split_fractions = split_fractions
        assert sum(self.split_fractions.values()) == 1

        if build_dataset:
            logger.info(f"Loading raw data from '{self.raw_data_path}'")
            self.samples = self.load()
            self.applications = {
                sample.application.number: sample.application for sample in self.samples.values()
            }
            self.splits = self.split()
            self.save_to_disk()

        else:
            logger.info(f"Loading data from '{self.dataset_path}'")
            self.samples, self.splits = self.load_from_disk()
            self.applications = {
                sample.application.number: sample.application for sample in self.samples.values()
            }

        logger.info(
            f"Loaded {len(self.samples)} samples\n"
            f"{' '.join(f'{split}: {len(split_ids)}' for split, split_ids in self.splits.items())}"
        )

    def load_from_disk(self) -> tuple[dict[str, datatypes.Sample], dict[str, list[str]]]:
        with self.dataset_path.open("rb") as fp:
            samples: dict[str, datatypes.Sample] = pickle.load(fp)
        splits = defaultdict(list)
        for sample_ in samples.values():
            splits[sample_.dataset_split].append(sample_.id)
        return samples, splits

    def save_to_disk(self):
        with self.dataset_path.open("wb") as fp:
            pickle.dump(self.samples, fp)

    def split(self) -> dict[str, list[str]]:
        applications = list(self.applications.keys())
        split_sizes = {
            split: int(len(applications) * frac) for split, frac in self.split_fractions.items()
        }
        for split, n_samples in split_sizes.items():
            split_applications = random.sample(applications, n_samples)
            for app_id in split_applications:
                self.applications[app_id].dataset_split = split
            applications = [a for a in applications if a not in split_applications]

        splits = {split: [] for split in self.split_fractions}
        for sid, sample in self.samples.items():
            splits[sample.application.dataset_split].append(sid)

        return splits

    def load(self) -> dict[str, datatypes.Sample]:
        samples = {}
        stats = defaultdict(int)

        def _create_application(app_num: str, claims: dict, spec: dict, rejections: dict):
            app_json_path = self.raw_data_path / "applications" / app_num / "application.json"
            app_json = json.loads(app_json_path.read_text())
            application = datatypes.Application(
                number=app_num,
                claims={
                    claim_number: datatypes.Claim.model_validate(claim)
                    for claim_number, claim in claims.items()
                },
                specification=[
                    datatypes.Section(heading=heading, paragraphs=paras)
                    for heading, paras in spec.items()
                ],
                rejections=rejections,
                dataset_split="train",
                filing_date=datetime.datetime.strptime(
                    app_json["applicationMetaData"]["filingDate"], r"%Y-%m-%d"
                ),
            )
            return application

        def _process_claims(application: datatypes.Application, is_indefinite: bool) -> None:
            if application.filing_date.year < 2014:
                stats["application/skipped_before_2014"] += 1
                return

            for claim in application.claims.values():
                if not all(p < claim.number for p in claim.parents):
                    return

            _flatten_claims_parents(application.claims)

            # if claims are empty, something went wrong during parsing
            if any(len(claim.text) < 20 for claim in application.claims.values()):
                return

            # if specification has few paragraphs, something went wrong during parsing
            if sum(len(section.paragraphs) for section in application.specification) < 20:
                return

            if is_indefinite:
                n_claims_removed, n_rejections_removed = _filter_rejections(application.rejections)
                stats["filter/samples"] += n_claims_removed
                stats["filter/reasons"] += n_rejections_removed
                claims_to_process = application.rejections
            else:
                current_ratio = (
                    stats["sample/definite"] / stats["application/definite"]
                    if stats["application/definite"]
                    else 0
                )
                n_claims = int(pos_samples_per_application)
                if current_ratio < pos_samples_per_application:
                    n_claims += 1
                n_claims = min(n_claims, len(application.claims))
                claims_to_process = random.sample(list(application.claims), n_claims)

            for cn in claims_to_process:
                claim = application.claims[cn]
                if (
                    claim.canceled
                    or any(parent not in application.claims for parent in claim.parents)
                    or any(application.claims[parent].canceled for parent in claim.parents)
                    or claim.number in claim.parents
                ):
                    continue

                sample = datatypes.Sample(application=application, claim_number=cn)
                samples[sample.id] = sample
                stats[f"sample/{'indefinite' if is_indefinite else 'definite'}"] += 1

            if claims_to_process:
                stats[f"application/{'indefinite' if is_indefinite else 'definite'}"] += 1

        pbar = RichTableProgress(print_every=50)
        pos_samples_per_application = 0

        for is_indefinite, glob_pattern in [
            (True, "**/0/rejection_structured.json"),
            (False, "**/0/rejection.md"),
        ]:
            paths = list(self.raw_data_path.glob(glob_pattern))
            random.shuffle(paths)  # avoid biases in negative samples from globs ordering
            for rej_path in paths:
                rejection_str = rej_path.read_text()
                if not is_indefinite and re.search(r"112\(?b\)?", rejection_str):
                    continue

                claims_path = rej_path.parent.joinpath("claims.json")
                if not claims_path.exists():
                    continue
                claims: dict = json.loads(claims_path.read_text())

                spec_path = rej_path.parent.joinpath("specification.json")
                if not spec_path.exists():
                    continue
                spec: dict = json.loads(spec_path.read_text())

                app_num = rej_path.parent.parent.name
                rejections = (
                    json.loads(rej_path.read_text())
                    if is_indefinite and glob_pattern.endswith("json")
                    else {}
                )
                # for label rejection reasons, we always enter 100% confidence
                for rej in rejections.values():
                    rej["p_indefinite"] = 1.0
                    for reason in rej["rejection_reasons"]:
                        reason["p_indefinite"] = 1.0

                application = _create_application(
                    app_num,
                    claims,
                    spec,
                    rejections=rejections,
                )

                _process_claims(application, is_indefinite)
                pbar.update(1, stats)

                if is_indefinite and application.rejections:
                    pos_samples_per_application = (
                        stats["sample/indefinite"] / stats["application/indefinite"]
                        if stats["application/indefinite"]
                        else 0
                    )

                if not is_indefinite and stats["sample/definite"] >= stats["sample/indefinite"]:
                    break

        return samples


    def save_statistics(self, stats_path: Path = root / "logs" / "dataset"):
        stats_path.mkdir(exist_ok=True, parents=True)
        stats_path.joinpath("main_dataset_table.tex").write_text(main_dataset_table(self))  # type: ignore



def _filter_rejections(
    rejections: dict[int, datatypes.ClaimExamination],
    remove_categories: tuple[str, ...] = ("dependence", "other"),
) -> tuple[int, int]:
    n_rejections_removed = 0
    remove_claim_rejections = []

    for claim_rejection in rejections.values():
        len_before = len(claim_rejection.rejection_reasons)

        # filter out remove_categories
        claim_rejection.rejection_reasons = [
            reason
            for reason in claim_rejection.rejection_reasons
            if reason.category not in remove_categories
        ]

        # filter out preamble-only reasons
        claim_rejection.rejection_reasons = [
            reason
            for reason in claim_rejection.rejection_reasons
            if not _is_reason_only_preamble(reason)
        ]

        # filter out recitations that have no occurences
        for reason in claim_rejection.rejection_reasons:
            reason.claim_recitations = [cr for cr in reason.claim_recitations if cr.occurrences]

        # filter out reasons without valid recitations
        claim_rejection.rejection_reasons = [
            reason for reason in claim_rejection.rejection_reasons if reason.claim_recitations
        ]

        n_rejections_removed += len_before - len(claim_rejection.rejection_reasons)

        # filter out claims that dont have a rejection reason after filtering
        if not claim_rejection.rejection_reasons:
            remove_claim_rejections.append(claim_rejection.claim)

    n_claims_removed = len(remove_claim_rejections)
    for claim_to_remove in remove_claim_rejections:
        del rejections[claim_to_remove]

    return n_claims_removed, n_rejections_removed


def _flatten_claims_parents(claims: dict[int, datatypes.Claim]) -> dict[int, datatypes.Claim]:
    def _collect_parents(claim: datatypes.Claim) -> list[int]:
        rec_parents = claim.parents + [
            cl
            for parent in claim.parents
            if parent != claim.number
            for cl in claims[parent].parents
        ]
        rec_parents = list(set(rec_parents))
        rec_parents.sort()
        return rec_parents

    for claim in sorted(claims.values(), key=lambda claim: claim.number):
        claim.parents = _collect_parents(claim)

    return claims


def _is_reason_only_preamble(r: datatypes.RejectionReason) -> bool:
    preamble_examples = [
        "Claims 1-20 are rejected under 35 U.S.C. 112(b) or 35 U.S.C. 112 (pre-AIA), as being indefinite for failing to particularly point out and distinctly claim the subject matter which the inventor or a joint inventor, or for pre-AIA the applicant regards as the invention.",
        "Claims are 1-20 rejected under 35 U.S.C. 112(b) or 35 U.S.C. 112 (pre-AIA), second paragraph, as being indefinite for failing to particularly point out and distinctly claim the subject matter which the inventor or a joint inventor (or for applications subject to pre-AIA 35 U.S.C. 112, the applicant), regards as the invention.",
        "Claim 1 is rejected under 35 U.S.C. 112(b) or 35 U.S.C. 112 (pre-AIA), second paragraph, as being indefinite for failing to particularly point out and distinctly claim the subject matter which the inventor or a joint inventor, or for pre-AIA the applicant regards as the invention.",
        "Claims 1-19 are is rejected under 35 U.S.C. 112(b), as being indefinite for failing to particularly point out and distinctly claim the subject matter which the inventor or a joint inventor, or for pre-AIA the applicant regards as the invention.",
        "Claims 1-20 rejected under 35 U.S.C. 112(b) or 35 U.S.C. 112 (pre-AIA), second paragraph, as being indefinite for failing to particularly point out and distinctly claim the subject matter which the inventor or a joint inventor (or for applications subject to pre-AIA 35 U.S.C. 112, the applicant), regards as the invention.",
        "Claims 8, 9, 17, and 18 are rejected under 35 U.S.C. 112(b) as being indefinite for failing to particularly point out and distinctly claim the subject matter which the inventor or a joint inventor regards as the invention.",
    ]
    for example in preamble_examples:
        score = fuzz.ratio(r.reason_text, example)
        if score > 85:
            return True
    return False


if __name__ == "__main__":
    from hydralette import Config

    cfg = Config(_from_signature=PEDANTICDataset)
    cfg.apply()
    ds = PEDANTICDataset(**cfg.to_dict())
    print(main_dataset_table(ds))  # type: ignore
