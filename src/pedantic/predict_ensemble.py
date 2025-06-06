from datetime import datetime
from pyrootutils import setup_root
from hydralette import Config, Field
from pathlib import Path

import pedantic


def get_run_dir(cfg: Config) -> Path:
    out_dir: Path = root / "logs" / "runs" / cfg.run_name
    if out_dir.exists():
        out_dir = out_dir.parent / f"{cfg.run_name}-{datetime.now().strftime('%Y-%m-%d-%H-%M-%S')}"
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


cfg = Config(
    run_name="ensemble",
    llm_dir=Field(type=Path),
    logistic_regression_dir=Field(type=Path),
    out_dir=Field(reference=get_run_dir),
)

root = setup_root(__file__)
logger = pedantic.utils.get_logger()


def merge_rejection_reasons(
    llm_reasons: list[pedantic.RejectionReason],
    lr_reasons: list[pedantic.RejectionReason],
) -> list[pedantic.RejectionReason]:
    merged_reasons = []
    lr_confidences = {r.category: r.p_indefinite for r in lr_reasons}
    for llm_reason in llm_reasons:
        merged_reason = llm_reason.model_copy()
        if llm_reason.category in lr_confidences:
            merged_reason.p_indefinite = (
                merged_reason.p_indefinite + lr_confidences[llm_reason.category]
            ) / 2
        merged_reasons.append(merged_reason)
    return merged_reasons


def main(cfg: Config):
    llm_dir: Path = cfg.llm_dir
    logistic_regression_dir: Path = cfg.logistic_regression_dir
    out_dir: Path = cfg.out_dir

    for llm_sample_dir in llm_dir.glob("predictions/*/*"):
        lr_sample_dir = logistic_regression_dir / str(llm_sample_dir.relative_to(llm_dir))
        out_sample_dir = out_dir / str(llm_sample_dir.relative_to(llm_dir))

        llm_examination = pedantic.ClaimExamination.model_validate_json(
            llm_sample_dir.joinpath("examination.json").read_text()
        )
        lr_examination = pedantic.ClaimExamination.model_validate_json(
            lr_sample_dir.joinpath("examination.json").read_text()
        )
        assert lr_examination.p_indefinite is not None

        out_examination = pedantic.ClaimExamination(
            claim=llm_examination.claim,
            rejection_reasons=merge_rejection_reasons(
                llm_examination.rejection_reasons, lr_examination.rejection_reasons
            ),
            p_indefinite=(lr_examination.p_indefinite + llm_examination.p_indefinite) / 2,
        )

        out_sample_dir.mkdir(parents=True)
        out_sample_dir.joinpath("examination.json").write_text(
            out_examination.model_dump_json(indent=4)
        )


if __name__ == "__main__":
    cfg.apply()
    main(cfg)
