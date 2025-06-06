import asyncio
import math
import pickle
from collections import defaultdict
from pathlib import Path
from typing import Mapping

import openai
import torch
from openai.types.chat.chat_completion import ChatCompletion
from pyrootutils import setup_root

import pedantic
from pedantic.utils import RichTableProgress

SAMPLES = dict[str, pedantic.ClaimExamination]

root = setup_root(__file__)
instruction = root.joinpath("prompts/judge/instruction.md").read_text()
logger = pedantic.utils.get_logger()


def compute_judge_metrics(
    label_samples: SAMPLES, pred_samples: SAMPLES, base_url: str, sample_scores_path: Path
) -> Mapping[str, dict | float]:
    return asyncio.run(
        _compute_judge_metrics(
            label_samples=label_samples,
            pred_samples=pred_samples,
            base_url=base_url,
            sample_scores_path=sample_scores_path,
        )
    )


async def _compute_judge_metrics(
    label_samples: SAMPLES, pred_samples: SAMPLES, base_url: str, sample_scores_path: Path
) -> Mapping[str, dict | float]:
    openai_client = openai.AsyncClient(api_key="EMPTY", base_url=base_url)
    model = list(await openai_client.models.list())[0][1][0].id

    kwargs_list = [
        dict(
            sample_id=sample_id,
            client=openai_client,
            model=model,
            label=label_samples[sample_id],
            pred=pred_samples[sample_id],
        )
        for sample_id in label_samples
    ]
    metrics = []
    stats = defaultdict(int)
    sample_scores = []
    progress = RichTableProgress(print_every=5, total=len(kwargs_list))

    async for metrics_, sample_scores_, stats_ in pedantic.utils.run_async(
        score_sample, kwargs_list, n_parallel=32, n_retries=3, raise_after_retries=True
    ):
        metrics.append(metrics_)

        for stat, count in stats_.items():
            stats[stat] += count

        if metrics_:
            stats["samples/evaluated"] += 1
        else:
            stats["samples/skipped"] += 1

        sample_scores.append(sample_scores_)

        stats["usage/completion_tokens_per_sec"] = RichTableProgress.AvgPerSec(  # type: ignore
            "usage/completion_tokens", "tok/s"
        )
        stats["usage/prompt_tokens_per_sec"] = RichTableProgress.AvgPerSec(  # type: ignore
            "usage/prompt_tokens", "tok/s"
        )
        progress.update(1, data=stats)

    avg_metrics = pedantic.utils.MetricAverager(metrics).get_average()

    with sample_scores_path.open("wb") as fp:
        pickle.dump(sample_scores, fp)

    return {
        "model": model,
        **avg_metrics,
    }


async def score_sample(
    sample_id: str,
    client: openai.AsyncClient,
    model: str,
    label: pedantic.ClaimExamination,
    pred: pedantic.ClaimExamination,
) -> tuple[dict[str, float], tuple[str, list, list], dict[str, int]]:
    stats = defaultdict(int)
    scores = torch.zeros(len(label.rejection_reasons), len(pred.rejection_reasons))
    for i, reason_1 in enumerate(label.rejection_reasons):
        for j, reason_2 in enumerate(pred.rejection_reasons):
            prompt = instruction.format(
                reason_1=reason_1.reason_text, reason_2=reason_2.reason_text
            )
            scores[i][j], usage = await score_reason_pair(client, model, prompt)
            for k, c in usage.items():
                stats[f"usage/{k}"] += c

    metrics = {
        "precision": (p := scores.max(dim=0).values.mean().item() if scores.shape[0] > 0 else 0),
        "recall": (r := scores.max(dim=1).values.mean().item() if scores.shape[1] > 0 else 0),
        "f1": 2 * r * p / (r + p) if r + p > 0 else 0,
        "thresholded": {
            str(threshold): {
                "precision": {
                    "matched": (
                        matched := ((scores.max(dim=0).values >= threshold).sum()).item()
                        if scores.shape[0] > 0
                        else 0
                    ),
                    "total": (total := scores.shape[1]),
                    "fraction": matched / total if total else 0,
                },
                "recall": {
                    "matched": (
                        matched := ((scores.max(dim=1).values >= threshold).sum()).item()
                        if scores.shape[1] > 0
                        else 0
                    ),
                    "total": (total := scores.shape[0]),
                    "fraction": matched / total if total else 0,
                },
            }
            for threshold in (torch.arange(5, 101, 5) / 100).tolist()
        },
    }
    return (
        metrics,
        (sample_id, scores.tolist(), [r.p_indefinite for r in pred.rejection_reasons]),
        stats,
    )


async def score_reason_pair(
    client: openai.AsyncClient,
    model: str,
    prompt: str,
    choices: list[str] = ["1", "2", "3", "4", "5"],
) -> tuple[float, dict[str, int]]:
    usage = {"prompt_tokens": 0, "completion_tokens": 0}
    msg: list[dict] = [{"role": "user", "content": prompt}]

    response = await client.chat.completions.create(
        model=model,
        messages=msg,  # type: ignore
        max_completion_tokens=512,
    )
    assert response.usage is not None
    usage["prompt_tokens"] += response.usage.prompt_tokens
    usage["completion_tokens"] += response.usage.completion_tokens

    msg.append({"role": "assistant", "content": response.choices[0].message.content})
    msg.append(
        {
            "role": "user",
            "content": "Which score would you give it? Reply with nothing except the numerical score!",
        }
    )
    response = await client.chat.completions.create(
        model=model,
        messages=msg,  # type: ignore
        extra_body={"guided_choice": choices},
        logprobs=True,
        top_logprobs=20,
        max_completion_tokens=1,
    )
    assert response.usage is not None
    usage["prompt_tokens"] += response.usage.prompt_tokens
    usage["completion_tokens"] += response.usage.completion_tokens

    return get_mean_score(response, choices=choices), usage


def get_mean_score(response: ChatCompletion, choices: list[str]) -> float:
    assert response.choices[0].logprobs is not None
    assert response.choices[0].logprobs.content is not None
    logprobs = response.choices[0].logprobs.content[0].top_logprobs

    def get_logprob_for_token(token: str, default: float = 0.0) -> float:
        for prob in logprobs:
            if prob.token == token:
                return math.e**prob.logprob
        return default

    ps = [get_logprob_for_token(choice) for choice in choices]
    total = sum(ps)
    if total < 0.99 or total > 1.01:
        logger.warning(f"Combined probability mass doesnt equal 100%: {logprobs}")
    choices_int = [int(c) for c in choices]
    ps = [p / total for p in ps]
    score = sum(score * p for score, p in zip(choices_int, ps))
    return (score - min(choices_int)) / (max(choices_int) - min(choices_int))
