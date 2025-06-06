import asyncio
import json
import re
import time
from collections import defaultdict
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Literal, overload

import bm25s
import jsonref
import requests
from agno.agent.agent import Agent
from agno.models.openai.chat import OpenAIChat
from agno.run.response import RunResponse
from hydralette import Config, Field
from pydantic import BaseModel, ValidationError
from pyrootutils import setup_root

import pedantic
from pedantic.dataset_creation.rejection_schema import format_category_descriptions
from pedantic.dataset_creation.step_03_parse_112b_rejections import find_fuzzy_matches

root = setup_root(__file__)
logger = pedantic.utils.get_logger()


def get_run_dir(cfg: Config) -> Path:
    out_dir: Path = root / "logs" / "runs" / cfg.run_name
    if out_dir.exists():
        out_dir = out_dir.parent / f"{cfg.run_name}-{datetime.now().strftime('%Y-%m-%d-%H-%M-%S')}"
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


cfg = Config(
    base_url="http://localhost:59535/v1",
    run_name="llm",
    splits=["test", "val"],
    out_dir=Field(reference=get_run_dir, type=Path),
    temperature=0.7,
    top_p=0.8,
)


likelihood_expressions = {
    "almost certain": 0.96,
    "highly likely": 0.9,
    "very good chance": 0.8,
    "likely": 0.7,
    "more likely than even": 0.6,
    "about even": 0.5,
    "less likely than even": 0.4,
    "probably not": 0.25,
    "unlikely": 0.2,
    "little chance": 0.1,
    "highly unlikely": 0.05,
    "almost no chance": 0.02,
}
# likelihood_expressions = {f"{n}%": n/100 for n in range(0, 101, 5)}
LikelihoodExpressionsEnum = Enum(
    "LikelihoodExpressionsEnum", {k.replace(" ", "_"): k for k in likelihood_expressions}
)


instructions_examination = root.joinpath(
    "prompts/prediction/instruction_examination.md"
).read_text()
instructions_structure = root.joinpath("prompts/prediction/instruction_structured.md").read_text()


class IndefinitenessReason(BaseModel):
    category: pedantic.IndefinitenessCategoryEnum  # type: ignore
    reason_text: str
    claim_recitations: list[str]
    likelihood: LikelihoodExpressionsEnum  # type: ignore

    model_config = {"use_enum_values": True}


class ModelResponse(BaseModel):
    likelihood_indefinite: LikelihoodExpressionsEnum  # type: ignore
    indefiniteness_reasons: list[IndefinitenessReason]

    model_config = {"use_enum_values": True}


model_response_schema = jsonref.replace_refs(ModelResponse.model_json_schema(), lazy_load=False)
if isinstance(model_response_schema, dict) and "$defs" in model_response_schema:
    del model_response_schema["$defs"]
model_response_schema_str = json.dumps(model_response_schema, indent=4, sort_keys=False)


def match_claim_recitations(
    model_response: ModelResponse, claim: pedantic.Claim
) -> pedantic.ClaimExamination:
    """Transform model response format to dataset format and match recited claim spans"""
    examination = pedantic.ClaimExamination(
        claim=claim.number,
        p_indefinite=likelihood_expressions[model_response.likelihood_indefinite],
        rejection_reasons=[
            pedantic.RejectionReason(
                reason_text=reason.reason_text,
                category=reason.category,
                usc_code="112(b)",
                p_indefinite=likelihood_expressions[reason.likelihood],
                claim_recitations=[
                    pedantic.ClaimRecitation(
                        cited_text=recitation,
                        occurrences=[
                            pedantic.ClaimRecitationOccurrence(
                                start=start, stop=end, text=text
                            )
                            for start, end, text, _ in find_fuzzy_matches(
                                query=recitation, text=claim.text, threshold=90
                            )
                        ],
                    )
                    for recitation in reason.claim_recitations
                ],
            )
            for reason in model_response.indefiniteness_reasons
        ],
    )
    return examination

@overload
async def get_structured_result(
    agno_model: OpenAIChat, run_response: RunResponse, raise_wrong_structure: Literal[True] = True
) -> tuple[ModelResponse, list[dict]]:
    ...

@overload
async def get_structured_result(
    agno_model: OpenAIChat, run_response: RunResponse, raise_wrong_structure: Literal[False] = False
) -> tuple[ModelResponse, list[dict]]:
    ...

async def get_structured_result(
    agno_model: OpenAIChat, run_response: RunResponse, raise_wrong_structure: bool = True
) -> tuple[ModelResponse | None, list[dict]]:
    assert run_response.messages is not None
    messages = [m.to_dict() for m in run_response.messages]
    messages.append(
        {
            "role": "user",
            "content": instructions_structure.format(
                model_response_schema_str=model_response_schema_str,
                likelihood_expressions="\n".join(
                    f"- {expr}" for expr in likelihood_expressions.keys()
                ),
            ),
        }
    )
    structured_response = await agno_model.get_async_client().chat.completions.create(
        model=agno_model.id,
        messages=messages,  # type: ignore
        temperature=0,
    )
    examination_json: str = structured_response.choices[0].message.content  # type: ignore
    messages.append({"role": "assistant", "content": examination_json})
    if matches := re.findall(r"```json(.*)```", examination_json, re.DOTALL):
        examination_json = matches[0]
    try:
        examination_obj = ModelResponse.model_validate_json(examination_json)
    except ValidationError:
        if raise_wrong_structure:
            raise
        else:
            examination_obj = None
    return examination_obj, messages


def get_agent(
    model: OpenAIChat,
    description: str,
    claims: dict[int, pedantic.Claim],
    n_paragraphs: int = 5,
) -> Agent:
    bm25 = bm25s.BM25()
    description_paras = [p for p in description.split("\n\n") if len(p) > 30]
    spec_tokens: bm25s.tokenization.Tokenized = bm25s.tokenize(
        description_paras, show_progress=False
    )  # type: ignore
    bm25.index(spec_tokens, show_progress=False)

    def get_claim(claim_number: int) -> str:
        """Use this function to get other claims from the same patent application"""
        if isinstance(claim_number, str):
            claim_number = int(claim_number)
        if claim_number not in claims:
            return f"Claim {claim_number} does not exist. Available claims: {list(claims.keys())}"
        return claims[claim_number].text

    def truncate(s: str, max_chars: int = 10_000) -> str:
        # truncate if a single paragraph is too long to avoid running out of tokens
        if len(s) > max_chars:
            s = s[:max_chars] + " ..."
        return s

    def search_description(query: str) -> str:
        """Use this function to retrieve relevant paragraphs from the accompanying patent description. If you want to search for multiple terms, invoke this for each of them separately."""
        query_tokens = bm25s.tokenize(query, show_progress=False)
        results: bm25s.Results = bm25.retrieve(query_tokens, k=n_paragraphs, show_progress=False)  # type: ignore
        return "\n\n".join([truncate(description_paras[i]) for i in results.documents[0]])

    agent = Agent(
        model=model,
        tools=[get_claim, search_description],
        show_tool_calls=True,
    )

    return agent


async def examine_sample(sample: pedantic.Sample, model_id: str, save_dir: Path) -> dict:
    agno_model = OpenAIChat(
        id=model_id,
        base_url=cfg.base_url,
        api_key="EMPTY",
        temperature=cfg.temperature,
        top_p=cfg.top_p,
    )
    agno_model.role_map["system"] = "system"
    agent = get_agent(
        agno_model,
        pedantic.utils.format_sections_list_md(sample.specification),
        sample.application.claims,
    )
    run_response = await agent.arun(
        instructions_examination.format(
            indefiniteness_categories=format_category_descriptions(
                indent="", ignore={"dependence", "other"}, show_example=False
            ),
            claim=sample.claim.text,
        )
    )
    examination_obj, messages = await get_structured_result(agno_model, run_response)
    examination_obj_post = match_claim_recitations(examination_obj, sample.claim)

    save_dir.mkdir(parents=True, exist_ok=True)
    save_dir.joinpath("examination.json").write_text(examination_obj_post.model_dump_json(indent=4))
    save_dir.joinpath("messages.json").write_text(json.dumps(messages, indent=4))

    stats = defaultdict(int)
    stats[f"label/{'indefinite' if examination_obj_post.p_indefinite >= 0.5 else 'definite'}"] = 1
    stats[f"confidence/{examination_obj_post.p_indefinite}"] += 1
    for reason in examination_obj.indefiniteness_reasons:
        stats[f"reasons/{reason.category}"] += 1
    for msg in messages:
        stats["usage/prompt_tokens"] += msg.get("metrics", {}).get("prompt_tokens", 0)
        stats["usage/completion_tokens"] += msg.get("metrics", {}).get("completion_tokens", 0)
    return stats


def get_model_id(base_url: str) -> str:
    url = f"{base_url.rstrip('/')}/models"
    response = requests.get(url)
    response.raise_for_status()
    return response.json()["data"][0]["id"]


async def main(cfg: Config) -> None:
    logger.info("Initializing Model")
    while True:
        try:
            model_id = get_model_id(cfg.base_url)
            break
        except:  # noqa
            logger.warning("Failed to connect to vllm")
            time.sleep(5)

    dataset = pedantic.PEDANTICDataset()
    out_dir: Path = cfg.out_dir
    pred_dir = out_dir / "predictions"

    logger.info("Collecting samples")
    all_samples = [
        dataset.samples[sample_id] for split in cfg.splits for sample_id in dataset.splits[split]
    ]

    logger.info("Starting prediction")
    pbar = pedantic.utils.RichTableProgress(total=len(all_samples), print_every=20)
    stats = defaultdict(int)
    kwargs_list = [
        dict(
            sample=sample,
            model_id=model_id,
            save_dir=pred_dir / sample.dataset_split / sample.id,
        )
        for sample in all_samples
    ]

    async for stats_ in pedantic.utils.run_async(
        examine_sample, kwargs_list, n_parallel=32, n_retries=5, raise_after_retries=True
    ):
        for k, v in stats_.items():
            stats[k] += v
        stats["usage/completion_tokens_per_sec"] = pedantic.utils.RichTableProgress.AvgPerSec(  # type: ignore
            "usage/completion_tokens", "tok/s"
        )
        stats["usage/prompt_tokens_per_sec"] = pedantic.utils.RichTableProgress.AvgPerSec(  # type: ignore
            "usage/prompt_tokens", "tok/s"
        )
        pbar.update(1, data=stats)


if __name__ == "__main__":
    cfg.apply()
    with (
        cfg.out_dir.joinpath("output.log").open("w") as log_f,
        pedantic.utils.redirect_stdout_stderr(log_f),
    ):
        asyncio.run(main(cfg))
