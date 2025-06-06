import asyncio
import json
from collections import defaultdict
from pathlib import Path
import re

import openai
import rich.syntax
from hydralette import Config, Field
from pyrootutils import setup_root
from rapidfuzz import fuzz

from pedantic.utils import (
    RichTableProgress,
    get_logger,
    redirect_stdout_stderr,
    run_async,
    format_sections_dict_md,
)
from pedantic.dataset_creation.rejection_schema import (
    schema_str,
    Rejection,
    format_category_descriptions,
)
from pedantic import datatypes

root = setup_root(__file__)
logger = get_logger()
rich_console = rich.console.Console()


system_prompt = root.joinpath("prompts/parsing/system.txt").read_text()
instruction = (
    root.joinpath("prompts/parsing/instruction.txt")
    .read_text()
    .format(
        schema=schema_str,
        rejection_categories=format_category_descriptions(),
    )
)

# print(instruction)

few_shot_examples = [
    {
        "role": ("assistant" if "label" in file.name else "user"),
        "content": file.read_text(),
    }
    for sample_path in (
        root / "prompts/parsing/examples/14962506",  # with many different
        root / "prompts/parsing/examples/15183831",  # with reasonContext
    )
    for file in (
        sample_path / "0" / "rejection_selected.md",
        sample_path / "0" / "rejection_label.json",
    )
]
for example_label in root.glob("prompts/parsing/examples/**/rejection_label.json"):
    Rejection.model_validate_json(example_label.read_text())


cfg = Config(
    out_dir=Field(default=root / "data" / "output" / "applications", type=Path),
    openai_base_url="http://localhost:59535/v1",
)


async def parse_rejection_vllm(
    rejection_text: str,
    openai_client: openai.AsyncClient,
    model: str,
) -> tuple[list, Rejection, dict[str, int]]:
    messages = []
    if "gemma" not in model:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": instruction})
    response = await openai_client.chat.completions.create(
        model=model,
        messages=messages,  # type: ignore
    )
    reply = response.choices[0].message.content
    assert reply is not None
    messages.extend(
        [
            {"role": "assistant", "content": reply},
            *few_shot_examples,
            {"role": "user", "content": rejection_text},
        ]
    )
    response = await openai_client.chat.completions.create(
        model=model,
        messages=messages,  # type: ignore
        # extra_body={"guided_json": schema_str, "guided_decoding_backend": "outlines"},
        temperature=0.6,
        top_p=0.95,
    )
    rejection_str = response.choices[0].message.content
    assert rejection_str is not None
    assert response.usage is not None
    if match := re.match(r"```json(.*)```", rejection_str, re.DOTALL):
        rejection_str = match.group(1)
    usage = {
        "prompt_tokens": response.usage.prompt_tokens,
        "completion_tokens": response.usage.completion_tokens,
    }
    messages.append({"role": "assistant", "content": rejection_str})
    rejection = Rejection.model_validate_json(rejection_str)
    return messages, rejection, usage


def resolve_claimspec(claimspec: int | str):
    if isinstance(claimspec, int):
        return [claimspec]
    elif re.match(r"^\d+$", claimspec):
        return [int(claimspec)]
    elif start_stop := re.findall(r"^(\d+)\s*-\s*(\d+)$", claimspec):
        start, stop = start_stop[0]
        return list(range(int(start), int(stop) + 1))
    else:
        raise ValueError(f"Invalid claimspec: {claimspec}")


def transpose_rejection(
    rej: Rejection, claims: dict[int, dict]
) -> dict[int, datatypes.ClaimExamination]:
    """Transform from format aligned with the way information is organized in the text (reason first) to our format (claim first)"""
    reasons_per_claim = defaultdict(list)
    for rej_reason in rej.rejection_112_b.rejectionReasons:
        claim_numbers = list(
            set(i for claimspec in rej_reason.claims for i in resolve_claimspec(claimspec))
        )
        claim_numbers.sort()

        for claim in claim_numbers:
            if claim not in claims:
                logger.warning(f"Invalid claim number: '{claim}'")
                continue
            rej_reason_ = datatypes.RejectionReason(
                reason_text=(
                    rej_reason.reasonText
                    if not rej_reason.reasonContext else
                    f"{rej_reason.reasonText}\n\n{rej_reason.reasonContext}"
                ),
                category=rej_reason.reasonCategory,
                usc_code="112(b)",
                claim_recitations=[
                    datatypes.ClaimRecitation(
                        cited_text=recitation,
                        occurrences=[
                            datatypes.ClaimRecitationOccurrence(start=start, stop=end, text=text)
                            for start, end, text, _ in find_fuzzy_matches(
                                query=recitation, text=claims[claim]["text"], threshold=90
                            )
                        ],
                    )
                    for recitation in rej_reason.claimRecitations
                ],
                p_indefinite=1.0,
            )
            reasons_per_claim[claim].append(rej_reason_)
    return {
        claim: datatypes.ClaimExamination(
            claim=claim, rejection_reasons=reasons, p_indefinite=1.0 if reasons else 0.0
        )
        for claim, reasons in reasons_per_claim.items()
    }


def find_fuzzy_matches(
    query: str,
    text: str,
    threshold: int,
    window_expansion: int = 10,
    match_word_boundary: bool = True,
) -> list[tuple[int, int, str, int]]:
    if match_word_boundary:

        def find_word_boundary(s: str, i: int, direction: str) -> int:
            if direction == "left":
                s = "".join(c for c in s[::-1])
                i = len(s) - i - 1
            while i + 1 < len(s) and not re.match(r"\s", s[i + 1]):
                i += 1
            return i if direction != "left" else len(s) - i - 1
    else:

        def find_word_boundary(s: str, i: int, direction: str) -> int:
            return i

    punctuation_free_text = re.sub(r"[^\w]", "", text)
    position_map = []
    punctuation_free_index = 0
    for original_index, char in enumerate(text):
        if re.match(r"\w", char):
            position_map.append(original_index)
            punctuation_free_index += 1

    punctuation_free_query = re.sub(r"[^\w]", "", query)

    matches = []
    query_length = len(punctuation_free_query)

    for i in range(len(punctuation_free_text)):
        for window_size in range(
            max(1, query_length - window_expansion), query_length + window_expansion + 1
        ):
            if i + window_size > len(punctuation_free_text):
                continue

            window = punctuation_free_text[i : i + window_size]
            score = fuzz.ratio(punctuation_free_query, window)

            if score >= threshold:
                original_start_position = position_map[i]
                original_end_position = (
                    position_map[i + window_size - 1]
                    if i + window_size - 1 < len(position_map)
                    else len(text) - 1
                )
                original_matched_text = text[original_start_position : original_end_position + 1]
                matches.append(
                    (
                        original_start_position,
                        original_start_position + len(original_matched_text),
                        original_matched_text,
                        score,
                    )
                )

    # Non-Maximum Suppression (NMS)
    matches.sort(key=lambda x: x[3], reverse=True)
    filtered_matches = []
    while matches:
        best_match = matches.pop(0)
        filtered_matches.append(best_match)
        matches = [
            (
                find_word_boundary(text, start, "right"),
                find_word_boundary(text, end, "left"),
                match_text,
                score,
            )
            for start, end, match_text, score in matches
            if not (best_match[0] < end and best_match[1] > start)
        ]

    return filtered_matches


async def search_for_112b(
    rejection_path: Path,
    openai_client: openai.AsyncClient,
    model: str,
) -> dict:
    # -------- Load data ---------
    stats = defaultdict(int)
    claims_path = rejection_path.parent / "claims.json"
    spec_path = rejection_path.parent / "specification.json"

    if not claims_path.exists() or not (claims := json.loads(claims_path.read_text())):
        stats["applications/no_claims"] += 1
        return stats

    elif not spec_path.exists() or not json.loads(spec_path.read_text()):
        stats["applications/no_spec"] += 1
        return stats

    # -------- Get potentially relevant sections ---------
    rejection_json = json.loads(rejection_path.read_text())
    ignore_headings = ("101", "102", "103", "priority", "double patenting", "prior")
    rejection_112_json = {
        heading: paras
        for heading, paras in rejection_json.items()
        if (
            paras
            and any("112(b)" in para for para in paras)
            and not any(s in heading.lower() for s in ignore_headings)
        )
    }
    rejection_md = format_sections_dict_md(rejection_112_json).strip()

    if not rejection_md:
        stats["applications/no_112_section"] += 1
        return stats

    if "112(b)" not in rejection_md:
        stats["applications/no_112(b)"] += 1
        return stats

    claims = {int(num): claim for num, claim in claims.items()}

    # -------- Parse rejection with LLM ---------
    rejection_structured_llm_path = rejection_path.parent / "rejection_structured_llm.json"
    if rejection_structured_llm_path.exists():
        stats["applications/cached"] += 1
        messages = json.loads(
            rejection_structured_llm_path.parent.joinpath("parsing_messages.json").read_text()
        )
        rejection_structured_llm = Rejection.model_validate_json(
            rejection_structured_llm_path.read_text()
        )

    else:
        messages, rejection_structured_llm, usage = await parse_rejection_vllm(
            rejection_md, openai_client, model
        )
        for k, c in usage.items():
            stats[f"usage/{k}"] += c
        if (
            not rejection_structured_llm.rejection_112_b.rejectionReasons
            or not rejection_structured_llm.rejection_112_b.rejectedClaims
        ):
            stats["applications/no_112(b)_detected"] += 1
            return stats

    # -------- Postprocess ---------
    rejection_structured = transpose_rejection(rejection_structured_llm, claims)
    for cr in rejection_structured.values():
        stats["claims/total"] += 1
        if claims[cr.claim]["independent"] and not claims[cr.claim]["canceled"]:
            stats["claims/independent"] += 1
        else:
            stats["claims/dependent"] += 1

        for reason in cr.rejection_reasons:
            stats["reasons/total"] += 1
            stats[f"reasons/{reason.category}"] += 1
            stats["citations/total"] += len(reason.claim_recitations)

    # -------- Save results ---------
    rejection_structured_llm_path.write_text(
        rejection_structured_llm.model_dump_json(indent=4, by_alias=True)
    )
    rejection_structured_path = rejection_path.parent / "rejection_structured.json"
    rejection_structured_dict = {cn: r.model_dump() for cn, r in rejection_structured.items()}
    rejection_structured_path.write_text(json.dumps(rejection_structured_dict, indent=4))
    msg_path = rejection_path.parent / "parsing_messages.json"
    msg_path.write_text(json.dumps(messages, indent=4))

    stats["applications/success"] += 1

    return stats


async def main(cfg: Config):
    rich_console.print(rich.syntax.Syntax(cfg.to_yaml(), "yaml"))
    out_dir: Path = cfg.out_dir
    openai_client = openai.AsyncClient(api_key="EMPTY", base_url=cfg.openai_base_url)
    try:
        model = list(await openai_client.models.list())[0][1][0].id
    except:  # noqa
        logger.warning("Couldnt determine model name.")
        model = ""

    logger.info("Listing rejections")
    kwargs_list = [
        {"rejection_path": rejection_path, "openai_client": openai_client, "model": model}
        for rejection_path in list(out_dir.glob("**/rejection.json"))
    ]
    stats = defaultdict(int)
    logger.info("Starting parsing")
    progress = RichTableProgress(
        print_every=50 if len(kwargs_list) > 20 else 1, total=len(kwargs_list)
    )
    progress.update(0, stats)

    async for stats_ in run_async(
        search_for_112b,
        kwargs_list=kwargs_list,
        n_parallel=24,
        n_retries=1,
        raise_after_retries=False,
    ):
        if stats_ is None:
            stats["applications/failed"] += 1
        else:
            for k, v in stats_.items():
                stats[k] += v
            stats["usage/completion_tokens_per_sec"] = RichTableProgress.AvgPerSec(  # type: ignore
                "usage/completion_tokens", "tok/s"
            )
            stats["usage/prompt_tokens_per_sec"] = RichTableProgress.AvgPerSec(  # type: ignore
                "usage/prompt_tokens", "tok/s"
            )
        progress.update(1, dict(stats))
    progress.update(0, dict(stats))


if __name__ == "__main__":
    cfg.apply()
    with (
        cfg.out_dir.parent.joinpath("output_step_03.log").open("w") as log_f,
        redirect_stdout_stderr(log_f),
    ):
        asyncio.run(main(cfg))
