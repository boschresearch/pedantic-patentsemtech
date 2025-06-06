from collections import defaultdict
import os
from datetime import datetime
from pathlib import Path
import pickle
import time
from typing import Generator

import requests
import rich.syntax
from hydralette import Config, Field
from pyrootutils import setup_root
from tqdm import tqdm

from pedantic.utils import get_logger, redirect_stdout_stderr, get_cpc_symbols

root = setup_root(__file__)
logger = get_logger()
rich_console = rich.console.Console()

QUERY = {
    "q": "applicationMetaData.applicationTypeLabelName:Utility",
    "filters": [
        {"name": "applicationMetaData.cpcClassificationBag", "value": get_cpc_symbols("G06F40")},
    ],
    "rangeFilters": [
        {
            "field": "applicationMetaData.filingDate",
            "valueFrom": "2010-01-01",
            "valueTo": "2023-01-01",
        }
    ],
    "sort": [{"field": "applicationMetaData.filingDate", "order": "desc"}],
    "fields": [
        "applicationMetaData",
        "applicationNumberText",
        "eventDataBag",
        "parentContinuityBag",
    ],
    "pagination": {"offset": 0, "limit": 100},
    "facets": [
        "applicationMetaData.applicationTypeLabelName",
        "applicationMetaData.cpcClassificationBag",
    ],
}
SLEEP_AFTER_429 = 0.1


def get_out_dir():
    out_dir = root / "data" / "output"
    if out_dir.exists():
        out_dir = out_dir.parent / f"output-{datetime.now().strftime('%Y-%m-%d-%H-%M-%S')}"
    return out_dir


cfg = Config(
    out_dir=Field(default_factory=get_out_dir, type=Path),
)


def run_query(query: dict, retries_left: int = 3) -> dict:
    resp = requests.post(
        "https://api.uspto.gov/api/v1/patent/applications/search",
        headers={"X-API-KEY": os.environ["ODP_API_KEY"]},
        json=query,
    )
    if resp.status_code == 429:
        logger.warning(f"{resp.text}\n\nRetrying ...")
        time.sleep(SLEEP_AFTER_429)
        return run_query(query, retries_left=retries_left - 1)
    resp.raise_for_status()
    return resp.json()


def get_patent_metadata() -> Generator[dict, None, None]:
    start = 0
    query = QUERY

    while True:
        query["pagination"]["offset"] = start

        resp = run_query(query)

        applications = resp["patentFileWrapperDataBag"]
        start += len(applications)

        for app in applications:
            yield app

        if start >= resp["count"]:
            break


def has_no_parent(application: dict) -> bool:
    return "parentContinuityBag" not in application or len(application["parentContinuityBag"]) == 0


def has_rejection(application: dict) -> bool:
    return any(e["eventCode"] in ("CTNF", "CTFR") for e in application["eventDataBag"])


def main(cfg: Config):
    rich_console.print(rich.syntax.Syntax(cfg.to_yaml(), "yaml"))
    out_dir: Path = cfg.out_dir
    out_dir.mkdir(exist_ok=True, parents=True)
    out_file = out_dir / "seed_patents.pkl"

    first_req = run_query(QUERY)
    stats = defaultdict(int)
    with open(out_file, "wb") as fp, tqdm(total=first_req["count"], postfix=stats) as pbar:
        for application in get_patent_metadata():
            if has_rejection(application) and has_no_parent(application):
                pickle.dump(application, fp)
                stats["with_rejection_and_without_parent"] += 1
            stats["date"] = application["applicationMetaData"]["filingDate"]
            pbar.update(1)
            pbar.set_postfix(stats)


if __name__ == "__main__":
    cfg.apply()
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    with (
        cfg.out_dir.joinpath("output_step_00.log").open("w") as log_f,
        redirect_stdout_stderr(log_f),
    ):
        main(cfg)
