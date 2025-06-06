import asyncio
import io
import json
import os
import pickle
import random
import tarfile
from collections import defaultdict
from pathlib import Path
from typing import Callable, Generator

import aiohttp
import rich.syntax
from hydralette import Config, Field
from pyrootutils import setup_root
from tqdm import tqdm

from pedantic.utils import get_logger, redirect_stdout_stderr, run_async

root = setup_root(__file__)
logger = get_logger()
rich_console = rich.console.Console()


cfg = Config(out_dir=Field(default=root / "data" / "output", type=Path), parallel_requests=4)
SLEEP_AFTER_429 = (0.1, 0.2)


async def query_application_documents(
    session: aiohttp.ClientSession, application_number: str, retries_left: int = 3
) -> dict:
    resp = None
    try:
        async with session.get(
            f"https://api.uspto.gov/api/v1/patent/applications/{application_number}/documents",
            headers={"X-API-KEY": os.environ["ODP_API_KEY"]},
        ) as resp:
            resp.raise_for_status()
            return await resp.json()

    except Exception as e:
        if not retries_left:
            logger.error(f"Failed to get files for '{application_number}'")
            raise
        if resp is not None and resp.status == 429:
            await asyncio.sleep(random.uniform(*SLEEP_AFTER_429))
        logger.warning(f"Failed to get files for '{application_number}': {repr(e)}. Retrying ...")
        return await query_application_documents(
            session, application_number, retries_left=retries_left - 1
        )


def get_file_contents(
    tar: tarfile.TarFile,
    filter_member: Callable[[tarfile.TarInfo], bool] = lambda x: True,
):
    for member in tar.getmembers():
        if member.isfile() and filter_member(member):
            content = tar.extractfile(member)
            if content:
                yield member.name, content.read().decode("utf-8")


async def download_file(
    session: aiohttp.ClientSession, download_url: str, retries_left: int = 3
) -> str:
    resp = None
    try:
        async with session.get(
            download_url,
            headers={"X-API-KEY": os.environ["ODP_API_KEY"]},
            allow_redirects=True,
        ) as resp:
            resp.raise_for_status()
            tar_bytes = await resp.read()
            with (
                io.BytesIO(tar_bytes) as tar_io,
                tarfile.open(fileobj=tar_io, mode="r") as tar_archive,
            ):
                files = dict(
                    get_file_contents(
                        tar_archive,
                        filter_member=lambda m: m.name.lower().endswith("xml"),
                    )
                )

                if len(files) > 1:
                    save_path = root / f"{hash(download_url)}.tar"
                    logger.warning(
                        f"{download_url}: Multiple XML files found in archive. Saving tar to '{save_path}'"
                    )
                    with open(save_path, "wb") as fp:
                        fp.write(tar_bytes)

                return next(iter(files.values()))

    except Exception as e:
        if not retries_left:
            logger.error(f"Failed to download '{download_url}'")
            raise
        if resp is not None and resp.status == 429:
            await asyncio.sleep(random.uniform(*SLEEP_AFTER_429))
        logger.warning(f"Failed to download '{download_url}': {repr(e)}")
        return await download_file(session, download_url, retries_left=retries_left - 1)


def get_rejections_with_prior_state(
    application_documents: dict, use_only_first_rejection: bool
) -> Generator[dict, None, None]:
    doc_bag = application_documents["documentBag"]

    rejection_indices = [
        i for i, doc in enumerate(doc_bag) if doc["documentCode"] in ("CTFR", "CTNF")
    ]

    for rej_i in rejection_indices:
        rej = doc_bag[rej_i]

        claims_i_list = [i for i in range(rej_i) if doc_bag[i]["documentCode"] == "CLM"]
        if not claims_i_list:
            app_num = rej["applicationNumberText"]
            doc_code = doc_bag[rej_i]["documentCode"]
            doc_date = doc_bag[rej_i]["officialDate"]
            logger.warning(f"{app_num:15s}{doc_code:10s}{doc_date:35s}No preceding claims found")
            continue
        claims = doc_bag[claims_i_list[-1]]

        spec_i_list = [i for i in range(rej_i) if doc_bag[i]["documentCode"] == "SPEC"]
        if not spec_i_list:
            app_num = rej["applicationNumberText"]
            doc_code = doc_bag[rej_i]["documentCode"]
            doc_date = doc_bag[rej_i]["officialDate"]
            logger.warning(
                f"{app_num:15s}{doc_code:10s}{doc_date:35s}No preceding specification found"
            )
            continue
        spec = doc_bag[spec_i_list[-1]]

        yield {"rejection": rej, "specification": spec, "claims": claims}

        if use_only_first_rejection:
            break


async def download_application(
    session: aiohttp.ClientSession, out_dir: Path, application: dict
) -> int:
    application_number: str = application["applicationNumberText"]

    try:
        application_documents = await query_application_documents(session, application_number)
        application_documents["documentBag"].sort(key=lambda d: d["officialDate"])

        rejections = list(
            get_rejections_with_prior_state(application_documents, use_only_first_rejection=True)
        )

        if not rejections:
            return 0

        for rej_i, rej in enumerate(rejections):
            for doc in rej.values():
                xml_download_options = [
                    dob for dob in doc["downloadOptionBag"] if dob["mimeTypeIdentifier"] == "XML"
                ]
                if len(xml_download_options) != 1:
                    logger.warning(
                        f"{application_number:15s}Rejection {rej_i}{doc['documentCode']:10s}No XML download option found"
                    )
                    return -1
                doc["xml"] = await download_file(session, xml_download_options[0]["downloadUrl"])

        appl_dir = out_dir / "applications" / application_number
        appl_dir.mkdir(parents=True, exist_ok=True)
        appl_dir.joinpath("application.json").write_text(json.dumps(application))

        for rej_i, rej in enumerate(rejections):
            sample_dir = appl_dir / str(rej_i)
            sample_dir.mkdir(parents=True, exist_ok=True)

            sample_dir.joinpath("rejection_response.json").write_text(json.dumps(rej["rejection"]))
            sample_dir.joinpath("rejection.xml").write_text(rej["rejection"]["xml"])

            sample_dir.joinpath("claims_response.json").write_text(json.dumps(rej["claims"]))
            sample_dir.joinpath("claims.xml").write_text(rej["claims"]["xml"])

            sample_dir.joinpath("specification_response.json").write_text(
                json.dumps(rej["specification"])
            )
            sample_dir.joinpath("specification.xml").write_text(rej["specification"]["xml"])

        return len(rejections)

    except KeyboardInterrupt:
        raise

    except:  # noqa
        logger.exception(f"{application_number:15s} Unhandled exception")
        return -1


def get_seed_patents(out_dir: Path) -> Generator[dict, None, None]:
    with out_dir.joinpath("seed_patents.pkl").open("rb") as fp:
        while True:
            try:
                yield pickle.load(fp)
            except EOFError:
                break


async def main(cfg: Config):
    rich_console.print(rich.syntax.Syntax(cfg.to_yaml(), "yaml"))
    out_dir: Path = cfg.out_dir

    async with aiohttp.ClientSession(trust_env=True) as session:
        kwargs_list = [
            {"session": session, "application": appl, "out_dir": out_dir}
            for appl in get_seed_patents(out_dir)
        ]
        stats = defaultdict(int)
        with tqdm(total=len(kwargs_list)) as pbar:
            async for n_samples in run_async(
                download_application, kwargs_list, n_parallel=cfg.parallel_requests
            ):
                if n_samples > 0:
                    stats["samples"] += n_samples
                    stats["applications"] += 1
                pbar.set_postfix(stats)
                pbar.update(1)


if __name__ == "__main__":
    cfg.apply()
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    with (
        cfg.out_dir.joinpath("output_step_01.log").open("w") as log_f,
        redirect_stdout_stderr(log_f),
    ):
        asyncio.run(main(cfg))
