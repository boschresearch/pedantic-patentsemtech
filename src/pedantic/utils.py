import asyncio
from collections import defaultdict
import copy
import logging
import sys
from typing import Any, AsyncGenerator, Callable, Coroutine, TypeVar, TYPE_CHECKING

import debugpy
import pandas as pd
from pyrootutils import setup_root
from rich.console import Console
from rich.table import Table
from rich.logging import RichHandler

if TYPE_CHECKING:
    from pedantic import datatypes

root = setup_root(__file__)


def get_logger(name="pedantic") -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = RichHandler()
        formatter = logging.Formatter("%(message)s")
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger


logger = get_logger()


def launch_debugger(port=59531) -> None:
    debugpy.listen(("0.0.0.0", port))
    logger.info(f"debugpy debugger ready to connect on port {port}")
    debugpy.wait_for_client()


class redirect_stdout_stderr:
    def __init__(self, file_object):
        self.file_object = file_object
        self.stdout_original = sys.stdout
        self.stderr_original = sys.stderr

    def __enter__(self):
        sys.stdout = self
        sys.stderr = self
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        sys.stdout = self.stdout_original
        sys.stderr = self.stderr_original

    def write(self, data):
        self.file_object.write(data)
        self.stdout_original.write(data)
        self.file_object.flush()
        self.stdout_original.flush()

    def flush(self):
        self.file_object.flush()
        self.stdout_original.flush()


def get_cpc_symbols(prefix: str, path=root / "data" / "CPCSymbolList202501.csv") -> list[str]:
    df = pd.read_csv(path, sep=",")
    return [cpc for cpc in df["SYMBOL"].str.replace(" ", "") if cpc.startswith(prefix)]


def format_sections_dict_md(sections: dict[str, list[str]]) -> str:
    s = ""
    for heading, paras in sections.items():
        s += f"# {heading}\n\n"
        for para in paras:
            s += para
            s += "\n\n"
    return s.strip()


def format_sections_list_md(sections: list["datatypes.Section"]) -> str:
    s = ""
    for section in sections:
        s += f"# {section.heading}\n\n"
        for para in section.paragraphs:
            s += para
            s += "\n\n"
    return s.strip()


def with_semaphore(semaphore):
    def decorator(f):
        async def inner(*args, **kwargs):
            async with semaphore:
                return await f(*args, **kwargs)

        return inner

    return decorator


def with_return_kwargs(f):
    async def inner(**kwargs):
        return kwargs, await f(**kwargs)

    return inner


async def imap_unordered(f, kwargs_list) -> AsyncGenerator:
    tasks = [f(**kwargs) for kwargs in kwargs_list]
    for task in asyncio.as_completed(tasks):
        yield await task


async def imap_ordered(f, kwargs_list) -> AsyncGenerator:
    tasks = [f(**kwargs) for kwargs in kwargs_list]
    for task in tasks:
        yield await task


def with_retry(n_retries: int, raise_after: bool = False):
    def decorator(
        f: Callable[..., Coroutine[Any, Any, T]],
    ) -> Callable[..., Coroutine[Any, Any, T]]:
        async def inner(*args, retries_left=n_retries, **kwargs):
            try:
                return await f(*args, **kwargs)
            except Exception as e:
                if retries_left > 0:
                    logger.warning(
                        f"Exception with {retries_left} retries left: {repr(e)}. Retrying ..."
                    )
                    return await inner(*args, retries_left=retries_left - 1, **kwargs)  # type: ignore
                elif not raise_after:
                    logger.exception(f"Exception after {n_retries} retries.")
                else:
                    raise e

        return inner  # type: ignore

    return decorator


T = TypeVar("T")


async def run_async(
    f: Callable[..., Coroutine[Any, Any, T]],
    kwargs_list: list[dict],
    n_parallel: int,
    n_retries: int | None = None,
    raise_after_retries: bool = False,
    ordered: bool = False,
) -> AsyncGenerator[T, None]:
    if n_retries is not None:
        f = with_retry(n_retries=n_retries, raise_after=raise_after_retries)(f)
    semaphore = asyncio.Semaphore(n_parallel)
    f = with_semaphore(semaphore)(f)
    if ordered:
        async for result in imap_ordered(f, kwargs_list):
            yield result
    else:
        async for result in imap_unordered(f, kwargs_list):
            yield result


T = TypeVar("T")


async def run_async_with_kwargs(
    f: Callable[..., Coroutine[Any, Any, T]], kwargs_list: list[dict], n_parallel: int
) -> AsyncGenerator[tuple[dict, T], None]:
    semaphore = asyncio.Semaphore(n_parallel)
    f = with_semaphore(semaphore)(f)
    async for result in imap_unordered(with_return_kwargs(f), kwargs_list):
        yield result


def fill_template_partially(template: str, **data) -> str:
    for k, v in data.items():
        template = template.replace(f"{{{k}}}", v)
    return template


class RichTableProgress:
    def __init__(self, total: int | None = None, print_every: int = 1):
        self.total = total
        self.print_every = print_every
        self.i = 0
        self.start_time = pd.Timestamp.now()
        self.console = Console()

    def update(
        self,
        n: int = 1,
        data: dict | None = None,
        sort: bool = False,
        add_defaults: bool = True,
        _default_group: str = "default",
    ) -> None:
        self.i += n

        if data is None:
            data = {}

        elapsed_time = (pd.Timestamp.now() - self.start_time).total_seconds()

        data = copy.deepcopy(data)
        for k in data:
            v = data[k]
            data[k] = (
                v
                if not isinstance(v, RichTableProgress.AvgPerSec)
                else v.resolve(data, elapsed_time)
            )

        if sort:
            data = dict(sorted(data.items(), key=lambda x: x[0]))

        if add_defaults:
            if self.total is not None:
                data = {
                    f"{_default_group}/progress": f"{self.i} / {self.total} ({self.i/self.total*100:.1f}%)",
                    f"{_default_group}/time": self.format_time(elapsed_time),
                    f"{_default_group}/total_time": (
                        self.format_time((elapsed_time / self.i) * self.total)
                        if self.i > 0
                        else "N/A"
                    ),
                    f"{_default_group}/remaining_time": (
                        self.format_time((elapsed_time / self.i) * self.total - elapsed_time)
                        if self.i > 0
                        else "N/A"
                    ),
                    f"{_default_group}/speed": f"{self.i / elapsed_time:.2f} it/s",
                    **data,
                }
            else:
                data = {
                    f"{_default_group}/progress": str(self.i),
                    f"{_default_group}/time": f"{elapsed_time:.2f} sec",
                    f"{_default_group}/speed": f"{self.i / elapsed_time:.2f} it/s",
                    **data,
                }

        if n == 0 or self.i % self.print_every == 0:
            groups = self._group(data)
            if len(groups) > 1:
                table = Table()
                table.add_column("Group")
                table.add_column("Key")
                table.add_column("Value")
                for group, rows in groups.items():
                    middle_i = len(rows) // 2
                    for i, (k, v) in enumerate(rows):
                        g = group if i == middle_i else ""
                        table.add_row(g, str(k), str(v))
                    table.add_section()
            else:
                table = Table()
                table.add_column("Key")
                table.add_column("Value")
                for _, rows in groups.items():
                    for k, v in rows:
                        table.add_row(str(k), str(v))
            self.table = table
            self.print()

    @staticmethod
    def _group(data: dict) -> dict:
        groups = defaultdict(list)
        for k, v in data.items():
            if "/" in k:
                si = k.index("/")
                group = k[:si]
                k = k[si + 1 :]
            else:
                group = ""
            groups[group].append((k, v))
        return dict(groups)

    def print(self) -> None:
        self.console.print(self.table)

    @staticmethod
    def format_time(seconds):
        if seconds < 1:
            return f"{seconds * 1000:.0f}ms"
        elif seconds < 60:
            return f"{seconds:.1f}s"
        elif seconds < 3600:
            return f"{seconds // 60:.0f}min {seconds % 60:.0f}s"
        elif seconds < 86400:
            return f"{seconds // 3600:.0f}h {seconds % 3600 // 60:.0f}min"
        else:
            return f"{seconds // 86400:.0f}days {seconds % 86400 // 3600:.0f}h"

    class AvgPerSec:
        def __init__(self, key: str, unit: str):
            self.key = key
            self.unit = unit

        def resolve(self, data, elapsed_time):
            total = data.get(self.key)
            if total:
                return f"{total / elapsed_time:.2f} {self.unit}"
            else:
                return "N/A"


class MetricAverager:
    def __init__(self, all_metrics: list[dict]):
        self.all_metrics = all_metrics
        self.paths = set(path for metrics in all_metrics for path in self.get_paths(metrics))

    @staticmethod
    def get_paths(metrics, _path=tuple()):
        if isinstance(metrics, dict):
            for k, v in metrics.items():
                yield from MetricAverager.get_paths(v, (*_path, k))
        elif isinstance(metrics, list):
            for k, v in enumerate(metrics):
                yield from MetricAverager.get_paths(v, (*_path, k))
        elif isinstance(metrics, int) or isinstance(metrics, float):
            yield _path

    def get_average(self):
        averaged_metrics = {}
        for path in self.paths:
            all_values = [self.get_value(metrics, path) for metrics in self.all_metrics]
            all_values = pd.Series([value for value in all_values if value is not None])
            self.set_value(
                averaged_metrics,
                path,
                {
                    "mean": all_values.mean(),
                    "n": len(all_values),
                    "std": all_values.std(),
                },
            )
        return averaged_metrics

    @staticmethod
    def get_value(metrics, path):
        if metrics is None:
            return None
        if len(path) == 0:
            return metrics
        key, path = path[0], path[1:]
        try:
            metrics = metrics[key]
        except (KeyError, IndexError):
            return None
        return MetricAverager.get_value(metrics, path)

    @staticmethod
    def set_value(metrics: dict | list, path: tuple[str | int, ...], value):
        if len(path) == 1:
            metrics[path[0]] = value  # type: ignore
            return
        key, path = path[0], path[1:]
        if isinstance(metrics, dict):
            assert isinstance(key, str), "key is not str"
            if key not in metrics:
                if isinstance(key, str):
                    metrics[key] = {}
                elif isinstance(key, int):
                    metrics[key] = []
        elif isinstance(metrics, list):
            assert isinstance(key, int), "key is not int"
            if len(metrics) < key + 1:
                metrics = metrics + [None] * (len(metrics) - key + 1)
        return MetricAverager.set_value(metrics[key], path, value)  # type: ignore
