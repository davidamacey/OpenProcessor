"""What one run of the chapter 16 kit holds, and the bar-scoring helpers every row shares (lane EK16)."""

from __future__ import annotations

import random
import shlex
import subprocess  # nosec B404  the operator's own psql command, an argv list
import time
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Any

from scripts.bench._eval_api import wait_job
from scripts.bench._eval_run_ch9 import UnregisteredBarError, not_measured, score
from scripts.bench._phone_api import PhoneHttp, new_device_id
from scripts.bench._phone_store import PhoneStore


if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from scripts.bench._eval_api import Bar
    from scripts.bench._eval_sets_ch9 import WorkTree

__all__ = [
    'SCRIPTED_PHONE_NAME',
    'BarTable',
    'Kit',
    'SetupError',
    'UnregisteredBarError',
    'new_phone',
    'not_measured',
    'psql',
    'recorded',
    'score',
    'score_value',
    'timed',
]


class SetupError(RuntimeError):
    """A precondition of a row that the operator can fix (a missing flag, a library without a setting)."""


@dataclass(frozen=True)
class BarTable:
    """The registered bars of every row; nothing is scored without one."""

    rows: Mapping[str, tuple[Bar, ...]]

    def named(self, row: str) -> dict[str, Bar]:
        """The bars of ``row`` by name; a row with none raises."""
        found = self.rows.get(row)
        if not found:
            raise UnregisteredBarError(f'row {row!r} has no registered bar')
        return {b.name: b for b in found}

    def as_json(self) -> dict[str, Any]:
        return {'bars': {r: [asdict(b) for b in bars] for r, bars in self.rows.items()}}

    def lines(self) -> list[str]:
        """One help line per bar: its name, direction, limit and the least it is judged on."""
        out: list[str] = []
        for row, bars in self.rows.items():
            out.append(f'  row {row}:')
            out += [
                f'    {b.name}: {"at most" if b.side == "upper" else "at least"} {b.point:g} '
                f'(judged on at least {b.min_photos})'
                for b in bars
            ]
        return out


@dataclass
class Kit:
    """One library, one credential and the operator's options; ``options`` are the CLI flags by name."""

    http: PhoneHttp
    project: str
    work: WorkTree
    seed: int
    options: Mapping[str, Any]
    timeout: float = 600.0
    timing: bool = False
    rng: random.Random = field(init=False)

    def __post_init__(self) -> None:
        self.rng = random.Random(self.seed)

    def option(self, name: str) -> Any:
        return self.options.get(name)

    def wait(self, job_id: str) -> str:
        return wait_job(_JobApi(self.http), job_id, self.timeout)


class _JobApi:
    """``wait_job`` reads ``/jobs/{id}`` under the project (not under the library)."""

    def __init__(self, http: PhoneHttp) -> None:
        self._http = http

    def post(self, path: str, body: dict[str, Any]) -> Any:
        raise NotImplementedError('only the job poll is needed')

    def get(self, path: str, **params: Any) -> Any:
        r = self._http.client.get(
            f'{self._http.library.removesuffix("/library")}{path}', params=params or None
        )
        r.raise_for_status()
        return r.json()


SCRIPTED_PHONE_NAME = 'EK16 scripted phone'
SQL_TIMEOUT_SECONDS = 120


def psql(command: str, sql: str) -> list[list[str]]:
    """Run one statement with the operator's psql command (``-At`` output): rows of ``|``-separated fields."""
    argv = [*shlex.split(command), '-At', '-c', sql]
    done = subprocess.run(
        argv, capture_output=True, text=True, timeout=SQL_TIMEOUT_SECONDS, check=True
    )  # nosec B603  the operator's own command
    return [line.split('|') for line in done.stdout.splitlines() if line]


def new_phone(http: PhoneHttp, name: str = SCRIPTED_PHONE_NAME) -> tuple[PhoneStore, str]:
    """A fresh phone: an empty store and a device registered with the server."""
    device = new_device_id()
    answer = http.register(device, name)
    answer.raise_for_status()
    return PhoneStore(), device


def timed[T](call: Callable[[], T]) -> tuple[T, float]:
    """The call's answer and its wall seconds (monotonic)."""
    start = time.monotonic()
    result = call()
    return result, time.monotonic() - start


def recorded(name: str, **measured: Any) -> dict[str, Any]:
    """A measurement with no bar (the chapter's section 6): printed and kept, never judged."""
    return {'bar': name, 'verdict': 'recorded', 'measured': measured}


def score_value(bars: Mapping[str, Bar], name: str, value: float, n: int) -> dict[str, Any]:
    """A measured number against a registered bar that is a plain limit (``side`` ``upper``: at most ``point``)."""
    bar = bars.get(name)
    if bar is None:
        raise UnregisteredBarError(f'no bar is registered under {name!r}')
    if n < bar.min_photos:
        verdict = 'too_few'
    else:
        verdict = 'pass' if value <= bar.point else 'fail'
    return {'bar': name, 'verdict': verdict, 'value': value, 'n': n, 'limit': bar.point}
