"""The project's routes over HTTP and the bar verdicts shared by the library evaluation scripts (one copy)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

import httpx

from scripts.bench._eval_stats import rate


EXIT_BARS_MISSED = 1
EXIT_TOO_FEW = 3


@dataclass(frozen=True)
class Bar:
    """One registered bar: a rate on at least ``min_photos`` photos over at least ``min_identities``."""

    name: str
    point: float
    bound: float
    side: str  # 'lower': rate >= point and lower95 >= bound; 'upper': rate <= point and upper95 <= bound
    min_photos: int
    min_identities: int = 0


class Reader(Protocol):
    def get(self, path: str, **params: Any) -> Any: ...


class Api(Reader, Protocol):
    def post(self, path: str, body: dict[str, Any]) -> Any: ...


class HttpApi:
    """The project's routes over HTTP; every call has a timeout and a failed status raises."""

    def __init__(self, base_url: str, project: str, timeout: float = 60.0) -> None:
        self._client = httpx.Client(base_url=base_url, timeout=timeout)
        self._prefix = f'/curation/projects/{project}'

    def get(self, path: str, **params: Any) -> Any:
        r = self._client.get(self._prefix + path, params=params or None)
        r.raise_for_status()
        return r.json()

    def post(self, path: str, body: dict[str, Any]) -> Any:
        r = self._client.post(self._prefix + path, json=body)
        r.raise_for_status()
        return r.json()


def judge(bar: Bar, k: int, n: int, identities: int) -> dict[str, Any]:
    """The rate of ``k`` in ``n`` against ``bar``: ``verdict`` is pass, fail or too_few."""
    row = rate(k, n)
    row['bar'] = bar.name
    row['identities'] = identities
    if n < bar.min_photos or identities < bar.min_identities:
        row['verdict'] = 'too_few'
    elif bar.side == 'lower':
        ok = row['rate'] >= bar.point and row['lower95'] >= bar.bound
        row['verdict'] = 'pass' if ok else 'fail'
    else:
        ok = row['rate'] <= bar.point and row['upper95'] <= bar.bound
        row['verdict'] = 'pass' if ok else 'fail'
    return row


def exit_code(rows: list[dict[str, Any]]) -> int:
    verdicts = {r['verdict'] for r in rows}
    if 'fail' in verdicts:
        return EXIT_BARS_MISSED
    return EXIT_TOO_FEW if 'too_few' in verdicts else 0
