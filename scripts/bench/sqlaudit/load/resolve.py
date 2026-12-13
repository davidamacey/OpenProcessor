"""Fill a step's path, query and body from the pools of ids a user has harvested and from the run's environment.

Locust-free, so the offline suite exercises it. A step that needs a pool the user has not filled yet is skipped (``None``),
never sent with a made-up id.
"""

from __future__ import annotations

import os
import random
import re
import uuid
from typing import TYPE_CHECKING, Any, Final


if TYPE_CHECKING:
    from collections.abc import Mapping

    from scripts.bench.sqlaudit.load.steps import Step

POOL_LIMIT: Final = 500
_PARAM: Final = re.compile(r'\{([A-Za-z_][A-Za-z0-9_]*)\}')
_POOL_REF: Final = re.compile(r'^@([a-z_][a-z0-9_]*)(?:\*(\d+))?$')


class Pools:
    """Ids harvested from answers, one bounded list per pool name."""

    def __init__(self, rng: random.Random | None = None) -> None:
        self._pools: dict[str, list[str]] = {}
        self.rng = rng or random.Random()

    def add(self, name: str, values: list[str]) -> None:
        pool = self._pools.setdefault(name, [])
        pool.extend(v for v in values if v not in pool)
        del pool[:-POOL_LIMIT]

    def pick(self, name: str) -> str | None:
        pool = self._pools.get(name)
        return self.rng.choice(pool) if pool else None

    def sample(self, name: str, count: int) -> list[str] | None:
        pool = self._pools.get(name)
        if not pool:
            return None
        return self.rng.sample(pool, min(count, len(pool)))


def env_value(token: str, environ: Mapping[str, str]) -> str | None:
    """The value of ``@env:NAME`` from the environment, ``None`` when it is not set."""
    return environ.get(token.removeprefix('@env:'))


def fill_value(value: Any, pools: Pools, environ: Mapping[str, str] | None = None) -> Any:
    """Resolve ``@pool``, ``@pool*N``, ``@env:NAME`` and ``@uniq`` inside a body or query value; ``None`` when one is missing."""
    environ = os.environ if environ is None else environ
    if isinstance(value, str):
        if value == '@uniq':
            return f'load-{uuid.uuid4().hex[:12]}'
        if value.startswith('@env:'):
            return env_value(value, environ)
        match = _POOL_REF.match(value)
        if match is None:
            return value
        name, count = match.group(1), match.group(2)
        if count is None:
            return pools.pick(name)
        return pools.sample(name, int(count))
    if isinstance(value, dict):
        out = {k: fill_value(v, pools, environ) for k, v in value.items()}
        return None if any(v is None for v in out.values()) else out
    if isinstance(value, list):
        out_list = [fill_value(v, pools, environ) for v in value]
        return None if any(v is None for v in out_list) else out_list
    return value


def fill_path(
    step: Step, pools: Pools, project: str, environ: Mapping[str, str] | None = None
) -> str | None:
    """The request path of a step, with ``{project}`` and every other parameter filled; ``None`` when a pool is empty."""
    environ = os.environ if environ is None else environ
    missing = False

    def replace(match: re.Match[str]) -> str:
        nonlocal missing
        name = match.group(1)
        if name == 'project':
            return project
        if name in step.fixed:
            value = fill_value(step.fixed[name], pools, environ)
        else:
            value = pools.pick(step.use.get(name, name))
        if value is None:
            missing = True
            return match.group(0)
        return str(value)

    path = _PARAM.sub(replace, step.contract_path)
    return None if missing else path


def fill_params(
    step: Step, pools: Pools, environ: Mapping[str, str] | None = None
) -> dict[str, Any] | None:
    """The query parameters of a step; ``None`` when a ``@pool`` value cannot be filled yet."""
    filled = {k: fill_value(v, pools, environ) for k, v in step.params.items()}
    if any(v is None for v in filled.values()):
        return None
    return {k: (','.join(v) if isinstance(v, list) else v) for k, v in filled.items()}


def fill_body(
    step: Step, pools: Pools, environ: Mapping[str, str] | None = None
) -> dict[str, Any] | None:
    """The JSON body of a step (``{}`` when it has none); ``None`` when a ``@pool`` value cannot be filled yet."""
    if step.body is None:
        return {}
    body: dict[str, Any] | None = fill_value(step.body, pools, environ)
    return body
