"""The data layer of a scenario: a step is one request of a persona, written against the contract's path templates.

Nothing here imports Locust, so the plan checks run in the offline suite. ``{P}`` stands for
``/curation/projects/{project}`` and ``{L}`` for ``{P}/library``; every other ``{name}`` is a contract path parameter that the
runner fills from a pool of ids harvested out of earlier answers (``Step.harvest``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Final


PROJECT_PREFIX: Final = '/curation/projects/{project}'
LIBRARY_PREFIX: Final = PROJECT_PREFIX + '/library'


def expand(template: str) -> str:
    """The contract path of a scenario path written with the ``{P}`` and ``{L}`` shorthands."""
    if template.startswith('{L}'):
        return LIBRARY_PREFIX + template[3:]
    if template.startswith('{P}'):
        return PROJECT_PREFIX + template[3:]
    return template


@dataclass(frozen=True)
class Step:
    """One request a persona makes.

    ``weight`` is the share of the persona's tasks; ``main`` marks the routes of the persona's main path, which the pacing
    check holds to 1,000 calls in a turn. ``walk`` is the number of further cursor pages read after the first
    (``cursor.py``). ``starts`` names the Celery tasks the request queues, so the job list of ``families.py`` finds them
    covered. ``harvest`` maps a pool name to the answer key whose values feed later steps' path parameters (a pool is named
    like the path parameter it fills). ``fixed`` gives a path parameter a constant; ``use`` names the pool that fills a path parameter when it is not the
    parameter's own name (a video's ``image_id`` comes from the videos list, not from the photos). ``every`` makes the step run once in that
    many picks (the bulk annotation of 200 photos runs once per 50 sessions). In ``body``, ``"@pool"`` is one harvested id and
    ``"@pool*N"`` a list of N of them.
    """

    method: str
    path: str
    weight: int = 1
    main: bool = False
    params: dict[str, str] = field(default_factory=dict)
    body: dict[str, object] | None = None
    walk: int = 0
    starts: tuple[str, ...] = ()
    harvest: dict[str, str] = field(default_factory=dict)
    fixed: dict[str, str] = field(default_factory=dict)
    use: dict[str, str] = field(default_factory=dict)
    every: int = 1

    @property
    def contract_path(self) -> str:
        return expand(self.path)


@dataclass(frozen=True)
class Persona:
    """A kind of user: ``users`` of them at ``rate`` tasks per second each (Locust ``constant_throughput``).

    A ``stream`` persona holds its requests open (server-sent events) until the turn ends instead of pacing them."""

    name: str
    weight: int
    users: int
    rate: float
    steps: tuple[Step, ...]
    stream: bool = False

    @property
    def total_weight(self) -> int:
        return sum(s.weight for s in self.steps)


def get(path: str, weight: int = 1, **kw: Any) -> Step:
    return Step('GET', path, weight, **kw)


def post(path: str, weight: int = 1, **kw: Any) -> Step:
    return Step('POST', path, weight, **kw)


def put(path: str, weight: int = 1, **kw: Any) -> Step:
    return Step('PUT', path, weight, **kw)
