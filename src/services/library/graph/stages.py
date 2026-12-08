"""The stages of the graph build and the context every stage runs in.

A stage is ``async def stage(ctx: StageContext) -> StageResult``: it reads its inputs with grouped, keyset-chunked
statements, computes the wanted relations in a pure domain function, and writes them only through
the one relation writer (a set upsert and a set delete), one transaction per chunk, checking ``ctx.cancelled()`` between
chunks. Every stage is idempotent, so a killed build starts the stage again.

Each stage module registers itself by appending one ``(name, stage)`` to :data:`STAGES` (in the order they run:
``presence``, ``copresence``, ``places``, ``groups``, ``holidays``) and one ``(name, version)`` to :data:`VERSIONS`.
The version names the stage's analyser row beside the profile numbers: a version bump, or a changed profile number,
makes every row of that stage differ, so the diff rewrites them.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from src.domain.graph_model import StageResult
from src.services.library.graph import groups, people, places
from src.services.library.graph.holidays import run_holidays


if TYPE_CHECKING:
    import datetime as dt
    import uuid

    from src.schemas.curation.memories_profile import GraphProfile


@dataclass(frozen=True)
class StageContext:
    """What a stage may read: the project (already bound), its own analyser, the profile numbers, the library's
    day, the persons a ``block`` or ``hide`` rule excludes, and the job's cancel flag."""

    project: uuid.UUID
    analyser_id: int
    profile: GraphProfile
    today: dt.date
    excluded: frozenset[int]
    cancelled: Callable[[], bool]


Stage = Callable[[StageContext], Awaitable[StageResult]]

STAGES: Final[tuple[tuple[str, Stage], ...]] = (
    ('presence', people.presence),
    ('copresence', people.copresence),
    ('groups', groups.groups),
    ('holidays', run_holidays),
    ('places', places.places),
)
"""The stages in the order they run: ``(name, stage)``."""
VERSIONS: Final[tuple[tuple[str, str], ...]] = (
    ('presence', people.PRESENCE_VERSION),
    ('copresence', people.COPRESENCE_VERSION),
    ('groups', groups.GROUPS_VERSION),
    ('holidays', '1'),
    ('places', places.PLACES_VERSION),
)
"""The version of each registered stage: ``(name, version)``."""

PEOPLE_STAGES: Final = ('presence', 'copresence', 'groups')
"""The stages a change of persons (a grouping run, a merge, a split, a face decision, a forget, an erasure chunk)
can change: the build of scope ``people`` runs only these (:mod:`~src.services.library.graph.start`)."""
PEOPLE: Final = 'people'
SCOPES: Final = ('full', PEOPLE)


def version_of(name: str) -> str | None:
    """The registered version of a stage, ``None`` when it has none."""
    return dict(VERSIONS).get(name)
