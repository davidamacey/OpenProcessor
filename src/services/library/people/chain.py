"""Start the full grouping run (``library_people_group``) a library needs to show its people.

Only a full run makes persons; the assignment (``library_people_assign``) places a face in a person
that exists. So a library whose photos just arrived has faces and no people until a full run, and
the faces of someone new never form a person. A full run starts

* when a library's photo run ends (:func:`start_after_run`) and the library has faces but no
  finished full run: the idempotency key is the run's job id, so a redelivered run starts one;
* on the assignment tick (:func:`start_on_tick`) for the same case (a start after a run that was
  refused, photos that came by another path, a run that failed), when
  :data:`REGROUP_UNHELD_FACES` faces newer than the last full run's read are held by no person, and
  when the last full run was made under another grouping configuration
  (:data:`~src.db.repos.analysers.FACE_GROUPING_CONFIG`, recorded by every run): a library grouped
  before the grouping's rules changed is grouped again once, on the next tick after the upgrade.

A full run never starts while face recognition is off for the library
(:mod:`~src.services.library.people.face_switch`).

The job shares the exclusive group ``library_people`` with the assignment, so a start while one is
live answers ``job_busy``; that is not an error and the next tick asks again. A run that fails is
asked for again once an hour (the key carries the hour), not every tick. The run keeps confirmed
and refused faces, and the key of every person a person acted on (``face_identity.grouping`` says
which acts), so starting it by itself moves none of their faces to another person.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, Literal

from src.config.project_context import current_project
from src.db.repos import person_faces
from src.db.repos.analysers import FACE_GROUPING_CONFIG
from src.db.session import async_session_factory, project_tx
from src.services.library import settings
from src.services.library.people import face_switch
from src.services.library.people.grouping import GROUP_KIND
from src.services.periodic.runner import start_job_or_busy


if TYPE_CHECKING:
    import uuid

REQUESTER: Final = 'library-people-chain'
REGROUP_UNHELD_FACES: Final = 2_000
"""Faces newer than the last full run that no person holds, at which a new full run starts. A person
needs three linked faces, so 2,000 faces nobody holds are likely to hold new people; a run links every
face of the library, so it waits for that many instead of running for a handful. Below it the faces wait:
assignment already places those of known people."""
GROWTH_CHECK_SLOTS: Final = 20
"""The growth count runs on every 20th assignment tick (five minutes): it is a range read, not a probe."""
RETRY_S: Final = 3600
"""A start that made a job is not repeated for this long, so a failing run is not retried every tick."""

Reason = Literal['first', 'grown', 'method']


@dataclass(frozen=True)
class GroupingState:
    """What decides a start: whether the library has faces, the face mark of its last finished full
    run (``None``: it has none) and the faces newer than the mark that no person holds."""

    faces: bool
    last_full_run_mark: int | None
    unheld_since: int
    faces_on: bool = True
    """Face recognition is on for the library (:func:`~src.services.library.people.face_switch.faces_on`):
    off, no full run starts, whatever the faces say."""
    current_method: bool = True
    """The last finished full run recorded today's grouping configuration."""


def reason(state: GroupingState) -> Reason | None:
    """Why a full run should start, or ``None``."""
    if not state.faces_on:
        return None
    if state.last_full_run_mark is None:
        return 'first' if state.faces else None
    if not state.current_method:
        return 'method'
    return 'grown' if state.unheld_since >= REGROUP_UNHELD_FACES else None


async def read_state(project_id: uuid.UUID, *, count_growth: bool) -> GroupingState:
    """Read the state in one short transaction; the growth count only when asked for."""
    async with async_session_factory()() as session, project_tx(session, project_id):
        if not face_switch.faces_on(await settings.read_values(session, project_id)):
            return GroupingState(False, None, 0, faces_on=False)
        run = await person_faces.last_full_run(session, project_id, GROUP_KIND)
        if run is None:
            has = await person_faces.count_faces(session, project_id, cap=1) > 0
            return GroupingState(has, None, 0)
        unheld = 0
        if count_growth:
            unheld = await person_faces.unheld_faces_since(
                session, project_id, run.mark, cap=REGROUP_UNHELD_FACES
            )
        current = run.config == FACE_GROUPING_CONFIG
        return GroupingState(True, run.mark, unheld, current_method=current)


async def start_after_run(project_id: uuid.UUID, run_id: uuid.UUID) -> bool:
    """Start the first full run after the photo run ``run_id`` of the bound project ended; ``True``
    when a job was started. Only a library project starts one."""
    if current_project().record.kind != 'library':
        return False
    if reason(await read_state(project_id, count_growth=False)) != 'first':
        return False
    return await start_job_or_busy(
        project_id,
        GROUP_KIND,
        f'{GROUP_KIND}:run:{run_id}',
        requested_by=REQUESTER,
        parent_job_id=run_id,
    )


async def start_on_tick(
    project_id: uuid.UUID, slug: str, now: float, *, count_growth: bool
) -> bool:
    """Start a full run of a library project when :func:`reason` says so; ``True`` when started."""
    state = await read_state(project_id, count_growth=count_growth)
    why = reason(state)
    if why is None:
        return False
    hour = int(now // RETRY_S)
    keys = {
        'first': f'{GROUP_KIND}:first:{slug}:{hour}',
        'method': f'{GROUP_KIND}:method:{slug}:{FACE_GROUPING_CONFIG[:16]}:{hour}',
        'grown': f'{GROUP_KIND}:grown:{slug}:{state.last_full_run_mark}:{hour}',
    }
    key = keys[why]
    return await start_job_or_busy(project_id, GROUP_KIND, key)
