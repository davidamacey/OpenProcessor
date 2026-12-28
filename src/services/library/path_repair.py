"""The repair of legacy duplicates at one folder key (docs/design/changed_file_same_photo_plan.md, section 8).

Before a file edited in place stayed the same photo, an edit made a second photo at the same key. Ingest refuses a
file whose key two present photos hold (``path_held_twice``) until this job has left one.

* A **group** is a folder key (not an upload, not the quarantine) with two or more present photos. A group that
  holds a combine copy is left alone: a combine target legitimately holds one key twice.
* The kept photo is the **oldest**: it holds what a person did before the edit. The others go through the
  erasure runner as :class:`SupersededPhotos`: their rows and derived files, no tombstone, no quarantine, and the
  file itself is never touched. The claims of an erased photo are erased with it, so a group whose newer photos
  hold live human claims is refused unless ``include_claimed`` is set.
* The path is then sent once through the project's ingest route (as a bulk run does), which refreshes the kept
  photo from the file: the file's time is later than the photo's ``created_at`` or its version differs, which is
  the edit evidence the rule asks for.

:func:`survey_pages` is the read both the dry run (``scripts/curation/repair_same_path_photos.py``) and the job use, so
the dry run lists exactly what the job would do. If the job stops after the erase and before the send of a
group, the health check lists the kept photo as changed; running the source again with ``fresh`` sends the path.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Final

from src.clients.photo_path_keys import key_path
from src.config.curation import CURATION_PREFIX
from src.db.repos import path_repair as repo
from src.domain.job_failure import EngineCredentialsRefusedError, JobFailedError
from src.domain.storage_keys import PROJECT_STATE_ROOT_NAME, is_quarantinable
from src.domain.wire_ids import to_wire
from src.services.curation.bulk_ingest.limits import loopback_url
from src.services.curation.bulk_ingest.sender import (
    BatchRequestError,
    BatchSignInRefusedError,
    url_sender,
)
from src.services.erasure.files import SOURCE
from src.services.erasure.runner import CHUNK, SupersededPhotos, erase_photos
from src.services.jobs.bound import bound_job_project
from src.services.models.model_wait import read_models_state
from src.tasks.runtime.context import JobResult


if TYPE_CHECKING:
    import datetime as dt
    import uuid
    from collections.abc import AsyncIterator, Callable, Sequence
    from contextlib import AbstractAsyncContextManager

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.services.curation.bulk_ingest.sender import BatchSender
    from src.tasks.runtime.context import JobContext

type SessionOpener = Callable[[], AbstractAsyncContextManager[AsyncSession]]
"""Opens a session inside the project's transaction (a job's ``ctx.session``, a script's own)."""

JOB_KIND: Final = 'library_path_repair'
SOURCE_TAG: Final = 'path_repair'
GROUP_PAGE: Final = 200
"""Groups per page of the survey; a page is also the unit the job erases and sends."""
SEND_BATCH: Final = 50
"""Paths per call of the ingest route."""
STATE_PREFIX: Final = f'{SOURCE}{PROJECT_STATE_ROOT_NAME}/'


class Action(enum.StrEnum):
    REPAIR = 'repair'
    COMBINE_LEFT_ALONE = 'combine_left_alone'
    CLAIMS_REFUSED = 'claims_refused'


@dataclass(frozen=True)
class Member:
    photo_key: int
    created_at: dt.datetime
    human_claims: int
    image_id: str
    """The wire ``image_id``: the only name of the photo a person reads."""


@dataclass(frozen=True)
class Group:
    """A folder key and its present photos, the oldest first."""

    storage_key: str
    members: tuple[Member, ...]
    combined: bool


@dataclass(frozen=True)
class GroupPlan:
    group: Group
    action: Action
    keep: int
    drop: tuple[int, ...]


def plan_group(group: Group, *, include_claimed: bool) -> GroupPlan:
    """What the repair does with one group: keep the oldest photo and remove the rest, unless the group holds a
    combine copy (never touched) or a photo to remove holds live human claims (refused unless allowed)."""
    keep, *rest = group.members
    drop = tuple(m.photo_key for m in rest)
    if group.combined:
        action = Action.COMBINE_LEFT_ALONE
    elif any(m.human_claims for m in rest) and not include_claimed:
        action = Action.CLAIMS_REFUSED
    else:
        action = Action.REPAIR
    return GroupPlan(group, action, keep.photo_key, drop)


def _groups(found: Sequence[repo.SamePathGroup], facts: dict[int, repo.PhotoFacts]) -> list[Group]:
    no_facts = repo.PhotoFacts(combined=False, human_claims=0)
    out: list[Group] = []
    for g in found:
        if not is_quarantinable(g.storage_key):
            continue
        members = tuple(
            Member(key, created, facts.get(key, no_facts).human_claims, to_wire(image_id))
            for key, created, image_id in zip(g.photo_keys, g.created_at, g.image_ids, strict=True)
        )
        out.append(
            Group(
                g.storage_key, members, any(facts.get(k, no_facts).combined for k in g.photo_keys)
            )
        )
    return out


async def survey_pages(
    session: SessionOpener, project: uuid.UUID, *, include_claimed: bool
) -> AsyncIterator[list[GroupPlan]]:
    """The plans of every group of the project, one page of groups at a time, in key order (keyset)."""
    after = ''
    while True:
        async with session() as s:
            found = await repo.same_path_groups_page(
                s, project, after, GROUP_PAGE, source_prefix=SOURCE, state_prefix=STATE_PREFIX
            )
            facts = await repo.photo_facts(s, project, [k for g in found for k in g.photo_keys])
        if not found:
            return
        after = found[-1].storage_key
        yield [plan_group(g, include_claimed=include_claimed) for g in _groups(found, facts)]


@dataclass
class Tally:
    groups: int = 0
    repaired: int = 0
    removed: int = 0
    refreshed: int = 0
    unchanged: int = 0
    left_combine: int = 0
    refused_claims: int = 0
    send_failed: int = 0
    failures: list[str] = field(default_factory=list)

    def counters(self) -> dict[str, Any]:
        return {
            'groups': self.groups,
            'repaired': self.repaired,
            'photos_removed': self.removed,
            'refreshed': self.refreshed,
            'unchanged': self.unchanged,
            'combine_copies_left_alone': self.left_combine,
            'refused_for_claims': self.refused_claims,
            'send_failed': self.send_failed,
            'failures': self.failures[:20],
        }


def _count_skipped(plans: Sequence[GroupPlan], tally: Tally) -> list[GroupPlan]:
    todo: list[GroupPlan] = []
    for plan in plans:
        tally.groups += 1
        if plan.action is Action.COMBINE_LEFT_ALONE:
            tally.left_combine += 1
        elif plan.action is Action.CLAIMS_REFUSED:
            tally.refused_claims += 1
        else:
            todo.append(plan)
    return todo


async def _require_engine() -> None:
    """The engine can refresh a kept photo now. Asked before each page's removals: once the newer photos are
    gone the group is no longer listed, so a run again would not send its file.

    Raises:
        EngineCredentialsRefusedError: it refuses this server's sign-in.
        JobFailedError: ``engine_unavailable``: it does not answer, or a model is not ready.
    """
    state = await read_models_state()
    if state.refused:
        raise EngineCredentialsRefusedError
    if not state.all_ready:
        raise JobFailedError(
            'engine_unavailable',
            f'{state.summary()}. The photos not repaired yet were not touched; run it again.',
        )


async def _erase(job_id: uuid.UUID, project: uuid.UUID, todo: Sequence[GroupPlan]) -> int:
    keys = [k for plan in todo for k in plan.drop]
    removed = 0
    for start in range(0, len(keys), CHUNK):
        answer = await erase_photos(
            job_id,
            project,
            SupersededPhotos(tuple(keys[start : start + CHUNK])),
            reach_copies=False,
        )
        removed += answer.n_photos
    return removed


async def _send(
    sender: BatchSender, job_id: uuid.UUID, todo: Sequence[GroupPlan], tally: Tally
) -> None:
    """Send each repaired group's path through the ingest route; the kept photo is refreshed from its file."""
    paths = [str(key_path(plan.group.storage_key)) for plan in todo]
    for start in range(0, len(paths), SEND_BATCH):
        batch = paths[start : start + SEND_BATCH]
        try:
            body = await sender.post_batch(batch, source=SOURCE_TAG, run_id=str(job_id))
        except BatchSignInRefusedError as exc:
            raise EngineCredentialsRefusedError(str(exc)) from exc  # no group after this one goes
        except BatchRequestError as exc:
            tally.send_failed += len(batch)
            tally.failures.append(str(exc)[:200])
            continue
        for result in body.get('results', []):
            if result.get('status') == 'failed':
                tally.send_failed += 1
                tally.failures.append(f'{result.get("image_path")}: {result.get("error")}'[:200])
            elif result.get('refreshed'):
                tally.refreshed += 1
            else:
                tally.unchanged += 1


async def run(ctx: JobContext) -> JobResult:
    """``library_path_repair``: for every group of the project, keep the oldest photo, remove the others and
    send the path to the ingest route. ``params['include_claimed']`` allows a group whose newer photos hold claims."""
    include_claimed = bool(ctx.params.get('include_claimed'))
    tally = Tally()
    async with bound_job_project(ctx) as project:
        sender = url_sender(
            loopback_url(),
            api_prefix=CURATION_PREFIX,
            project=str(ctx.project_slug),
        )
        try:
            async for plans in survey_pages(ctx.session, project, include_claimed=include_claimed):
                if ctx.cancelled():
                    return JobResult({**tally.counters(), 'cancelled': True})
                todo = _count_skipped(plans, tally)
                if todo:
                    await _require_engine()
                    tally.removed += await _erase(ctx.job_id, project, todo)
                    tally.repaired += len(todo)
                    await _send(sender, ctx.job_id, todo, tally)
                await ctx.progress(tally.groups, None, 'groups', {'repaired': tally.repaired})
        finally:
            await sender.aclose()
    return JobResult(tally.counters(), with_errors=bool(tally.send_failed))
