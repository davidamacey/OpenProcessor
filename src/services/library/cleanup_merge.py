"""Keep the best, merge the rest: ``POST {L}/cleanup/merge`` (chapter 9, lane L-CU).

A merge acts on whole stacks of reason ``near_copy`` (the rules are :mod:`src.domain.cleanup`). Its
keeper is the stack's top among the photos the default list shows (``library_stacks.shown_tops``: the
person's pick, else the automatic top, else the representative), the same top the near-copy category
leaves out; its spares are the members that category lists. The keeper takes the spares' albums and
keywords (a person's edges and those read from the files), the favourite, the captions joined and an
agreed place, then the spares go to the trash; every claim carries the operation's id, so the
library's undo (``undo_gallery_operation``) withdraws exactly what the merge wrote and nothing a
person wrote later. It never calls keep-top: it carries what keep-top would drop.

A stack is skipped whole, with its reason, when two members are an edit and its original, a member is
in a trained model's set, in the frozen test holdout, when a spare holds a person's pick, or when another
transaction holds it. The model check reads the project's own models in the project transaction
(``kept.protected_keys``, which filters ``Model.project_id``) and the copies of the same photos in other
projects through ``kept.kept_elsewhere`` (one set read in its own deployment-wide transaction); both run
once per page to plan, and again for the stack once its locks are held. Each stack is one transaction: the gallery locks of the plan's
subjects (entities, then photos), the stack's ``near_dup_groups`` row ``FOR UPDATE SKIP LOCKED``
(https://www.postgresql.org/docs/18/sql-select.html#SQL-FOR-UPDATE-SHARE), the plan read again under
the locks, then one ``write_gallery_chunk``. More than :data:`INLINE_MAX_STACKS` stacks run as job
``library_cleanup_merge`` (one at a time per project), resumable from the last page it finished.

An operation is never left ``writing`` for good, so its undo always works for what was merged: the job
closes it with the partial tally when it is cancelled, fails or reaches its time limit (a killed worker
resumes it instead), and the request closes it in ``finally``. A request whose worker process dies cannot;
the inline walk stops taking stacks after :data:`INLINE_DEADLINE_S`, so an inline operation still
``writing`` after :data:`ABANDONED_AFTER` has no writer left (:func:`abandoned`) and its undo closes it
first (:func:`close_abandoned`).
"""

from __future__ import annotations

import asyncio
import datetime as dt
import time
import uuid
from collections import Counter
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from src.db.repos import (
    library_cleanup as repo,
    library_edited_copies as edits_repo,
    library_raw_pairs as raw_repo,
    library_stacks as stacks_repo,
)
from src.db.repos.photo_reads import pin_image_ids
from src.db.repos.records import save_label_operation
from src.db.session import async_session_factory, project_tx
from src.domain import cleanup as rules, edited_copies as edit_rule, raw_pairs as raw_rule
from src.domain.claim_builders_entity import member_added
from src.domain.claim_builders_library_meta import place_corrected, text_set
from src.domain.claim_builders_library_photo import favourite_set, trashed
from src.domain.cleanup_words import (
    SKIP_LABELS,
    job_sentence,
    merge_sentence,
    undo_changed_sentence,
)
from src.domain.library_filter import LibraryFilterSpec
from src.domain.wire_ids import parse_dashed, to_wire
from src.schemas.curation.library_tidy import (
    MAX_SKIPPED_LISTED,
    CleanupMergeRequest,
    CleanupMergeResult,
    CleanupSkippedStack,
)
from src.services.erasure import kept
from src.services.jobs.bound import bound_job_project
from src.services.jobs.service import start_job
from src.services.library import cleanup, query, timeline
from src.services.record.human import (
    LIBRARY_WRITER,
    GallerySubjects,
    lock_gallery,
    open_operation,
    undo_started,
    write_gallery_chunk,
)
from src.utils.timeutil import now_iso


if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.repos.library_operations import OperationListRow
    from src.db.repos.records import LabelOperationRow
    from src.domain.claims import ClaimDraft
    from src.services.library.query import BuiltList
    from src.tasks.runtime.context import JobContext

MERGE_KIND = 'cleanup_merge'
JOB_KIND = 'library_cleanup_merge'
INLINE_MAX_STACKS = 200
"""Stacks merged inside the request; more run as the job."""
PAGE = 200
"""Stacks read and planned together (one read of each kind per page)."""
DRY_RUN_PAGES = 5
"""Pages a dry run over every stack plans inside the request (1,000 stacks); past that it answers
``capped`` and its counts are "at least" (the capped-count rule of ``domain.list_totals``)."""
INLINE_DEADLINE_S = 300.0
"""The request's merge takes no further stack after this long; the rest is the person's next merge."""
ABANDONED_AFTER = dt.timedelta(seconds=INLINE_DEADLINE_S + 60)
"""An inline operation still ``writing`` this long after it opened has no writer left."""


@dataclass(frozen=True)
class _Lists:
    """The near-copy category's list (its spares) and the default list (the shown tops)."""

    run: uuid.UUID | None
    spares: BuiltList
    shown: BuiltList


async def _lists(session: AsyncSession, project: uuid.UUID) -> _Lists:
    spec = query.spec_of(cleanup.CATEGORY_FILTERS['near_copies'])
    scope = await timeline.scope_for(session, project, spec)
    spares = query.build(scope, query.ListSpec(timeline.defaulted(scope, spec)), prefix='sp')
    shown = query.build(scope, query.ListSpec(LibraryFilterSpec()), prefix='sh')
    return _Lists(scope.stack_run_id, spares, shown)


@dataclass(frozen=True)
class _Plan:
    group: repo.MergeGroup
    view: rules.StackView
    gains: rules.Gains
    skip: rules.SkipReason | None

    @property
    def keys(self) -> tuple[int, ...]:
        return tuple(sorted(self.group.members))


def _member(m: repo.Marks, collections: dict[int, frozenset[int]]) -> rules.Member:
    located = m.lat is not None and m.lon is not None
    return rules.Member(
        photo_key=m.photo_key,
        taken=m.taken,
        favourite=m.favourite,
        caption=m.caption,
        location=(m.lat, m.lon) if located and m.lat is not None and m.lon is not None else None,
        pick=m.pick,
        collections=collections.get(m.photo_key, frozenset()),
    )


def _groups_with_edits(
    groups: Sequence[repo.MergeGroup], pairs: Sequence[edits_repo.CandidatePair]
) -> set[uuid.UUID]:
    """The groups holding a photo and the photo it is an edit of (the edited-copy pass's tag rule)."""
    home = {k: g.group_id for g in groups for k in g.members}
    return {
        home[p.photo_key]
        for p in pairs
        if p.photo_key in home
        and home.get(p.other_key) == home[p.photo_key]
        and (
            edit_rule.is_edit_of(p.software, p.other_software, p.camera_model)
            or edit_rule.is_edit_of(p.other_software, p.software, p.camera_model)
        )
    }


def _groups_with_raw_pairs(
    groups: Sequence[repo.MergeGroup], facts: Mapping[int, raw_rule.Facts]
) -> set[uuid.UUID]:
    """The groups holding a camera RAW and its still of one shot (the RAW-pair rule's first three tests):
    one photo's two files, whatever the group's reason says."""
    return {
        g.group_id for g in groups if raw_rule.holds_pair(facts[k] for k in g.members if k in facts)
    }


async def _plans(
    session: AsyncSession, project: uuid.UUID, lists: _Lists, groups: Sequence[repo.MergeGroup]
) -> list[_Plan]:
    """The plan of each candidate stack that has a shown top and at least one listed spare."""
    candidates = [g for g in groups if rules.is_candidate(g.reason)]
    if not candidates:
        return []
    tops = await stacks_repo.shown_tops(
        session, [g.group_id for g in candidates], lists.shown.where, lists.shown.params
    )
    members = sorted({k for g in candidates for k in g.members})
    listed = await repo.keys_kept(
        session, project, members, lists.spares.where, lists.spares.params
    )
    marks = await repo.member_marks(session, project, members)
    collections = await repo.member_collections(session, project, members)
    protected = await kept.protected_keys(session, project, members)
    protected |= await kept.kept_elsewhere(project, members)
    edited = _groups_with_edits(
        candidates, await edits_repo.candidate_pairs(session, project, members)
    )
    paired = _groups_with_raw_pairs(candidates, await raw_repo.facts(session, project, members))
    plans = []
    for g in candidates:
        top = tops.get(g.group_id)
        if top is None or top.photo_key not in marks:
            continue
        spares = tuple(
            _member(marks[k], collections)
            for k in g.members
            if k in listed and k != top.photo_key and k in marks
        )
        if not spares:
            continue
        view = rules.StackView(g.has_holdout, _member(marks[top.photo_key], collections), spares)
        skip = rules.skip_reason(
            view,
            locked=False,
            protected=protected,
            holds_edit=g.group_id in edited,
            holds_raw_pair=g.group_id in paired,
        )
        plans.append(_Plan(g, view, rules.gains(view.keeper, spares), skip))
    return plans


@dataclass
class _Tally:
    n_stacks: int = 0
    n_trashed: int = 0
    n_photos: int = 0
    changes: Counter[str] = field(default_factory=Counter)
    n_skipped: int = 0
    skipped: list[dict[str, Any]] = field(default_factory=list)

    def merged(self, plan: _Plan) -> None:
        self.n_stacks += 1
        self.n_trashed += len(plan.view.spares)
        self.n_photos += len(plan.view.spares) + (1 if plan.gains.fields else 0)
        self.changes['trashed'] += len(plan.view.spares)
        for name in plan.gains.fields:
            self.changes[name] += 1

    def skip(self, lineage: uuid.UUID, reason: rules.SkipReason) -> None:
        self.n_skipped += 1
        if len(self.skipped) < MAX_SKIPPED_LISTED:
            self.skipped.append({'stack_id': to_wire(lineage), 'reason': reason})

    def to_json(self) -> dict[str, Any]:
        return {
            'n_stacks': self.n_stacks,
            'n_trashed': self.n_trashed,
            'n_photos': self.n_photos,
            'changes': dict(self.changes),
            'n_skipped': self.n_skipped,
            'skipped': self.skipped,
        }

    @classmethod
    def from_json(cls, data: dict[str, Any] | None) -> _Tally:
        if not data:
            return cls()
        return cls(
            int(data['n_stacks']),
            int(data['n_trashed']),
            int(data['n_photos']),
            Counter(data['changes']),
            int(data['n_skipped']),
            list(data['skipped']),
        )

    def result(
        self, *, dry_run: bool, op_id: str | None, job_id: str | None, capped: bool = False
    ) -> CleanupMergeResult:
        return CleanupMergeResult(
            dry_run=dry_run,
            n_photos=self.n_photos,
            changes=dict(self.changes),
            op_id=op_id,
            job_id=job_id,
            n_stacks=self.n_stacks,
            n_trashed=self.n_trashed,
            n_skipped=self.n_skipped,
            capped=capped,
            skipped=[
                CleanupSkippedStack(
                    stack_id=s['stack_id'],
                    reason=s['reason'],
                    reason_label=SKIP_LABELS[s['reason']],
                )
                for s in self.skipped
            ],
            sentence=merge_sentence(
                dry_run=dry_run,
                n_stacks=self.n_stacks,
                n_trashed=self.n_trashed,
                n_skipped=self.n_skipped,
                at_least=capped,
            ),
        )


def _lineages(stack_ids: Sequence[str]) -> list[uuid.UUID]:
    """The stacks' lineage ids; an id that is not one names no stack and is left out."""
    return sorted({parsed for wire in stack_ids if (parsed := parse_dashed(wire)) is not None})


async def _pages(
    project: uuid.UUID, lists: _Lists, params: dict[str, Any], after: Any
) -> AsyncIterator[tuple[list[repo.MergeGroup], Any]]:
    """The asked stacks, a page at a time, each page with the cursor that resumes after it."""
    run = lists.run
    if run is None:
        return
    named = params.get('stack_ids')
    while True:
        async with async_session_factory()() as session, project_tx(session, project):
            if named is not None:
                start = int(after or 0)
                chunk = [uuid.UUID(s) for s in named[start : start + PAGE]]
                nxt: Any = start + len(chunk)
            else:
                keyset = None if after is None else (int(after[0]), uuid.UUID(after[1]))
                rows = await repo.near_copy_groups(
                    session, project, run, lists.spares.where, lists.spares.params, keyset, PAGE
                )
                chunk = [lineage for _, lineage in rows]
                nxt = None if not rows else [rows[-1][0], str(rows[-1][1])]
            groups = await repo.groups_of_lineages(session, project, run, chunk)
        if not chunk:
            return
        yield groups, nxt
        after = nxt


def _drafts(plan: _Plan, photo_id: str, op: str) -> list[ClaimDraft]:
    keeper = plan.view.keeper.photo_key
    g = plan.gains
    drafts = [member_added(e, photo_key=keeper, photo_id=photo_id, op_id=op) for e in g.collections]
    if g.favourite:
        drafts.append(favourite_set(keeper, value=True, op_id=op))
    if g.caption is not None:
        drafts.append(text_set(keeper, caption=g.caption, op_id=op))
    if g.location is not None:
        drafts.append(place_corrected(keeper, lat=g.location[0], lon=g.location[1], op_id=op))
    drafts += [trashed(s.photo_key, op_id=op) for s in plan.view.spares]
    return drafts


async def _write_stack(
    project: uuid.UUID, lists: _Lists, planned: _Plan, op: str
) -> _Plan | rules.SkipReason | None:
    """One stack in one transaction: what it merged, why it was left whole, or ``None`` when nothing
    of it is left to merge."""
    subjects = GallerySubjects(planned.keys, tuple(sorted(planned.gains.collections)))
    async with async_session_factory()() as session, project_tx(session, project):
        if await undo_started(session, project, uuid.UUID(op)):
            return None
        await lock_gallery(session, project, subjects)
        if not await repo.lock_group(session, project, planned.group.group_id):
            return 'locked'
        again = await _plans(session, project, lists, [planned.group])
        if not again:
            return None
        plan = again[0]
        if plan.skip is not None:
            return plan.skip
        if not set(plan.gains.collections) <= set(planned.gains.collections):
            return 'locked'
        keeper = plan.view.keeper.photo_key
        photo_id = (await pin_image_ids(session, [keeper]))[keeper]
        drafts = _drafts(plan, photo_id, op)
        await write_gallery_chunk(session, project, subjects, lambda _seen: drafts)
    return plan


async def _walk(
    project: uuid.UUID,
    lists: _Lists,
    params: dict[str, Any],
    tally: _Tally,
    *,
    op: str | None,
    after: Any = None,
    ctx: JobContext | None = None,
    deadline: float | None = None,
    max_pages: int | None = None,
) -> bool:
    """Plan (and with ``op``, write) every asked stack from ``after``; ``False`` when a job was
    cancelled, the ``deadline`` (``time.monotonic``) passed, or a page past ``max_pages`` exists,
    before the end."""
    pages = 0
    async for groups, nxt in _pages(project, lists, params, after):
        if max_pages is not None and pages >= max_pages:
            return False
        pages += 1
        async with async_session_factory()() as session, project_tx(session, project):
            plans = await _plans(session, project, lists, groups)
        for planned in plans:
            reason: Any = planned.skip
            plan = planned
            if reason is None and op is not None:
                if deadline is not None and time.monotonic() > deadline:
                    return False
                outcome = await _write_stack(project, lists, planned, op)
                if outcome is None:
                    continue
                reason = outcome if isinstance(outcome, str) else None
                plan = outcome if isinstance(outcome, _Plan) else planned
            if reason is not None:
                tally.skip(plan.group.lineage_id, reason)
            else:
                tally.merged(plan)
        if ctx is not None:
            await ctx.checkpoint({'after': nxt, 'tally': tally.to_json()})
            await ctx.progress(tally.n_stacks, None, 'merging')
            if ctx.cancelled():
                return False
    return True


async def _close(project: uuid.UUID, op_id: uuid.UUID, tally: _Tally) -> None:
    async with async_session_factory()() as session, project_tx(session, project):
        if await undo_started(session, project, op_id):
            return
        await save_label_operation(
            session,
            project,
            op_id,
            status='written',
            params={**tally.to_json(), 'finished_at': now_iso()},
        )


async def _too_many(project: uuid.UUID, lists: _Lists, params: dict[str, Any]) -> bool:
    if params.get('stack_ids') is not None:
        return len(params['stack_ids']) > INLINE_MAX_STACKS
    if lists.run is None:
        return False
    async with async_session_factory()() as session, project_tx(session, project):
        rows = await repo.near_copy_groups(
            session,
            project,
            lists.run,
            lists.spares.where,
            lists.spares.params,
            None,
            INLINE_MAX_STACKS + 1,
        )
    return len(rows) > INLINE_MAX_STACKS


async def merge(project: uuid.UUID, body: CleanupMergeRequest) -> CleanupMergeResult:
    """``POST {L}/cleanup/merge``: a dry run counts; a merge of at most :data:`INLINE_MAX_STACKS`
    stacks is one operation written here, a larger one the job ``library_cleanup_merge``."""
    params: dict[str, Any] = (
        {'stack_ids': [str(x) for x in _lineages(body.stack_ids)]}
        if body.stack_ids is not None
        else {'all': True}
    )
    async with async_session_factory()() as session, project_tx(session, project):
        lists = await _lists(session, project)
    tally = _Tally()
    if body.dry_run:
        done = await _walk(project, lists, params, tally, op=None, max_pages=DRY_RUN_PAGES)
        return tally.result(dry_run=True, op_id=None, job_id=None, capped=not done)
    if await _too_many(project, lists, params):
        return await _start_job(project, params)
    async with async_session_factory()() as session, project_tx(session, project):
        op_id = await open_operation(
            session, project, kind=MERGE_KIND, created_by=LIBRARY_WRITER, params=params
        )
    try:
        await _walk(
            project,
            lists,
            params,
            tally,
            op=str(op_id),
            deadline=time.monotonic() + INLINE_DEADLINE_S,
        )
    finally:
        await _close(project, op_id, tally)
    return tally.result(dry_run=False, op_id=str(op_id), job_id=None)


async def _start_job(project: uuid.UUID, params: dict[str, Any]) -> CleanupMergeResult:
    """Open the operation and start the job in one transaction (``with_rows``)."""
    op_id = uuid.uuid4()

    async def open_row(inner: AsyncSession, job: Any) -> None:
        await open_operation(
            inner,
            project,
            kind=MERGE_KIND,
            created_by=LIBRARY_WRITER,
            params=params,
            op_id=op_id,
            job_id=job.id,
        )

    async with async_session_factory()() as session:
        started = await start_job(
            session,
            JOB_KIND,
            project,
            params={'op_id': str(op_id), **params},
            requested_by='api',
            with_rows=open_row,
        )
    tally = _Tally()
    answer = tally.result(dry_run=False, op_id=str(op_id), job_id=str(started.job.id))
    return answer.model_copy(update={'sentence': job_sentence()})


async def run_merge_job(ctx: JobContext) -> dict[str, Any]:
    """The body of job ``library_cleanup_merge``: merge from the saved cursor; a killed job resumes
    after the last page it finished, its counts carried in the cursor."""
    saved = ctx.resume_from or {}
    tally = _Tally.from_json(saved.get('tally'))
    op_id = uuid.UUID(str(ctx.params['op_id']))
    async with bound_job_project(ctx) as project:
        async with async_session_factory()() as session, project_tx(session, project):
            lists = await _lists(session, project)
        try:
            done = await _walk(
                project,
                lists,
                dict(ctx.params),
                tally,
                op=str(op_id),
                after=saved.get('after'),
                ctx=ctx,
            )
        except (Exception, asyncio.CancelledError):
            # A failure or the soft time limit ends the job for good: close with what was merged so its
            # undo works, then let the runtime write the failure. A killed worker never gets here; the
            # resumed job carries on.
            await _close(project, op_id, tally)
            raise
        await _close(project, op_id, tally)
    return {**tally.to_json(), 'complete': done}


UNDO_NAMED = 5
"""Stacks the undo's sentence names; a longer list ends "and more"."""


async def changed_after_sentence(project: uuid.UUID, op_id: uuid.UUID) -> str | None:
    """What the undo says when a person changed a merged stack after the merge, naming it; ``None`` when
    no one did. The undo withdraws only the merge's own claims, so those later changes stay."""
    async with async_session_factory()() as session, project_tx(session, project):
        names = await repo.changed_after(session, project, op_id, UNDO_NAMED + 1)
    if not names:
        return None
    return undo_changed_sentence(names[:UNDO_NAMED], more=len(names) > UNDO_NAMED)


def abandoned(row: LabelOperationRow | OperationListRow, now: dt.datetime) -> bool:
    """A request's merge whose worker died: no job, still ``writing``, past :data:`ABANDONED_AFTER`."""
    return (
        row.kind == MERGE_KIND
        and row.status == 'writing'
        and row.job_id is None
        and now - row.created_at > ABANDONED_AFTER
    )


async def close_abandoned(project: uuid.UUID, row: LabelOperationRow) -> None:
    """Close an :func:`abandoned` operation; its tally died with the request, so it says so."""
    async with async_session_factory()() as session, project_tx(session, project):
        await save_label_operation(
            session,
            project,
            row.id,
            status='written',
            params={**row.params, 'abandoned': True, 'finished_at': now_iso()},
        )


__all__ = [
    'INLINE_MAX_STACKS',
    'JOB_KIND',
    'MERGE_KIND',
    'abandoned',
    'changed_after_sentence',
    'close_abandoned',
    'merge',
    'run_merge_job',
]
