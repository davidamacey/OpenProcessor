"""The run of rules with actions: the next photos that reached each enabled rule's trigger, acted on once.

``run_automation_job`` (job kind ``library_automation``, one at a time per library by its exclusive group) is started
by the five-minute tick (:mod:`src.services.periodic.library_automation`). For each enabled rule it reads a window of
at most :data:`~src.domain.automations.WINDOW_KEYS` keys after the rule's cursor (``automation_cursors``): the
photos in the order their transactions wrote them, below the oldest transaction still running (so a photo whose
ingest commits late is not passed), up to the first whose trigger stage is still open (so a settled prefix is never
read again), or the ``face_confirmed`` claims after the cursor in the same order. Of those photos each action acts on the ones that pass
:func:`~src.db.repos.automation_runs.candidate_statement`: the rule's filter through the one list builder, the rules
that keep a photo out of anything the library makes, the trigger's state, the lock of the action (a person's earlier
decision on the same thing), no item in the frozen holdout, not trashed, and no ``automation_runs`` row for this rule
and action.

The write path is the gallery's own. Per chunk of at most 1,000 photos, in ONE transaction: the entity (album or
keyword) and the photos are locked, the candidate test is read again under the locks, the ``automation_runs`` rows
are inserted (the primary key is the "acted once"), the claims are written by the writer the person's own act uses
(``album_members.builder_for``, ``keywords.tag_builder_for``, ``annotations.write_photo_chunk``) and the one
operation of the run (kind ``automation_run``) is saved as written. A kill between chunks leaves every finished
chunk whole, and the next run reads from the same cursor and acts on what is left. The cursor moves after the
window is done. The undo is the gallery's claim walk of that operation; the ``automation_runs`` rows stay, so the
rule never acts on those photos again. An undo while the run goes on stops it first: each chunk after the first locks
the operation's row before anything else and writes nothing once the undo has marked it ``undoing``, so the walk
withdraws every chunk the run wrote and no chunk lands after it. The photos of the window the run had not reached
are left alone by that action (the window counts as done, as for a run that ended and was undone).
"""

from __future__ import annotations

import itertools
import logging
import uuid
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Final

from src.core.exceptions import RequestRejectedError
from src.db.queries.item_filter.scope import Binder
from src.db.queries.library_filter.exclusions import ExclusionSql, rules_of
from src.db.repos import (
    automation_runs as repo,
    config as config_repo,
    library_albums as albums_repo,
)
from src.db.repos.entities import lock_entities
from src.db.repos.photo_locks import lock_photos
from src.db.repos.records import (
    lock_label_operation_status,
    new_label_operation_id,
    save_label_operation,
)
from src.db.session import async_session_factory, project_tx
from src.domain.automations import (
    LEDGER_KIND_OF_TRIGGER,
    WINDOW_KEYS,
    Action,
    AutomationError,
    parse_actions,
)
from src.domain.library_filter import LibraryFilterSpec
from src.domain.library_operations import AUTOMATION_RUN, rule_writer
from src.domain.library_visibility import created_clauses
from src.services.jobs.bound import bound_job_project
from src.services.library import album_members, albums, annotations as photo_acts, query
from src.services.library.metadata import keywords
from src.services.record import human
from src.services.sharing import audience
from src.utils.timeutil import now_iso


if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.queries.library_filter import LibraryScope
    from src.tasks.runtime.context import JobContext

_LOG = logging.getLogger(__name__)
KIND: Final = 'library_automation'
CHUNK: Final = human.CHUNK
ENTITY_PARAM: Final = 'ar_entity'


@dataclass(frozen=True)
class Eligibility:
    """The conjuncts of a rule's filter over ``photo_state s`` and their bound values: the one list builder's
    (the project, the default list, the filter's tests, the view rules) and the rules that keep a photo out of a
    created output."""

    where: tuple[str, ...]
    params: dict[str, Any]


async def eligibility(
    session: AsyncSession, project: uuid.UUID, rule: dict[str, Any]
) -> Eligibility:
    """The eligibility of ``rule`` (a checked plain rule) as the library's rules stand now; the session is inside
    ``project_tx``.

    Raises:
        ValueError: the rule holds a meaning search, or a field the library no longer serves.
    """
    return eligibility_in(await query.library_scope(session, project, rules=[rule]), rule)


def eligibility_in(scope: LibraryScope, rule: dict[str, Any]) -> Eligibility:
    """The eligibility of ``rule`` in a library scope read already.

    Raises:
        ValueError: the rule holds a meaning search, or a field the library no longer serves.
    """
    built = query.build(scope, query.ListSpec(LibraryFilterSpec(), rule=rule), prefix='ar')
    b = Binder(prefix='xc')
    created = created_clauses(rules_of(scope), ExclusionSql(scope, b))
    return Eligibility((*built.where, *created), {**built.params, **b.params})


@dataclass(frozen=True)
class Window:
    """The keys one run reads for a rule and where its cursor goes when they are done."""

    keys: list[int]
    """Photo keys, ascending (the chunks are cut from it)."""
    read: int
    """Rows read to make it (photos, or claims)."""
    next_after: repo.Cursor


SETTLED: Final = frozenset({'done', 'failed', 'skipped'})
"""Ledger states a trigger's stage has left for good: a photo whose row is missing or ``pending`` holds the
cursor (its stage has not run yet), a ``failed`` or ``skipped`` one is passed and never fires."""


async def window_of(
    session: AsyncSession, project: uuid.UUID, trigger: str, after: repo.Cursor
) -> Window:
    """At most :data:`WINDOW_KEYS` photos after the cursor in ``(xid, key)`` order below the oldest running
    transaction, cut before the first photo whose trigger stage has not settled (no ledger row of its kind yet,
    or a ``pending`` one); for ``person_confirmed`` the photos of the ``face_confirmed`` claims after it."""
    if trigger == 'person_confirmed':
        claims = await repo.confirmed_after(session, project, after, WINDOW_KEYS)
        last = (claims[-1][0], claims[-1][1]) if claims else after
        return Window(sorted({p for _x, _c, p in claims}), len(claims), last)
    ledger = LEDGER_KIND_OF_TRIGGER.get(trigger)
    if ledger is None:
        rows = await repo.keys_after(session, project, after, WINDOW_KEYS)
        return Window(sorted(k for _x, k in rows), len(rows), rows[-1] if rows else after)
    states = await repo.ledger_after(session, project, ledger, after, WINDOW_KEYS)
    settled = list(itertools.takewhile(lambda r: r[2] in SETTLED, states))
    last = (settled[-1][0], settled[-1][1]) if settled else after
    return Window(sorted(k for _x, k, _state in settled), len(states), last)


@dataclass
class RuleSummary:
    rule_id: str
    read: int = 0
    acted: int = 0
    refused: list[str] = field(default_factory=list)


@dataclass
class _Target:
    """What an action writes to: its entity key (``None`` for a keyword not created yet) and its name."""

    entity_key: int | None
    name: str | None
    told: audience.Audience | None = None
    """For an album that is shared: the people told of the photos added (read once for the run)."""


async def _target(project: uuid.UUID, action: Action) -> _Target:
    """Resolve the album or keyword of an action without creating anything.

    Raises:
        RequestRejectedError: the album is gone (404).
    """
    if action.kind == 'add_to_album':
        async with async_session_factory()() as session, project_tx(session, project):
            row = await albums.album_row(session, project, str(action.album_id))
        return _Target(row.entity_key, row.name, await audience.of_album(project, row.entity_key))
    if action.kind == 'add_keyword':
        found = await keywords.find_path(project, str(action.keyword))
        return _Target(None if found is None else found.entity_key, action.keyword)
    return _Target(None, None)


@dataclass
class _Chunk:
    """What one chunk of one action did, and the operation it belongs to."""

    op_id: uuid.UUID | None
    n: int = 0
    stopped: bool = False
    """A person undid the run while it went on: it writes no further chunk."""


async def _still_running(session: AsyncSession, project: uuid.UUID, op_id: uuid.UUID) -> bool:
    """Whether the run's operation may take another chunk: its row, locked first (rank 1, the order of the undo,
    which marks it ``undoing`` under the same lock), is not being undone or undone."""
    return await lock_label_operation_status(session, project, op_id) not in (
        None,
        'undoing',
        'undone',
    )


def _params(doc: config_repo.ConfigDoc, action: Action, target: _Target, n: int) -> dict[str, Any]:
    return {
        'rule_id': str(doc.id),
        'rule_title': doc.body.get('title', ''),
        'action_id': action.action_id,
        'action': action.kind,
        'target': target.name,
        'n_photos': n,
    }


async def _claims(
    session: AsyncSession,
    project: uuid.UUID,
    action: Action,
    target: _Target,
    keys: list[int],
    op_id: uuid.UUID,
) -> None:
    """Write the claims of ``keys`` through the writer the person's own act uses, in the caller's transaction."""
    entity_key = target.entity_key
    if action.kind == 'add_to_album':
        assert entity_key is not None  # resolved before the chunk
        last = await albums_repo.end_position(session, entity_key, 'last')
        build = await album_members.builder_for(
            entity_key, 'add', keys, 0.0 if last is None else float(last), target.told
        )(session, str(op_id))
        await human.write_gallery_chunk(
            session, project, human.GallerySubjects(tuple(keys), (entity_key,)), build
        )
    elif action.kind == 'add_keyword':
        assert entity_key is not None
        build = await keywords.tag_builder_for(keys, [entity_key], [])(session, str(op_id))
        await human.write_gallery_chunk(
            session, project, human.GallerySubjects(tuple(keys), (entity_key,)), build
        )
    else:
        field_name = 'favourite' if action.kind == 'set_favourite' else 'archived'
        act = photo_acts.annotate_of({field_name: True})
        await photo_acts.write_photo_chunk(session, project, act, keys, op_id)


async def _act_on_slice(
    project: uuid.UUID,
    doc: config_repo.ConfigDoc,
    trigger: str,
    action: Action,
    target: _Target,
    elig: Eligibility,
    slice_keys: list[int],
    run: _Chunk,
) -> _Target:
    """One chunk of one action. The candidates are read, then (inside the chunk's transaction and under the locks of
    the entity and the photos) read again, so a photo that was trashed, excluded or decided meanwhile is left out."""
    sql = repo.candidate_statement(
        elig.where,
        trigger=trigger,
        action=action.kind,
        entity_param=ENTITY_PARAM if target.entity_key is not None else None,
    )

    def params(keys: Sequence[int], entity: int | None) -> dict[str, Any]:
        found = {
            **elig.params,
            'keys': sorted(keys),
            'lim': CHUNK,
            'rule': str(doc.id),
            'action_id': action.action_id,
        }
        if entity is not None:
            found[ENTITY_PARAM] = entity
        return found

    async with async_session_factory()() as session, project_tx(session, project):
        first = await repo.candidates(session, sql, params(slice_keys, target.entity_key))
    if not first:
        return target
    if action.kind == 'add_keyword' and target.entity_key is None:
        made = await keywords.ensure_path(project, str(action.keyword))
        target = _Target(made.entity_key, target.name)
        sql = repo.candidate_statement(
            elig.where, trigger=trigger, action=action.kind, entity_param=ENTITY_PARAM
        )
    async with async_session_factory()() as session, project_tx(session, project):
        if run.op_id is not None and not await _still_running(session, project, run.op_id):
            run.stopped = True
            return target
        if target.entity_key is not None:
            await lock_entities(session, [target.entity_key])
        await lock_photos(session, first)
        keys = await repo.candidates(session, sql, params(first, target.entity_key))
        if not keys:
            return target
        op_id = run.op_id or await new_label_operation_id(session)
        recorded = await repo.record_runs(
            session,
            project,
            rule=doc.id,
            action_id=action.action_id,
            action=action.kind,
            op=op_id,
            keys=keys,
        )
        if not recorded:
            return target
        if run.op_id is None:
            await human.open_operation(
                session,
                project,
                kind=AUTOMATION_RUN,
                created_by=rule_writer(str(doc.id)),
                params=_params(doc, action, target, 0),
                op_id=op_id,
            )
        await _claims(session, project, action, target, recorded, op_id)
        total = run.n + len(recorded)
        await save_label_operation(
            session,
            project,
            op_id,
            status='written',
            params={**_params(doc, action, target, total), 'finished_at': now_iso()},
        )
    run.op_id = op_id
    run.n += len(recorded)
    return target


async def _run_action(
    project: uuid.UUID,
    doc: config_repo.ConfigDoc,
    trigger: str,
    action: Action,
    elig: Eligibility,
    keys: list[int],
    cancelled: Callable[[], bool],
) -> int:
    """One action over the window, a chunk at a time, as one operation; the photos it acted on."""
    target = await _target(project, action)
    run = _Chunk(None)
    for start in range(0, len(keys), CHUNK):
        if cancelled() or run.stopped:
            break
        target = await _act_on_slice(
            project, doc, trigger, action, target, elig, keys[start : start + CHUNK], run
        )
    return run.n


async def _run_rule(
    project: uuid.UUID, doc: config_repo.ConfigDoc, cancelled: Callable[[], bool]
) -> RuleSummary:
    summary = RuleSummary(str(doc.id))
    trigger = str(doc.body.get('trigger', {}).get('kind'))
    try:
        actions = parse_actions(doc.body.get('actions', []))
    except AutomationError as exc:
        summary.refused.append(str(exc))
        return summary
    async with async_session_factory()() as session, project_tx(session, project):
        after = await repo.read_cursor(session, doc.id, doc.revision)
        window = await window_of(session, project, trigger, after)
        elig = await eligibility(session, project, doc.body['filter']) if window.keys else None
    summary.read = window.read
    if elig is not None:
        for action in actions:
            try:
                summary.acted += await _run_action(
                    project, doc, trigger, action, elig, window.keys, cancelled
                )
            except RequestRejectedError as exc:
                summary.refused.append(f'{action.kind}: {exc.detail}')
    if cancelled():
        return summary
    if window.next_after != after:
        async with async_session_factory()() as session, project_tx(session, project):
            await repo.write_cursor(session, project, doc.id, doc.revision, window.next_after)
    return summary


async def run_project(
    project: uuid.UUID, cancelled: Callable[[], bool], *, only: uuid.UUID | None = None
) -> list[RuleSummary]:
    """Every enabled rule of the library (or the rule ``only``, when a person started it), one after the other; a
    rule that cannot run is reported and does not stop the others."""
    async with async_session_factory()() as session, project_tx(session, project):
        docs = await config_repo.list_configs(session, project_id=project, kind=KIND)
    out = []
    for doc in docs:
        if cancelled():
            break
        if doc.body.get('enabled') is not True or (only is not None and doc.id != only):
            continue
        try:
            out.append(await _run_rule(project, doc, cancelled))
        except ValueError as exc:  # a filter the library no longer serves: fail closed, say so
            _LOG.warning('automation_rule_refused', extra={'rule': str(doc.id), 'error': str(exc)})
            out.append(RuleSummary(str(doc.id), refused=[str(exc)]))
    return out


async def run_automation_job(ctx: JobContext) -> dict[str, Any]:
    """``library_automation``: run every enabled rule of the job's library once (the tick), or the one rule
    ``params.rule_id`` names (a person's run now)."""
    only = ctx.params.get('rule_id')
    async with bound_job_project(ctx) as project:
        rules = await run_project(
            project, ctx.cancelled, only=None if only is None else uuid.UUID(str(only))
        )
    return {
        'rules': len(rules),
        'acted': sum(r.acted for r in rules),
        'read': sum(r.read for r in rules),
        'refused': {r.rule_id: r.refused for r in rules if r.refused},
    }
