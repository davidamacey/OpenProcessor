"""The job ``phone_marks_rule``: make every phone hear of the photos that changed side.

The feed applies the rules in force at every read (``feed``), so nothing hidden is ever sent; but a rule
changes what a phone may see without writing any row a trigger watches, so a photo that a new rule hides,
or that a deleted rule gives back, would reach a phone only by chance. This job moves the marks of those
photos (S10, chapter 16 INTERFACE section 5 item 7) and of their album members, in batches of
:data:`BATCH` photos, one transaction each. Three modes, in ``params['mode']``:

- ``rule``: after a rule write commits (``src/services/library/exclusions.py``), ``params['changes']``
  holds each rule's key and both versions of it (``old``, ``new``; ``None`` where there is none). The photos
  either version's view test covers are marked; an album a version names is marked too.
- ``reconcile``: the daily backstop (S11, ``op.periodic.phone_marks_reconcile``): every photo an enabled
  hide-level rule covers now, so a table the marking triggers read only at read time
  (``src/db/phone_marks.READ_TIME_ONLY``) cannot leave a phone stale for more than a day.
- ``stack``: a near-duplicate run that turned current (``params['run_id']``, ``params['previous_run_id']``):
  the photos whose stack it changed, which no trigger sees (the B16 change note of 2 December).

A version's test is the library's own view rule for that rule alone (``view_clauses`` over
``ExclusionSql``, failing closed on unprocessed photos for a person rule), so the job and the feed never
disagree about what a rule covers. Re-running a batch only moves marks again: a killed job resumes safely.
"""

from __future__ import annotations

import logging
import uuid
from typing import TYPE_CHECKING, Any, Final

from sqlalchemy import text

from src.core.exceptions import RequestRejectedError
from src.db.queries.item_filter.scope import Binder
from src.db.queries.library_filter.exclusions import RULES_SQL, ExclusionSql, active_rule
from src.db.repos import phone_sync
from src.db.session import async_session_factory, project_tx
from src.domain.library_visibility import PERSON_RULE, VIEW_LEVELS, ActiveRule, view_clauses
from src.services.jobs.bound import bound_job_project
from src.services.jobs.service import start_job
from src.services.library import query


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.queries.library_filter.objects import LibraryScope
    from src.tasks.runtime.context import JobContext

logger = logging.getLogger(__name__)

KIND: Final = 'phone_marks_rule'
BATCH: Final = 5_000
"""Photos marked per transaction."""
MODE_RULE: Final = 'rule'
MODE_RECONCILE: Final = 'reconcile'
MODE_STACK: Final = 'stack'
_PREFIX: Final = 'pm'
_VERSION_FIELDS: Final = ('rule_key', 'subject_kind', 'subject', 'level', 'enabled', 'entity_id')


def rule_version(row: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """A rule row (``exclusions.RULES_SQL``) as one version of a change: what its test needs, JSON."""
    if row is None:
        return None
    version = {f: row.get(f) for f in _VERSION_FIELDS}
    version['rule_key'] = int(row['rule_key'])
    version['enabled'] = bool(version['enabled'])
    version['entity_id'] = None if row.get('entity_id') is None else str(row['entity_id'])
    return version


def change(rule_id: uuid.UUID | str, old: Mapping[str, Any] | None) -> dict[str, Any]:
    """One rule write: the rule's id and the version it had before (``None`` for a new rule). The job
    reads the version it has now (none once deleted) when it runs: a later write starts its own job."""
    return {'rule_id': str(rule_id), 'old': rule_version(old)}


async def start_rule_marks(
    session: AsyncSession, project: uuid.UUID, changes: Sequence[Mapping[str, Any]]
) -> None:
    """Start the job for rule writes that have committed (``session`` has no transaction open). A job
    that cannot be queued is logged, not raised: the rule is saved and the feed applies it at every read;
    the daily reconcile marks what an enabled rule covers."""
    if not changes:
        return
    try:
        await start_job(
            session, KIND, project, params={'mode': MODE_RULE, 'changes': list(changes)}
        )
    except RequestRejectedError as exc:
        logger.warning('phone_marks_rule not queued project=%s: %s', project, exc.detail)


async def start_stack_marks(
    project: uuid.UUID, run_id: uuid.UUID, previous_run_id: uuid.UUID | None
) -> None:
    """Start the job for an image-level near-duplicate run that has turned current (committed), in a
    library: a workspace has no phone."""
    params = {
        'mode': MODE_STACK,
        'run_id': str(run_id),
        'previous_run_id': None if previous_run_id is None else str(previous_run_id),
    }
    async with async_session_factory()() as session:
        async with project_tx(session, project):
            library = await phone_sync.is_library(session, project)
        if not library:
            return
        try:
            await start_job(
                session, KIND, project, params=params, idempotency_key=f'{KIND}:stack:{run_id}'
            )
        except RequestRejectedError as exc:
            logger.warning('phone stack marks not queued project=%s: %s', project, exc.detail)


# --- the job ----------------------------------------------------------------------------------------------


async def run_job(ctx: JobContext) -> dict[str, Any]:
    """``phone_marks_rule``: the photos of ``params`` marked; counts only in the answer."""
    mode = str(ctx.params.get('mode', ''))
    async with bound_job_project(ctx) as project:
        if mode == MODE_STACK:
            previous = ctx.params.get('previous_run_id')
            return {
                'marked': await mark_stack(
                    project,
                    uuid.UUID(str(ctx.params['run_id'])),
                    None if previous is None else uuid.UUID(str(previous)),
                )
            }
        if mode == MODE_RECONCILE:
            return {'marked': await mark_covered(project, None)}
        if mode == MODE_RULE:
            return {'marked': await mark_covered(project, list(ctx.params.get('changes') or []))}
    msg = f'phone_marks_rule: unknown mode {mode!r}'
    raise ValueError(msg)


def _versions(changes: Sequence[Mapping[str, Any]]) -> list[tuple[int, Mapping[str, Any]]]:
    """Every version of the changes (``old`` and ``new``) whose rule takes photos out of the views."""
    out = []
    for item in changes:
        for side in ('old', 'new'):
            version = item.get(side)
            if version and version.get('enabled') and version.get('level') in VIEW_LEVELS:
                out.append((int(version['rule_key']), version))
    return out


async def _with_current(
    session: AsyncSession, project: uuid.UUID, changes: Sequence[Mapping[str, Any]]
) -> list[dict[str, Any]]:
    """The changes with the version each rule has now (``new``), read in one statement."""
    found = await session.execute(text(RULES_SQL), {'project': project})
    now = {str(r['rule_id']): dict(r) for r in found.mappings()}
    return [{**c, 'new': rule_version(now.get(str(c['rule_id'])))} for c in changes]


def _albums(changes: Sequence[Mapping[str, Any]]) -> set[int]:
    """The albums a hide-level version names (they leave or re-enter the phone's album list)."""
    return {
        int(v['subject']['entity_key'])
        for _key, v in _versions(changes)
        if v.get('subject_kind') == 'album' and v.get('subject', {}).get('entity_key') is not None
    }


async def _scope(
    session: AsyncSession, project: uuid.UUID, versions: Sequence[tuple[int, Mapping[str, Any]]]
) -> LibraryScope:
    persons = sorted(
        {
            str(v['entity_id'])
            for _k, v in versions
            if v['subject_kind'] == PERSON_RULE and v['entity_id']
        }
    )
    classes = sorted(
        {str(v['subject']['class_name']) for _k, v in versions if v['subject_kind'] == 'class'}
    )
    return await query.library_scope(session, project, class_names=classes, persons=persons)


def rule_tests(
    scope: LibraryScope, rules: Sequence[ActiveRule]
) -> tuple[list[str], dict[str, Any]]:
    """The tests over ``photo_state s`` TRUE for a photo one of ``rules`` keeps out of the views: the
    negation of each rule's own view clauses, with their bound values."""
    b = Binder(prefix=_PREFIX)
    tests = [
        f'NOT ({clause})'
        for rule in rules
        for clause in view_clauses([rule], ExclusionSql(scope, b))
    ]
    return tests, b.params


async def mark_covered(project: uuid.UUID, changes: Sequence[Mapping[str, Any]] | None) -> int:
    """Mark every photo the versions of ``changes`` cover (``None``: every enabled hide-level rule of the
    library now), and the albums they name; the photos marked."""
    async with async_session_factory()() as session, project_tx(session, project):
        if changes is None:
            scope = await query.library_scope(session, project)
            rules = [r for r in scope.exclusion_rules if r.level in VIEW_LEVELS]
            albums = {int(r.subject['entity_key']) for r in rules if r.subject_kind == 'album'}
        else:
            complete = await _with_current(session, project, changes)
            versions = _versions(complete)
            scope = await _scope(session, project, versions)
            rules = [active_rule(dict(v), scope.person_keys) for _key, v in versions]
            albums = _albums(complete)
        tests, params = rule_tests(scope, rules)
        for album in sorted(albums):
            await phone_sync.mark_album(session, project, album)
    return await _walk(project, tests, params)


async def _walk(project: uuid.UUID, tests: Sequence[str], params: dict[str, Any]) -> int:
    if not tests:
        return 0
    marked, after = 0, 0
    while True:
        async with async_session_factory()() as session, project_tx(session, project):
            keys = await phone_sync.covered_keys(session, project, tests, params, after, BATCH)
            await phone_sync.mark_photos(session, project, keys)
        marked += len(keys)
        if len(keys) < BATCH:
            return marked
        after = keys[-1]


async def mark_stack(project: uuid.UUID, run_id: uuid.UUID, previous: uuid.UUID | None) -> int:
    """Mark the photos whose stack the run changed against the run it replaced; the photos marked."""
    async with async_session_factory()() as session, project_tx(session, project):
        keys = await phone_sync.stack_changes(session, run_id, previous)
    for start in range(0, len(keys), BATCH):
        async with async_session_factory()() as session, project_tx(session, project):
            await phone_sync.mark_photos(session, project, keys[start : start + BATCH])
    return len(keys)


__all__ = [
    'BATCH',
    'KIND',
    'change',
    'mark_covered',
    'mark_stack',
    'rule_tests',
    'rule_version',
    'run_job',
    'start_rule_marks',
    'start_stack_marks',
]
