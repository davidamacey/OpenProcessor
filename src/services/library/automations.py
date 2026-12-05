"""Rules with actions: the documents (list, save, delete), the preview count and the runs of a rule.

A rule is the revisioned config document of kind ``library_automation``; its id is the document's id, which the
person's client numbers on the first ``PUT`` (a second ``PUT`` of the same id is the next revision). Nothing here
acts on a photo: :mod:`src.services.library.automation_run` does, and only through the gallery's own writers.

A save checks what the run would otherwise meet: the filter follows the served rule schema and holds no meaning
search, an ``add_to_album`` action names a live album that is not Favourites, an ``add_keyword`` action names a
keyword path, and every action has an id given here. The closed action list is the wire's own (a kind outside it is
a 422 before this module sees it).
"""

from __future__ import annotations

import datetime as dt
import logging
import uuid
from typing import TYPE_CHECKING, Any, Final

from pydantic import ValidationError
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError

from src.core.exceptions import RequestRejectedError
from src.db.queries.totals import scalar_in_budget
from src.db.repos import automation_runs as runs_repo, config as repo
from src.db.session import project_tx
from src.domain import automation_words as words
from src.domain.automations import (
    MAX_RULES,
    Action,
    AutomationError,
    album_uuid,
    assign_action_ids,
    parse_actions,
)
from src.domain.library_rules import RuleError, holds_meaning
from src.domain.list_totals import TOTAL_CAP
from src.domain.wire_ids import parse_dashed
from src.schemas.curation.config_common import JobRefWire
from src.schemas.curation.library_tidy import (
    MAX_AUTOMATION_ACTIONS,
    Automation,
    AutomationOption,
    AutomationPreview,
    AutomationRun,
    AutomationRuns,
    Automations,
)
from src.services.curation.list_cursor import CursorError, decode_cursor, encode_cursor
from src.services.jobs.service import rejection as job_rejection, start_job
from src.services.library import albums, automation_run, smart_albums
from src.services.library.metadata import keywords
from src.services.rejections import rejection


if TYPE_CHECKING:
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

_LOG = logging.getLogger(__name__)
KIND: Final = 'library_automation'
COUNT_BUDGET_MS: Final = 1500
"""The budget of a preview's count: over it the answer is "unknown", never a guess."""
_RULES_SORT: Final = 'library_automations'
_RUNS_SORT: Final = 'library_automation_runs'


def options() -> dict[str, Any]:
    """The closed lists with their words, as the list route serves them."""
    return {
        'triggers': [AutomationOption(kind=k, label=label) for k, label in words.trigger_options()],
        'actions': [
            AutomationOption(kind=k, label=label, needs=needs)
            for k, label, needs in words.action_options()
        ],
        'max_actions': MAX_AUTOMATION_ACTIONS,
    }


def _rule_id(rule_id: str) -> uuid.UUID:
    parsed = parse_dashed(rule_id)
    if parsed is None:
        raise rejection(404, 'not_found', words.NO_RULE)
    return parsed


def _wire(doc: repo.ConfigDoc) -> Automation:
    return Automation.model_validate({**doc.body, 'rule_id': str(doc.id), 'revision': doc.revision})


def _stored(
    body: Automation, plain: dict[str, Any], actions: list[dict[str, Any]]
) -> dict[str, Any]:
    return {
        'title': body.title,
        'enabled': body.enabled,
        'trigger': {'kind': body.trigger.kind},
        'filter': plain,
        'actions': actions,
    }


async def _checked_filter(
    session: AsyncSession, project: uuid.UUID, body: Automation
) -> dict[str, Any]:
    """The filter once it follows the served schema, its holiday names worked out and no meaning search in it.

    Raises:
        RuleError: the first fault, with its path (422 ``rule_invalid``).
    """
    plain = await smart_albums.checked_rule(session, project, body.filter, 'smart_album')
    if holds_meaning(plain):
        raise RuleError(words.MEANING_IN_FILTER, 'filter')
    return plain


async def _check_target(
    session: AsyncSession, project: uuid.UUID, action: dict[str, Any]
) -> dict[str, Any]:
    """The action with its album's canonical id, or its keyword path in the form the keyword tree keeps."""
    if action['kind'] == 'add_to_album':
        try:
            album = album_uuid(str(action['album_id']))
            if albums.is_favourites(project, album):
                raise rejection(422, 'validation_failed', words.FAVOURITES_ALBUM)
            await albums.album_row(session, project, album)
        except AutomationError as exc:
            raise rejection(422, 'validation_failed', str(exc)) from exc
        except RequestRejectedError as exc:
            if exc.status_code == 404:
                raise rejection(422, 'validation_failed', words.NO_ALBUM) from exc
            raise
        return {**action, 'album_id': album}
    if action['kind'] == 'add_keyword':
        path = keywords.SEPARATOR.join(
            ' '.join(part.split()) for part in keywords.split_path(str(action['keyword']))
        )
        return {**action, 'keyword': path}
    return action


async def _previous(
    session: AsyncSession, project: uuid.UUID, rid: uuid.UUID
) -> tuple[repo.ConfigDoc | None, dict[str, Action]]:
    doc = await repo.get_config_by_id(session, rid)
    if doc is None or doc.kind != KIND or doc.project_id != project:
        return None, {}
    return doc, {a.action_id: a for a in parse_actions(doc.body.get('actions', []))}


async def put_automation(
    session: AsyncSession, project: uuid.UUID, rule_id: str, body: Automation
) -> Automation:
    """Save the rule as its next revision, or create it under the id the caller named.

    Raises:
        RuleError: the filter does not follow the served schema (422 ``rule_invalid``).
        RequestRejectedError: an action that cannot be saved (422), a library at its rule limit (409), an id that
            belongs to something else or a rule saved by another request meanwhile (409).
    """
    rid = _rule_id(rule_id)
    plain = await _checked_filter(session, project, body)
    async with project_tx(session, project):
        existing, previous = await _previous(session, project, rid)
        actions = [await _check_target(session, project, a.model_dump()) for a in body.actions]
        try:
            given = assign_action_ids(actions, previous)
        except AutomationError as exc:
            raise rejection(422, 'validation_failed', str(exc)) from exc
        stored = _stored(body, plain, given)
        try:
            if existing is None:
                if (
                    len(await repo.list_configs(session, project_id=project, kind=KIND))
                    >= MAX_RULES
                ):
                    raise rejection(409, 'name_conflict', words.TOO_MANY_RULES.format(n=MAX_RULES))
                saved = await repo.save_config(
                    session, project_id=project, kind=KIND, name=str(rid), body=stored,
                    expected_revision=None, config_id=rid,
                )  # fmt: skip
            else:
                saved = await repo.save_config(
                    session, project_id=project, kind=KIND, name=existing.name, body=stored,
                    expected_revision=existing.current_revision,
                )  # fmt: skip
        except repo.RevisionConflictError as exc:
            raise rejection(409, 'revision_conflict', words.RULE_CHANGED) from exc
        except IntegrityError as exc:  # the id is another library's, or two creates of it raced
            raise rejection(409, 'name_conflict', words.RULE_ID_TAKEN) from exc
    return _wire(saved)


async def delete_automation(session: AsyncSession, project: uuid.UUID, rule_id: str) -> None:
    """Delete the rule; what it did stays done, and its runs stay in the operations list to undo.

    Raises:
        RequestRejectedError: no such rule (404), or one changed meanwhile (409).
    """
    rid = _rule_id(rule_id)
    async with project_tx(session, project):
        existing, _ = await _previous(session, project, rid)
        if existing is None:
            raise rejection(404, 'not_found', words.NO_RULE)
        try:
            await repo.delete_config(
                session, project_id=project, kind=KIND, name=existing.name,
                expected_revision=existing.current_revision,
            )  # fmt: skip
        except repo.RevisionConflictError as exc:
            raise rejection(409, 'revision_conflict', words.RULE_CHANGED) from exc


def _after(cursor: str | None, sort_id: str) -> tuple[str, str] | None:
    if cursor is None:
        return None
    found = decode_cursor(cursor, sort_id=sort_id)
    if len(found) != 2 or not all(isinstance(v, str) for v in found):
        msg = 'cursor is not one this list served'
        raise CursorError(msg)
    return found[0], found[1]


async def list_automations(
    session: AsyncSession, project: uuid.UUID, *, cursor: str | None, limit: int
) -> Automations:
    """The rules, oldest first, with the closed lists. A library holds at most :data:`MAX_RULES`, so the whole set
    is read and cut at the cursor.

    Raises:
        CursorError: the cursor is garbage or belongs to another list (400).
    """
    after = _after(cursor, _RULES_SORT)
    async with project_tx(session, project):
        docs = await repo.list_configs(session, project_id=project, kind=KIND)
    ordered = sorted(docs, key=lambda d: (d.created_at.isoformat(), str(d.id)))
    if after is not None:
        ordered = [d for d in ordered if (d.created_at.isoformat(), str(d.id)) > after]
    page = ordered[:limit]
    rows: list[Automation] = []
    for doc in page:
        try:
            rows.append(_wire(doc))
        except ValidationError:
            _LOG.warning('automation_document_unreadable', extra={'rule': str(doc.id)})
    more = len(ordered) > limit
    return Automations(
        automations=rows,
        next_cursor=(
            encode_cursor(_RULES_SORT, [page[-1].created_at.isoformat(), str(page[-1].id)])
            if more
            else None
        ),
        total=len(docs),
        **options(),
    )


async def _resolved_actions(
    session: AsyncSession, project: uuid.UUID, rid: uuid.UUID, body: Automation
) -> list[tuple[Action, int | None]]:
    """The actions of a preview as the run would see them: an id the rule already holds keeps it (so what it has
    acted on is left out), a new action has none; each with its entity key (an album, or a keyword that exists)."""
    _, previous = await _previous(session, project, rid)
    out: list[tuple[Action, int | None]] = []
    for position, action in enumerate(body.actions):
        checked = await _check_target(session, project, action.model_dump())
        known = previous.get(str(checked.get('action_id')))
        same = known is not None and (known.kind, known.album_id, known.keyword) == (
            checked['kind'], checked.get('album_id'), checked.get('keyword'),
        )  # fmt: skip
        action_id = str(checked['action_id']) if same else f'new:{position}'
        entity: int | None = None
        if checked['kind'] == 'add_to_album':
            entity = (await albums.album_row(session, project, str(checked['album_id']))).entity_key
        elif checked['kind'] == 'add_keyword':
            found = await keywords.find_path(project, str(checked['keyword']))
            entity = None if found is None else found.entity_key
        out.append(
            (
                Action(action_id, checked['kind'], checked.get('album_id'), checked.get('keyword')),
                entity,
            )
        )
    return out


def preview_branches(
    acting: Sequence[tuple[Action, int | None]],
) -> tuple[list[str], dict[str, Any]]:
    """One branch per action of a preview (its lock, and "not acted on yet" for an action the rule already holds)
    and the values the branches bind besides ``:rule``."""
    branches: list[str] = []
    params: dict[str, Any] = {}
    for i, (action, entity) in enumerate(acting):
        lock = runs_repo.lock_clause(action.kind, entity_param=f'pve{i}' if entity else None)
        if entity:
            params[f'pve{i}'] = entity
        if action.action_id.startswith('new:'):
            branches.append(lock)
        else:
            params[f'pva{i}'] = action.action_id
            branches.append(f'{lock} AND {runs_repo.not_acted_clause("rule", f"pva{i}")}')
    return branches, params


async def preview(
    session: AsyncSession, project: uuid.UUID, rule_id: str, body: Automation
) -> AutomationPreview:
    """How many photos the (unsaved) rule would act on now, counted to the list cap inside a budget: the photos
    that match its filter and have reached its trigger, are not kept out of anything the library makes, are not
    trashed, held out or decided by a person, and that at least one action has not acted on yet.

    Raises:
        RuleError: the filter does not follow the served schema (422 ``rule_invalid``).
        RequestRejectedError: an action that cannot be saved (422).
    """
    rid = _rule_id(rule_id)
    plain = await _checked_filter(session, project, body)
    async with project_tx(session, project):
        acting = await _resolved_actions(session, project, rid, body)
        elig = await automation_run.eligibility(session, project, plain)
        branches, bound = preview_branches(acting)
        params: dict[str, Any] = {**elig.params, **bound, 'cap': TOTAL_CAP + 1, 'rule': str(rid)}
        sql = runs_repo.preview_statement(elig.where, trigger=body.trigger.kind, branches=branches)
        n = await scalar_in_budget(session, text(sql), params, COUNT_BUDGET_MS)
    if n is None:
        return AutomationPreview(
            n_photos=0, n_photos_capped=False, n_photos_unknown=True,
            sentence=words.preview_sentence(0, capped=False, unknown=True),
        )  # fmt: skip
    count = min(int(n), TOTAL_CAP)
    capped = int(n) > TOTAL_CAP
    return AutomationPreview(
        n_photos=count, n_photos_capped=capped, n_photos_unknown=False,
        sentence=words.preview_sentence(count, capped=capped, unknown=False),
    )  # fmt: skip


async def list_runs(
    session: AsyncSession, project: uuid.UUID, rule_id: str, *, cursor: str | None, limit: int
) -> AutomationRuns:
    """The runs of a rule, newest first; each is one operation and its Undo is the library operations undo.

    Raises:
        CursorError: the cursor is garbage or belongs to another list (400).
        RequestRejectedError: no such rule (404).
    """
    rid = _rule_id(rule_id)
    raw = _after(cursor, _RUNS_SORT)
    after = None if raw is None else (dt.datetime.fromisoformat(raw[0]), uuid.UUID(raw[1]))
    async with project_tx(session, project):
        existing, _ = await _previous(session, project, rid)
        if existing is None:
            raise rejection(404, 'not_found', words.NO_RULE)
        found = await runs_repo.list_runs(session, project, rid, after=after, limit=limit + 1)
        total = await runs_repo.count_runs(session, project, rid)
    page = found[:limit]
    return AutomationRuns(
        runs=[
            AutomationRun(
                op_id=str(r.op_id),
                action_id=str(r.params.get('action_id', '')),
                action=r.params['action'],
                n_photos=int(r.params.get('n_photos', 0)),
                ran_at=r.created_at.isoformat(),
                undone=r.undone_at is not None,
                sentence=words.run_sentence(r.params),
            )
            for r in page
        ],
        next_cursor=(
            encode_cursor(_RUNS_SORT, [page[-1].created_at.isoformat(), str(page[-1].op_id)])
            if len(found) > limit
            else None
        ),
        total=total,
    )


async def start_run(session: AsyncSession, project: uuid.UUID, rule_id: str) -> JobRefWire:
    """``POST {L}/automations/{rule_id}/run``: start the run job for this rule now, through the same job kind and
    exclusive group as the five-minute tick, so one run at a time goes on in a library.

    Raises:
        RequestRejectedError: no such rule (404), the rule is off (422 ``validation_failed``), a run of the
            library's rules is going on (409 ``job_busy`` with the served sentence and the running job's id).
    """
    rid = _rule_id(rule_id)
    async with project_tx(session, project):
        existing, _ = await _previous(session, project, rid)
    if existing is None:
        raise rejection(404, 'not_found', words.NO_RULE)
    if existing.body.get('enabled') is not True:
        raise rejection(422, 'validation_failed', words.RULE_OFF)
    try:
        started = await start_job(
            session, automation_run.KIND, project, params={'rule_id': str(rid)}, requested_by='api'
        )
    except RequestRejectedError as exc:
        if exc.status_code != 409 or exc.detail.get('error') != 'job_busy':
            raise
        raise job_rejection(
            409, 'job_busy', words.RUN_BUSY, active_job_id=exc.detail.get('active_job_id')
        ) from exc
    return JobRefWire(
        kind=automation_run.KIND,
        kind_label=words.RUN_KIND_LABEL,
        id=str(started.job.id),
        label=words.run_now_label(str(existing.body.get('title', ''))),
    )
