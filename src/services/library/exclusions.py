"""The exclusion rules of a library: the rules, what a rule would leave out, its coverage, the reset,
and the reads other services call so every surface honours the rules.

A rule (``exclusion_rules``) stores keys, never wire ids: a person or an album as
``{"entity_key": n}`` (a person's live key at the time; a later merge is followed on every read), a
class as ``{"class_name": s}``, the other kinds as their wire fields. It is served with the wire id
of the live person or of the album, a served ``subject_label`` and its counts. At most
:data:`RULES_MAX` rules per library. A change applies on the next request: every list reads the
enabled rules once (:func:`src.services.library.query.library_scope`) and ``query.build()`` applies
the view clauses; created outputs and send to project apply the created clauses
(:mod:`src.domain.library_visibility`).

Deleting a rule is one library operation (kind ``exclusion_rule_delete``) whose ``params`` hold the
rule's columns and the photos a person decided under it; its undo brings the rule back with the same
``rule_id`` and refolds those photos, so the decision claims, which name the ``rule_id``, apply again.
The delete locks those photos first (the photo writer's lock, rank 5, key order), so a refold of one
of them cannot write a decision row for a rule that is being deleted: it either finishes first (the
cascade then removes its row) or waits and finds the rule gone.
"""

from __future__ import annotations

import datetime as dt
import json
import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final, cast

from sqlalchemy import text

from src.config.faces import faces_enabled
from src.config.project_context import project_api_base
from src.db.queries.item_filter.scope import Binder
from src.db.queries.library_filter.exclusions import (
    ALBUM_KEY_SQL,
    AUDIT_SQL,
    DECIDED_PHOTOS_SQL,
    DELETE_ALL_RULES_SQL,
    DELETE_PERSON_RULES_SQL,
    DELETE_RULE_SQL,
    ENABLED_RULES_SQL,
    ENTITY_ID_SQL,
    ENTITY_NAMES_SQL,
    INSERT_RULE_SQL,
    RULE_COUNT_SQL,
    RULE_SQL,
    RULE_TALLIES_SQL,
    RULES_SQL,
    UPDATE_RULE_SQL,
    ExclusionSql,
    active_rule,
    rule_counts_sql,
    tests_sql,
)
from src.db.queries.totals import rows_in_budget
from src.db.repos import library_people_reads, settings as settings_repo
from src.db.repos.exclusion_rules import live_decision_photos, lock_rules
from src.db.repos.photo_locks import lock_photos
from src.db.repos.photo_state import store_photo_states
from src.db.repos.records import lock_label_operation_status, save_label_operation
from src.db.session import async_session_factory, project_tx
from src.domain.date_words import annual_words, day_words
from src.domain.library_operations import EXCLUSION_RULE_DELETE
from src.domain.library_visibility import PERSON_RULE, PLACE_RULE, ActiveRule, left_out_by_surface
from src.domain.location_policy import DEFAULT_LOCATION_POLICY
from src.domain.text_query import EMPTY, NEGATION_ONLY, text_query_fault
from src.domain.wire_ids import to_wire
from src.schemas.curation.library_curate import (
    SUBJECT_MODELS,
    AuditRow,
    ExclusionCoverage,
    ExclusionCreated,
    ExclusionPreview,
    ExclusionPreviewRequest,
    ExclusionResetRequest,
    ExclusionResetResponse,
    ExclusionRule,
    ExclusionRuleCreate,
    ExclusionRulePatch,
    ExclusionRules,
    ExclusionSubject,
)
from src.schemas.curation.library_organise import ExcludedBy, LibraryOpResponse
from src.services.curation.image_facts import face_thumbnail_url
from src.services.library import query
from src.services.library.exclusion_holiday import holiday_subject
from src.services.library.exclusion_identity import identity_note
from src.services.library.exclusion_words import EXCLUSION_OPTIONS
from src.services.phone import marks_job
from src.services.record.human import LIBRARY_WRITER, open_operation
from src.services.rejections import rejection


if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.queries.item_filter.scope import FilterScope
    from src.db.queries.library_filter import LibraryScope

RULES_MAX: Final = 200
RULE_COUNT_BUDGET_MS: Final = 2_000
"""The budget of the one statement that counts the rules of a rule route; over it the counts are
unknown (null on the wire), never a wait without bound."""
AUDIT_ROWS: Final = 20
"""The newest sweeps and nightly checks a coverage answer lists."""
UNNAMED_PERSON: Final = 'Unnamed person'
GONE_PERSON: Final = 'A person no longer in the library'
UNTITLED_ALBUM: Final = 'Untitled album'
GONE_ALBUM: Final = 'An album no longer in the library'
_WAITING: Final = 'Not yet checked for faces of {label}'
_FIRST_REVISION: Final = 1


class RuleNotFoundError(LookupError):
    """No rule of this library has that id (404)."""


# --- one read of the rules: the scope their tests run in, their wire subjects and labels ------------


@dataclass(frozen=True)
class _Rules:
    rows: list[dict[str, Any]]
    scope: LibraryScope
    active: dict[int, ActiveRule]
    subjects: dict[int, tuple[ExclusionSubject, str]]
    covers: dict[int, str]


async def _rows(session: AsyncSession, sql: str, params: Mapping[str, Any]) -> list[dict[str, Any]]:
    return [dict(r) for r in (await session.execute(text(sql), params)).mappings()]


async def _read(session: AsyncSession, project: uuid.UUID, rows: list[dict[str, Any]]) -> _Rules:
    """The scope the tests of ``rows`` run in (every class they name, every person resolved to the
    live end of its merge chain, the location policy when a rule names a box) and each rule's wire
    subject and label, in a fixed number of set reads."""
    persons = [str(r['entity_id']) for r in rows if _entity_of(r, PERSON_RULE)]
    scope = await query.library_scope(
        session,
        project,
        positions=False,
        class_names=sorted(
            {r['subject']['class_name'] for r in rows if r['subject_kind'] == 'class'}
        ),
        persons=persons,
    )
    live = await library_people_reads.live_persons(
        session, project, sorted({uuid.UUID(p) for p in persons})
    )
    albums = [int(r['subject']['entity_key']) for r in rows if _entity_of(r, 'album')]
    names = {
        int(k): n
        for k, n in (
            await session.execute(text(ENTITY_NAMES_SQL), {'keys': sorted(set(albums))})
        ).all()
    }
    subjects = {}
    covers = {}
    for r in rows:
        entity = None if r['entity_id'] is None else uuid.UUID(str(r['entity_id']))
        person = live.get(entity) if entity is not None else None
        subjects[int(r['rule_key'])] = _served(r, person, names)
        if person is not None and person.cover_face_id is not None and person.cover_key is not None:
            covers[int(r['rule_key'])] = face_thumbnail_url(
                project_api_base(), to_wire(person.cover_face_id), person.cover_key
            )
    active = {int(r['rule_key']): active_rule(r, scope.person_keys) for r in rows}
    return _Rules(rows, scope, active, subjects, covers)


def _entity_of(row: Mapping[str, Any], kind: str) -> bool:
    return row['subject_kind'] == kind and row['entity_id'] is not None


def _subject(kind: str, data: Mapping[str, Any]) -> ExclusionSubject:
    return cast('ExclusionSubject', SUBJECT_MODELS[kind].model_validate(data))


def _served(
    row: Mapping[str, Any],
    person: library_people_reads.PersonRow | None,
    album_names: Mapping[int, str | None],
) -> tuple[ExclusionSubject, str]:
    """The wire subject and the served label of one stored rule."""
    kind, stored = row['subject_kind'], row['subject']
    entity = '' if row['entity_id'] is None else str(row['entity_id'])
    if kind == PERSON_RULE:
        if person is None:
            return _subject(kind, {'person_id': entity}), GONE_PERSON
        return _subject(kind, {'person_id': str(person.person_id)}), person.name or UNNAMED_PERSON
    if kind == 'album':
        wire = _subject(kind, {'album_id': entity})
        if not entity:
            return wire, GONE_ALBUM
        return wire, album_names.get(int(stored['entity_key'])) or UNTITLED_ALBUM
    # a holiday's expanded days are not wire
    plain = {k: v for k, v in stored.items() if k != 'days'}
    return _subject(kind, plain), _LABELS[kind](stored)


def _day(value: str) -> str:
    return day_words(dt.date.fromisoformat(value[:10]))


def _annual_label(stored: Mapping[str, Any]) -> str:
    if stored.get('holiday') is not None:
        return str(stored['holiday'])
    words = f'{annual_words(int(stored["month"]), int(stored["day"]))} every year'
    span = int(stored.get('span_days', 0))
    return f'{words} and the {span} days after' if span else words


def _place_label(stored: Mapping[str, Any]) -> str:
    if stored.get('bbox') is not None:
        return 'An area on the map'
    if stored.get('locality') is not None:
        return f'Town {stored["locality"]}'
    if stored.get('admin1') is not None:
        return f'Region {stored["admin1"]} of {stored.get("country_code")}'
    return f'Country {stored["country_code"]}'


_LABELS: Final[dict[str, Callable[[Mapping[str, Any]], str]]] = {
    'class': lambda s: str(s['class_name']),
    'text': lambda s: f'Text "{s["text"]}"',
    'date_range': lambda s: f'{_day(s["from"])} to {_day(s["to"])}',
    'annual_date': _annual_label,
    'place': _place_label,
}
"""The served words of a subject that names no entity, by kind."""


async def _counts(
    session: AsyncSession, scope: FilterScope, rules: Sequence[ActiveRule]
) -> tuple[list[int | None], int | None]:
    """How many photos outside the trash each rule covers, and how many are not yet checked for
    faces: one statement, each rule counted from its own index (``rule_counts_sql``), read inside
    :data:`RULE_COUNT_BUDGET_MS`; ``None`` (unknown) for every count when it ran over.

    Raises:
        ValueError: a rule whose subject no longer reads (422 at the route)."""
    b = Binder(prefix='xr')
    statement = text(rule_counts_sql(rules, scope, b))
    found = await rows_in_budget(session, statement, b.params, RULE_COUNT_BUDGET_MS)
    if found is None:
        return [None] * len(rules), None
    values = [int(v) for v in found[0]]
    return list(values[:-1]), values[-1]


async def _wire(session: AsyncSession, project: uuid.UUID, rules: _Rules) -> list[ExclusionRule]:
    if not rules.rows:
        return []
    keys = [int(r['rule_key']) for r in rules.rows]
    covered, waiting = await _counts(session, rules.scope, [rules.active[k] for k in keys])
    tallies = {
        int(t.rule_key): (int(t.n_reviewed), int(t.n_candidates))
        for t in await session.execute(text(RULE_TALLIES_SQL), {'project': project, 'keys': keys})
    }
    out = []
    for r, n_covered in zip(rules.rows, covered, strict=True):
        key = int(r['rule_key'])
        subject, label = rules.subjects[key]
        out.append(
            ExclusionRule(
                rule_id=str(r['rule_id']),
                subject_kind=r['subject_kind'],
                subject=subject,
                subject_label=label,
                cover_url=rules.covers.get(key),
                level=r['level'],
                enabled=bool(r['enabled']),
                note=r['note'],
                n_excluded=n_covered,
                n_candidates=tallies.get(key, (0, 0))[1],
                n_waiting=waiting if r['subject_kind'] == PERSON_RULE else 0,
                revision=int(r['revision']),
                updated_at=r['updated_at'].isoformat(),
            )
        )
    return out


_TEXT_FAULTS = {
    EMPTY: 'the text has no word to match; type at least one word',
    NEGATION_ONLY: 'a text made only of -words would cover almost every photo; add a word to match',
}


_FACES_OFF_NOTE = (
    'Face detection is off in this deployment, so new photos are not checked for faces and stay '
    'out of view while a person rule exists. Turn face detection on to finish the wait.'
)


def _refused(exc: ValueError) -> Exception:
    return rejection(422, 'validation_failed', str(exc))


async def _one(session: AsyncSession, project: uuid.UUID, rule_id: str) -> dict[str, Any]:
    try:
        wanted = uuid.UUID(rule_id)
    except ValueError as exc:
        raise RuleNotFoundError(rule_id) from exc
    rows = await _rows(session, RULE_SQL, {'project': project, 'rule_id': wanted})
    if not rows:
        raise RuleNotFoundError(rule_id)
    return rows[0]


async def _answer(
    session: AsyncSession, project: uuid.UUID, rows: list[dict[str, Any]]
) -> list[ExclusionRule]:
    try:
        return await _wire(session, project, await _read(session, project, rows))
    except ValueError as exc:
        raise _refused(exc) from exc


# --- the routes -------------------------------------------------------------------------------------


async def list_rules(session: AsyncSession, project: uuid.UUID) -> ExclusionRules:
    """``GET {L}/exclusions``: every rule, oldest first, with its counts."""
    async with project_tx(session, project):
        rows = await _rows(session, RULES_SQL, {'project': project})
        return ExclusionRules(
            rules=await _answer(session, project, rows), options=EXCLUSION_OPTIONS
        )


async def get_rule(session: AsyncSession, project: uuid.UUID, rule_id: str) -> ExclusionRule:
    """``GET {L}/exclusions/{rule_id}``.

    Raises:
        RuleNotFoundError: no such rule (404)."""
    async with project_tx(session, project):
        (rule,) = await _answer(session, project, [await _one(session, project, rule_id)])
    return rule


async def _stored_subject(
    session: AsyncSession, project: uuid.UUID, request: ExclusionPreviewRequest
) -> dict[str, Any]:
    """The subject as a rule stores it: a person by the live end of its merge chain, an album by
    its key, the other kinds as given.

    Raises:
        RequestRejectedError: 422 for a person or album the library does not hold, 422
            ``validation_failed`` for a yearly date given by a holiday the library's place does not have (or
            with no holiday country set), 422 ``text_rule_invalid`` for a text with no word or made of negations only."""
    given = request.subject.model_dump(by_alias=True, exclude_none=True)
    kind = request.subject_kind
    if kind == PERSON_RULE:
        try:
            person = uuid.UUID(given['person_id'])
        except ValueError as exc:
            raise rejection(422, 'validation_failed', 'person_id is not a person id') from exc
        ends = await library_people_reads.person_end_keys(session, project, [person])
        if ends.get(person) is None:
            raise rejection(
                422, 'validation_failed', f'no person {given["person_id"]} in this library'
            )
        return {'entity_key': ends[person]}
    if kind == 'album':
        found = None
        try:
            found = (
                await session.execute(
                    text(ALBUM_KEY_SQL),
                    {'project': project, 'album_id': uuid.UUID(given['album_id'])},
                )
            ).scalar_one_or_none()
        except ValueError:
            found = None
        if found is None:
            raise rejection(
                422, 'validation_failed', f'no album {given["album_id"]} in this library'
            )
        return {'entity_key': int(found)}
    if kind == 'text' and (fault := text_query_fault(given['text'])) is not None:
        raise rejection(422, 'text_rule_invalid', _TEXT_FAULTS[fault])
    if kind == 'annual_date' and given.get('holiday') is not None:
        return await holiday_subject(session, project, given['holiday'])
    return given


def _row_of(
    rule_key: int | None, kind: str, stored: Mapping[str, Any], entity_id: Any
) -> dict[str, Any]:
    return {
        'rule_key': rule_key,
        'subject_kind': kind,
        'subject': stored,
        'entity_id': entity_id,
    }


async def _entity_id(
    session: AsyncSession, project: uuid.UUID, kind: str, stored: Mapping[str, Any]
) -> Any:
    if kind not in (PERSON_RULE, 'album'):
        return None
    found = await session.execute(
        text(ENTITY_ID_SQL), {'project': project, 'key': int(stored['entity_key'])}
    )
    return found.scalar_one_or_none()


async def create_rule(
    session: AsyncSession, project: uuid.UUID, request: ExclusionRuleCreate
) -> ExclusionCreated:
    """``POST {L}/exclusions``: a new enabled rule at revision 1. ``sweep_job_id`` is null here: the
    route goes through :func:`src.services.library.exclusion_sweep.create_rule`, which queues the sweep
    of a person rule and fills it.

    Raises:
        RequestRejectedError: 422 for a subject the library does not hold, a subject that cannot be
            a rule, a place rule while the location policy is ``drop`` (``location_policy_drop``),
            or a library that holds :data:`RULES_MAX` rules already."""
    async with project_tx(session, project):
        stored = await _stored_subject(session, project, request)
        if request.subject_kind == PLACE_RULE:
            await _check_place_policy(session, project)
        await _check_room(session, project)
        found = await session.execute(
            text(INSERT_RULE_SQL),
            {
                'project': project,
                'rule_id': None,
                'subject_kind': request.subject_kind,
                'subject': json.dumps(stored),
                'level': request.level,
                'enabled': True,
                'note': request.note,
                'revision': _FIRST_REVISION,
            },
        )
        rule_id = found.scalar_one()
    async with project_tx(session, project):
        (rule,) = await _answer(session, project, [await _one(session, project, str(rule_id))])
    await marks_job.start_rule_marks(session, project, [marks_job.change(rule_id, None)])
    return ExclusionCreated(rule=rule, sweep_job_id=None, identity_note=None)


async def _check_place_policy(session: AsyncSession, project: uuid.UUID) -> None:
    """Refuse an enabled place rule under the location policy ``drop`` (no place is stored, so the
    rule would cover nothing), read under the rule lock a switch to ``drop`` takes too."""
    await lock_rules(session, project)
    row = await settings_repo.get_settings(session, project)
    if (DEFAULT_LOCATION_POLICY if row is None else row.location_policy) == 'drop':
        raise rejection(
            422,
            'location_policy_drop',
            'the location policy is drop, so no place is stored and a place rule would cover '
            'nothing',
        )


async def _check_room(session: AsyncSession, project: uuid.UUID) -> None:
    """Refuse a rule past :data:`RULES_MAX`, counted under the rule lock (a create and an undo of a
    delete both come here, so two of them cannot both see room for one rule; audit L8)."""
    await lock_rules(session, project)
    n = (await session.execute(text(RULE_COUNT_SQL), {'project': project})).scalar_one()
    if int(n) >= RULES_MAX:
        raise rejection(
            422, 'validation_failed', f'a library holds at most {RULES_MAX} exclusion rules'
        )


async def patch_rule(
    session: AsyncSession, project: uuid.UUID, rule_id: str, patch: ExclusionRulePatch
) -> ExclusionRule:
    """``PATCH {L}/exclusions/{rule_id}``: only what is sent changes, at the revision edited against.

    Raises:
        RuleNotFoundError: no such rule (404).
        RequestRejectedError: 409 ``revision_conflict`` when the rule changed since it was read,
            422 ``location_policy_drop`` when it enables a place rule under the policy ``drop``."""
    async with project_tx(session, project):
        row = await _one(session, project, rule_id)
        if patch.enabled and not row['enabled'] and row['subject_kind'] == PLACE_RULE:
            await _check_place_policy(session, project)
        changed = await session.execute(
            text(UPDATE_RULE_SQL),
            {
                'project': project,
                'rule_key': row['rule_key'],
                'expected': patch.expected_revision,
                'level': patch.level or row['level'],
                'enabled': row['enabled'] if patch.enabled is None else patch.enabled,
                'note': patch.note if 'note' in patch.model_fields_set else row['note'],
            },
        )
        if changed.scalar_one_or_none() is None:
            raise rejection(
                409,
                'revision_conflict',
                f'the rule changed since you saw it (revision {row["revision"]})',
            )
    async with project_tx(session, project):
        (rule,) = await _answer(session, project, [await _one(session, project, rule_id)])
    await marks_job.start_rule_marks(session, project, [marks_job.change(rule_id, row)])
    return rule


async def _lock_decided(session: AsyncSession, rule_keys: Iterable[int]) -> list[int]:
    """The photos decided under the rules, locked by the photo writer's lock (rank 5, key order)."""
    wanted = sorted(set(rule_keys))
    if not wanted:
        return []
    found = await session.execute(text(DECIDED_PHOTOS_SQL), {'keys': wanted})
    return await lock_photos(session, [int(k) for k in found.scalars()])


async def delete_rule(session: AsyncSession, project: uuid.UUID, rule_id: str) -> LibraryOpResponse:
    """``DELETE {L}/exclusions/{rule_id}``: one ``exclusion_rule_delete`` operation; its undo brings
    the rule and its decisions back.

    Raises:
        RuleNotFoundError: no such rule (404)."""
    async with project_tx(session, project):
        row = await _one(session, project, rule_id)
        photos = await _lock_decided(session, [int(row['rule_key'])])
        params = {
            'rule': {
                'rule_id': str(row['rule_id']),
                'subject_kind': row['subject_kind'],
                'subject': row['subject'],
                'level': row['level'],
                'enabled': bool(row['enabled']),
                'note': row['note'],
                'revision': int(row['revision']),
            },
            'photo_keys': photos,
            'n_photos': len(photos),
        }
        op_id = await open_operation(
            session, project, kind=EXCLUSION_RULE_DELETE, created_by=LIBRARY_WRITER, params=params
        )
        await session.execute(
            text(DELETE_RULE_SQL), {'project': project, 'rule_key': row['rule_key']}
        )
        await save_label_operation(session, project, op_id, status='written', params=params)
    await marks_job.start_rule_marks(session, project, [marks_job.change(row['rule_id'], row)])
    return LibraryOpResponse(
        dry_run=False, n_photos=len(photos), changes={}, op_id=str(op_id), job_id=None
    )


async def undo_rule_delete(
    session: AsyncSession, project: uuid.UUID, op_id: uuid.UUID, params: Mapping[str, Any]
) -> int:
    """Undo an ``exclusion_rule_delete``: the rule again, with its ``rule_id`` and a new revision,
    and the photos of every live forced or released claim naming it refolded so their decisions apply
    again (read from the claims, not from the list the delete stored: a decision made while the delete
    ran is in no list); the operation is marked undone. The photos refolded (a photo erased since is
    skipped). The rule's candidates are not brought back (they went with the rule): the rule has no
    audit row, so the nightly check sweeps it again, and a photo only a candidate covered shows
    until then.

    Raises:
        RequestRejectedError: 409 ``already_undone`` when a request undid it first (the status is read
            again under a row lock: the caller's read is outside this transaction), 422 when the
            library holds :data:`RULES_MAX` rules already."""
    rule = params['rule']
    async with project_tx(session, project):
        if await lock_label_operation_status(session, project, op_id) != 'written':
            raise rejection(409, 'already_undone', f'{op_id} was already undone')
        decided = await live_decision_photos(session, rule['rule_id'])
        photos = await lock_photos(session, decided)
        await _check_room(session, project)
        await session.execute(
            text(INSERT_RULE_SQL),
            {
                'project': project,
                'rule_id': rule['rule_id'],
                'subject_kind': rule['subject_kind'],
                'subject': json.dumps(rule['subject']),
                'level': rule['level'],
                'enabled': rule['enabled'],
                'note': rule['note'],
                'revision': int(rule['revision']) + 1,
            },
        )
        if photos:
            await store_photo_states(session, project, photos)
        await save_label_operation(
            session,
            project,
            op_id,
            status='undone',
            params=params,
            undone_at=dt.datetime.now(dt.UTC),
        )
    await marks_job.start_rule_marks(session, project, [marks_job.change(rule['rule_id'], None)])
    return len(photos)


async def preview_rule(
    session: AsyncSession, project: uuid.UUID, request: ExclusionPreviewRequest
) -> ExclusionPreview:
    """``POST {L}/exclusions/preview``: how many photos an unsaved rule would leave out of each
    surface, and how many are not yet checked for faces (a person rule).

    Raises:
        RequestRejectedError: 422 as :func:`create_rule`."""
    async with project_tx(session, project):
        stored = await _stored_subject(session, project, request)
        entity = await _entity_id(session, project, request.subject_kind, stored)
        row = _row_of(None, request.subject_kind, stored, entity)
        row.update({'level': request.level, 'rule_key': 0})
        try:
            read = await _read(session, project, [row])
            unsaved = ActiveRule(
                rule_key=None,
                subject_kind=request.subject_kind,
                level=request.level,
                subject=stored,
                person_key=read.active[0].person_key,
                album_id=read.active[0].album_id,
            )
            (covered,), waiting = await _counts(session, read.scope, [unsaved])
        except ValueError as exc:
            raise _refused(exc) from exc
    person = request.subject_kind == PERSON_RULE
    return ExclusionPreview(
        by_surface=left_out_by_surface(request.level, covered),
        n_candidates=0,
        n_waiting=waiting if person else 0,
    )


async def coverage(session: AsyncSession, project: uuid.UUID, rule_id: str) -> ExclusionCoverage:
    """``GET {L}/exclusions/{rule_id}/coverage``: what the rule covers, its candidates, the photos
    decided, the photos waiting for faces, and its newest sweeps (``exclusion_audit``, written by the
    sweep; null sweep fields while it has none). A person rule while face detection is off carries
    ``waiting_note``: the photos wait for faces that are not coming.

    Raises:
        RuleNotFoundError: no such rule (404)."""
    async with project_tx(session, project):
        row = await _one(session, project, rule_id)
        key = int(row['rule_key'])
        (rule,) = await _answer(session, project, [row])
        tallies = (
            await session.execute(text(RULE_TALLIES_SQL), {'project': project, 'keys': [key]})
        ).one()
        audit = (
            (await session.execute(text(AUDIT_SQL), {'rule_key': key, 'limit': AUDIT_ROWS}))
            .mappings()
            .all()
        )
    rows = [
        AuditRow(
            run_at=a['run_at'].isoformat(),
            n_photos_excluded=a['n_photos_excluded'],
            n_candidates=a['n_candidates'],
            n_reviewed=a['n_reviewed'],
            n_pending_faces=a['n_pending_faces'],
            thresholds=dict(a['thresholds']),
            face_model=a['face_model'] or '',
            sweep_state=a['sweep_state'],
        )
        for a in audit
    ]
    last = rows[0] if rows else None
    faces_off = row['subject_kind'] == PERSON_RULE and not faces_enabled()
    async with project_tx(session, project):
        note = (
            await identity_note(session, project, uuid.UUID(rule_id))
            if row['subject_kind'] == PERSON_RULE
            else None
        )
    return ExclusionCoverage(
        n_excluded=rule.n_excluded,
        n_candidates=rule.n_candidates,
        n_reviewed=int(tallies.n_reviewed),
        n_waiting_faces=rule.n_waiting,
        waiting_note=_FACES_OFF_NOTE if faces_off else None,
        identity_note=note,
        last_sweep_at=None if last is None else last.run_at,
        last_sweep_state=None if last is None else last.sweep_state,
        thresholds={} if last is None else last.thresholds,
        audit=rows,
    )


async def reset_rules(
    session: AsyncSession, project: uuid.UUID, request: ExclusionResetRequest
) -> ExclusionResetResponse:
    """``POST {L}/exclusions/reset``: delete every rule, its decisions and candidates; a dry run
    only counts. The photos decided under the rules are locked first, as a delete does.

    Raises:
        RequestRejectedError: 409 ``confirm_mismatch`` when the rules are not the number confirmed."""
    async with project_tx(session, project):
        n = int((await session.execute(text(RULE_COUNT_SQL), {'project': project})).scalar_one())
        if request.dry_run:
            return ExclusionResetResponse(dry_run=True, n_rules_deleted=n)
        if request.confirm_count != n:
            raise rejection(
                409,
                'confirm_mismatch',
                f'the library has {n} rules now, not {request.confirm_count}',
            )
        rows = await _rows(session, RULES_SQL, {'project': project})
        await _lock_decided(session, [int(r['rule_key']) for r in rows])
        await session.execute(text(DELETE_ALL_RULES_SQL), {'project': project})
    await marks_job.start_rule_marks(
        session, project, [marks_job.change(r['rule_id'], r) for r in rows]
    )
    return ExclusionResetResponse(dry_run=False, n_rules_deleted=n)


# --- what other services call (the session is inside the caller's project_tx) ---------------------


async def reasons_for_photo(
    session: AsyncSession, project: uuid.UUID, photo_key: int
) -> list[ExcludedBy]:
    """The enabled rules that cover one photo, by rule; a person rule also names a photo not yet
    checked for faces, since it fails closed on it."""
    rows = await _rows(session, ENABLED_RULES_SQL, {'project': project})
    if not rows:
        return []
    read = await _read(session, project, rows)
    b = Binder(prefix='xr')
    sql = ExclusionSql(read.scope, b)
    keys = [int(r['rule_key']) for r in rows]
    tests = [sql.excluded([read.active[k]]) for k in keys]
    tests.append(sql.unprocessed())
    found = (
        await session.execute(text(tests_sql(tests)), {**b.params, 'photo_key': photo_key})
    ).one()
    out = []
    for r, covered in zip(rows, found[:-1], strict=True):
        key = int(r['rule_key'])
        label = read.subjects[key][1]
        if covered:
            out.append(ExcludedBy(rule_id=str(r['rule_id']), level=r['level'], reason_label=label))
        elif found[-1] and r['subject_kind'] == PERSON_RULE:
            out.append(
                ExcludedBy(
                    rule_id=str(r['rule_id']),
                    level=r['level'],
                    reason_label=_WAITING.format(label=label),
                )
            )
    return out


async def _person_rules(
    session: AsyncSession, project: uuid.UUID, person_entity_keys: Sequence[int]
) -> list[dict[str, Any]]:
    """Delete the rules of a person being forgotten, locking the photos decided under them first; the
    rows deleted."""
    rows = await _rows(session, RULES_SQL, {'project': project})
    wanted = set(person_entity_keys)
    doomed = [
        r
        for r in rows
        if r['subject_kind'] == PERSON_RULE and int(r['subject']['entity_key']) in wanted
    ]
    if not doomed:
        return []
    await _lock_decided(session, [int(r['rule_key']) for r in doomed])
    await session.execute(
        text(DELETE_PERSON_RULES_SQL), {'project': project, 'keys': sorted(wanted)}
    )
    return doomed


async def delete_rules_of_person(
    session: AsyncSession, project: uuid.UUID, person_entity_keys: Sequence[int]
) -> int:
    """Delete the rules of a person being forgotten (``person_entity_keys``: the person and every
    person merged into it), locking the photos decided under them first, in the caller's transaction;
    the rules deleted. :func:`forget_person_rules` also tells the phones once it committed."""
    return len(await _person_rules(session, project, person_entity_keys))


async def forget_person_rules(project: uuid.UUID, person_entity_keys: Sequence[int]) -> int:
    """:func:`delete_rules_of_person` in its own transaction, then, once it committed, the marking job
    that tells every phone of the photos the rules gave back; the rules deleted."""
    async with async_session_factory()() as session:
        async with project_tx(session, project):
            doomed = await _person_rules(session, project, person_entity_keys)
        await marks_job.start_rule_marks(
            session, project, [marks_job.change(r['rule_id'], r) for r in doomed]
        )
    return len(doomed)


__all__ = [
    'RULES_MAX',
    'RuleNotFoundError',
    'coverage',
    'create_rule',
    'delete_rule',
    'delete_rules_of_person',
    'forget_person_rules',
    'get_rule',
    'list_rules',
    'patch_rule',
    'preview_rule',
    'reasons_for_photo',
    'reset_rules',
    'undo_rule_delete',
]
