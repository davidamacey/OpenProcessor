"""Assisted culling: the profile, the suggestions with their reasons, and applying them.

Offline: the act that applies a suggestion, the cursor of the list, the profile save and the job it
starts, the ranking job's loop and the job kinds (there is no refit). Database tests (``db`` mark,
pending the wave run) prove the list end to end, that a mark a person set is never suggested or
overwritten, that a hidden photo is never suggested and that a new profile ranks the stored tops again.
"""

from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast
from unittest.mock import AsyncMock, MagicMock

import pytest
from _exclusion_worlds import _sql, create_person_rule
from _stack_worlds import GROUP_B, bound_project, seed_run, set_signals

from src.clients import task_queue
from src.config.job_kinds import KINDS
from src.core.exceptions import RequestRejectedError
from src.db.repos import library_stacks as stacks_repo
from src.db.repos.library_annotations import PhotoMarks
from src.db.session import async_session_factory, project_tx
from src.domain.culling import BLUR_LABEL, COPY_LABEL, UTILITY_LABEL
from src.domain.quality_signals import DEFAULT_BLUR_MAX
from src.schemas.curation.culling_profile import CullingProfileBody
from src.schemas.curation.library_curate import (
    CullingApplyRequest,
    CullingProfilePut,
    CullingSuggestionsQuery,
)
from src.schemas.curation.library_organise import LibrarySelection
from src.services.config_store import research_kinds
from src.services.curation.list_cursor import CursorError, encode_cursor
from src.services.jobs import service as job_service
from src.services.library import (
    annotations as photo_acts,
    culling,
    culling_profile,
    operations,
    stack_ranking,
)
from src.services.library.stack_ranking import rank_stacks
from tests._fake_args import fake_job_context


if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Sequence

    from src.schemas.curation.library_curate import CullingSuggestion

PROJECT = uuid.uuid4()
PROFILE: Any = object()
DEFAULTS = CullingProfileBody()
PUT = CullingProfilePut(
    thresholds=DEFAULTS.thresholds.model_dump(),
    weights=DEFAULTS.weights.model_dump(),
    expected_revision=0,
)


# --- the counts of a page ------------------------------------------------------------------------


def test_a_full_page_of_rejects_is_counted_as_at_least_that_many_when_more_follow() -> None:
    page = [SimpleNamespace(suggest='reject') for _ in range(100)]
    counts = culling.page_counts(cast('Sequence[CullingSuggestion]', page), more=True)
    assert (counts.pick, counts.reject) == (0, 100)
    assert (counts.pick_capped, counts.reject_capped) == (False, True)
    done = culling.page_counts(cast('Sequence[CullingSuggestion]', page[:3]), more=False)
    assert (done.pick_capped, done.reject_capped) == (False, False)


# --- the act that applies a suggestion -----------------------------------------------------------


def test_each_photo_gets_its_own_suggested_mark() -> None:
    act = culling.cull_act({1: 'reject', 2: 'pick'})
    assert act.kind == 'annotate'
    assert act.asked == {'pick': 'mixed'}
    assert set(act.plan(PhotoMarks(), 1, None)) == {'pick'}
    assert act.plan(PhotoMarks(), 1, None)['pick'] != act.plan(PhotoMarks(), 2, None)['pick']


def test_a_photo_that_carries_a_mark_by_the_time_the_act_runs_is_left_alone() -> None:
    act = culling.cull_act({1: 'reject'})
    assert act.plan(PhotoMarks(pick='pick'), 1, None) == {}
    assert act.plan(PhotoMarks(pick='reject'), 1, None) == {}
    assert act.plan(PhotoMarks(), 9, None) == {}


def test_an_act_of_one_kind_records_that_kind() -> None:
    assert culling.cull_act({1: 'reject', 2: 'reject'}).asked == {'pick': 'reject'}


# --- the list's cursor ---------------------------------------------------------------------------


def test_a_cursor_names_the_pass_and_its_place() -> None:
    assert culling._after(None) == (0, None)
    assert culling._after(encode_cursor(culling.SORT_ID, [1, 4.5, 77])) == (1, (4.5, 77))


@pytest.mark.parametrize('after', [[], ['x'], [9, 1]])
def test_a_cursor_that_names_no_pass_is_refused(after: list[Any]) -> None:
    with pytest.raises(CursorError):
        culling._after(encode_cursor(culling.SORT_ID, after))


def test_another_lists_cursor_is_refused() -> None:
    with pytest.raises(CursorError):
        culling._after(encode_cursor('library_stacks', [0]))


# --- the profile ----------------------------------------------------------------------------------


def test_every_key_of_the_profile_is_documented_in_the_served_schema() -> None:
    schema = culling._wire(culling_profile.Profile(DEFAULTS, 0)).json_schema
    for group in ('thresholds', 'weights'):
        name = schema['properties'][group]['$ref'].rsplit('/', 1)[-1]
        fields = schema['$defs'][name]['properties']
        assert fields
        assert all(f.get('description') for f in fields.values()), group


@pytest.fixture
def saved(monkeypatch: pytest.MonkeyPatch) -> dict[str, AsyncMock]:
    mocks = {
        'save': AsyncMock(),
        'start': AsyncMock(),
        'read': AsyncMock(return_value=PROFILE),
    }

    @asynccontextmanager
    async def tx(_session: Any, _project: uuid.UUID) -> Any:
        yield

    monkeypatch.setattr(research_kinds, 'save_document', mocks['save'])
    monkeypatch.setattr(culling, 'project_tx', tx)
    monkeypatch.setattr(culling, 'start_job', mocks['start'])
    monkeypatch.setattr(culling, 'get_profile', mocks['read'])
    return mocks


@pytest.mark.asyncio
async def test_a_save_ranks_the_stored_tops_again_through_the_job(
    saved: dict[str, AsyncMock],
) -> None:
    answer = await culling.put_profile(AsyncMock(), PROJECT, PUT)
    assert answer is PROFILE
    assert saved['save'].await_args_list[0].kwargs['expected_revision'] is None  # 0 creates it
    assert saved['start'].await_args_list[0].args[1:3] == ('library_stack_rank', PROJECT)


@pytest.mark.asyncio
async def test_a_save_while_the_pass_runs_is_not_an_error(saved: dict[str, AsyncMock]) -> None:
    saved['start'].side_effect = RequestRejectedError(409, {'error': 'job_busy'})
    assert await culling.put_profile(AsyncMock(), PROJECT, PUT) is PROFILE


@pytest.mark.asyncio
async def test_any_other_refusal_of_the_job_is_raised(saved: dict[str, AsyncMock]) -> None:
    saved['start'].side_effect = RequestRejectedError(500, {'error': 'unknown_job_kind'})
    with pytest.raises(RequestRejectedError):
        await culling.put_profile(AsyncMock(), PROJECT, PUT)


@pytest.mark.asyncio
async def test_a_stale_revision_is_a_409_and_starts_no_pass(saved: dict[str, AsyncMock]) -> None:
    saved['save'].side_effect = research_kinds.RevisionConflictError(7)
    with pytest.raises(RequestRejectedError) as refused:
        await culling.put_profile(
            AsyncMock(), PROJECT, PUT.model_copy(update={'expected_revision': 3})
        )
    assert (refused.value.status_code, refused.value.detail['current_revision']) == (409, 7)
    saved['start'].assert_not_awaited()


@pytest.mark.asyncio
async def test_a_value_the_schema_refuses_is_a_422_with_its_reasons(
    saved: dict[str, AsyncMock],
) -> None:
    errors = [{'loc': ('weights', 'pixels'), 'msg': 'Input should be greater than or equal to 0'}]
    saved['save'].side_effect = research_kinds.InvalidConfigBodyError(errors)
    with pytest.raises(RequestRejectedError) as refused:
        await culling.put_profile(AsyncMock(), PROJECT, PUT)
    assert refused.value.status_code == 422
    assert refused.value.detail['reasons'] == [
        'weights.pixels: Input should be greater than or equal to 0'
    ]


@pytest.mark.asyncio
async def test_a_save_with_the_broker_away_answers_and_leaves_the_ranking_queued(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The save is committed before the job is sent: a refused message must not fail the job or the request."""
    inserted: list[str] = []
    failed: list[uuid.UUID] = []

    @asynccontextmanager
    async def tx(_session: Any, _project: uuid.UUID) -> Any:
        yield

    async def insert(_session: Any, kind: str, _project: Any, **_fields: Any) -> Any:
        inserted.append(kind)
        job: Any = SimpleNamespace(id=uuid.uuid4(), kind=kind)
        return job_service.StartResult(job, True)

    def refuse(_kind: str, _job_id: uuid.UUID) -> None:
        raise task_queue.QueueUnavailableError('the broker does not answer')

    monkeypatch.setattr(research_kinds, 'save_document', AsyncMock())
    monkeypatch.setattr(culling, 'get_profile', AsyncMock(return_value=PROFILE))
    for module in (culling, job_service):
        monkeypatch.setattr(module, 'project_tx', tx)
    monkeypatch.setattr(job_service, '_insert', insert)
    monkeypatch.setattr(job_service, 'wake', lambda _project: None)
    monkeypatch.setattr(job_service.dispatching, 'dispatch', refuse)
    monkeypatch.setattr(
        job_service, '_fail_after_commit', lambda _s, job_id, _m: failed.append(job_id)
    )
    session = AsyncMock()
    session.run_sync.side_effect = lambda fn: fn(None)

    assert await culling.put_profile(session, PROJECT, PUT) is PROFILE
    assert inserted == ['library_stack_rank']
    assert failed == []


# --- the ranking job and the job kinds -----------------------------------------------------------


def test_the_job_kinds_hold_no_refit_kind() -> None:
    assert 'library_stack_rank' in KINDS
    assert [name for name in KINDS if 'refit' in name or 'fit_' in name] == []


class _Ctx:
    """The parts of a job context the ranking job reads."""

    def __init__(self) -> None:
        self.progress = AsyncMock()

    def cancelled(self) -> bool:
        return False

    @asynccontextmanager
    async def session(self) -> AsyncIterator[Any]:
        yield MagicMock()


@pytest.mark.asyncio
async def test_a_profile_saved_during_the_pass_makes_it_go_round_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    @asynccontextmanager
    async def bound(_ctx: Any) -> AsyncIterator[uuid.UUID]:
        yield PROJECT

    revisions = iter([1, 2, 2, 2])
    monkeypatch.setattr(stack_ranking, 'bound_job_project', bound)
    monkeypatch.setattr(
        stack_ranking.culling_profile,
        'load',
        AsyncMock(side_effect=lambda *_a: culling_profile.Profile(DEFAULTS, next(revisions))),
    )
    monkeypatch.setattr(
        stack_ranking.near_dup_repo,
        'current_run',
        AsyncMock(return_value=MagicMock(id=uuid.uuid4())),
    )
    ranked = AsyncMock(return_value=5)
    monkeypatch.setattr(stack_ranking, 'rank_stacks', ranked)
    result = await stack_ranking.run_rank_job(fake_job_context(_Ctx()))
    assert ranked.await_count == 2
    assert ranked.await_args_list[1].kwargs == {'redo': True}
    assert result == {'groups': 10}


# --- database tests (pending the wave run) --------------------------------------------------------


async def _list(world: dict[str, Any], **query: Any) -> Any:
    async with async_session_factory()() as session:
        return await culling.suggestions(
            session, world['project'], CullingSuggestionsQuery(**query)
        )


async def _auto_tops(world: dict[str, Any], tops: dict[int, int]) -> None:
    """Store the automatic top of the group that holds each photo position."""
    keys = world['keys']
    async with async_session_factory()() as session, project_tx(session, world['project']):
        run = _sql(
            world['pg'], 'SELECT id FROM near_dup_runs WHERE project_id = %s', world['project']
        )
        groups = {
            r[0]: r[1]
            for r in _sql(
                world['pg'],
                'SELECT member_id, group_id FROM near_dup_members WHERE run_id = %s',
                run[0][0],
            )
        }
        await stacks_repo.set_auto_tops(
            session, {groups[keys[p]]: keys[top] for p, top in tops.items()}
        )


def _suggested(page: Any) -> list[tuple[str, str]]:
    return [(s.image_id, s.suggest) for s in page.photos]


@pytest.mark.db
@pytest.mark.asyncio
async def test_the_list_names_each_photo_its_suggestion_and_its_reasons(
    world: dict[str, Any],
) -> None:
    """Blurry photos worst first, then each stack: its best photo a pick, its near-copies rejects; a
    photo a blur pass listed is not listed again by the stack pass, and keeps both reasons."""
    ids, keys = world['ids'], world['keys']
    seed_run(world, [GROUP_B])
    sharp = DEFAULT_BLUR_MAX * 2  # clear of the default limit, whatever scale it is measured at
    set_signals(world, {6: 2.0, 3: 5.0, 4: sharp * 3, 5: sharp, 7: sharp * 2}, {5: 0.6})
    await _auto_tops(world, {3: 4})
    page = await _list(world)
    assert _suggested(page) == [
        (ids[keys[6]], 'reject'),
        (ids[keys[3]], 'reject'),
        (ids[keys[4]], 'pick'),
        (ids[keys[5]], 'reject'),
    ]
    by_id = {s.image_id: s for s in page.photos}
    blurry = by_id[ids[keys[6]]].reasons[0]
    assert (blurry.label, blurry.value, blurry.threshold) == (BLUR_LABEL, 2.0, DEFAULT_BLUR_MAX)
    assert not any(ch.isdigit() for ch in blurry.text)
    assert [r.label for r in by_id[ids[keys[3]]].reasons] == [BLUR_LABEL, COPY_LABEL]
    assert by_id[ids[keys[5]]].reasons[-1].value == 0.6
    assert (page.counts.pick, page.counts.reject, page.next_cursor) == (1, 3, None)


@pytest.mark.db
@pytest.mark.asyncio
async def test_a_photo_that_looks_like_a_document_is_suggested_as_a_reject(
    world: dict[str, Any],
) -> None:
    from sqlalchemy import text

    from src.db.repos.analysers import get_or_create_analyser
    from src.db.repos.gallery_state import create_machine_entity, store_memberships

    keys, project = world['keys'], world['project']
    seed_run(world, [GROUP_B])
    async with async_session_factory()() as session, project_tx(session, project):
        analyser = await get_or_create_analyser(
            session, kind='meanings', name='meaning_set', version='1@test@1', params={}
        )
        ref = await create_machine_entity(
            session, project, 'meaning', 'receipt', {'analyser_id': analyser}
        )
        await session.execute(
            text(
                'INSERT INTO meaning_details (entity_key, project_id, meaning_kind, mode, active, '
                "document_revision) VALUES (:k, :p, 'utility', 'photo', true, 1)"
            ),
            {'k': ref.entity_key, 'p': project},
        )
        await session.execute(
            text(
                'INSERT INTO entity_edges (entity_key, project_id, subject_kind, subject_key, '
                "analyser_id, weight) VALUES (:k, :p, 'photo', :photo, :a, 0.3)"
            ),
            {'k': ref.entity_key, 'p': project, 'photo': keys[7], 'a': analyser},
        )
        await store_memberships(session, project, [(ref.entity_key, keys[7])])
    page = await _list(world)
    assert (world['ids'][keys[7]], 'reject') in _suggested(page)
    reasons = {s.image_id: [r.label for r in s.reasons] for s in page.photos}
    assert reasons[world['ids'][keys[7]]] == [UTILITY_LABEL]


@pytest.mark.db
@pytest.mark.asyncio
async def test_a_photo_a_person_marked_is_never_suggested_and_never_overwritten(
    world: dict[str, Any],
) -> None:
    ids, keys, project = world['ids'], world['keys'], world['project']
    seed_run(world, [GROUP_B])
    set_signals(world, {6: 2.0, 4: 90.0})
    await _auto_tops(world, {3: 4})
    await photo_acts.run_photo_act(
        project,
        photo_acts.annotate_of({'pick': 'pick'}),
        LibrarySelection(image_ids=[ids[keys[5]]]),
        dry=False,
    )
    everyone = LibrarySelection(image_ids=[ids[keys[p]] for p in (3, 4, 5, 6)])
    assert ids[keys[5]] not in {s.image_id for s in (await _list(world)).photos}
    dry = await culling.apply(
        project, CullingApplyRequest(selection=everyone, accept='both', dry_run=True)
    )
    assert dry.n_photos == 3
    rejects = await culling.apply(project, CullingApplyRequest(selection=everyone, accept='reject'))
    assert rejects.n_photos == 2

    def marks() -> dict[int, str]:
        rows = _sql(
            world['pg'], 'SELECT photo_key, pick FROM photo_state WHERE project_id = %s', project
        )
        return {int(k): p for k, p in rows}

    assert (marks()[keys[3]], marks()[keys[6]], marks()[keys[4]], marks()[keys[5]]) == (
        'reject', 'reject', 'none', 'pick'
    )  # fmt: skip
    assert rejects.op_id is not None
    await operations.undo_operation(project, rejects.op_id)
    assert (marks()[keys[3]], marks()[keys[6]], marks()[keys[5]]) == ('none', 'none', 'pick')


@pytest.mark.db
@pytest.mark.asyncio
async def test_a_hidden_photo_is_never_suggested(world: dict[str, Any]) -> None:
    """``culling/suggestions`` reads through the view clauses: a photo a hide rule covers is not
    suggested, and an apply that names it writes nothing for it."""
    ids, keys, project = world['ids'], world['keys'], world['project']
    seed_run(world, [GROUP_B])
    set_signals(world, {0: 1.0, 1: 1.0, 6: 2.0})
    before = {s.image_id for s in (await _list(world)).photos}
    assert {ids[keys[0]], ids[keys[1]], ids[keys[6]]} <= before
    await create_person_rule(world, 'hide')
    after = {s.image_id for s in (await _list(world)).photos}
    assert after == before - {ids[keys[0]], ids[keys[1]]}  # the stack's own photos stay listed
    assert ids[keys[6]] in after
    named = LibrarySelection(image_ids=[ids[keys[0]], ids[keys[6]]])
    done = await culling.apply(project, CullingApplyRequest(selection=named, accept='both'))
    assert done.n_photos == 1


@pytest.mark.db
@pytest.mark.asyncio
async def test_the_profile_is_saved_by_revision_and_the_stored_tops_follow_the_weights(
    world: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(job_service.dispatching, 'dispatch', lambda _kind, _job_id: None)
    keys, project = world['keys'], world['project']
    (lineage,) = seed_run(world, [GROUP_B])
    set_signals(world, {3: 5.0, 4: 90.0, 5: 50.0})

    @asynccontextmanager
    async def scope() -> AsyncIterator[Any]:
        async with async_session_factory()() as session, project_tx(session, project):
            yield session

    run = _sql(world['pg'], 'SELECT id FROM near_dup_runs WHERE project_id = %s', project)[0][0]

    def stored_top() -> int:
        return int(
            _sql(
                world['pg'],
                'SELECT auto_top_key FROM near_dup_groups WHERE lineage_id = %s',
                lineage,
            )[0][0]
        )

    assert await rank_stacks(scope, project, run) == 1
    assert stored_top() == keys[4]  # the sharpest
    async with async_session_factory()() as session:
        first = await culling.get_profile(session, project)
    assert first.revision == 0
    weights = dict.fromkeys(first.weights, 0.0) | {'taken': 1.0}
    body = CullingProfilePut(thresholds=first.thresholds, weights=weights, expected_revision=0)
    async with bound_project(world), async_session_factory()() as session:
        saved = await culling.put_profile(session, project, body)
    assert saved.revision == 1
    assert (
        _sql(world['pg'], "SELECT count(*) FROM jobs WHERE kind = 'library_stack_rank'")[0][0] == 1
    )
    assert await rank_stacks(scope, project, run) == 0  # an untouched ranking is not redone
    assert stored_top() == keys[4]
    assert await rank_stacks(scope, project, run, redo=True) == 1
    assert stored_top() == keys[3]  # only the capture time decides now: the earliest
    async with bound_project(world), async_session_factory()() as session:
        with pytest.raises(RequestRejectedError) as stale:
            await culling.put_profile(session, project, body)
    assert stale.value.status_code == 409
