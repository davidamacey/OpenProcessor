"""The purge of plate text, offline: its refusals, its scope, its chunk order, its resume, its
pause of the region stage, its audit and its counts.

The statements run against PostgreSQL in ``tests/db/test_plate_text_purge_db.py``; here the repository
calls, the runner and the context are replaced by recorders. Synthetic marks only.
"""

from __future__ import annotations

import dataclasses
import uuid
from collections.abc import Iterator
from contextlib import asynccontextmanager, contextmanager
from types import SimpleNamespace
from typing import Any

import pytest
from jobs_fakes import FakeJobContext

from src.config.curation_accessors import base_curation_config
from src.config.project_context import bind_project
from src.config.projects import ProjectKind, new_project_record
from src.db.repos import erasure as erasure_repo, plate_text_claims as claims
from src.services.curation import plate_text_purge as purge


PROJECT = uuid.UUID(int=7)
ROW_ID = uuid.UUID(int=9)
ZERO = dict.fromkeys(purge.rows.SINKS, 0)
CLASSES = ('car', 'truck')


def test_a_drawn_box_is_inserted_again_with_its_id_and_without_its_text() -> None:
    row: dict[str, Any] = {
        'claim_id': 4,
        'kind': 'box_created',
        'payload': {'bbox': [0.1, 0.1, 0.2, 0.2], 'text': 'ZZ99QQ88', 'state': 'accepted'},
        'op_id': None,
    }
    again = claims.emptied(row)
    assert again['claim_id'] == 4
    assert again['payload'] == {'bbox': [0.1, 0.1, 0.2, 0.2], 'text': None, 'state': 'accepted'}
    assert row['payload']['text'] == 'ZZ99QQ88'


def test_a_typed_reading_is_inserted_again_with_its_id_and_no_text() -> None:
    row = {'claim_id': 8, 'kind': 'box_text_set', 'payload': {'text': 'ZZ99', 'region_seq': 1}}
    again = claims.emptied(row)
    assert (again['claim_id'], again['payload']['text']) == (8, None)
    assert again['payload']['region_seq'] == 1


def test_any_other_claim_is_inserted_again_as_it_was() -> None:
    row = {'claim_id': 5, 'kind': 'box_moved', 'payload': {'bbox': [0.2, 0.2, 0.3, 0.3]}}
    assert claims.emptied(row) == row


def test_the_statements_hold_the_id_and_the_override_that_keeps_it() -> None:
    assert 'OVERRIDING SYSTEM VALUE' in claims.INSERT_AGAIN.text
    assert 'claim_id' in claims.INSERT_AGAIN.text
    for statement in (claims.HOLDING, claims.WITHDRAWS_OF, claims.DELETE_BY_ID):
        assert ':project' in statement.text


def test_the_claims_are_selected_by_photo_and_the_item_scope_only_excludes_an_item_that_exists() -> (
    None
):
    assert claims.IN_SCOPE in claims.HOLDING.text
    assert 'JOIN items' not in claims.HOLDING.text
    assert claims.IN_SCOPE in purge.rows.CHUNK_COUNTS.text
    assert 'JOIN items' not in purge.rows._HOLDING_CLAIMS


@pytest.fixture
def calls(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    log: list[str] = []
    state: dict[str, Any] = {'counts': [{**ZERO, 'box_texts': 2, 'claims_text_set': 1}, ZERO]}

    def recorder(name: str, value: Any):
        async def call(*_a: Any, **_k: Any) -> Any:
            log.append(name)
            return value

        return call

    async def counts(*_a: Any, **_k: Any) -> dict[str, int]:
        log.append('count')
        return state['counts'].pop(0)

    monkeypatch.setattr(purge.rows, 'scoped_items', recorder('scoped', [11, 12]))
    monkeypatch.setattr(purge.rows, 'chunk_counts', counts)
    monkeypatch.setattr(purge.rows, 'affected_items', recorder('affected', [11]))
    monkeypatch.setattr(purge, 'lock_photos', recorder('lock_photos', []))
    monkeypatch.setattr(purge, 'item_keys_of_photos', recorder('all_items', [11, 12, 13]))
    monkeypatch.setattr(purge, 'lock_items', recorder('lock_items', []))
    monkeypatch.setattr(purge.rows, 'delete_box_texts', recorder('delete_box_texts', 2))
    monkeypatch.setattr(purge.claims, 'empty_reading_claims', recorder('empty_claims', 3))
    monkeypatch.setattr(purge.rows, 'delete_crop_lines', recorder('crop_lines', 5))
    monkeypatch.setattr(purge, 'fold_context', recorder('context', None))
    monkeypatch.setattr(purge, 'apply', recorder('apply', None))
    monkeypatch.setattr(purge, 'refresh_search_copy', recorder('refresh_search', None))
    return log


@pytest.mark.asyncio
async def test_a_chunk_locks_empties_and_refolds_in_that_order(calls: list[str]) -> None:
    done = await purge.purge_chunk(None, PROJECT, [1, 2], CLASSES)  # type: ignore[arg-type]
    assert calls == [
        'scoped',
        'count',
        'affected',
        'lock_photos',
        'all_items',
        'lock_items',
        'delete_box_texts',
        'empty_claims',
        'crop_lines',
        'context',
        'apply',
        'refresh_search',
        'count',
    ]
    assert done['before_box_texts'] == 2
    assert done['before_claims_text_set'] == 1
    assert {done[f'after_{s}'] for s in purge.rows.SINKS} == {0}
    assert (done['box_texts_deleted'], done['claims_emptied'], done['crop_lines_deleted']) == (
        2,
        3,
        5,
    )
    assert (done['items_refolded'], done['photos_seen']) == (1, 2)


def test_the_purge_has_no_sink_or_move_for_copy_text_lines() -> None:
    """Copy text is whole-photo text (plan 15b): the purge never deletes a line of it."""
    assert 'lines' not in purge.rows.SINKS
    assert 'lines_removed' not in purge.MOVES
    assert 'lines_removed' not in purge.NAMES
    assert not hasattr(purge, 'remove_lines_on_boxes')
    assert not hasattr(purge.rows, 'drop_overlapping_lines')


@pytest.mark.asyncio
async def test_a_chunk_with_nothing_to_remove_writes_nothing(
    calls: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    both = iter([ZERO, ZERO])

    async def counts(*_a: Any, **_k: Any) -> dict[str, int]:
        calls.append('count')
        return next(both)

    monkeypatch.setattr(purge.rows, 'chunk_counts', counts)
    done = await purge.purge_chunk(None, PROJECT, [1, 2], CLASSES)  # type: ignore[arg-type]
    assert calls == ['scoped', 'count', 'count']
    assert done['box_texts_deleted'] == done['claims_emptied'] == 0


@pytest.mark.asyncio
async def test_the_claims_and_their_counts_are_read_by_photo_with_the_scoped_items_as_a_filter(
    calls: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict[str, tuple[Any, ...]] = {}
    both = iter([{**ZERO, 'claims_created_with_text': 1}, ZERO])

    async def counts(_session: Any, _project: Any, photos: Any, items: Any) -> dict[str, int]:
        seen.setdefault('counts', (photos, items))
        return next(both)

    async def empty(_session: Any, _project: Any, photos: Any, items: Any) -> int:
        seen['empty'] = (photos, items)
        return 1

    monkeypatch.setattr(purge.rows, 'scoped_items', _returning([]))
    monkeypatch.setattr(purge.rows, 'affected_items', _returning([]))
    monkeypatch.setattr(purge.rows, 'chunk_counts', counts)
    monkeypatch.setattr(purge.claims, 'empty_reading_claims', empty)
    done = await purge.purge_chunk(None, PROJECT, [3, 4], CLASSES)  # type: ignore[arg-type]
    assert seen['counts'] == ([3, 4], [])
    assert seen['empty'] == ([3, 4], [])
    assert done['claims_emptied'] == 1
    assert done['items_refolded'] == 0


def test_the_fragment_copy_is_a_counted_sink_of_the_purge() -> None:
    assert 'txt' in purge.rows.SINKS
    assert {'before_txt', 'after_txt'} <= set(purge.NAMES)


@pytest.mark.asyncio
async def test_a_fragment_copy_row_left_after_the_chunk_shows_in_the_after_count(
    calls: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    both = iter([{**ZERO, 'txt': 2}, {**ZERO, 'txt': 1}])

    async def counts(*_a: Any, **_k: Any) -> dict[str, int]:
        return next(both)

    monkeypatch.setattr(purge.rows, 'chunk_counts', counts)
    monkeypatch.setattr(purge.rows, 'affected_items', _returning([]))
    done = await purge.purge_chunk(None, PROJECT, [1, 2], CLASSES)  # type: ignore[arg-type]
    assert (done['before_txt'], done['after_txt']) == (2, 1)


def test_the_word_search_copy_is_a_counted_sink_of_the_purge() -> None:
    assert 'photo_search' in purge.rows.SINKS
    assert {'before_photo_search', 'after_photo_search'} <= set(purge.NAMES)


@pytest.mark.asyncio
async def test_a_search_document_that_still_holds_a_reading_is_rebuilt_with_no_item_to_refold(
    calls: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    both = iter([{**ZERO, 'photo_search': 1}, ZERO])

    async def counts(*_a: Any, **_k: Any) -> dict[str, int]:
        return next(both)

    monkeypatch.setattr(purge.rows, 'chunk_counts', counts)
    monkeypatch.setattr(purge.rows, 'affected_items', _returning([]))
    done = await purge.purge_chunk(None, PROJECT, [1, 2], CLASSES)  # type: ignore[arg-type]
    assert 'refresh_search' in calls
    assert 'apply' not in calls
    assert (done['before_photo_search'], done['after_photo_search']) == (1, 0)


def _returning(value: Any) -> Any:
    async def call(*_a: Any, **_k: Any) -> Any:
        return value

    return call


def _record(kind: ProjectKind) -> Any:
    return dataclasses.replace(
        new_project_record('purged', base_curation_config()), kind=kind, id=PROJECT
    )


@pytest.fixture
def job(monkeypatch: pytest.MonkeyPatch) -> Iterator[dict[str, Any]]:
    state: dict[str, Any] = {
        'mode': 'off',
        'profile': SimpleNamespace(plate_text=True, parent_classes=frozenset({'Car', 'truck'})),
        'pages': [[1, 2], [3], []],
        'after': [],
        'guards': 0,
        'finished': [],
        'failed': [],
        'stored': [],
        'scopes': [],
        'pauses': [],
        'row_state': erasure_repo.RUNNING,
        'chunk_error': None,
        'already_paused': False,
        'video': [],
        'video_calls': [],
    }

    @asynccontextmanager
    async def bound(_ctx: Any):
        yield PROJECT

    async def mode(_session: Any, _project: uuid.UUID) -> str:
        return state['mode']

    async def profile(_session: Any, _project: uuid.UUID) -> Any:
        return state['profile']

    async def open_row(*_a: Any, **_k: Any) -> Any:
        return erasure_repo.JobRow(ROW_ID, PROJECT, state['row_state'], {}, ())

    async def page(_session: Any, _project: uuid.UUID, after: int, _limit: int) -> list[int]:
        state['after'].append(after)
        return state['pages'].pop(0)

    async def chunk(
        _session: Any,
        _project: uuid.UUID,
        photos: list[int],
        classes: tuple[str, ...],
        retention_days: int | None = None,
    ) -> dict[str, int]:
        if state['chunk_error'] is not None:
            raise state['chunk_error']
        state['scopes'].append(classes)
        state.setdefault('retention', []).append(retention_days)
        return {'photos_seen': len(photos), 'before_box_texts': len(photos), 'after_box_texts': 0}

    async def video_chunk(
        _session: Any, _project: uuid.UUID, retention_days: int | None = None
    ) -> dict[str, int]:
        state['video_calls'].append(retention_days)
        return state['video'].pop(0) if state['video'] else dict.fromkeys(purge.VIDEO_MOVES, 0)

    async def guard(_session: Any, row_id: uuid.UUID) -> None:
        assert row_id == ROW_ID
        state['guards'] += 1

    async def store(_session: Any, _project: uuid.UUID, _row: uuid.UUID, counts: Any, files: Any):
        assert files == []
        state['stored'].append(dict(counts))

    async def finish(job_id: uuid.UUID, kind: str, names: tuple[str, ...]) -> None:
        state['finished'].append((kind, names))

    async def fail(job_id: uuid.UUID, kind: str, names: tuple[str, ...]) -> None:
        state['failed'].append((kind, names))

    @contextmanager
    def held(ours: bool | None = None):
        owns = (not state['already_paused']) if ours is None else ours
        state['pauses'].append(('pause', ours))
        try:
            yield owns
        finally:
            state['pauses'].append(('resume', owns))

    monkeypatch.setattr(purge, 'bound_job_project', bound)
    monkeypatch.setattr(purge, 'project_mode', mode)
    monkeypatch.setattr(purge, 'active_region_profile', profile)
    monkeypatch.setattr(purge, 'region_stage_held', held)
    monkeypatch.setattr(purge.runner, 'open_row', open_row)
    monkeypatch.setattr(purge.rows, 'photo_page', page)
    monkeypatch.setattr(purge, 'purge_chunk', chunk)
    monkeypatch.setattr(purge, 'purge_video_chunk', video_chunk)
    monkeypatch.setattr(purge.repo, 'set_guard', guard)
    monkeypatch.setattr(purge.repo, 'finish_chunk', store)
    monkeypatch.setattr(purge.runner, 'finish', finish)
    monkeypatch.setattr(purge.runner, 'fail', fail)
    with bind_project(_record('workspace')):
        yield state


@pytest.mark.asyncio
async def test_the_job_refuses_unless_the_mode_is_off_and_touches_nothing(
    job: dict[str, Any],
) -> None:
    job['mode'] = 'raw'
    with pytest.raises(purge.PlateTextPurgeRefusedError) as refused:
        await purge.run_purge_job(FakeJobContext())
    assert refused.value.code == 'plate_text_not_off'
    assert (job['guards'], job['after'], job['pauses'], job['failed']) == (0, [], [], [])


@pytest.mark.asyncio
@pytest.mark.parametrize('profile', [None, SimpleNamespace(plate_text=False, parent_classes=())])
async def test_the_job_refuses_when_no_profile_marks_plate_text(
    job: dict[str, Any], profile: Any
) -> None:
    job['profile'] = profile
    with pytest.raises(purge.PlateTextNotMarkedError) as refused:
        await purge.run_purge_job(FakeJobContext())
    assert refused.value.code == 'plate_text_not_marked'
    assert (job['guards'], job['after'], job['pauses']) == (0, [], [])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'profile', [None, SimpleNamespace(plate_text=True, parent_classes=frozenset({'car'}))]
)
async def test_a_library_is_purged_without_a_marking_profile_over_every_item(
    job: dict[str, Any], profile: Any
) -> None:
    job['profile'] = profile
    with bind_project(_record('library')):
        totals = await purge.run_purge_job(FakeJobContext())
        assert await purge.purge_scope(None, PROJECT) == ()  # type: ignore[arg-type]
    assert job['scopes'] == [(), ()]
    assert job['finished'] == [('plate_text', purge.NAMES)]
    assert totals['before_box_texts'] == 3


@pytest.mark.asyncio
async def test_a_library_still_refuses_unless_the_mode_is_off(job: dict[str, Any]) -> None:
    job['mode'] = 'raw'
    job['profile'] = None
    with bind_project(_record('library')), pytest.raises(purge.PlateTextPurgeRefusedError):
        await purge.run_purge_job(FakeJobContext())
    assert (job['guards'], job['after'], job['pauses']) == (0, [], [])


@pytest.mark.asyncio
async def test_a_retention_run_purges_in_any_mode_with_the_bound_and_holds_no_pause(
    job: dict[str, Any],
) -> None:
    job['mode'] = 'raw'
    totals = await purge.run_purge_job(FakeJobContext(params={'retention_days': 30}))
    assert job['retention'] == [30, 30]
    assert job['pauses'] == []
    assert job['finished'] == [('plate_text', purge.NAMES)]
    assert totals['before_box_texts'] == 3


@pytest.mark.asyncio
async def test_a_chunk_with_a_retention_keeps_only_the_items_read_before_the_bound(
    calls: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict[str, Any] = {}

    async def old(_session: Any, _project: Any, items: Any, days: int) -> list[int]:
        seen['old'] = (list(items), days)
        calls.append('old')
        return [12]

    async def affected(_session: Any, _project: Any, items: Any) -> list[int]:
        seen['affected'] = list(items)
        return list(items)

    monkeypatch.setattr(purge.rows, 'items_read_before', old)
    monkeypatch.setattr(purge.rows, 'affected_items', affected)
    await purge.purge_chunk(None, PROJECT, [1, 2], CLASSES, 30)  # type: ignore[arg-type]
    assert calls[:2] == ['scoped', 'old']
    assert seen == {'old': ([11, 12], 30), 'affected': [12]}


@pytest.mark.asyncio
async def test_a_mode_purge_chunk_does_not_ask_the_age(
    calls: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    async def old(*_a: Any, **_k: Any) -> list[int]:
        raise AssertionError('the age is a retention question')

    monkeypatch.setattr(purge.rows, 'items_read_before', old)
    await purge.purge_chunk(None, PROJECT, [1, 2], CLASSES)  # type: ignore[arg-type]


def test_the_age_statements_bound_the_runs_by_the_project_and_the_days() -> None:
    for statement in (purge.rows.RUN_BEFORE, purge.rows.ITEMS_READ_BEFORE):
        assert ':project' in statement.text
        assert ':days' in statement.text
    assert 'NOT EXISTS' in purge.rows.ITEMS_READ_BEFORE.text


@pytest.mark.asyncio
async def test_the_scope_is_the_marked_profiles_classes_in_lower_case(job: dict[str, Any]) -> None:
    await purge.run_purge_job(FakeJobContext())
    assert job['scopes'] == [('car', 'truck'), ('car', 'truck')]
    job['profile'] = SimpleNamespace(plate_text=True, parent_classes=frozenset())
    assert await purge.purge_scope(None, PROJECT) == ()  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_the_job_walks_the_photos_by_key_sums_the_counts_and_audits_once(
    job: dict[str, Any],
) -> None:
    ctx = FakeJobContext()
    totals = await purge.run_purge_job(ctx)
    assert job['after'] == [0, 2, 3]
    assert ctx.checkpoints == [
        {'after': 0, 'paused': 1},
        {'after': 2, 'paused': 1},
        {'after': 3, 'paused': 1},
    ]
    assert job['guards'] == 2
    assert job['stored'][-1]['before_box_texts'] == 3
    assert (totals['before_box_texts'], totals['after_box_texts']) == (3, 0)
    assert job['finished'] == [('plate_text', purge.NAMES)]
    assert job['failed'] == []


@pytest.mark.asyncio
async def test_the_region_stage_is_paused_for_the_run_and_resumed_after(
    job: dict[str, Any],
) -> None:
    await purge.run_purge_job(FakeJobContext())
    assert job['pauses'] == [('pause', None), ('resume', True)]


@pytest.mark.asyncio
async def test_a_pause_the_owner_set_before_stays_set(job: dict[str, Any]) -> None:
    job['already_paused'] = True
    ctx = FakeJobContext()
    await purge.run_purge_job(ctx)
    assert job['pauses'] == [('pause', None), ('resume', False)]
    assert ctx.checkpoints[0]['paused'] == 0


@pytest.mark.asyncio
async def test_the_pause_this_run_made_is_checkpointed_before_the_first_chunk(
    job: dict[str, Any],
) -> None:
    class Ctx(FakeJobContext):
        photo_pages_read_at_first_checkpoint: int | None = None

        async def checkpoint(self, cursor: dict[str, int]) -> None:
            if self.photo_pages_read_at_first_checkpoint is None:
                self.photo_pages_read_at_first_checkpoint = len(job['after'])
            await super().checkpoint(cursor)

    ctx = Ctx()
    await purge.run_purge_job(ctx)
    assert ctx.photo_pages_read_at_first_checkpoint == 0
    assert ctx.checkpoints[0] == {'after': 0, 'paused': 1}


@pytest.mark.asyncio
async def test_a_run_that_died_in_its_first_chunk_resumes_and_lifts_the_pause_it_made(
    job: dict[str, Any],
) -> None:
    job['chunk_error'] = RuntimeError('killed in the first chunk')
    first = FakeJobContext()
    with pytest.raises(RuntimeError, match='first chunk'):
        await purge.run_purge_job(first)
    assert first.checkpoints == [{'after': 0, 'paused': 1}]
    job['chunk_error'] = None
    job['already_paused'] = True  # the first run's flag is still on the disk
    job['pauses'].clear()
    job['pages'] = [[]]
    await purge.run_purge_job(FakeJobContext(resume_from=first.checkpoints[-1]))
    assert job['pauses'] == [('pause', True), ('resume', True)]


@pytest.mark.asyncio
async def test_the_scope_is_read_again_in_every_chunk(
    job: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    profiles = iter(
        [
            SimpleNamespace(plate_text=True, parent_classes=frozenset({'car'})),
            SimpleNamespace(plate_text=True, parent_classes=frozenset({'car'})),
            SimpleNamespace(plate_text=True, parent_classes=frozenset({'bus'})),
        ]
    )

    async def profile(_session: Any, _project: uuid.UUID) -> Any:
        return next(profiles)

    monkeypatch.setattr(purge, 'active_region_profile', profile)
    await purge.run_purge_job(FakeJobContext())
    assert job['scopes'] == [('car',), ('bus',)]


@pytest.mark.asyncio
async def test_a_profile_that_stops_marking_plate_text_mid_run_stops_the_run(
    job: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    profiles = iter(
        [
            SimpleNamespace(plate_text=True, parent_classes=frozenset({'car'})),
            SimpleNamespace(plate_text=True, parent_classes=frozenset({'car'})),
            SimpleNamespace(plate_text=False, parent_classes=frozenset()),
        ]
    )

    async def profile(_session: Any, _project: uuid.UUID) -> Any:
        return next(profiles)

    monkeypatch.setattr(purge, 'active_region_profile', profile)
    with pytest.raises(purge.PlateTextNotMarkedError):
        await purge.run_purge_job(FakeJobContext())
    assert job['failed'] == [('plate_text', purge.NAMES)]
    assert job['pauses'][-1] == ('resume', True)


@pytest.mark.asyncio
async def test_the_stage_is_resumed_and_the_failure_audited_when_a_chunk_fails(
    job: dict[str, Any],
) -> None:
    job['chunk_error'] = RuntimeError('boom')
    with pytest.raises(RuntimeError, match='boom'):
        await purge.run_purge_job(FakeJobContext())
    assert job['pauses'] == [('pause', None), ('resume', True)]
    assert job['failed'] == [('plate_text', purge.NAMES)]
    assert job['finished'] == []


@pytest.mark.asyncio
async def test_a_mode_set_back_to_raw_mid_run_audits_what_was_removed(
    job: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    modes = iter(['off', 'off', 'raw'])

    async def mode(_session: Any, _project: uuid.UUID) -> str:
        return next(modes)

    monkeypatch.setattr(purge, 'project_mode', mode)
    with pytest.raises(purge.PlateTextPurgeRefusedError):
        await purge.run_purge_job(FakeJobContext())
    assert job['guards'] == 1
    assert job['failed'] == [('plate_text', purge.NAMES)]
    assert job['pauses'][-1] == ('resume', True)


@pytest.mark.asyncio
async def test_a_resumed_job_starts_after_its_checkpoint_and_lifts_its_own_pause(
    job: dict[str, Any],
) -> None:
    job['pages'] = [[]]
    await purge.run_purge_job(FakeJobContext(resume_from={'after': 2, 'paused': 1}))
    assert job['after'] == [2]
    assert job['pauses'] == [('pause', True), ('resume', True)]


@pytest.mark.asyncio
async def test_a_cancelled_job_stops_at_a_chunk_boundary_and_audits_a_failed_row(
    job: dict[str, Any],
) -> None:
    # the checkpoint before the first chunk is the first of two: the run stops after one chunk
    await purge.run_purge_job(FakeJobContext(cancel_after=2))
    assert job['after'] == [0]
    assert job['finished'] == []
    assert job['failed'] == [('plate_text', purge.NAMES)]
    assert job['pauses'][-1] == ('resume', True)


@pytest.mark.asyncio
async def test_a_finished_row_is_not_run_again(job: dict[str, Any]) -> None:
    job['row_state'] = 'done'
    await purge.run_purge_job(FakeJobContext())
    assert job['after'] == []
    assert (job['finished'], job['failed'], job['pauses']) == ([], [], [])


@pytest.mark.asyncio
async def test_the_project_count_adds_every_page_of_photos_for_the_scoped_items(
    job: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    found = iter([{**ZERO, 'box_texts': 2}, {**ZERO, 'box_texts': 1, 'crop_lines': 4}])
    seen: list[tuple[str, ...]] = []

    async def counts(*_a: Any, **_k: Any) -> dict[str, int]:
        return next(found)

    async def items(
        _session: Any, _project: uuid.UUID, photos: list[int], classes: Any
    ) -> list[int]:
        seen.append(tuple(classes))
        return photos

    monkeypatch.setattr(purge.rows, 'chunk_counts', counts)
    monkeypatch.setattr(purge.rows, 'scoped_items', items)
    total = await purge.count_project(None, PROJECT, CLASSES)  # type: ignore[arg-type]
    assert job['after'] == [0, 2, 3]
    assert seen == [CLASSES, CLASSES]
    assert (total['box_texts'], total['crop_lines'], total['box_state']) == (3, 4, 0)


def _video_moves(**over: int) -> dict[str, int]:
    return {**dict.fromkeys(purge.VIDEO_MOVES, 0), **over}


@pytest.mark.asyncio
async def test_a_library_takes_its_videos_after_its_photos_until_a_chunk_takes_nothing(
    job: dict[str, Any],
) -> None:
    job['video'] = [
        _video_moves(video_readings_deleted=4, video_boxes_cleared=2),
        _video_moves(text_alerts_deleted=1, known_deleted=3),
    ]
    with bind_project(_record('library')):
        totals = await purge.run_purge_job(FakeJobContext())
    assert job['video_calls'] == [None, None, None]
    assert job['after'] == [0, 2, 3]  # the photos were walked first
    assert (totals['video_readings_deleted'], totals['video_boxes_cleared']) == (4, 2)
    assert (totals['text_alerts_deleted'], totals['known_deleted']) == (1, 3)
    assert job['finished'] == [('plate_text', purge.NAMES)]
    assert (
        job['guards'] == 5
    )  # two photo chunks and three video chunks, the last of which took nothing


@pytest.mark.asyncio
async def test_a_workspace_holds_no_video_so_no_video_chunk_runs(job: dict[str, Any]) -> None:
    await purge.run_purge_job(FakeJobContext())
    assert job['video_calls'] == []


@pytest.mark.asyncio
async def test_a_retention_run_passes_its_bound_to_the_video_chunks(job: dict[str, Any]) -> None:
    job['mode'] = 'raw'
    with bind_project(_record('library')):
        await purge.run_purge_job(FakeJobContext(params={'retention_days': 30}))
    assert job['video_calls'] == [30]


@pytest.mark.asyncio
async def test_a_video_chunk_still_refuses_unless_the_mode_is_off(
    job: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The mode is read again in every video chunk, as in every photo chunk."""
    job['pages'] = [[]]
    modes = iter(['off', 'off', 'raw'])

    async def mode(_session: Any, _project: uuid.UUID) -> str:
        return next(modes)

    job['video'] = [_video_moves(video_readings_deleted=1)]
    monkeypatch.setattr(purge, 'project_mode', mode)
    with bind_project(_record('library')), pytest.raises(purge.PlateTextPurgeRefusedError):
        await purge.run_purge_job(FakeJobContext())
    assert job['failed'] == [('plate_text', purge.NAMES)]


@pytest.mark.asyncio
async def test_a_cancelled_run_stops_between_video_chunks_and_audits_a_failed_row(
    job: dict[str, Any],
) -> None:
    job['video'] = [_video_moves(video_readings_deleted=1)] * 5
    ctx = FakeJobContext()
    ctx.cancel_now()
    with bind_project(_record('library')):
        await purge.run_purge_job(ctx)
    assert job['video_calls'] == []
    assert job['failed'] == [('plate_text', purge.NAMES)]
    assert job['finished'] == []


@pytest.fixture
def video_rows(monkeypatch: pytest.MonkeyPatch) -> list[tuple[Any, ...]]:
    log: list[tuple[Any, ...]] = []

    def recorder(name: str, value: Any):
        async def call(_session: Any, _project: uuid.UUID, *args: Any, **_k: Any) -> Any:
            log.append((name, *args))
            return value

        return call

    for name, value in (
        ('delete_video_readings', [5, 5, 7]),
        ('boxes_read_before', [5, 7]),
        ('delete_readings_of', 3),
        ('clear_box_text', 2),
        ('clear_text_boxes', 1),
        ('delete_text_alerts', 4),
        ('delete_known', 6),
    ):
        monkeypatch.setattr(purge.rows, name, recorder(name, value))
    return log


@pytest.mark.asyncio
async def test_a_purge_chunk_takes_every_video_store_including_the_known_vehicles(
    video_rows: list[tuple[Any, ...]],
) -> None:
    moves = await purge.purge_video_chunk(None, PROJECT)  # type: ignore[arg-type]
    assert moves == {
        'video_readings_deleted': 3,
        'video_boxes_cleared': 3,
        'text_alerts_deleted': 4,
        'known_deleted': 6,
    }
    assert ('clear_box_text', [5, 7]) in video_rows
    assert ('delete_text_alerts', purge.VIDEO_CHUNK, None) in video_rows
    assert ('delete_known', purge.VIDEO_CHUNK) in video_rows


@pytest.mark.asyncio
async def test_a_retention_chunk_takes_old_boxes_and_alerts_and_leaves_the_known_vehicles(
    video_rows: list[tuple[Any, ...]],
) -> None:
    moves = await purge.purge_video_chunk(None, PROJECT, 30)  # type: ignore[arg-type]
    assert moves == {
        'video_readings_deleted': 3,
        'video_boxes_cleared': 2,
        'text_alerts_deleted': 4,
        'known_deleted': 0,
    }
    names = [row[0] for row in video_rows]
    assert 'delete_known' not in names
    assert 'delete_video_readings' not in names
    assert ('boxes_read_before', 30, purge.VIDEO_CHUNK) in video_rows
    assert ('delete_text_alerts', purge.VIDEO_CHUNK, 30) in video_rows


def test_the_video_moves_and_sinks_are_named_in_the_audit_row() -> None:
    assert set(purge.VIDEO_MOVES) <= set(purge.NAMES)
    assert purge.rows.VIDEO_SINKS == (
        'still_box_texts',
        'video_box_text',
        'text_alerts',
        'known_vehicles',
    )


@pytest.mark.asyncio
async def test_the_dry_run_counts_the_videos_of_a_library_only(
    job: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    async def video_counts(*_a: Any, **_k: Any) -> dict[str, int]:
        return {'still_box_texts': 8, 'video_box_text': 6, 'text_alerts': 2, 'known_vehicles': 1}

    monkeypatch.setattr(purge.rows, 'video_counts', video_counts)
    monkeypatch.setattr(purge.rows, 'photo_page', _returning([]))
    workspace = await purge.count_project(None, PROJECT)  # type: ignore[arg-type]
    assert 'still_box_texts' not in workspace
    with bind_project(_record('library')):
        library = await purge.count_project(None, PROJECT)  # type: ignore[arg-type]
    assert (library['still_box_texts'], library['known_vehicles']) == (8, 1)


@pytest.mark.asyncio
async def test_what_a_library_has_left_names_its_videos(monkeypatch: pytest.MonkeyPatch) -> None:
    class Row(SimpleNamespace):
        pass

    class Session:
        async def execute(self, statement: Any, _params: Any) -> Any:
            row = (
                Row(box_texts=0)
                if statement is purge.rows.READINGS_LEFT
                else Row(still_box_texts=1, video_box_text=0, text_alerts=0, known_vehicles=0)
            )
            return SimpleNamespace(one=lambda: row)

    async def txt(*_a: Any, **_k: Any) -> int:
        return 0

    monkeypatch.setattr(purge.rows, 'count_box_text', txt)
    left = await purge.rows.readings_left(Session(), PROJECT)  # type: ignore[arg-type]
    assert left == {
        'box_texts': 0,
        'txt': 0,
        'still_box_texts': 1,
        'video_box_text': 0,
        'text_alerts': 0,
        'known_vehicles': 0,
    }
    assert any(left.values())
