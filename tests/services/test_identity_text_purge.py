"""The purge of text on an object, offline: its refusals, its chunk order, its resume and its counts.

The statements run against PostgreSQL in ``tests/db/test_identity_text_purge.py``; here the repository
calls, the runner and the context are replaced by recorders. Synthetic marks only.
"""

from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from typing import Any

import pytest

from src.db.repos import erasure as erasure_repo, identity_text_claims as claims
from src.services.curation import identity_text_purge as purge


PROJECT = uuid.UUID(int=7)
ROW_ID = uuid.UUID(int=9)
ZERO = dict.fromkeys(purge.rows.SINKS, 0)


def test_a_drawn_box_is_inserted_again_without_its_text_and_without_its_id() -> None:
    row: dict[str, Any] = {
        'claim_id': 4,
        'kind': 'box_created',
        'payload': {'bbox': [0.1, 0.1, 0.2, 0.2], 'text': 'ZZ99QQ88', 'state': 'accepted'},
        'op_id': None,
    }
    again = claims._without_text(row)
    assert 'claim_id' not in again
    assert again['payload'] == {'bbox': [0.1, 0.1, 0.2, 0.2], 'text': None, 'state': 'accepted'}
    assert row['payload']['text'] == 'ZZ99QQ88'


def test_any_other_claim_is_inserted_again_as_it_was() -> None:
    row = {'claim_id': 5, 'kind': 'box_moved', 'payload': {'bbox': [0.2, 0.2, 0.3, 0.3]}}
    assert claims._without_text(row) == {'kind': 'box_moved', 'payload': row['payload']}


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

    monkeypatch.setattr(purge, 'item_keys_of_photos', recorder('items_of_photos', [11, 12]))
    monkeypatch.setattr(purge.rows, 'chunk_counts', counts)
    monkeypatch.setattr(purge.rows, 'affected_items', recorder('affected', [11]))
    monkeypatch.setattr(purge, 'lock_photos', recorder('lock_photos', []))
    monkeypatch.setattr(purge, 'lock_items', recorder('lock_items', []))
    monkeypatch.setattr(purge.rows, 'delete_box_texts', recorder('delete_box_texts', 2))
    monkeypatch.setattr(purge.claims, 'delete_text_set_claims', recorder('delete_set', 1))
    monkeypatch.setattr(purge.claims, 'rewrite_text_created_claims', recorder('rewrite', 3))
    monkeypatch.setattr(purge, 'fold_context', recorder('context', None))
    monkeypatch.setattr(purge, 'apply', recorder('apply', None))
    monkeypatch.setattr(purge, 'remove_lines_on_boxes', recorder('lines', 4))
    return log


@pytest.mark.asyncio
async def test_a_chunk_locks_deletes_rewrites_refolds_and_scrubs_in_that_order(
    calls: list[str],
) -> None:
    done = await purge.purge_chunk(None, PROJECT, [1, 2])  # type: ignore[arg-type]
    assert calls == [
        'items_of_photos',
        'count',
        'affected',
        'lock_photos',
        'lock_items',
        'delete_box_texts',
        'delete_set',
        'rewrite',
        'context',
        'apply',
        'lines',
        'count',
    ]
    assert done['before_box_texts'] == 2
    assert done['before_claims_text_set'] == 1
    assert {done[f'after_{s}'] for s in purge.rows.SINKS} == {0}
    assert (done['box_texts_deleted'], done['claims_text_set_deleted']) == (2, 1)
    assert (done['claims_rewritten'], done['lines_removed'], done['items_refolded']) == (3, 4, 1)
    assert done['photos_seen'] == 2


@pytest.mark.asyncio
async def test_a_chunk_with_nothing_to_remove_writes_nothing(
    calls: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    both = iter([ZERO, ZERO])

    async def counts(*_a: Any, **_k: Any) -> dict[str, int]:
        calls.append('count')
        return next(both)

    monkeypatch.setattr(purge.rows, 'chunk_counts', counts)
    done = await purge.purge_chunk(None, PROJECT, [1, 2])  # type: ignore[arg-type]
    assert calls == ['items_of_photos', 'count', 'count']
    assert done['box_texts_deleted'] == done['claims_rewritten'] == done['lines_removed'] == 0


class FakeCtx:
    job_id = uuid.UUID(int=1)

    def __init__(
        self, resume: dict[str, int] | None = None, cancel_after: int | None = None
    ) -> None:
        self.resume_from = resume
        self.checkpoints: list[dict[str, int]] = []
        self.cancel_after = cancel_after

    def cancelled(self) -> bool:
        return self.cancel_after is not None and len(self.checkpoints) >= self.cancel_after

    async def checkpoint(self, cursor: dict[str, int]) -> None:
        self.checkpoints.append(cursor)

    async def progress(self, *_a: Any, **_k: Any) -> None:
        return None

    @asynccontextmanager
    async def session(self):
        yield object()


@pytest.fixture
def job(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    state: dict[str, Any] = {
        'mode': 'off',
        'pages': [[1, 2], [3], []],
        'after': [],
        'guards': 0,
        'finished': [],
        'stored': [],
        'row_state': erasure_repo.RUNNING,
    }

    @asynccontextmanager
    async def bound(_ctx: Any):
        yield PROJECT

    async def mode(_session: Any, _project: uuid.UUID) -> str:
        return state['mode']

    async def open_row(*_a: Any, **_k: Any) -> Any:
        return erasure_repo.JobRow(ROW_ID, PROJECT, state['row_state'], {}, ())

    async def page(_session: Any, _project: uuid.UUID, after: int, _limit: int) -> list[int]:
        state['after'].append(after)
        return state['pages'].pop(0)

    async def chunk(_session: Any, _project: uuid.UUID, photos: list[int]) -> dict[str, int]:
        return {'photos_seen': len(photos), 'before_box_texts': len(photos), 'after_box_texts': 0}

    async def guard(_session: Any, row_id: uuid.UUID) -> None:
        assert row_id == ROW_ID
        state['guards'] += 1

    async def store(_session: Any, _project: uuid.UUID, _row: uuid.UUID, counts: Any, files: Any):
        assert files == []
        state['stored'].append(dict(counts))

    async def finish(job_id: uuid.UUID, kind: str, names: tuple[str, ...]) -> None:
        state['finished'].append((kind, names))

    monkeypatch.setattr(purge, 'bound_job_project', bound)
    monkeypatch.setattr(purge, 'project_mode', mode)
    monkeypatch.setattr(purge.runner, 'open_row', open_row)
    monkeypatch.setattr(purge.rows, 'photo_page', page)
    monkeypatch.setattr(purge, 'purge_chunk', chunk)
    monkeypatch.setattr(purge.repo, 'set_guard', guard)
    monkeypatch.setattr(purge.repo, 'finish_chunk', store)
    monkeypatch.setattr(purge.runner, 'finish', finish)
    return state


@pytest.mark.asyncio
async def test_the_job_refuses_unless_the_mode_is_off_and_touches_nothing(
    job: dict[str, Any],
) -> None:
    job['mode'] = 'raw'
    with pytest.raises(purge.IdentityTextPurgeRefusedError) as refused:
        await purge.run_purge_job(FakeCtx())  # type: ignore[arg-type]
    assert refused.value.code == 'identity_text_not_off'
    assert job['guards'] == 0
    assert job['after'] == []


@pytest.mark.asyncio
async def test_the_job_walks_the_photos_by_key_sums_the_counts_and_audits_once(
    job: dict[str, Any],
) -> None:
    ctx = FakeCtx()
    totals = await purge.run_purge_job(ctx)  # type: ignore[arg-type]
    assert job['after'] == [0, 2, 3]
    assert ctx.checkpoints == [{'after': 2}, {'after': 3}]
    assert job['guards'] == 2
    assert job['stored'][-1]['before_box_texts'] == 3
    assert totals['before_box_texts'] == 3
    assert totals['after_box_texts'] == 0
    assert job['finished'] == [('identity_text', purge.NAMES)]


@pytest.mark.asyncio
async def test_a_resumed_job_starts_after_its_checkpoint(job: dict[str, Any]) -> None:
    job['pages'] = [[]]
    await purge.run_purge_job(FakeCtx({'after': 2}))  # type: ignore[arg-type]
    assert job['after'] == [2]


@pytest.mark.asyncio
async def test_a_cancelled_job_stops_at_a_chunk_boundary_and_is_not_finished(
    job: dict[str, Any],
) -> None:
    await purge.run_purge_job(FakeCtx(cancel_after=1))  # type: ignore[arg-type]
    assert job['after'] == [0]
    assert job['finished'] == []


@pytest.mark.asyncio
async def test_a_finished_row_is_not_run_again(job: dict[str, Any]) -> None:
    job['row_state'] = 'done'
    await purge.run_purge_job(FakeCtx())  # type: ignore[arg-type]
    assert job['after'] == []
    assert job['finished'] == []


@pytest.mark.asyncio
async def test_the_project_count_adds_every_page_of_photos(
    job: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    found = iter([{**ZERO, 'box_texts': 2}, {**ZERO, 'box_texts': 1, 'lines': 4}])

    async def counts(*_a: Any, **_k: Any) -> dict[str, int]:
        return next(found)

    async def items(_session: Any, photos: list[int]) -> list[int]:
        return photos

    monkeypatch.setattr(purge.rows, 'chunk_counts', counts)
    monkeypatch.setattr(purge, 'item_keys_of_photos', items)
    total = await purge.count_project(None, PROJECT)  # type: ignore[arg-type]
    assert job['after'] == [0, 2, 3]
    assert (total['box_texts'], total['lines'], total['box_state']) == (3, 4, 0)
