"""The re-index adapter over the record and the vector tables (no database: the repositories are faked).

What the run does to a space's table: it pages the record by key, hands the encoder each photo by its
stored key, writes each batch against the revision read, records why a subject has no vector,
builds the index before the space is ready, and clears a failed or retired space.
"""

from __future__ import annotations

import datetime as dt
import uuid
from contextlib import asynccontextmanager
from typing import Any

import pytest

from src.db import vector_ddl
from src.db.repos import embedding_spaces as repo, reindex_reads as reads
from src.db.repos.vectors import VectorRow
from src.db.vector_names import lock_key_of
from src.domain.embedding_spaces import Role, Status, Target, VectorIndexSpec
from src.services.embedding_spaces import reindex_vectors as mod
from src.services.embedding_spaces.reindex import ReindexMode, VectorWrite


pytestmark = pytest.mark.asyncio

PROJECT = uuid.uuid4()
SHA = 'a' * 64


def _space(target: Target = Target.ITEM, status: Status = Status.BUILDING) -> repo.SpaceRow:
    code = vector_ddl.TARGET_CODES[target]
    return repo.SpaceRow(
        id=uuid.uuid4(),
        project_id=PROJECT,
        space_key='pe_core_l14_336_v1',
        model_version_id=uuid.uuid4(),
        target=target,
        dim=2,
        role=Role.CANDIDATE,
        status=status,
        vector_field='vec_k',
        vector_table=f'vec.v12_{code}_pe_core_l14_336_v1',
        vector_index=VectorIndexSpec(),
        revision=1,
        built_by_job_id=None,
        ready_at=None,
        retired_at=None,
        created_at=dt.datetime.now(dt.UTC),
        created_by='t',
    )


def _doc(key: int, *, sha: str | None = SHA, rev: int = 0) -> reads.ReadDoc:
    return reads.ReadDoc(key, (0.0, 0.0, 0.5, 0.5), rev, f'source/p{key}.jpg', 10, 'b' * 32, sha)


@pytest.fixture
def calls(monkeypatch: pytest.MonkeyPatch) -> dict[str, list[Any]]:
    log: dict[str, list[Any]] = {}

    @asynccontextmanager
    async def tx(_session: Any, _project: Any):
        yield

    class _Factory:
        def __call__(self) -> Any:
            @asynccontextmanager
            async def session():
                yield object()

            return session()

    monkeypatch.setattr(mod, 'async_session_factory', _Factory)
    monkeypatch.setattr(mod, 'project_tx', tx)

    def record(name: str, positional_from: int = 0) -> Any:
        async def call(*args: Any, **_kwargs: Any) -> None:
            log.setdefault(name, []).append(args[positional_from:])

        return call

    monkeypatch.setattr(mod, 'lock_items', record('lock_items', 1))
    monkeypatch.setattr(mod, 'replace_vectors', record('replace_vectors', 1))
    monkeypatch.setattr(mod, 'replace_box_vectors', record('replace_box_vectors', 1))
    monkeypatch.setattr(mod, 'record_gaps', record('record_gaps', 2))
    monkeypatch.setattr(mod.build, 'build_index', record('build_index'))
    monkeypatch.setattr(mod.build, 'reset_table', record('reset_table'))
    monkeypatch.setattr(mod.build, 'retire_table', record('retire_table'))
    monkeypatch.setattr(mod.ddl, 'create_space_tables', record('create_space_tables'))
    return log


async def test_a_page_reads_the_record_after_the_cursor_and_carries_each_photo(
    monkeypatch: pytest.MonkeyPatch, calls: dict[str, list[Any]]
) -> None:
    seen: list[dict[str, Any]] = []

    async def page_docs(_s: Any, _p: Any, target: Target, table: str, **kw: Any) -> list[Any]:
        seen.append({'target': target, 'table': table, **kw})
        return [_doc(5), _doc(6, sha=None)]

    monkeypatch.setattr(mod.reads, 'page_docs', page_docs)
    space = _space()
    refs = await mod.RecordReindexIndex().page(space, ReindexMode.BACKFILL, {}, None, 64)

    assert seen == [
        {
            'target': Target.ITEM,
            'table': space.vector_table,
            'after': 0,
            'limit': 64,
            'missing_only': True,
        }
    ]
    assert [r.key for r in refs] == [5, 6]
    assert refs[0].photo is not None
    assert refs[0].photo.key == 'source/p5.jpg'
    assert refs[1].photo is None  # a photo the front has not hashed cannot be sent to the engine


async def test_a_scope_is_refused() -> None:
    with pytest.raises(ValueError, match='scope'):
        await mod.RecordReindexIndex().page(_space(), ReindexMode.BUILD, {'x': 1}, None, 10)


async def test_a_backfill_counts_what_has_no_vector(
    monkeypatch: pytest.MonkeyPatch, calls: dict[str, list[Any]]
) -> None:
    async def total(*_a: Any) -> int:
        return 100

    async def stored(*_a: Any) -> int:
        return 30

    monkeypatch.setattr(mod.reads, 'count_subjects', total)
    monkeypatch.setattr(mod.reads, 'count_stored', stored)
    index = mod.RecordReindexIndex()
    assert await index.count(_space(), ReindexMode.BUILD, {}) == 100
    assert await index.count(_space(), ReindexMode.BACKFILL, {}) == 70


async def test_a_write_skips_the_subject_that_moved_or_vanished(
    monkeypatch: pytest.MonkeyPatch, calls: dict[str, list[Any]]
) -> None:
    async def now(*_a: Any) -> dict[int, int]:
        return {1: 5, 2: 6}

    monkeypatch.setattr(mod.reads, 'current_revisions', now)
    space = _space()
    writes = [
        VectorWrite(1, [0.5, 0.5], 5),
        VectorWrite(2, [1.0, 0.0], 5),
        VectorWrite(3, [1.0], 0),
    ]
    out = await mod.RecordReindexIndex().write(space, writes)

    assert out == {1: 'written', 2: 'moved', 3: 'missing'}
    assert calls['lock_items'] == [([1, 2, 3],)]  # the item rows are locked before the guard
    [(project, lock_key, row_space, rows)] = calls['replace_vectors']
    assert (project, lock_key) == (PROJECT, lock_key_of(space.vector_table))
    assert row_space is space
    assert rows == [VectorRow(1, [0.5, 0.5], 5)]


async def test_a_box_write_locks_the_items_of_the_boxes_and_goes_through_the_box_writer(
    monkeypatch: pytest.MonkeyPatch, calls: dict[str, list[Any]]
) -> None:
    async def items_of(_s: Any, _p: Any, _keys: Any) -> list[int]:
        return [40, 41]

    async def now(*_a: Any) -> dict[int, int]:
        return {7: 2}

    monkeypatch.setattr(mod.reads, 'item_keys_of_boxes', items_of)
    monkeypatch.setattr(mod.reads, 'current_revisions', now)
    space = _space(Target.BOX)
    out = await mod.RecordReindexIndex().write(space, [VectorWrite(7, [0.5, 0.5], 2)])

    assert out == {7: 'written'}
    assert calls['lock_items'] == [([40, 41],)]
    assert calls['replace_box_vectors'] == [(PROJECT, space.space_key, [(7, [0.5, 0.5])])]
    assert 'replace_vectors' not in calls


async def test_a_failed_subject_gets_a_gap_and_a_moved_one_writes_nothing(
    calls: dict[str, list[Any]],
) -> None:
    space = _space()
    index = mod.RecordReindexIndex()
    await index.mark(space, [4], 'deferred')
    assert 'record_gaps' not in calls
    await index.mark(space, [4, 9], 'failed')
    assert calls['record_gaps'] == [(space.id, [(4, 'failed'), (9, 'failed')])]


def _rows(monkeypatch: pytest.MonkeyPatch, held: int) -> None:
    async def count_stored(_s: Any, _table: str) -> int:
        return held

    monkeypatch.setattr(mod.reads, 'count_stored', count_stored)


async def test_the_index_is_built_after_the_fill_sized_for_the_rows_and_recorded(
    monkeypatch: pytest.MonkeyPatch, calls: dict[str, list[Any]]
) -> None:
    """1M vectors: 1,024 lists (``src.domain.vector_index.target_lists``); the space records the spec."""
    _rows(monkeypatch, 1_000_000)
    monkeypatch.setattr(mod.repo, 'set_vector_index', _record_into(calls, 'set_vector_index'))
    space = _space()
    await mod.RecordReindexIndex().finish(space)
    sized = VectorIndexSpec(lists=1024, sampling_factor=256)
    assert calls['build_index'] == [(space.vector_table, sized)]
    assert calls['set_vector_index'] == [(space.project_id, space.id, sized)]


async def test_an_index_already_sized_for_its_rows_records_nothing_new(
    monkeypatch: pytest.MonkeyPatch, calls: dict[str, list[Any]]
) -> None:
    _rows(monkeypatch, 5_000)
    monkeypatch.setattr(mod.repo, 'set_vector_index', _record_into(calls, 'set_vector_index'))
    space = _space()  # VectorIndexSpec(): one list, what 5,000 rows get
    await mod.RecordReindexIndex().finish(space)
    assert calls['build_index'] == [(space.vector_table, space.vector_index)]
    assert 'set_vector_index' not in calls


def _record_into(log: dict[str, list[Any]], name: str) -> Any:
    async def call(_session: Any, *args: Any) -> None:
        log.setdefault(name, []).append(args)

    return call


@pytest.mark.parametrize(
    ('status', 'expected'), [(Status.FAILED, 'reset_table'), (Status.RETIRING, 'retire_table')]
)
async def test_clear_empties_a_failed_space_and_drops_a_retired_one(
    calls: dict[str, list[Any]], status: Status, expected: str
) -> None:
    await mod.RecordReindexIndex().clear(_space(status=status))
    assert list(calls) == [expected]


async def test_stored_vectors_are_read_back_as_numbers(
    monkeypatch: pytest.MonkeyPatch, calls: dict[str, list[Any]]
) -> None:
    async def stored(*_a: Any) -> dict[int, str]:
        return {3: '[0.5,-0.25]'}

    monkeypatch.setattr(mod.reads, 'stored_texts', stored)
    assert await mod.RecordReindexIndex().read_vectors(_space(), [3]) == {3: [0.5, -0.25]}


async def test_the_page_statement_is_a_keyset_with_no_offset() -> None:
    table = vector_ddl.qualified(12, 'item', 'pe_core_l14_336_v1')
    sql = reads.page_sql(Target.ITEM, table, missing_only=True)
    assert 's.item_key > :after' in sql
    assert 'ORDER BY s.item_key LIMIT :limit' in sql
    assert 'OFFSET' not in sql
    assert f'NOT EXISTS (SELECT 1 FROM {table} v WHERE v.subject_key = s.item_key)' in sql
    assert 'NOT EXISTS' not in reads.page_sql(Target.ITEM, table, missing_only=False)


async def test_a_box_page_keeps_the_embeddable_states_and_the_totals_read_the_summaries() -> None:
    table = vector_ddl.qualified(12, 'box', 'pe_core_l14_336_v1')
    assert 'bs.state = ANY' in reads.page_sql(Target.BOX, table, missing_only=False)
    assert 'sum_box_now' in reads.total_sql(Target.BOX)
    assert 'sum_items_now' in reads.total_sql(Target.ITEM)
    assert 'sum_photos_now' in reads.total_sql(Target.FRAME)


async def test_a_table_name_that_vector_ddl_would_not_build_is_refused() -> None:
    with pytest.raises(vector_ddl.VectorDdlError):
        reads.page_sql(Target.ITEM, 'vec.items; DROP TABLE x', missing_only=True)


async def test_an_item_text_space_is_not_filled_from_the_record() -> None:
    with pytest.raises(ValueError, match='item_text'):
        reads.total_sql(Target.ITEM_TEXT)
