"""The VLM answer writers, with the repository calls replaced by recorders (no database).

What a server does with the same statements (two sessions, a person's label racing a batch) is in
``tests/db/test_vlm_opinion_race.py`` (pending the wave run).
"""

from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any

import pytest
from sqlalchemy.dialects import postgresql
from sqlalchemy.sql.functions import now

from src.db.repos import results
from src.db.repos.assist_answers import StoredAnswer
from src.db.repos.photo_reads import CropSource, PhotoSource
from src.db.repos.upserts import upsert_distinct
from src.domain.item_geometry import crop_revision
from src.services.curation import vlm_record_write as writer
from src.services.curation.assist.slot_write import RunMeta
from src.services.curation.vlm_rows import assist_answer_row, opinion_row
from tests._fake_args import fake_session


PROJECT = uuid.UUID('00000000-0000-4000-8000-000000000001')
BOX = (0.1, 0.1, 0.5, 0.5)
MOVED = (0.2, 0.2, 0.6, 0.6)
RUN = uuid.UUID('00000000-0000-4000-8000-0000000000aa')
OLD_RUN = uuid.UUID('00000000-0000-4000-8000-0000000000bb')
OLD_TIME = datetime(2026, 11, 1, tzinfo=UTC)
META = RunMeta(
    run_id=str(RUN),
    created_at='2026-11-20T10:00:00+00:00',
    vlm_endpoint='ep',
    vlm_model='qwen',
    prompt_pack='pack',
    prompt_pack_revision=2,
)


def _crop(item_key: int, box: tuple[float, float, float, float] = BOX) -> CropSource:
    photo = PhotoSource(item_key, f'{item_key:032x}', 'a/b', 1, '00', None, 10, 10)
    return CropSource(photo, item_key, box, None, None)


class _World:
    """What the writer's repository calls saw and answer."""

    def __init__(self) -> None:
        self.locked: list[int] = []
        self.revisions: dict[int, tuple[int, int]] = {}
        self.held: set[int] = set()
        self.applied: list[dict[str, Any]] = []
        self.upserts: list[Any] = []
        self.stored: dict[int, StoredAnswer] = {}
        self.analysers: list[dict[str, Any]] = []
        self.published: list[dict[str, Any]] = []
        self.keys_by_crop: dict[str, int] = {}


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> _World:
    w = _World()

    @asynccontextmanager
    async def session_cm() -> Any:
        yield object()

    @asynccontextmanager
    async def tx(_session: Any, _project: Any) -> Any:
        yield

    async def lock_items(_s: Any, keys: Any) -> list[int]:
        w.locked = sorted(set(keys))
        return w.locked

    async def target_revisions(_s: Any, keys: Any) -> dict[int, tuple[int, int]]:
        return {k: w.revisions[k] for k in keys if k in w.revisions}

    async def held_out_among(_s: Any, keys: Any) -> set[int]:
        assert set(keys) <= set(w.locked), 'read under the item locks'
        return w.held & set(keys)

    async def get_or_create_analyser(_s: Any, **kw: Any) -> int:
        w.analysers.append(kw)
        return 42

    async def apply(_s: Any, project: Any, **kw: Any) -> None:
        w.applied.append({'project': project, **kw})

    async def fold_context(_s: Any, _p: Any) -> str:
        return 'ctx'

    async def upsert_results(_s: Any, _p: Any, writes: Any) -> int:
        w.upserts.extend(writes)
        return 1

    async def stored_answers(_s: Any, keys: Any) -> dict[int, StoredAnswer]:
        return {k: v for k, v in w.stored.items() if k in set(keys)}

    async def item_keys_by_crop_id(_s: Any, _p: Any, crop_ids: Any) -> dict[str, int]:
        return {c: w.keys_by_crop[c] for c in crop_ids if c in w.keys_by_crop}

    async def publish(updates: dict[str, dict[str, Any]]) -> None:
        w.published.append(updates)

    monkeypatch.setattr(writer, 'current_project_id', lambda: PROJECT)
    monkeypatch.setattr(writer, 'async_session_factory', lambda: session_cm)
    monkeypatch.setattr(writer, 'project_tx', tx)
    monkeypatch.setattr(writer, 'lock_items', lock_items)
    monkeypatch.setattr(writer, 'target_revisions', target_revisions)
    monkeypatch.setattr(writer, 'held_out_among', held_out_among)
    monkeypatch.setattr(writer, 'get_or_create_analyser', get_or_create_analyser)
    monkeypatch.setattr(writer, 'apply', apply)
    monkeypatch.setattr(writer, 'fold_context', fold_context)
    monkeypatch.setattr(writer, 'upsert_results', upsert_results)
    monkeypatch.setattr(writer, 'stored_answers', stored_answers)
    monkeypatch.setattr(writer, 'item_keys_by_crop_id', item_keys_by_crop_id)
    monkeypatch.setattr(writer, 'publish_classified', publish)
    return w


def _ctx() -> Any:
    return SimpleNamespace(
        labeler=SimpleNamespace(identity=SimpleNamespace(model='qwen', endpoint_ref='ep@2')),
        pack_stamp='p@1',
    )


def _revision(box: tuple[float, float, float, float] = BOX) -> tuple[int, int]:
    return (crop_revision(box), 1)


@pytest.mark.asyncio
async def test_a_row_whose_box_moved_during_the_call_is_dropped(world: _World) -> None:
    world.revisions = {1: _revision(), 2: _revision(MOVED)}
    crops = {'c1': _crop(1), 'c2': _crop(2)}
    rows = {
        'c1': opinion_row(outcome='matched', class_name='car', class_id_hint=7),
        'c2': opinion_row(outcome='matched', class_name='car', class_id_hint=7),
    }
    assert await writer.write_vlm_opinions(_ctx(), rows, crops) == 1
    [applied] = world.applied
    assert applied['item_keys'] == [1]
    [write] = applied['results']
    assert [r['item_key'] for r in write.rows] == [1]
    assert world.locked == [1, 2]


@pytest.mark.asyncio
async def test_an_item_frozen_while_the_model_ran_is_left_as_it_is(world: _World) -> None:
    world.revisions = {1: _revision(), 2: _revision()}
    world.held = {2}
    crops = {'c1': _crop(1), 'c2': _crop(2)}
    rows = {
        'c1': opinion_row(outcome='matched', class_name='car', class_id_hint=7),
        'c2': opinion_row(outcome='matched', class_name='car', class_id_hint=7),
    }
    assert await writer.write_vlm_opinions(_ctx(), rows, crops) == 1
    [applied] = world.applied
    assert applied['item_keys'] == [1]
    [write] = applied['results']
    assert [r['item_key'] for r in write.rows] == [1]
    assert [list(updates) for updates in world.published] == [['c1']]


@pytest.mark.asyncio
async def test_an_item_that_vanished_while_the_model_ran_is_skipped(world: _World) -> None:
    world.revisions = {}
    row = opinion_row(outcome='empty', empty_reason='no_answer')
    assert await writer.write_vlm_opinions(_ctx(), {'c1': row}, {'c1': _crop(1)}) == 0
    assert world.applied == []
    assert world.published == []


@pytest.mark.asyncio
async def test_an_empty_re_ask_is_written_with_the_attempt_time_and_publishes_nothing(
    world: _World,
) -> None:
    world.revisions = {1: _revision()}
    row = opinion_row(outcome='empty', empty_reason='no_answer')
    assert await writer.write_vlm_opinions(_ctx(), {'c1': row}, {'c1': _crop(1)}) == 1
    [write] = world.applied[0]['results']
    assert write.table == 'class_opinions'
    [stored] = write.rows
    assert isinstance(stored['created_at'], now)
    assert (stored['item_key'], stored['analyser_id'], stored['outcome']) == (1, 42, 'empty')
    identity = {'prompt_pack': 'p@1', 'vlm_endpoint': 'ep@2'}
    # the wire reads the pack and the endpoint back from the analyser's configuration
    assert world.analysers == [
        {
            'kind': 'vlm',
            'name': 'qwen',
            'version': '1',
            'params': identity,
            'config_ref': identity,
        }
    ]
    assert world.published == [{}]


@pytest.mark.asyncio
async def test_only_matched_answers_are_published(world: _World) -> None:
    world.revisions = {1: _revision(), 2: _revision()}
    rows = {
        'c1': opinion_row(outcome='matched', class_name='car', class_id_hint=7),
        'c2': opinion_row(outcome='unmatched', raw_class='banana'),
    }
    crops = {'c1': _crop(1), 'c2': _crop(2)}
    assert await writer.write_vlm_opinions(_ctx(), rows, crops) == 2
    assert world.published == [{'c1': {'class_id': 7, 'class_name': 'car', 'class_source': 'vlm'}}]


@pytest.mark.asyncio
async def test_a_row_with_no_crop_read_is_not_written(world: _World) -> None:
    row = opinion_row(outcome='matched', class_name='car', class_id_hint=7)
    assert await writer.write_vlm_opinions(_ctx(), {'c9': row}, {}) == 0
    assert world.locked == []


def _item_row(name: str | None = 'car') -> dict[str, Any]:
    return assist_answer_row(META, class_name=name, class_confidence='high', attributes={})


@pytest.mark.asyncio
async def test_an_item_row_never_names_box_attributes(world: _World) -> None:
    world.revisions = {1: _revision()}
    assert await writer.write_assist_answers(META, {'c1': _item_row()}, {'c1': _crop(1)}) == 1
    [write] = world.upserts
    [row] = write.rows
    assert 'box_attributes' not in row
    assert (row['item_key'], row['analyser_id'], row['run_id']) == (1, 42, RUN)
    assert world.analysers[0]['kind'] == 'assist'
    assert world.analysers[0]['config_ref'] == world.analysers[0]['params']


@pytest.mark.asyncio
async def test_an_assist_row_whose_box_moved_is_dropped(world: _World) -> None:
    world.revisions = {1: _revision(MOVED)}
    assert await writer.write_assist_answers(META, {'c1': _item_row()}, {'c1': _crop(1)}) == 0
    assert world.upserts == []


@pytest.mark.asyncio
async def test_a_box_write_keeps_other_boxes_and_the_stored_run(world: _World) -> None:
    world.keys_by_crop = {'c1': 1}
    world.stored = {
        1: StoredAnswer(
            analyser_id=5,
            run_id=OLD_RUN,
            run_created_at=OLD_TIME,
            box_attributes=[
                {'box_id': 'b1', 'attributes': [{'key': 'k', 'value': 'old'}]},
                {'box_id': 'b2', 'attributes': [{'key': 'k', 'value': 'keep'}]},
            ],
        )
    }
    new = [{'key': 'k', 'value': 'new', 'confidence': 'high'}]
    assert await writer.write_assist_box_attributes(META, {'c1': {'b1': new}}) == 1
    [write] = world.upserts
    [row] = write.rows
    assert row == {
        'item_key': 1,
        'analyser_id': 5,
        'run_id': OLD_RUN,
        'run_created_at': OLD_TIME,
        'box_attributes': [
            {'box_id': 'b2', 'attributes': [{'key': 'k', 'value': 'keep'}]},
            {'box_id': 'b1', 'attributes': new},
        ],
    }
    assert 'attributes' not in row


@pytest.mark.asyncio
async def test_a_box_write_on_an_item_without_an_answer_carries_this_run(world: _World) -> None:
    world.keys_by_crop = {'c1': 1}
    attrs = [{'key': 'k', 'value': 'v', 'confidence': 'low'}]
    assert await writer.write_assist_box_attributes(META, {'c1': {'b1': attrs}}) == 1
    [row] = world.upserts[0].rows
    assert (row['analyser_id'], row['run_id']) == (42, RUN)
    assert row['run_created_at'] == datetime(2026, 11, 20, 10, tzinfo=UTC)
    assert row['box_attributes'] == [{'box_id': 'b1', 'attributes': attrs}]


@pytest.mark.asyncio
async def test_a_box_write_for_an_unknown_crop_writes_nothing(world: _World) -> None:
    attrs = [{'key': 'k', 'value': 'v', 'confidence': 'low'}]
    assert await writer.write_assist_box_attributes(META, {'c9': {'b1': attrs}}) == 0
    assert world.upserts == []
    assert await writer.write_assist_box_attributes(META, {}) == 0


# --- the statements the rows become ---------------------------------------------------------


class _Recorder:
    def __init__(self) -> None:
        self.sql: list[str] = []

    async def execute(self, statement: Any, params: Any = None) -> Any:
        compiled = statement.compile(dialect=postgresql.dialect())
        self.sql.append(' '.join(str(compiled).split()))
        return SimpleNamespace(rowcount=1)


async def _upsert_sql(rows: list[dict[str, Any]]) -> str:
    recorder = _Recorder()
    await results.upsert_results(
        fake_session(recorder),
        PROJECT,
        [results.ResultWrite('assist_answers', rows)],
    )
    return recorder.sql[0]


@pytest.mark.asyncio
async def test_a_run_never_replaces_the_answer_of_a_newer_run() -> None:
    item = {'item_key': 1, 'analyser_id': 2, **_item_row()}
    sql = await _upsert_sql([item])
    assert 'excluded.run_created_at >= assist_answers.run_created_at' in sql


@pytest.mark.asyncio
async def test_item_and_box_statements_update_only_the_columns_they_name() -> None:
    item = {'item_key': 1, 'analyser_id': 2, **_item_row()}
    box = {
        'item_key': 1,
        'analyser_id': 2,
        'run_id': RUN,
        'run_created_at': OLD_TIME,
        'box_attributes': [],
    }
    item_set = (await _upsert_sql([item])).split(' DO UPDATE SET ')[1].split(' WHERE ')[0]
    box_set = (await _upsert_sql([box])).split(' DO UPDATE SET ')[1].split(' WHERE ')[0]
    assert 'box_attributes' not in item_set
    assert 'attributes' in item_set
    assert 'attributes =' not in box_set.replace('box_attributes =', '')
    assert 'box_attributes = excluded.box_attributes' in box_set


@pytest.mark.asyncio
async def test_the_opinion_statement_moves_created_at_even_for_an_unchanged_empty_answer() -> None:
    recorder = _Recorder()
    row = {'item_key': 1, 'project_id': PROJECT, 'analyser_id': 2, **opinion_row(outcome='empty')}
    await upsert_distinct(
        fake_session(recorder),
        results.RESULT_SPECS['class_opinions'].model,
        [row],
        key=('item_key', 'source'),
    )
    sql = recorder.sql[0]
    assert 'created_at = excluded.created_at' in sql
    assert 'now()' in sql
