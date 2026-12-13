"""The policy row, the effective mode on a loaded record, and the one-text groups, on a real database.

Readings are synthetic: 12 characters, or a character outside A to Z and 0 to 9, so none is a real
registration mark. The pattern of ``test_crop_page_box_text.py``.
"""

from __future__ import annotations

import datetime as dt
from typing import Any

import psycopg
import pytest
from _item_read_support import new_project, seed_items
from _storage_seed import analyser

from src.db.repos.item_records import load_item_records
from src.db.repos.plate_text_groups import group_rows, group_total, representatives
from src.db.repos.privacy_policies import read_policy
from src.db.repos.region_text import finish_run, open_run
from src.db.repos.results import ResultWrite, upsert_results
from src.db.session import async_session_factory, project_tx
from src.services.curation import plate_text_groups
from src.services.curation.list_cursor import CursorError


pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]

STAMP = dt.datetime(2026, 11, 20, 9, 0, tzinfo=dt.UTC)
# (item index, box id, text fold, tier, score): two items share one fold, a third item has another,
# a `none` reading and an unread box hold no group, and one fold has a confident and a partial box
READINGS: list[tuple[int, str, str | None, str | None, float]] = [
    (0, 'b1', 'QW3RT7YU1OP9', 'partial', 0.5),
    (1, 'b1', 'QW3RT7YU1OP9', 'confident', 0.4),
    (1, 'b2', 'AB-12', 'partial', 0.9),
    (2, 'b1', 'MN8BV5CX2ZL4', 'partial', 0.7),
    (2, 'b2', 'ZZ-99', 'none', 0.9),
    (3, 'b1', None, None, 0.9),
]


@pytest.fixture
def world(pg_env: Any) -> tuple[Any, list[int]]:
    with psycopg.connect(pg_env.conninfo('super'), autocommit=True) as conn:
        project = new_project(conn)
        seed_items(conn, project, rows=4)
        keys = [
            r[0]
            for r in conn.execute(
                'SELECT item_key FROM item_state WHERE project_id = %s ORDER BY item_key',
                (project,),
            )
        ]
        for n, box_id, fold, tier, score in READINGS:
            conn.execute(
                'INSERT INTO box_state (project_id, item_key, box_id, bbox, state, score, detector, '
                'text, text_fold, text_tier, detected_at, ordinal) VALUES (%s, %s, %s, '
                "'{0.1,0.1,0.2,0.3}'::real[], 'accepted', %s, 'det', %s, %s, %s, %s, 0)",
                (
                    project,
                    keys[n],
                    box_id,
                    score,
                    fold,
                    fold,
                    tier,
                    STAMP + dt.timedelta(minutes=n),
                ),
            )
        conn.execute('ANALYZE box_state')
    return project, keys


def _policy(pg_env: Any, project: Any, mode: str) -> None:
    with psycopg.connect(pg_env.conninfo('super'), autocommit=True) as conn:
        conn.execute(
            'INSERT INTO privacy_policies (project_id, plate_mode, updated_by) VALUES (%s, %s, %s)',
            (project, mode, 'test'),
        )


@pytest.mark.asyncio
async def test_a_project_with_no_policy_row_has_none(world: Any, pg_env: Any) -> None:
    project, _keys = world
    async with async_session_factory()() as session, project_tx(session, project):
        assert await read_policy(session, project) is None
    _policy(pg_env, project, 'raw')
    async with async_session_factory()() as session, project_tx(session, project):
        row = await read_policy(session, project)
    assert row is not None
    assert (row.plate_mode, row.raw_retention_days, row.revision) == ('raw', None, 1)


@pytest.mark.asyncio
@pytest.mark.parametrize(('row', 'expected'), [(None, 'raw'), ('off', 'off'), ('raw', 'raw')])
async def test_a_loaded_record_carries_the_effective_mode(
    world: Any, pg_env: Any, row: str | None, expected: str
) -> None:
    project, keys = world
    if row is not None:
        _policy(pg_env, project, row)
    async with async_session_factory()() as session, project_tx(session, project):
        records = await load_item_records(session, keys)
    assert {r.text_mode for r in records} == {expected}


@pytest.mark.asyncio
async def test_the_groups_are_the_folded_texts_of_partial_and_confident_readings_in_order(
    world: Any,
) -> None:
    project, _keys = world
    async with async_session_factory()() as session, project_tx(session, project):
        rows = await group_rows(session, project, None, 10)
        total = await group_total(session, project)
        reps = await representatives(session, project, [r.text_fold for r in rows])
    assert [(r.text_fold, r.n_items) for r in rows] == [
        ('AB-12', 1),
        ('MN8BV5CX2ZL4', 1),
        ('QW3RT7YU1OP9', 2),
    ]
    assert total == (3, False)
    first = rows[2]
    assert (first.first_at, first.last_at) == (STAMP, STAMP + dt.timedelta(minutes=1))
    # the confident reading stands for its group, not the better-scored partial one
    assert reps['QW3RT7YU1OP9'].box_id == 'b1'
    assert reps['AB-12'].box_id == 'b2'
    assert 'ZZ-99' not in reps


@pytest.mark.asyncio
async def test_the_keyset_resumes_after_the_last_folded_text(world: Any) -> None:
    project, _keys = world
    async with async_session_factory()() as session, project_tx(session, project):
        one = await group_rows(session, project, None, 1)
        rest = await group_rows(session, project, one[-1].text_fold, 10)
    assert [r.text_fold for r in one + rest] == ['AB-12', 'MN8BV5CX2ZL4', 'QW3RT7YU1OP9']


@pytest.mark.asyncio
async def test_off_leaves_a_workspace_of_ordinary_text_its_groups(
    world: Any, pg_env: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    project, _keys = world
    monkeypatch.setattr(plate_text_groups, 'project_api_base', lambda: '/curation/projects/p')
    _policy(pg_env, project, 'off')
    async with async_session_factory()() as session:
        ordinary = await plate_text_groups.list_groups(session, project, None, 2)
    assert (ordinary.effective_mode, ordinary.total) == ('off', 3)
    assert [g.text for g in ordinary.groups] == ['AB-12', 'MN8BV5CX2ZL4']


@pytest.mark.asyncio
async def test_the_route_service_pages_by_cursor_and_holds_no_group_while_off(
    world: Any, pg_env: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    project, _keys = world
    monkeypatch.setattr(plate_text_groups, 'project_api_base', lambda: '/curation/projects/p')
    with psycopg.connect(pg_env.conninfo('super'), autocommit=True) as conn:
        conn.execute("UPDATE projects SET kind = 'library' WHERE id = %s", (project,))
    _policy(pg_env, project, 'off')
    async with async_session_factory()() as session:
        off = await plate_text_groups.list_groups(session, project, None, 2)
    assert (off.effective_mode, off.groups, off.total) == ('off', [], 0)

    with psycopg.connect(pg_env.conninfo('super'), autocommit=True) as conn:
        conn.execute('DELETE FROM privacy_policies WHERE project_id = %s', (project,))
    async with async_session_factory()() as session:
        page = await plate_text_groups.list_groups(session, project, None, 2)
        assert [g.text for g in page.groups] == ['AB-12', 'MN8BV5CX2ZL4']
        assert page.next_cursor is not None
        assert page.total == 3
        rep = page.groups[0].representative
        assert rep.same_text_as == f'{rep.crop_id}:{rep.box_id}'
        assert rep.thumbnail_url is not None
        assert rep.thumbnail_url.startswith('/curation/projects/p/crops/')
        last = await plate_text_groups.list_groups(session, project, page.next_cursor, 2)
        assert [g.text for g in last.groups] == ['QW3RT7YU1OP9']
        assert last.next_cursor is None
        assert last.total == 3
        with pytest.raises(CursorError):
            await plate_text_groups.list_groups(session, project, 'not-a-cursor', 2)


@pytest.mark.asyncio
async def test_a_reading_is_stored_with_its_tier_and_the_finished_pass_that_read_it(
    world: Any, pg_env: Any
) -> None:
    project, keys = world
    with psycopg.connect(pg_env.conninfo('super'), autocommit=True) as conn:
        reader = analyser(conn, 'text_reader', 'reader-test')
        conn.execute(
            'INSERT INTO region_boxes (project_id, item_key, box_id, analyser_id, region_seq, bbox, '
            "state) VALUES (%s, %s, 'b9', %s, 1, '{0.1,0.1,0.2,0.3}'::real[], 'accepted')",
            (project, keys[3], reader),
        )
    runs = []
    for _ in range(
        2
    ):  # a second pass opens after the first finished: the open-pass index allows it
        async with async_session_factory()() as session, project_tx(session, project):
            run = await open_run(
                session,
                project,
                trigger='region_pass',
                reader='reader-test',
                reader_version='1',
                created_by='test',
            )
            await finish_run(session, project, run, {'boxes_read': 1, 'partial': 1})
        runs.append(run)
    reading = {
        'item_key': keys[3], 'box_id': 'b9', 'reader': 'ocr', 'analyser_id': reader,
        'text': 'QW3RT7YU1OP9', 'text_raw': 'QW3RT7YU1OP9', 'text_frame': 'QW3RT7YU1OP9',
        'invalid': None, 'confidence': 0.9, 'conf_char_min': 0.8, 'tier': 'partial',
        'run_id': runs[1],
    }  # fmt: skip
    async with async_session_factory()() as session, project_tx(session, project):
        await upsert_results(session, project, [ResultWrite('box_texts', [reading])])

    with psycopg.connect(pg_env.conninfo('super'), autocommit=True) as conn:
        row = conn.execute(
            'SELECT t.tier, t.run_id, t.conf_char_min FROM box_texts t JOIN region_boxes r '
            "ON r.box_key = t.box_key WHERE r.project_id = %s AND r.box_id = 'b9'",
            (project,),
        ).fetchone()
        finished = conn.execute(
            'SELECT count(*) FROM region_text_runs WHERE project_id = %s AND finished_at IS NOT NULL',
            (project,),
        ).fetchone()
    assert row == ('partial', runs[1], pytest.approx(0.8))
    assert finished == (2,)
