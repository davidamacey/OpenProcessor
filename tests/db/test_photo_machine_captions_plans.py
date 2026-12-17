"""The statements of ``photo_machine_captions`` and what the word search does with a caption (pending the wave run:
needs PostgreSQL 18).

Plans, as the application role under row-level security on a project of 100,000 photos beside a neighbour: the page of
photos still to caption reads ``ix_photos_project_photo`` for the range and order and each photo's ``photo_state`` and
caption by their primary keys; the page of captions and the read of one caption read ``pk_photo_machine_captions``; no
library table is read by a sequential scan.

Behaviour on the database: the search document holds a caption's words while the library's ``machine_captions`` switch
is on and not while it is off; a person's own caption is a different text that no write here touches; the page skips a
hidden, locked, trashed or captioned photo; the erase of a photo removes its caption.
"""

from __future__ import annotations

import uuid
from typing import Any

import psycopg
import pytest
from _plan_seed import analyse, library, neighbour
from _research_seed import make_project
from _site_plan import compiled, plan_of, plan_of_call

from src.db.repos.photo_machine_captions import (
    ELIGIBLE_NOW,
    UNCAPTIONED_PAGE,
    MachineCaption,
    caption_of,
    captioned_page,
    still_eligible,
    upsert_captions,
)
from src.db.repos.search_copy import _REFRESH


pytestmark = pytest.mark.db

LARGE = ('photos', 'photo_state', 'photo_machine_captions')
PAGE = 200
# A point read: ``photo_key`` is unique across projects (``photos`` primary key) and the table keeps a foreign-key
# index on it beside the primary key, so the planner may read one caption by either index. A page must read the
# project-leading primary key.
BY_KEY = ('pk_photo_machine_captions', 'ix_photo_machine_captions_photo_key')


def _reads_by_key(plan: str) -> bool:
    return any(index in plan for index in BY_KEY)


def _settings(conn: Any, project: uuid.UUID, library_json: str) -> None:
    conn.execute(
        'INSERT INTO project_settings (project_id, updated_by, library) VALUES (%s, %s, %s::jsonb) '
        'ON CONFLICT (project_id) DO UPDATE SET library = EXCLUDED.library',
        (project, 'test', library_json),
    )


def _states(conn: Any, project: uuid.UUID) -> None:
    conn.execute(
        'INSERT INTO photo_state (photo_key, project_id, revision, updated_at) '
        'SELECT photo_key, project_id, 1, now() FROM photos WHERE project_id = %s',
        (project,),
    )


@pytest.fixture(scope='module')
def planner(pg):
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        project = make_project(conn, f'captions-{uuid.uuid4().hex[:8]}')
        library(conn, project)
        other = neighbour(conn, photos=200_000)
        _states(conn, project)
        # the neighbour's photos are captioned too: the project is a minority of the table, so a scan of the
        # foreign-key index on photo_key alone would read other projects' captions to fill one page
        conn.execute(
            'INSERT INTO photo_machine_captions (project_id, photo_key, text, model_label) '
            "SELECT project_id, photo_key, 'a cat', 'model' FROM photos WHERE project_id = %s",
            (other,),
        )
        conn.execute(
            'INSERT INTO photo_machine_captions (project_id, photo_key, text, model_label) '
            "SELECT project_id, photo_key, 'a dog', 'model' FROM photos WHERE project_id = %s "
            'AND photo_key %% 2 = 0',
            (project,),
        )
        analyse(conn, *LARGE)
        yield conn, project


def test_the_page_of_photos_without_a_caption_reads_the_photo_range_and_each_key_once(
    planner: Any,
) -> None:
    conn, project = planner
    plan = plan_of(
        conn, UNCAPTIONED_PAGE, {'project': project, 'after': 0, 'limit': PAGE}, project=project
    )

    assert 'ix_photos_project_photo' in plan or 'pk_photos' in plan, plan
    assert 'pk_photo_state' in plan, plan
    assert 'pk_photo_machine_captions' in plan, plan
    for table in LARGE:
        assert f'Seq Scan on {table}' not in plan, plan


def test_the_check_before_a_write_reads_each_key_by_its_primary_keys(planner: Any) -> None:
    conn, project = planner
    plan = plan_of(
        conn, ELIGIBLE_NOW, {'project': project, 'keys': [5, 500, 50_000]}, project=project
    )
    again = plan_of_call(conn, lambda s: still_eligible(s, project, [5, 500]), project=project)

    for found in (plan, again):
        assert 'pk_photos' in found or 'ix_photos_project_photo' in found, found
        assert 'pk_photo_state' in found, found
        for table in LARGE:
            assert f'Seq Scan on {table}' not in found, found


def test_the_page_of_captions_reads_the_primary_key(planner: Any) -> None:
    conn, project = planner
    plan = plan_of_call(conn, lambda s: captioned_page(s, project, 0, PAGE), project=project)

    assert 'pk_photo_machine_captions' in plan, plan
    assert 'Seq Scan on photo_machine_captions' not in plan, plan


def test_the_read_of_one_caption_reads_the_primary_key(planner: Any) -> None:
    conn, project = planner
    plan = plan_of_call(conn, lambda s: caption_of(s, project, 5), project=project)

    assert _reads_by_key(plan), plan


def test_the_search_refresh_reads_the_caption_and_the_switch_by_their_keys(planner: Any) -> None:
    conn, project = planner
    plan = plan_of(conn, _REFRESH, {'keys': [5, 500, 50_000]}, project=project)

    assert _reads_by_key(plan), plan
    assert 'Seq Scan on photo_machine_captions' not in plan, plan


def test_the_batch_write_is_one_statement_over_the_primary_key(planner: Any) -> None:
    conn, project = planner
    plan = plan_of_call(
        conn,
        lambda s: upsert_captions(s, project, [MachineCaption(7, 'a boat', 'model')]),
        project=project,
    )

    assert 'pk_photo_machine_captions' in plan, plan


# --- behaviour ----------------------------------------------------------------------------------


@pytest.fixture
def world(pg):
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        project = make_project(conn, f'captionsb-{uuid.uuid4().hex[:8]}')
        library(conn, project, rows=6)
        _states(conn, project)
        keys = [
            r[0]
            for r in conn.execute(
                'SELECT photo_key FROM photos WHERE project_id = %s ORDER BY photo_key', (project,)
            )
        ]
        yield conn, project, keys


def _refresh(conn: Any, keys: list[int]) -> None:
    sql, values = compiled(_REFRESH, {'keys': keys})
    conn.execute(sql, values)


def _finds(conn: Any, key: int, word: str) -> bool:
    row = conn.execute(
        "SELECT doc @@ to_tsquery('op_simple', %s) FROM photo_search WHERE photo_key = %s",
        (word, key),
    ).fetchone()
    return bool(row and row[0])


def _caption(conn: Any, project: uuid.UUID, key: int, text: str = 'a dog on a beach') -> None:
    conn.execute(
        'INSERT INTO photo_machine_captions (project_id, photo_key, text, model_label) '
        'VALUES (%s, %s, %s, %s)',
        (project, key, text, 'model'),
    )


def test_a_search_for_a_caption_word_finds_the_photo_while_the_switch_is_on(world: Any) -> None:
    conn, project, keys = world
    _caption(conn, project, keys[0])
    _refresh(conn, keys)

    assert _finds(conn, keys[0], 'beach')
    assert not _finds(conn, keys[1], 'beach')


def test_the_switch_off_leaves_the_caption_out_of_the_document(world: Any) -> None:
    conn, project, keys = world
    _caption(conn, project, keys[0])
    _settings(conn, project, '{"machine_captions": false}')
    _refresh(conn, keys)

    assert not _finds(conn, keys[0], 'beach')


def test_a_persons_own_caption_is_a_different_text_that_stays(world: Any) -> None:
    conn, project, keys = world
    conn.execute("UPDATE photo_state SET caption = 'my holiday' WHERE photo_key = %s", (keys[0],))
    _caption(conn, project, keys[0])
    _refresh(conn, keys)

    assert _finds(conn, keys[0], 'holiday')
    assert _finds(conn, keys[0], 'beach')
    kept = conn.execute(
        'SELECT caption FROM photo_state WHERE photo_key = %s', (keys[0],)
    ).fetchone()
    assert kept == ('my holiday',)


def test_the_page_skips_hidden_locked_trashed_and_captioned_photos(world: Any) -> None:
    conn, project, keys = world
    conn.execute('UPDATE photo_state SET hidden = true WHERE photo_key = %s', (keys[0],))
    conn.execute(
        'UPDATE photo_state SET hidden = true, locked = true WHERE photo_key = %s', (keys[1],)
    )
    conn.execute('UPDATE photo_state SET trashed_at = now() WHERE photo_key = %s', (keys[2],))
    _caption(conn, project, keys[3])
    sql, values = compiled(UNCAPTIONED_PAGE, {'project': project, 'after': 0, 'limit': PAGE})

    page = [r[0] for r in conn.execute(sql, values)]

    assert page == keys[4:]


def test_the_erase_of_a_photo_removes_its_caption(world: Any) -> None:
    conn, project, keys = world
    _caption(conn, project, keys[0])
    conn.execute('DELETE FROM photos WHERE photo_key = %s', (keys[0],))

    assert conn.execute(
        'SELECT count(*) FROM photo_machine_captions WHERE photo_key = %s', (keys[0],)
    ).fetchone() == (0,)
