"""The library's word search reads every text of a photo, whatever the plate settings (plan 15b), against PostgreSQL.

The document ``photo_search.doc`` holds the title, caption, keywords, every whole-photo copy-text line (a line on a
plate box included) and the text read on the photo's boxes, as one unweighted document. ``op_photos_matching(query)`` is
the one definer function the word filter, the ranked words and the core text search go through; it takes no plate
argument, so one query serves a library whose plate mode is ``raw``, ``off`` by its row or ``off`` by the deployment
ceiling. Pending the wave run.

The statements run as the application role under row-level security (``_app_plan.as_app``), the way the API runs
them.
"""

from __future__ import annotations

import re
import uuid

import psycopg
import pytest
from _app_plan import as_app
from _plan_seed import boxes, detections_and_results, library
from _research_seed import make_project

from src.db.migrations.schema_0086.apply import REBUILD_SCOPE
from src.db.repos.search_copy import rebuild_documents_sql
from src.db.search_config import SEARCH_CONFIG


pytestmark = pytest.mark.db

PLATE = 'ZZ99QQ88'
READ_TWICE = 'ZZ77RR66'
OCR_ONLY = 'ZZ55SS44'
VISIBLE = 'harbour'
TOP_LEFT_BOX = '{0.1,0.1,0.3,0.2}'
MOVED_BOX = '{0.5,0.5,0.7,0.6}'
ON_PLATE = '{0.12,0.12,0.28,0.18}'
ELSEWHERE = '{0.6,0.6,0.9,0.7}'


@pytest.fixture(scope='module')
def world(pg):
    """A library of four photos, each with a plate box at the top left.

    0: the plate read on the box and a line elsewhere; 1: a line elsewhere only; 2: a plate read on the box and
    the same characters as a whole-photo line on the box; 3: a line on the box and no reading at all."""
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        project = make_project(conn, f'platemode-{uuid.uuid4().hex[:8]}')
        library(conn, project, rows=4)
        det = detections_and_results(conn, project)
        boxes(conn, project, det)
        keys = [
            r[0]
            for r in conn.execute(
                'SELECT photo_key FROM photos WHERE project_id = %s ORDER BY photo_key', (project,)
            )
        ]
        conn.execute(
            f"UPDATE box_state SET bbox = '{TOP_LEFT_BOX}'::real[] WHERE project_id = %s",
            (project,),
        )
        for key, reading in ((keys[0], PLATE), (keys[2], READ_TWICE)):
            conn.execute(
                'UPDATE box_state SET text = %s, text_fold = %s WHERE item_key IN '
                '(SELECT item_key FROM items WHERE photo_key = %s)',
                (reading, reading, key),
            )
        lines = (
            (keys[0], f'sunny {VISIBLE}', ELSEWHERE),
            (keys[1], f'sunny {VISIBLE}', ELSEWHERE),
            (keys[2], READ_TWICE, ON_PLATE),
            (keys[3], OCR_ONLY, ON_PLATE),
        )
        for key, line, box in lines:
            conn.execute(
                'INSERT INTO text_lines (project_id, photo_key, analyser_id, seq, text, box_norm) '
                f"VALUES (%s, %s, %s, 0, %s, '{box}'::real[])",
                (project, key, det, line),
            )
        conn.execute(rebuild_documents_sql(SEARCH_CONFIG))
        yield conn, project, keys


def found(world, words: str) -> set[int]:
    conn, project, _ = world
    with as_app(conn, project) as app:
        rows = app.execute(
            f"SELECT * FROM public.op_photos_matching(websearch_to_tsquery('{SEARCH_CONFIG}', %s))",
            (words,),
        ).fetchall()
    return {r[0] for r in rows}


def _doc(world, key: int) -> str:
    conn, project, _ = world
    with as_app(conn, project) as app:
        (doc,) = app.execute(
            'SELECT doc::text FROM photo_search WHERE photo_key = %s', (key,)
        ).fetchone()
    return doc


def test_a_typed_plate_finds_its_photo_by_the_reading_on_the_box(world) -> None:
    keys = world[2]
    assert found(world, PLATE) == {keys[0]}
    assert found(world, PLATE.lower()) == {keys[0]}


def test_the_same_plate_read_twice_is_found_by_its_reading_and_its_copy_line(world) -> None:
    keys = world[2]
    assert found(world, READ_TWICE) == {keys[2]}


def test_a_copy_line_on_a_box_with_no_reading_is_in_the_document_and_found(world) -> None:
    keys = world[2]
    assert found(world, OCR_ONLY) == {keys[3]}
    assert OCR_ONLY.lower() in _doc(world, keys[3])


def test_words_typed_elsewhere_on_the_photo_are_found(world) -> None:
    keys = world[2]
    assert found(world, VISIBLE) == set(keys[:2])


def test_a_phrase_and_a_plate_with_a_visible_word_find_the_photo(world) -> None:
    keys = world[2]
    assert found(world, f'{VISIBLE} {PLATE}') == {keys[0]}
    assert found(world, f'{PLATE} or {VISIBLE}') == set(keys[:2])


def test_excluding_the_plate_removes_its_photo(world) -> None:
    keys = world[2]
    assert found(world, f'{VISIBLE} -{PLATE}') == {keys[1]}


def test_a_typed_prefix_finds_the_plate(world) -> None:
    keys = world[2]
    prefix = f"to_tsquery('{SEARCH_CONFIG}', '{PLATE[:4].lower()}:*')"
    conn, project, _ = world
    with as_app(conn, project) as app:
        rows = app.execute(f'SELECT * FROM public.op_photos_matching({prefix})').fetchall()
    assert {r[0] for r in rows} == {keys[0]}


def test_the_document_is_one_unweighted_document(world) -> None:
    keys = world[2]
    assert PLATE.lower() in _doc(world, keys[0])
    for key in keys:
        assert re.search(r':\d+[ABC]', _doc(world, key)) is None


def test_a_moved_box_leaves_the_document_unchanged(world) -> None:
    conn, _project, keys = world
    before = _doc(world, keys[3])
    conn.execute(
        f"UPDATE box_state SET bbox = '{MOVED_BOX}'::real[] WHERE item_key IN "
        '(SELECT item_key FROM items WHERE photo_key = %s)',
        (keys[3],),
    )
    conn.execute(rebuild_documents_sql(SEARCH_CONFIG))
    assert _doc(world, keys[3]) == before
    conn.execute(
        f"UPDATE box_state SET bbox = '{TOP_LEFT_BOX}'::real[] WHERE item_key IN "
        '(SELECT item_key FROM items WHERE photo_key = %s)',
        (keys[3],),
    )


def test_one_definer_function_and_no_plate_helper_are_installed(world) -> None:
    conn, _project, _ = world
    rows = conn.execute(
        'SELECT p.proname, pg_get_function_identity_arguments(p.oid) FROM pg_proc p '
        "JOIN pg_namespace n ON n.oid = p.pronamespace WHERE n.nspname = 'public' "
        "AND p.proname IN ('op_photos_matching', 'op_search_query', 'op_search_doc') ORDER BY 1, 2"
    ).fetchall()
    assert rows == [('op_photos_matching', 'q_query tsquery')]


def test_the_revision_rebuilds_only_the_documents_that_change(world) -> None:
    conn, _project, keys = world
    conn.execute(
        "UPDATE photo_search SET doc = to_tsvector(%s, 'harbour') WHERE photo_key = %s",
        (SEARCH_CONFIG, keys[3]),
    )
    untouched = conn.execute(
        'SELECT xmin::text FROM photo_search WHERE photo_key = %s', (keys[1],)
    ).fetchone()
    assert found(world, OCR_ONLY) == set()

    conn.execute(rebuild_documents_sql(SEARCH_CONFIG, scope=REBUILD_SCOPE))

    assert found(world, OCR_ONLY) == {keys[3]}
    assert (
        conn.execute(
            'SELECT xmin::text FROM photo_search WHERE photo_key = %s', (keys[1],)
        ).fetchone()
        == untouched
    )
