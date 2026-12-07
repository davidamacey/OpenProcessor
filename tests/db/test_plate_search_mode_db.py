"""The library's word search and the mode of plate reading (chapter 18, G-15), against PostgreSQL.

A library whose effective mode is ``off`` (the policy row or the ceiling) may still hold plate readings stored in an
earlier ``raw`` period, in ``box_state`` and so in ``photo_search.doc``. The word search must not find a photo by
that text while the mode is ``off``, whether the typed words ask for it alone, in a phrase, or by exclusion, and must
find it while the mode is ``raw``. Text typed elsewhere on the photo (a whole-photo line) is found in both modes.

The statements run as the application role under row-level security (``_app_plan.as_app``), the way the API runs
them: ``op_photos_matching(query, plates)`` is the definer function the word filter, the ranked words and the core
text search all go through.
"""

from __future__ import annotations

import uuid

import psycopg
import pytest
from _app_plan import as_app
from _plan_seed import boxes, detections_and_results, library
from _research_seed import make_project

from src.db.repos.search_copy import rebuild_sql
from src.db.search_config import SEARCH_CONFIG


pytestmark = pytest.mark.db

PLATE = 'ZZ99QQ88'
VISIBLE = 'harbour'


@pytest.fixture(scope='module')
def world(pg):
    """A library of three photos: the first has the plate on a box and a whole-photo line; the second a line only."""
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        project = make_project(conn, f'platemode-{uuid.uuid4().hex[:8]}')
        library(conn, project, rows=3)
        det = detections_and_results(conn, project)
        boxes(conn, project, det)
        keys = [
            r[0]
            for r in conn.execute(
                'SELECT photo_key FROM photos WHERE project_id = %s ORDER BY photo_key', (project,)
            )
        ]
        conn.execute(
            'UPDATE box_state SET text = %s, text_fold = %s WHERE item_key IN '
            '(SELECT item_key FROM items WHERE photo_key = %s)',
            (PLATE, PLATE, keys[0]),
        )
        for key in keys[:2]:
            conn.execute(
                'INSERT INTO text_lines (project_id, photo_key, analyser_id, seq, text, box_norm) '
                "VALUES (%s, %s, %s, 0, %s, '{0.6,0.6,0.9,0.7}'::real[])",
                (project, key, det, f'sunny {VISIBLE}'),
            )
        conn.execute(rebuild_sql(SEARCH_CONFIG))
        yield conn, project, keys


def found(world, words: str, *, plates: bool) -> set[int]:
    conn, project, _ = world
    with as_app(conn, project) as app:
        rows = app.execute(
            f"SELECT * FROM public.op_photos_matching(websearch_to_tsquery('{SEARCH_CONFIG}', %s), %s)",
            (words, plates),
        ).fetchall()
    return {r[0] for r in rows}


def test_a_typed_plate_finds_its_photo_only_while_plate_text_is_searchable(world) -> None:
    keys = world[2]
    assert found(world, PLATE, plates=True) == {keys[0]}
    assert found(world, PLATE, plates=False) == set()


def test_the_lowercase_and_folded_forms_of_the_plate_are_hidden_too(world) -> None:
    assert found(world, PLATE.lower(), plates=False) == set()


def test_words_typed_elsewhere_on_the_photo_are_found_in_both_modes(world) -> None:
    keys = world[2]
    for plates in (True, False):
        assert found(world, VISIBLE, plates=plates) == set(keys[:2])


def test_a_phrase_across_a_visible_word_and_the_plate_does_not_find_it_when_hidden(world) -> None:
    keys = world[2]
    phrase = f'"{VISIBLE} {PLATE}"'
    assert found(world, phrase, plates=True) == {keys[0]}
    assert found(world, phrase, plates=False) == set()


def test_a_plate_and_a_visible_word_together_find_it_only_when_visible(world) -> None:
    keys = world[2]
    assert found(world, f'{VISIBLE} {PLATE}', plates=True) == {keys[0]}
    assert found(world, f'{VISIBLE} {PLATE}', plates=False) == set()


def test_excluding_the_plate_does_not_reveal_it_when_hidden(world) -> None:
    keys = world[2]
    both = found(world, f'{VISIBLE} -{PLATE}', plates=True)
    hidden = found(world, f'{VISIBLE} -{PLATE}', plates=False)
    assert both == {keys[1]}
    assert hidden == set(keys[:2])


def test_an_or_query_still_finds_the_visible_side(world) -> None:
    keys = world[2]
    assert found(world, f'{PLATE} or {VISIBLE}', plates=False) == set(keys[:2])


def test_the_doc_filter_for_ranking_drops_the_plate_lexemes_only(world) -> None:
    conn, project, keys = world
    with as_app(conn, project) as app:
        shown = app.execute(
            'SELECT public.op_search_doc(doc, %s)::text FROM photo_search WHERE photo_key = %s',
            (False, keys[0]),
        ).fetchone()
        whole = app.execute(
            'SELECT public.op_search_doc(doc, %s)::text FROM photo_search WHERE photo_key = %s',
            (True, keys[0]),
        ).fetchone()
    assert PLATE.lower() not in shown[0]
    assert VISIBLE in shown[0]
    assert PLATE.lower() in whole[0]


def _matching(world, tsquery_sql: str, *, plates: bool) -> set[int]:
    conn, project, _ = world
    with as_app(conn, project) as app:
        rows = app.execute(
            f'SELECT * FROM public.op_photos_matching({tsquery_sql}, %s)', (plates,)
        ).fetchall()
    return {r[0] for r in rows}


def test_a_typed_prefix_keeps_its_star_and_hides_the_plate(world) -> None:
    keys = world[2]
    prefix = f"to_tsquery('{SEARCH_CONFIG}', '{PLATE[:4].lower()}:*')"
    assert _matching(world, prefix, plates=True) == {keys[0]}
    assert _matching(world, prefix, plates=False) == set()
    visible = f"to_tsquery('{SEARCH_CONFIG}', 'harb:*')"
    assert _matching(world, visible, plates=False) == set(keys[:2])


def test_a_weight_label_a_person_typed_cannot_reach_the_plate_weight(world) -> None:
    keys = world[2]
    wanted = f"to_tsquery('{SEARCH_CONFIG}', '{PLATE.lower()}:C')"
    assert _matching(world, wanted, plates=True) == {keys[0]}
    assert _matching(world, wanted, plates=False) == set()


def test_a_query_with_several_lexemes_restricts_every_one(world) -> None:
    conn, project, _ = world
    with as_app(conn, project) as app:
        (query,) = app.execute(
            "SELECT public.op_search_query(to_tsquery('simple', $$a & b:* & !c & (d | e)$$), false)::text"
        ).fetchone()
    assert query == "'a':ABD & 'b':*ABD & !'c':ABD & ( 'd':ABD | 'e':ABD )"
