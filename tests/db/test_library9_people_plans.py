"""Plans of the statements that read the people of a library and their faces: what waits for the person (lane L-PP)
and the face regions of files (lane L-FR). The world is the people library of ``_people_handle.PEOPLE_SEED``
(100,000 faces, 2,000 people, a neighbour of 200,000 photos) with the pinned, counted and named people below."""

from __future__ import annotations

import uuid
from collections.abc import Iterator, Mapping
from typing import Any

import psycopg
import pytest
from _library9_frame import named, psycopg_style
from _library9_people_frame import count_and_name_people, settle_entity_state
from _library_people_seed import SEED_TIMEOUT_S
from _people_handle import PEOPLE_SEED, PROJECT_FACES, people_from_handle
from _site_plan import explain
from fixtures.seed_cache import Seed, seed_handle

from src.db.repos import library_people_reads as reads


pytestmark = [pytest.mark.db, pytest.mark.timeout(SEED_TIMEOUT_S)]


def _extras(conn: Any, handle: Mapping[str, Any]) -> dict[str, Any]:
    conn.execute(
        'INSERT INTO person_details (entity_key, project_id, pinned_at) '
        'SELECT entity_key, project_id, CASE WHEN entity_key % 100 = 0 THEN now() END '
        "FROM entities WHERE kind = 'person' ON CONFLICT DO NOTHING"
    )
    conn.execute('ANALYZE person_details')
    count_and_name_people(conn)
    settle_entity_state(conn, people_from_handle(handle).project)
    return dict(handle)


PG_SEED = Seed(_extras, on=PEOPLE_SEED)


@pytest.fixture(scope='module')
def people_planner(pg: Any) -> Iterator[tuple[Any, dict[str, Any]]]:
    """``(connection, params)``: the people library as the grouping job and the owner leave it."""
    people = people_from_handle(seed_handle(pg, PG_SEED))
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        yield conn, {'p': people.project, 'states': list(reads.OWNING), 'cap': 10_001}


def _assert_bounded(plan: str, *, probes: str) -> None:
    assert probes in plan, f'{probes} is not used:\n{plan}'
    assert 'Seq Scan on entity_state' not in plan, plan
    assert 'Limit' in plan, f'the count does not stop at its cap:\n{plan}'


def _photo_keys(conn: Any, project: uuid.UUID, n: int = 200) -> list[int]:
    rows = conn.execute(
        'SELECT photo_key FROM photos WHERE project_id = %s ORDER BY photo_key LIMIT %s',
        (project, n),
    ).fetchall()
    return [r[0] for r in rows]


def test_the_unnamed_people_count_uses_the_people_list_index(people_planner) -> None:
    conn, params = people_planner
    statement = psycopg_style(reads.people_total_statement(include_hidden=False, named=False))
    _assert_bounded(
        explain(conn, statement, params, project=params['p']), probes='ix_entity_state_list'
    )


def test_the_review_faces_count_reads_the_review_index_and_the_listed_people_by_index(
    people_planner,
) -> None:
    """The count walks the partial review index (the faces in review only) and stops at its cap. The listed
    people are read through an index too: the planner merges them with the faces in review (people sorted by
    key) or probes each by its key, whichever it prices lower; neither reads a table in sequence."""
    conn, params = people_planner
    statement = psycopg_style(reads.review_faces_statement())
    plan = explain(conn, statement, params, project=params['p'])
    _assert_bounded(plan, probes='ix_face_state_review')
    assert 'pk_entity_state' in plan or 'ix_entity_state_list' in plan, plan
    assert 'Seq Scan on face_state' not in plan, plan


def test_the_unassigned_faces_count_stops_at_its_cap(people_planner) -> None:
    conn, params = people_planner
    plan = explain(conn, psycopg_style(reads._FACES_UNASSIGNED), params, project=params['p'])
    assert 'uq_faces_face_id' in plan or 'pk_face_state' in plan, plan
    assert 'Limit' in plan, plan


def test_the_review_person_walks_the_people_list_in_order_and_probes_each_person(
    people_planner,
) -> None:
    conn, params = people_planner
    plan = explain(
        conn, psycopg_style(reads.review_person_statement()), params, project=params['p']
    )
    assert 'ix_entity_state_list' in plan, plan
    assert 'ix_face_state_review' in plan, plan
    assert 'Seq Scan on entity_state' not in plan, plan
    assert 'Seq Scan on face_state' not in plan, plan


def test_the_faces_held_count_of_a_purge_reads_the_project_face_range_once(people_planner) -> None:
    """Both counts are one pass over the project's range of an index that begins with the project; no
    other library's face is read. The neighbour holds twice the faces, so a walk of ``ix_faces_photo_key`` in
    full (the order ``count(DISTINCT photo_key)`` wants) or a scan of ``faces`` would read them."""
    conn, params = people_planner
    plan = explain(conn, psycopg_style(reads._FACES_HELD), params, project=params['p'])
    assert any(index in plan for index in PROJECT_FACES.split('|')), plan
    assert plan.count('on faces') == 1, plan
    assert 'ix_faces_photo_key' not in plan, plan
    assert 'Seq Scan on faces' not in plan, plan
    assert 'Seq Scan on photos' not in plan, plan


def test_pp1_the_pinned_block_of_the_people_list_reads_the_pinned_index_and_each_person_by_key(
    people_planner,
) -> None:
    conn, params = people_planner
    statement = psycopg_style(reads.pinned_people_statement(include_hidden=False, named=None))
    plan = explain(conn, statement, {**params, 'pinned_max': reads.PINNED_MAX}, project=params['p'])
    assert 'ix_person_details_pinned' in plan, plan
    assert 'pk_entity_state' in plan, plan
    assert 'Seq Scan on entity_state' not in plan, plan
    assert 'Seq Scan on person_details' not in plan, plan


def test_f1_the_regions_walk_reads_the_next_photos_by_key_and_probes_each_ledger_row(
    people_planner,
) -> None:
    from src.db.repos import face_regions

    conn, params = people_planner
    binds = {'project': params['p'], 'after': 0, 'limit': 200}
    plan = explain(conn, named(face_regions.PHOTOS_PAGE), binds, project=params['p'])
    assert 'Seq Scan on photos' not in plan, plan
    assert 'Seq Scan on analysis_ledger' not in plan, plan
    assert 'Limit' in plan, plan


def test_f2_the_faces_of_a_page_of_photos_use_the_photo_index(people_planner) -> None:
    from src.db.repos import face_regions

    conn, params = people_planner
    binds = {'project': params['p'], 'keys': _photo_keys(conn, params['p'])}
    plan = explain(conn, named(face_regions.FACES), binds, project=params['p'])
    assert 'ix_faces_photo_key' in plan, plan
    assert 'Seq Scan on faces' not in plan, plan


def test_f3_the_people_of_a_page_of_names_read_the_people_list_index_not_the_table(
    people_planner,
) -> None:
    from src.db.repos import face_regions

    conn, params = people_planner
    binds = {'project': params['p'], 'names': ['ada', 'bea', 'cyd']}
    plan = explain(conn, named(face_regions.PEOPLE_BY_NAME), binds, project=params['p'])
    assert 'ix_entity_state_list' in plan, plan
    assert 'Seq Scan on entity_state' not in plan, plan


def test_f4_the_walk_of_named_photos_reaches_the_faces_by_index(people_planner) -> None:
    """The export's walk: the next photos with a confirmed named face, a page by key. The planner reads the
    cheaper side: the faces in photo order when many are named, the named people's faces first (then sorted)
    when few are; both reach ``faces`` by an index and never scan it."""
    from src.db.repos import face_regions

    conn, params = people_planner
    binds = {'project': params['p'], 'after': 0, 'limit': 512}
    plan = explain(conn, named(face_regions.NAMED_PHOTOS), binds, project=params['p'])
    assert 'ix_faces_photo_key' in plan or 'pk_faces' in plan, plan
    assert 'Seq Scan on faces' not in plan, plan
    assert 'Seq Scan on face_state' not in plan, plan
    assert 'Limit' in plan, plan


def test_f5_the_named_faces_of_a_chunk_of_photos_use_the_photo_index(people_planner) -> None:
    from src.db.repos import face_regions

    conn, params = people_planner
    binds = {'project': params['p'], 'keys': _photo_keys(conn, params['p'], 512)}
    plan = explain(conn, named(face_regions.NAMED_FACES), binds, project=params['p'])
    assert 'ix_faces_photo_key' in plan, plan
    assert 'Seq Scan on faces' not in plan, plan


def test_f6_the_sizes_of_a_chunk_of_photos_are_read_by_primary_key(people_planner) -> None:
    from src.db.repos import face_regions

    conn, params = people_planner
    binds = {'project': params['p'], 'keys': _photo_keys(conn, params['p'], 512)}
    plan = explain(conn, named(face_regions.SIZES), binds, project=params['p'])
    assert 'Seq Scan on photos' not in plan, plan
